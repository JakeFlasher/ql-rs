//! Daily price-limit and VWAP state-transition PIDE kernel.
//!
//! This module exposes a self-contained distributional state transition for
//! price-limit and rolling-VWAP reset valuation. All state arithmetic runs over
//! `Dual<32>` so primal transport and forward tangents share identical mass and
//! accumulator geometry.

use super::*;
use crate::contract::{
    CorporateAction, ExchangeableDividendRule, InstrumentClass, MissingObservationPolicy,
};
use crate::errors::CbPricingError;
use crate::market::ConvertibleMarketSnapshot;
use crate::pide::rolling_delivery::HistoryDfa;
use crate::resolve::ClauseOwner;
use crate::state::ObservationStatus;
use ql_ad::{Dual, Real};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::{Add, Mul};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W15BoardBand {
    Main10,
    ChiNext20,
    Star20,
    Convertible5,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W15SessionRegime {
    Open,
    LimitUp,
    LimitDown,
    Suspended,
    NoTrade,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W15LimitBand {
    pub up: f64,
    pub down: f64,
    pub tick_size: f64,
    pub rounding: W15LimitRounding,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum W15LimitRounding {
    /// Round the lower endpoint up and the upper endpoint down to venue ticks.
    #[default]
    VenueInnerTick,
    Continuous,
}

impl W15BoardBand {
    #[must_use]
    pub fn limit_band(self) -> W15LimitBand {
        band_for_board(self)
    }
}

impl W15LimitBand {
    pub fn validate(self) -> Result<(), CbPricingError> {
        validate_band(self)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W15RegimeParams {
    pub sigma: f64,
    pub jump_intensity: f64,
    pub volume_rate: f64,
    pub turnover_collapse: f64,
    pub transition_up: f64,
    pub transition_down: f64,
}

pub type W15JumpJet = Dual<32>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W15LimitVwapState {
    pub spot: W15JumpJet,
    pub reference_close: W15JumpJet,
    pub u20: W15JumpJet,
    pub q20: W15JumpJet,
    pub u1: W15JumpJet,
    pub q1: W15JumpJet,
    pub history: usize,
    pub regime: W15SessionRegime,
}

#[derive(Clone, Debug)]
pub struct W15LimitVwapConfig {
    pub board: W15BoardBand,
    pub reset_floor: f64,
    pub audited_bps: f64,
    pub contractual_min: f64,
    pub projection: CbVwapRollingProjection,
    pub jump_nodes: usize,
    pub max_working_cells: usize,
}

#[derive(Clone, Debug)]
pub struct PreparedW15LimitVwap {
    pub band: W15LimitBand,
    pub legal_history_states: usize,
    pub jump_bins: Vec<(f64, f64)>,
    pub spot_nodes: Vec<f64>,
    pub accumulator_nodes: [Vec<f64>; 4],
    pub regime_rows: Vec<Vec<f64>>,
    /// Canonical non-qualifying/qualifying transitions for a single owner.
    /// Joint owners expose the extreme low/high spot branches here.
    pub history_transitions: Vec<[usize; 2]>,
    pub history_threshold: f64,
    pub history_direction: u8,
    pub history_window: usize,
    history: W15History,
    schedule: Vec<(BoundResetFixing, Vec<Date>)>,
    fixing_axes: Vec<[Vec<f64>; 4]>,
    regime_params: Vec<W15RegimeParams>,
    reset_floor: f64,
    max_working_cells: usize,
}

pub struct W15KernelContext<'a> {
    pub market: &'a ConvertibleMarketSnapshot,
    pub model: &'a EbTwoNameJumpModel,
    pub prepared: &'a PreparedW15LimitVwap,
    pub regime_params: &'a [W15RegimeParams],
}

/// Diagnostics for one state slab.  The public state API remains compact,
/// while callers that need conservation checks can use this report-returning
/// sibling.
#[derive(Clone, Debug, PartialEq)]
pub struct W15LimitVwapReport {
    pub state: W15LimitVwapState,
    pub regime_mass_residual: f64,
    pub jump_mass_residual: f64,
    pub stock_moment_residual: f64,
    pub accumulator_moment_residual: f64,
    pub boundary_flux_residual: f64,
    pub cash_ordering_residual: f64,
    pub discontinuity_lanes: [bool; 32],
    pub tie_lanes: [bool; 32],
}

fn invalid(message: impl Into<String>) -> CbPricingError {
    CbPricingError::InvalidInput(message.into())
}

fn band_for_board(board: W15BoardBand) -> W15LimitBand {
    let limit = match board {
        W15BoardBand::Main10 => 0.10,
        W15BoardBand::ChiNext20 | W15BoardBand::Star20 => 0.20,
        W15BoardBand::Convertible5 => 0.05,
    };
    W15LimitBand {
        up: limit,
        down: limit,
        tick_size: 0.01,
        rounding: W15LimitRounding::VenueInnerTick,
    }
}

fn validate_band(band: W15LimitBand) -> Result<(), CbPricingError> {
    if !band.up.is_finite()
        || !band.down.is_finite()
        || band.up <= 0.0
        || band.down <= 0.0
        || band.up >= 1.0
        || band.down >= 1.0
    {
        return Err(invalid("W15 venue limit band must lie in (0,1)"));
    }
    if band.rounding == W15LimitRounding::VenueInnerTick
        && (!band.tick_size.is_finite() || band.tick_size <= 0.0)
    {
        return Err(invalid("W15 venue tick must be finite and positive"));
    }
    Ok(())
}

fn validate_params(params: W15RegimeParams) -> Result<(), CbPricingError> {
    if !params.sigma.is_finite()
        || params.sigma < 0.0
        || !params.jump_intensity.is_finite()
        || params.jump_intensity < 0.0
        || !params.volume_rate.is_finite()
        || params.volume_rate < 0.0
        || !params.turnover_collapse.is_finite()
        || !(0.0..=1.0).contains(&params.turnover_collapse)
        || !params.transition_up.is_finite()
        || !params.transition_down.is_finite()
        || params.transition_up < 0.0
        || params.transition_down < 0.0
        || params.transition_up + params.transition_down > 1.0 + 1e-12
    {
        return Err(invalid("invalid W15 regime parameters"));
    }
    Ok(())
}

fn regime_index(regime: W15SessionRegime) -> usize {
    match regime {
        W15SessionRegime::Open => 0,
        W15SessionRegime::LimitUp => 1,
        W15SessionRegime::LimitDown => 2,
        W15SessionRegime::Suspended => 3,
        W15SessionRegime::NoTrade => 4,
    }
}

fn jet_finite(jet: W15JumpJet) -> bool {
    jet.val.is_finite() && jet.d.iter().all(|lane| lane.is_finite())
}

#[inline]
fn jet_is_identically_zero(x: W15JumpJet) -> bool {
    x.val == 0.0 && x.d == [0.0; 32]
}

fn jump_bins(model: Option<CcbJumpModel>, nodes: usize) -> Result<Vec<(f64, f64)>, CbPricingError> {
    if nodes == 0 || nodes > 100_001 {
        return Err(invalid("invalid W15 jump quadrature size"));
    }
    if let Some(model) = model {
        let law = JumpLaw::new(
            model,
            &JumpAfvPideConfig {
                jump_nodes: nodes.max(3),
                ..JumpAfvPideConfig::default()
            },
        )?;
        if nodes == 1 {
            return Ok(vec![(law.bins.iter().map(|(x, p)| x * p).sum(), 1.0)]);
        }
        return Ok(law.bins);
    }
    let center = 0.5 * (nodes - 1) as f64;
    let mut bins = (0..nodes)
        .map(|i| (((i as f64 - center) * 0.05).exp(), 1.0 / nodes as f64))
        .collect::<Vec<_>>();
    let mean = bins.iter().map(|(x, p)| x * p).sum::<f64>();
    for (x, _) in &mut bins {
        *x /= mean;
    }
    validate_jump_bins(&bins)?;
    Ok(bins)
}

fn validate_jump_bins(bins: &[(f64, f64)]) -> Result<f64, CbPricingError> {
    let mass = bins.iter().map(|(_, p)| p).sum::<f64>();
    let mean = bins.iter().map(|(x, p)| x * p).sum::<f64>();
    if bins.is_empty()
        || bins
            .iter()
            .any(|(x, p)| !x.is_finite() || *x <= 0.0 || !p.is_finite() || !(0.0..=1.0).contains(p))
        || (mass - 1.0).abs() > 1e-12
        || !mean.is_finite()
        || mean <= 0.0
    {
        return Err(invalid("invalid W15 jump quadrature"));
    }
    Ok(mean - 1.0)
}

pub fn w15_regime_transition_rows(
    params: &[W15RegimeParams],
) -> Result<Vec<Vec<f64>>, CbPricingError> {
    if params.len() != 5 {
        return Err(invalid("W15 requires five regime parameter rows"));
    }
    let mut rows = vec![vec![0.0; 5]; 5];
    for (i, p) in params.iter().copied().enumerate() {
        validate_params(p)?;
        let (up, down) = match i {
            0 => (1, 2),
            1 => (3, 0),
            2 => (0, 3),
            3 => (0, 4),
            _ => (0, 3),
        };
        rows[i][i] = 1.0 - p.transition_up - p.transition_down;
        rows[i][up] = p.transition_up;
        rows[i][down] = p.transition_down;
    }
    w15_validate_regime_matrix(&rows)?;
    Ok(rows)
}

pub fn w15_validate_regime_matrix(matrix: &[Vec<f64>]) -> Result<(), CbPricingError> {
    if matrix.len() != 5
        || matrix.iter().any(|row| {
            row.len() != 5
                || row
                    .iter()
                    .any(|p| !p.is_finite() || !(0.0..=1.0).contains(p))
                || (row.iter().sum::<f64>() - 1.0).abs() > 1e-12
        })
    {
        return Err(invalid(
            "W15 regime transition matrix is not 5x5 stochastic",
        ));
    }
    Ok(())
}

fn default_regime_rows() -> Vec<Vec<f64>> {
    // Open, up-locked, down-locked, halted, and delisting/no-trade risk.
    vec![
        vec![0.94, 0.02, 0.02, 0.015, 0.005],
        vec![0.35, 0.60, 0.01, 0.03, 0.01],
        vec![0.30, 0.01, 0.63, 0.04, 0.02],
        vec![0.12, 0.01, 0.01, 0.83, 0.03],
        vec![0.01, 0.005, 0.005, 0.08, 0.90],
    ]
}

fn future_volume_total(session: &CbVwapRollingSession<'_>) -> Result<f64, CbPricingError> {
    let mut total = 0.0;
    let mut end = f64::NEG_INFINITY;
    for slice in session.future_volume {
        if !slice.start_time.is_finite()
            || !slice.end_time.is_finite()
            || !slice.volume_rate.is_finite()
            || slice.end_time <= slice.start_time
            || slice.volume_rate < 0.0
            || slice.start_time < end
        {
            return Err(invalid("invalid W15 future volume slice"));
        }
        total += slice.volume_rate * (slice.end_time - slice.start_time);
        end = slice.end_time;
    }
    if !total.is_finite() {
        return Err(invalid("W15 future volume overflows"));
    }
    Ok(total)
}

fn status_override(
    problem: &CbVwapRollingResetProblem<'_>,
    date: Date,
) -> Option<ObservationStatus> {
    problem
        .future_sessions
        .iter()
        .find(|s| s.date == date)
        .map(|s| s.status)
        .or_else(|| {
            problem
                .contract
                .trigger_audit
                .iter()
                .find(|s| s.date == date)
                .map(|s| s.status)
        })
}

fn observation_status(problem: &CbVwapRollingResetProblem<'_>, date: Date) -> ObservationStatus {
    status_override(problem, date).unwrap_or(ObservationStatus::Traded)
}

fn is_traded(status: ObservationStatus) -> bool {
    matches!(
        status,
        ObservationStatus::Traded | ObservationStatus::LimitHit
    )
}

fn validate_fixings(
    problem: &CbVwapRollingResetProblem<'_>,
    band: W15LimitBand,
) -> Result<(), CbPricingError> {
    if problem.fixings.is_empty()
        || !problem.market.spot.is_finite()
        || problem.market.spot <= 0.0
        || problem.market.valuation_date != problem.contract.valuation_date
    {
        return Err(invalid(
            "W15 requires fixings and a compatible positive market spot",
        ));
    }
    let as_of = problem.market.valuation_date;
    let mut statuses = BTreeSet::new();
    for session in problem.future_sessions {
        if !statuses.insert(session.date) {
            return Err(invalid("duplicate W15 status date"));
        }
    }
    let mut dates = BTreeSet::new();
    let mut fixing_dates = BTreeSet::new();
    let mut historical = BTreeMap::new();
    for fixing in problem.fixings {
        if !fixing_dates.insert(fixing.effective_date)
            || fixing.sessions.len() != 20
            || fixing.effective_date > problem.contract.spec.spec.maturity_date
            || fixing.sessions.windows(2).any(|w| w[0].date >= w[1].date)
            || fixing
                .sessions
                .iter()
                .any(|s| s.date > fixing.effective_date)
            || problem
                .contract
                .spec
                .spec
                .resets
                .get(fixing.reset_index)
                .is_none()
            || !fixing.audited_bps.is_finite()
            || fixing.audited_bps < 0.0
            || !fixing.contractual_price_floor.is_finite()
            || fixing.contractual_price_floor < 0.0
        {
            return Err(invalid(
                "invalid W15 fixing dates, sessions, index or floors",
            ));
        }
        let reset = &problem.contract.spec.spec.resets[fixing.reset_index];
        if !reset.lower_bound.is_finite()
            || reset.lower_bound < 0.0
            || reset
                .upper_bound
                .is_some_and(|x| !x.is_finite() || x <= 0.0)
            || reset
                .floor_ratio
                .is_some_and(|x| !x.is_finite() || x <= 0.0)
        {
            return Err(invalid("invalid W15 contractual reset bounds"));
        }
        if let CbVwapRollingResetCandidate::FractionOfCurrent { fraction } = fixing.candidate
            && (!fraction.is_finite() || fraction <= 0.0)
        {
            return Err(invalid("invalid W15 candidate fraction"));
        }
        if let CbVwapRollingResetRounding::CeilingTick { tick_size } = fixing.rounding
            && (!tick_size.is_finite() || tick_size <= 0.0)
        {
            return Err(invalid("invalid W15 reset tick"));
        }
        if let CbVwapRollingResetApproval::ExogenousProbability { probability } = fixing.approval
            && (!probability.is_finite() || !(0.0..=1.0).contains(&probability))
        {
            return Err(invalid("invalid W15 approval probability"));
        }
        let mut rebase_dates = BTreeSet::new();
        for rebase in fixing.rebases {
            if !rebase_dates.insert(rebase.effective_date)
                || !rebase.price_multiplier.is_finite()
                || rebase.price_multiplier <= 0.0
                || !rebase.price_shift.is_finite()
                || !rebase.volume_multiplier.is_finite()
                || rebase.volume_multiplier <= 0.0
            {
                return Err(invalid("invalid W15 accumulator rebase"));
            }
        }
        for session in fixing.sessions {
            if !dates.insert(session.date) {
                return Err(invalid("duplicate W15 fixing session date"));
            }
            let fut_vol = future_volume_total(session)?;
            match session.realized {
                Some(r) if session.date <= as_of => {
                    if !r.turnover_amount.is_finite()
                        || r.turnover_amount < 0.0
                        || !r.traded_volume.is_finite()
                        || r.traded_volume < 0.0
                        || (r.traded_volume == 0.0 && r.turnover_amount != 0.0)
                        || !session.future_volume.is_empty()
                    {
                        return Err(invalid("invalid realized W15 session"));
                    }
                    if !is_traded(observation_status(problem, session.date))
                        && (r.turnover_amount != 0.0 || r.traded_volume != 0.0)
                    {
                        return Err(invalid("historical halted W15 session supplies turnover"));
                    }
                    let close =
                        (r.traded_volume > 0.0).then(|| r.turnover_amount / r.traded_volume);
                    if close.is_some_and(|x| !x.is_finite() || x <= 0.0) {
                        return Err(invalid("invalid W15 realized price"));
                    }
                    historical.insert(session.date, (close, close));
                }
                None if session.date > as_of => {
                    if !is_traded(observation_status(problem, session.date))
                        && (fut_vol != 0.0
                            || session.future_volume.iter().any(|s| s.volume_rate != 0.0))
                    {
                        return Err(invalid("future halted W15 session supplies volume"));
                    }
                }
                _ => return Err(invalid("W15 realized/future session date mismatch")),
            }
        }
    }
    for entry in &problem.contract.trigger_audit {
        if entry.date > as_of {
            continue;
        }
        if entry.close.is_some_and(|x| !x.is_finite() || x <= 0.0) {
            return Err(invalid("invalid W15 historical close"));
        }
        if let Some(status) = problem
            .future_sessions
            .iter()
            .find(|s| s.date == entry.date)
            && status.status != entry.status
        {
            return Err(invalid("conflicting W15 historical status"));
        }
        historical
            .entry(entry.date)
            .and_modify(|row| row.1 = entry.close)
            .or_insert((None, entry.close));
    }
    let mut reference: Option<(Date, f64)> = None;
    for (date, (vwap, close)) in historical {
        if let Some((previous_date, mut previous)) = reference {
            let mut actions = problem
                .contract
                .spec
                .spec
                .corporate_actions
                .iter()
                .filter(|a| previous_date < a.date() && a.date() <= date)
                .collect::<Vec<_>>();
            actions.sort_by_key(|a| (a.date(), a.canonical_rank(), a.source_id()));
            for action in actions {
                let (a, b, _) = corporate_action_affine(action)?;
                previous = a * previous + b;
            }
            if !previous.is_finite() || previous <= 0.0 {
                return Err(invalid("invalid W15 historical reference close"));
            }
            let tol = 1e-10 * (1.0 + previous.abs());
            for price in [vwap, close].into_iter().flatten() {
                if !is_traded(observation_status(problem, date)) && (price - previous).abs() > tol {
                    return Err(invalid(
                        "historical W15 halted close is not carried forward",
                    ));
                }
                if price < previous * (1.0 - band.down) - tol
                    || price > previous * (1.0 + band.up) + tol
                {
                    return Err(invalid("historical W15 close is outside the venue band"));
                }
            }
            reference = Some((date, close.or(vwap).unwrap_or(previous)));
        } else if let Some(price) = close.or(vwap) {
            reference = Some((date, price));
        }
    }
    for action in &problem.contract.spec.spec.corporate_actions {
        action
            .validate()
            .map_err(|_| invalid("invalid W15 corporate action"))?;
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq)]
struct HistoryOwner {
    owner: ClauseOwner,
    rule: TriggerRule,
    end: Date,
    slot: usize,
    mask: Option<Vec<u8>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum CloseClock {
    Idle,
    First,
    Next,
}

// One (clear prior history, optional new observation) pair per owner.
type HistorySymbol = Vec<(bool, Option<bool>)>;

impl CloseClock {
    fn step(self, bit: Option<bool>) -> (bool, Option<bool>) {
        match self {
            Self::Idle => (true, None),
            Self::First => (true, bit),
            Self::Next => (false, bit),
        }
    }
}

#[derive(Clone, Debug)]
struct W15History {
    owners: Vec<HistoryOwner>,
    clocks: BTreeMap<Date, Vec<CloseClock>>,
    symbols: Vec<HistorySymbol>,
    next: Vec<Vec<usize>>,
    active: Vec<Vec<bool>>,
}

impl W15History {
    fn start(contract: &ResolvedConvertibleBond, owner: ClauseOwner, date: Date) -> Option<Date> {
        let terms = &contract.spec.spec;
        match owner {
            ClauseOwner::Call(i) => Some(terms.issuer_calls[i].observation_start(date)),
            ClauseOwner::Put(i) => Some(terms.holder_puts[i].start_date),
            ClauseOwner::Reset(_) => None,
        }
    }

    fn clocks(
        contract: &ResolvedConvertibleBond,
        owners: &[HistoryOwner],
    ) -> BTreeMap<Date, Vec<CloseClock>> {
        let mut clocks = BTreeMap::new();
        let mut previous = contract.valuation_date;
        let last = owners.iter().map(|o| o.end).max().unwrap_or(previous);
        for &date in &contract.future_exchange_dates {
            if date > last {
                break;
            }
            let day = owners
                .iter()
                .map(|o| {
                    let start = Self::start(contract, o.owner, date);
                    if date > o.end || start.is_some_and(|s| date < s) {
                        CloseClock::Idle
                    } else if start.is_some_and(|s| previous < s) {
                        CloseClock::First
                    } else {
                        CloseClock::Next
                    }
                })
                .collect::<Vec<_>>();
            if day.iter().any(|c| *c != CloseClock::Idle) {
                clocks.insert(date, day);
            }
            previous = date;
        }
        clocks
    }

    fn owners(
        problem: &CbVwapRollingResetProblem<'_>,
    ) -> Result<Vec<HistoryOwner>, CbPricingError> {
        let spec = &problem.contract.spec.spec;
        let mut owners = Vec::new();
        let clauses =
            spec.issuer_calls
                .iter()
                .enumerate()
                .filter_map(|(i, c)| c.trigger.map(|r| (ClauseOwner::Call(i), r, c.end_date)))
                .chain(spec.resets.iter().enumerate().filter_map(|(i, r)| {
                    r.trigger.map(|t| {
                        let end = problem
                            .fixings
                            .iter()
                            .filter(|f| f.reset_index == i)
                            .map(|f| f.effective_date)
                            .max()
                            .unwrap_or(r.effective_date);
                        (ClauseOwner::Reset(i), t, end)
                    })
                }))
                .chain(
                    spec.holder_puts.iter().enumerate().filter_map(|(i, p)| {
                        p.trigger.map(|t| (ClauseOwner::Put(i), t, p.end_date))
                    }),
                );
        for (slot, (owner, rule, end)) in clauses.enumerate() {
            let counter = crate::resolve::owning_counter(problem.contract, slot)?;
            if end < problem.market.valuation_date {
                continue;
            }
            if rule.window_days > 20 {
                return Err(invalid(
                    "W15 history window exceeds twenty trading sessions",
                ));
            }
            if counter.is_some_and(|c| {
                c.rule != rule || c.window_observations != c.window_qualifying_mask.len()
            }) {
                return Err(invalid("W15 trigger history provenance mismatch"));
            }
            owners.push(HistoryOwner {
                owner,
                rule,
                end,
                slot,
                mask: counter.map(|c| c.window_qualifying_mask.clone()),
            });
        }
        Ok(owners)
    }

    fn new(problem: &CbVwapRollingResetProblem<'_>, max: usize) -> Result<Self, CbPricingError> {
        let owners = Self::owners(problem)?;
        let mut dfas = Vec::with_capacity(owners.len());
        for owner in &owners {
            let counter = crate::resolve::owning_counter(problem.contract, owner.slot)?;
            // The fixing ledger contains turnover and volume. Only resolved
            // closing prices can seed a historical exercise counter.
            dfas.push(HistoryDfa::new(owner.rule, counter, max)?);
        }
        let mut thresholds = owners.iter().map(|o| o.rule.threshold).collect::<Vec<_>>();
        thresholds.sort_by(f64::total_cmp);
        thresholds.dedup();
        let mut probes = vec![0.0];
        for (i, threshold) in thresholds.iter().copied().enumerate() {
            probes.push(threshold);
            probes.push(
                threshold
                    + thresholds
                        .get(i + 1)
                        .map_or(threshold, |next| (next - threshold) * 0.5),
            );
        }
        let mut hits = probes
            .into_iter()
            .map(|ratio| {
                owners
                    .iter()
                    .map(|o| {
                        Some(if ratio.is_infinite() {
                            matches!(
                                o.rule.direction,
                                crate::contract::TriggerDirection::AtLeast
                                    | crate::contract::TriggerDirection::Greater
                            )
                        } else {
                            o.rule.qualifies(ratio, 1.0)
                        })
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        hits.push(vec![Some(false); owners.len()]);
        let clocks = Self::clocks(problem.contract, &owners);
        // An undated one-step kernel advances all owners. Dated valuation
        // needs only the distinct combinations of legal observation windows.
        let undated = vec![CloseClock::Next; owners.len()];
        let patterns = clocks.values().chain([&undated]).collect::<BTreeSet<_>>();
        let mut symbols = Vec::new();
        for day in patterns {
            for bits in &hits {
                symbols.push(
                    day.iter()
                        .zip(bits)
                        .map(|(c, b)| c.step(*b))
                        .collect::<HistorySymbol>(),
                );
            }
            if day.iter().zip(&owners).all(|(c, o)| {
                *c == CloseClock::Idle || o.rule.missing_policy != MissingObservationPolicy::Fail
            }) {
                symbols.push(
                    day.iter()
                        .zip(&owners)
                        .map(|(c, o)| {
                            c.step(
                                (o.rule.missing_policy != MissingObservationPolicy::Skip)
                                    .then_some(false),
                            )
                        })
                        .collect(),
                );
            }
        }
        symbols.sort();
        symbols.dedup();
        let initial = dfas.iter().map(|d| d.initial).collect::<Vec<_>>();
        let mut states = vec![initial.clone()];
        let mut ids = BTreeMap::from([(initial, 0)]);
        let mut next = Vec::new();
        let mut active = Vec::new();
        let mut cursor = 0;
        while cursor < states.len() {
            let state = &states[cursor];
            active.push(
                state
                    .iter()
                    .enumerate()
                    .map(|(i, h)| dfas[i].active[*h])
                    .collect::<Vec<_>>(),
            );
            let destinations = symbols
                .iter()
                .map(|bits| {
                    state
                        .iter()
                        .enumerate()
                        .map(|(i, h)| {
                            let (clear, bit) = bits[i];
                            let previous = if clear { 0 } else { *h };
                            bit.map_or(previous, |b| dfas[i].next[previous][usize::from(b)])
                        })
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let mut row = Vec::new();
            for destination in destinations {
                let count = states.len();
                let id = *ids.entry(destination.clone()).or_insert(count);
                if id == count {
                    if count >= max {
                        return Err(CbPricingError::ResourceLimit(
                            "W15 joint history budget exceeded".into(),
                        ));
                    }
                    states.push(destination);
                }
                row.push(id);
            }
            next.push(row);
            cursor += 1;
        }
        let mut partition = vec![0; states.len()];
        loop {
            let mut labels = BTreeMap::new();
            let refined = (0..states.len())
                .map(|h| {
                    let key = (
                        active[h].clone(),
                        next[h].iter().map(|d| partition[*d]).collect::<Vec<_>>(),
                    );
                    let count = labels.len();
                    *labels.entry(key).or_insert(count)
                })
                .collect::<Vec<_>>();
            if refined == partition {
                break;
            }
            partition = refined;
        }
        let count = partition.iter().max().copied().unwrap_or(0) + 1;
        let mut canonical_next = vec![vec![0; symbols.len()]; count];
        let mut canonical_active = vec![Vec::new(); count];
        for h in 0..states.len() {
            canonical_next[partition[h]] = next[h].iter().map(|d| partition[*d]).collect();
            canonical_active[partition[h]] = active[h].clone();
        }
        Ok(Self {
            owners,
            clocks,
            symbols,
            next: canonical_next,
            active: canonical_active,
        })
    }

    fn transition(
        &self,
        history: usize,
        spot: f64,
        strike: f64,
        status: ObservationStatus,
    ) -> Result<usize, CbPricingError> {
        let symbol = self.symbol(spot, strike, status, None)?;
        self.next
            .get(history)
            .map(|row| row[symbol])
            .ok_or_else(|| invalid("W15 history state out of range"))
    }

    fn symbol(
        &self,
        spot: f64,
        strike: f64,
        status: ObservationStatus,
        clocks: Option<&[CloseClock]>,
    ) -> Result<usize, CbPricingError> {
        let mut steps = Vec::with_capacity(self.owners.len());
        for (i, owner) in self.owners.iter().enumerate() {
            let clock = clocks.map_or(CloseClock::Next, |day| day[i]);
            let bit = match status {
                _ if clock == CloseClock::Idle => None,
                ObservationStatus::Traded | ObservationStatus::LimitHit => {
                    Some(owner.rule.qualifies(spot, strike))
                }
                ObservationStatus::Suspended | ObservationStatus::NoTrade => Some(false),
                ObservationStatus::Missing => match owner.rule.missing_policy {
                    MissingObservationPolicy::Skip => None,
                    MissingObservationPolicy::CountAsNonQualifying => Some(false),
                    MissingObservationPolicy::Fail => {
                        return Err(invalid("missing W15 history observation"));
                    }
                },
            };
            steps.push(clock.step(bit));
        }
        self.symbols
            .binary_search(&steps)
            .map_err(|_| invalid("unreachable W15 history symbol"))
    }

    fn enabled(&self, history: usize, owner: ClauseOwner) -> bool {
        self.owners
            .iter()
            .position(|o| o.owner == owner)
            .is_none_or(|i| self.active[history][i])
    }
}
/// Full-session increment `slope * spot + shift`, before the regime multiplier.
#[derive(Clone, Debug)]
pub struct W15LimitVwapAccumulatorContribution {
    pub date: Date,
    pub axis: usize,
    pub slope: W15JumpJet,
    pub shift: W15JumpJet,
}

type AccumulatorContribution = W15LimitVwapAccumulatorContribution;

struct FixingData {
    historical: [W15JumpJet; 2],
    historical_volume: [W15JumpJet; 2],
    volume: [W15JumpJet; 2],
}

impl FixingData {
    fn coordinates(&self) -> [W15JumpJet; 4] {
        [
            self.historical[0],
            self.historical[1],
            self.historical_volume[0],
            self.historical_volume[1],
        ]
    }
}

fn scalar_seed(
    value: f64,
    request: &[CbVwapRollingResetRiskParameter],
    predicate: impl Fn(CbVwapRollingResetRiskParameter) -> bool,
) -> W15JumpJet {
    let mut out = W15JumpJet::from_value(value);
    for (lane, parameter) in request.iter().copied().enumerate() {
        if predicate(parameter) {
            out.d[lane] = 1.0;
        }
    }
    out
}

fn fixing_data(
    problem: &CbVwapRollingResetProblem<'_>,
    request: &[CbVwapRollingResetRiskParameter],
) -> Result<(Vec<FixingData>, Vec<AccumulatorContribution>), CbPricingError> {
    let mut data = Vec::new();
    let mut contributions = Vec::new();
    for (fi, fixing) in problem.fixings.iter().enumerate() {
        let mut row = FixingData {
            historical: [W15JumpJet::from_value(0.0); 2],
            historical_volume: [W15JumpJet::from_value(0.0); 2],
            volume: [W15JumpJet::from_value(0.0); 2],
        };
        for (si, session) in fixing.sessions.iter().enumerate() {
            let axis = usize::from(si == 19);
            let (a, b, g) =
                super::session_rebase_factors_with_actions(problem.contract, fixing, session.date);
            if let Some(r) = session.realized {
                let turnover = scalar_seed(r.turnover_amount, request, |p| {
                    matches!(p,
                    CbVwapRollingResetRiskParameter::RealizedTurnover { fixing, session } if fixing == fi && session == si)
                });
                let volume = scalar_seed(r.traded_volume, request, |p| {
                    matches!(p,
                    CbVwapRollingResetRiskParameter::RealizedVolume { fixing, session } if fixing == fi && session == si)
                });
                row.historical[axis] += turnover * a + volume * b;
                row.historical_volume[0] += volume * g;
                row.volume[0] += volume * g;
                if axis == 1 {
                    row.historical_volume[1] += volume * g;
                    row.volume[1] += volume * g;
                }
            } else if is_traded(observation_status(problem, session.date)) {
                let volume = scalar_seed(1.0, request, |p| {
                    matches!(p,
                    CbVwapRollingResetRiskParameter::FutureVolumeScale { fixing, session } if fixing == fi && session == si)
                }) * future_volume_total(session)?;
                row.volume[0] += volume * g;
                if axis == 1 {
                    row.volume[1] += volume * g;
                }
                contributions.push(AccumulatorContribution {
                    date: session.date,
                    axis: 4 * fi + axis,
                    slope: volume * a,
                    shift: volume * b,
                });
                for volume_axis in 2..=2 + axis {
                    contributions.push(AccumulatorContribution {
                        date: session.date,
                        axis: 4 * fi + volume_axis,
                        slope: W15JumpJet::from_value(0.0),
                        shift: volume * g,
                    });
                }
            }
        }
        if row
            .historical
            .iter()
            .chain(&row.volume)
            .any(|x| !jet_finite(*x) || x.val < 0.0)
            || row.volume.iter().any(|q| q.val <= 0.0)
        {
            return Err(invalid(
                "W15 fixing requires finite numerators and positive Q20/Q1",
            ));
        }
        data.push(row);
    }
    Ok((data, contributions))
}

pub fn w15_limit_vwap_prepare(
    problem: &CbVwapRollingResetProblem<'_>,
    cfg: &W15LimitVwapConfig,
) -> Result<PreparedW15LimitVwap, CbPricingError> {
    w15_limit_vwap_prepare_with_regime_rows(problem, cfg, &default_regime_rows())
}

/// Prepare with caller-supplied session transition probabilities in public enum order.
pub fn w15_limit_vwap_prepare_with_regime_rows(
    problem: &CbVwapRollingResetProblem<'_>,
    cfg: &W15LimitVwapConfig,
    rows: &[Vec<f64>],
) -> Result<PreparedW15LimitVwap, CbPricingError> {
    prepare_with_regimes(
        problem,
        cfg,
        rows,
        &[W15RegimeParams {
            sigma: 0.0,
            jump_intensity: 0.0,
            volume_rate: 1.0,
            turnover_collapse: 0.25,
            transition_up: 0.0,
            transition_down: 0.0,
        }; 5],
    )
}

/// Prepare transition rows and relative scheduled-volume rates using the same
/// regime law as the forward kernel. `Open.volume_rate = 1` preserves the schedule.
pub fn w15_limit_vwap_prepare_with_regime_params(
    problem: &CbVwapRollingResetProblem<'_>,
    cfg: &W15LimitVwapConfig,
    params: &[W15RegimeParams],
) -> Result<PreparedW15LimitVwap, CbPricingError> {
    prepare_with_regimes(problem, cfg, &w15_regime_transition_rows(params)?, params)
}

fn prepare_with_regimes(
    problem: &CbVwapRollingResetProblem<'_>,
    cfg: &W15LimitVwapConfig,
    rows: &[Vec<f64>],
    params: &[W15RegimeParams],
) -> Result<PreparedW15LimitVwap, CbPricingError> {
    problem.market.validate_for_pricing()?;
    let band = band_for_board(cfg.board);
    validate_band(band)?;
    validate_fixings(problem, band)?;
    w15_validate_regime_matrix(rows)?;
    if [cfg.reset_floor, cfg.audited_bps, cfg.contractual_min]
        .iter()
        .any(|x| !x.is_finite() || *x < 0.0)
        || cfg.max_working_cells == 0
    {
        return Err(invalid("invalid W15 preparation configuration"));
    }
    let bins = jump_bins(problem.jumps, cfg.jump_nodes)?;
    let spot = problem.market.spot;
    let width = spot * (band.up.max(band.down) + 0.25);
    let spot_nodes = (0..=16)
        .map(|i| (spot - width + 2.0 * width * (i as f64 + 0.25) / 16.0).max(f64::MIN_POSITIVE))
        .collect::<Vec<_>>();
    let (data, contributions) = fixing_data(problem, &[])?;
    let max_volume_rate = params
        .iter()
        .copied()
        .enumerate()
        .map(|(r, p)| volume_rate(r, p))
        .fold(0.0_f64, f64::max);
    let mut fixing_axes = Vec::new();
    let mut accumulator_cells = 1usize;
    for (fi, row) in data.iter().enumerate() {
        let axes = std::array::from_fn(|axis| {
            let mut low = row.coordinates()[axis].val;
            let mut high = low;
            for c in contributions.iter().filter(|c| c.axis == 4 * fi + axis) {
                low += (c.slope.val * spot_nodes[0] + c.shift.val).min(0.0) * max_volume_rate;
                high += (c.slope.val * spot_nodes[spot_nodes.len() - 1] + c.shift.val).max(0.0)
                    * max_volume_rate;
            }
            if high <= low {
                vec![low]
            } else {
                let intervals = if axis < 2 { 4 } else { 2 };
                (0..=intervals)
                    .map(|i| low + (high - low) * i as f64 / intervals as f64)
                    .collect()
            }
        });
        for axis in &axes {
            accumulator_cells = accumulator_cells
                .checked_mul(axis.len())
                .ok_or_else(|| invalid("W15 cell count overflow"))?;
        }
        fixing_axes.push(axes);
    }
    let base = 5usize
        .checked_mul(spot_nodes.len())
        .and_then(|n| n.checked_mul(accumulator_cells))
        .ok_or_else(|| invalid("W15 cell count overflow"))?;
    if base > cfg.max_working_cells {
        return Err(CbPricingError::ResourceLimit(
            "W15 accumulator working-cell budget exceeded".into(),
        ));
    }
    let history = W15History::new(problem, cfg.max_working_cells / base)?;
    let legal_history_states = history.next.len();
    let history_threshold = history.owners.first().map_or(0.0, |o| {
        o.rule.threshold * problem.contract.state.conversion_price
    });
    let history_direction = history
        .owners
        .first()
        .map_or(0, |o| o.rule.direction.code());
    let history_window = history
        .owners
        .iter()
        .map(|o| o.rule.window_days)
        .max()
        .unwrap_or(0);
    let mut history_transitions = Vec::new();
    for h in 0..legal_history_states {
        if history.owners.len() == 1 {
            let indices = [false, true].map(|bit| {
                history
                    .symbols
                    .iter()
                    .position(|s| s[0] == (false, Some(bit)))
                    .unwrap()
            });
            history_transitions.push(indices.map(|i| history.next[h][i]));
        } else {
            history_transitions.push([
                history.transition(h, 0.0, 1.0, ObservationStatus::Traded)?,
                history.transition(
                    h,
                    history
                        .owners
                        .iter()
                        .map(|o| o.rule.threshold)
                        .fold(1.0, f64::max)
                        * 2.0,
                    1.0,
                    ObservationStatus::Traded,
                )?,
            ]);
        }
    }
    let accumulator_nodes = fixing_axes[0].clone();
    Ok(PreparedW15LimitVwap {
        band,
        legal_history_states,
        jump_bins: bins,
        spot_nodes,
        accumulator_nodes,
        regime_rows: rows.to_vec(),
        history_transitions,
        history_threshold,
        history_direction,
        history_window,
        history,
        schedule: problem
            .fixings
            .iter()
            .map(|f| {
                (
                    BoundResetFixing::new(f),
                    f.sessions.iter().map(|s| s.date).collect(),
                )
            })
            .collect(),
        fixing_axes,
        regime_params: params.to_vec(),
        reset_floor: cfg
            .reset_floor
            .max(cfg.audited_bps)
            .max(cfg.contractual_min),
        max_working_cells: cfg.max_working_cells,
    })
}
fn apply_price_affine(state: &mut W15LimitVwapState, a: f64, b: f64, volume: f64) {
    state.spot = state.spot * a + b;
    state.reference_close = state.reference_close * a + b;
    state.u20 = (state.u20 * a + state.q20 * b) * volume;
    state.u1 = (state.u1 * a + state.q1 * b) * volume;
    state.q20 = state.q20 * volume;
    state.q1 = state.q1 * volume;
}

pub fn w15_apply_limit_projection(
    band: W15LimitBand,
    reference_close: W15JumpJet,
    mut state: W15LimitVwapState,
) -> Result<W15LimitVwapState, CbPricingError> {
    validate_band(band)?;
    if !jet_finite(reference_close) || !jet_finite(state.spot) || reference_close.val <= 0.0 {
        return Err(invalid("invalid W15 limit projection state"));
    }
    state.spot = projected_spot(state.spot, reference_close, band, &mut [false; 32])?;
    state.reference_close = reference_close;
    Ok(state)
}

pub fn w15_apply_corporate_action(
    mut state: W15LimitVwapState,
    action: &CorporateAction,
) -> Result<W15LimitVwapState, CbPricingError> {
    let (a, b, volume) = corporate_action_affine(action)?;
    apply_price_affine(&mut state, a, b, volume);
    if !jet_finite(state.spot)
        || !jet_finite(state.reference_close)
        || !jet_finite(state.u20)
        || !jet_finite(state.q20)
        || !jet_finite(state.u1)
        || !jet_finite(state.q1)
        || state.spot.val <= 0.0
        || state.q20.val < 0.0
        || state.q1.val < 0.0
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    Ok(state)
}

fn corporate_action_affine(action: &CorporateAction) -> Result<(f64, f64, f64), CbPricingError> {
    action
        .validate()
        .map_err(|_| invalid("invalid W15 corporate action"))?;
    match action {
        // Claim-only actions use the separate cash and strike operators.
        CorporateAction::PartialRedemption { .. } | CorporateAction::DownwardReset { .. } => {
            Ok((1.0, 0.0, 1.0))
        }
        _ => passive_action_affine(action)
            .ok_or_else(|| invalid("invalid W15 corporate-action affine map")),
    }
}

fn market_zero_rate(market: &ConvertibleMarketSnapshot, t: f64) -> Result<f64, CbPricingError> {
    Ok(market
        .forward_view(crate::market::CurveExtrapolation::FlatForward)
        .instantaneous_forward(0.0, t)?)
}

fn market_borrow_rate(market: &ConvertibleMarketSnapshot, t: f64) -> Result<f64, CbPricingError> {
    let borrow = market.average_borrow_rate(0.0, t);
    if !borrow.is_finite() {
        return Err(invalid("invalid W15 borrow interval"));
    }
    Ok(borrow)
}

fn volume_rate(regime: usize, params: W15RegimeParams) -> f64 {
    match regime {
        0 => params.volume_rate,
        1 | 2 => params.volume_rate * params.turnover_collapse,
        _ => 0.0,
    }
}

fn regime_at(index: usize) -> W15SessionRegime {
    [
        W15SessionRegime::Open,
        W15SessionRegime::LimitUp,
        W15SessionRegime::LimitDown,
        W15SessionRegime::Suspended,
        W15SessionRegime::NoTrade,
    ][index]
}

fn poisson_weights(mean: W15JumpJet) -> Result<(Vec<W15JumpJet>, f64), CbPricingError> {
    if !jet_finite(mean) || !(0.0..=4.0 + 1e-12).contains(&mean.val) {
        return Err(invalid("invalid W15 uniformization mean"));
    }
    let mut term = (-mean).exp();
    let mut weights = vec![term];
    // Keep at least two powers so the zero-intensity derivative survives.
    for n in 1..64 {
        term = term * mean / n as f64;
        weights.push(term);
        if n > 1 && n as f64 >= mean.val && term.val * mean.val / (n + 1) as f64 <= 2e-15 {
            let tail = ql_math::try_incomplete_gamma_pq_f64((n + 1) as f64, mean.val)
                .map_err(|e| CbPricingError::Solver(format!("W15 Poisson tail: {e}")))?
                .0;
            if tail <= 2e-15 {
                // dP[N≥n]/dmean = P[N=n−1]. Avoid subtracting the whole body from one.
                weights[n].val += tail;
                weights[n].d = mean.d.map(|d| d * weights[n - 1].val);
                let mass = weights
                    .iter()
                    .copied()
                    .fold(W15JumpJet::from_value(0.0), |s, x| s + x);
                weights[mean.val.floor() as usize] += W15JumpJet::from_value(1.0) - mass;
                if weights.iter().any(|w| !jet_finite(*w) || w.val < 0.0) {
                    return Err(CbPricingError::NonFiniteResult);
                }
                return Ok((weights, tail));
            }
        }
    }
    Err(CbPricingError::ResourceLimit(
        "W15 Poisson series failed to converge".into(),
    ))
}

fn uniformization_pieces(intensity: f64, dt: f64) -> Result<usize, CbPricingError> {
    let mean = intensity * dt;
    if !mean.is_finite() || mean < 0.0 {
        return Err(invalid("invalid W15 jump intensity/time product"));
    }
    let pieces = (mean / 4.0).ceil().max(1.0);
    if pieces > 100_000.0 {
        return Err(CbPricingError::ResourceLimit(
            "W15 uniformization work budget exceeded".into(),
        ));
    }
    Ok(pieces as usize)
}

fn ordering_violation(dirty: f64, cash: f64) -> f64 {
    0.0_f64.max((-cash).max(cash - dirty))
}

/// Diagnostics accumulated across backward slabs and contract maps.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct W15LimitVwapSlabDiagnostics {
    pub max_mass_residual: f64,
    pub max_stock_moment_residual: f64,
    pub max_accumulator_moment_residual: f64,
    pub boundary_flux_residual: f64,
    pub cash_ordering_residual: f64,
    pub poisson_series_error_bound: f64,
    pub transport_work: usize,
    pub peak_active_cells: usize,
    pub reset_ties: [bool; 32],
    pub interpolation_knot: [bool; 32],
    pub obstacle_ties: [bool; 32],
    pub clamp_kinks: [bool; 32],
}

type W15SolverDiagnostics = W15LimitVwapSlabDiagnostics;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W15LimitVwapValue {
    pub dirty: W15JumpJet,
    pub cash: W15JumpJet,
}

type ValuePair = W15LimitVwapValue;

impl ValuePair {
    #[must_use]
    pub fn cash(amount: W15JumpJet) -> Self {
        Self {
            dirty: amount,
            cash: amount,
        }
    }
    #[must_use]
    pub fn zero() -> Self {
        Self::cash(W15JumpJet::from_value(0.0))
    }

    fn same_mark(&self, other: &Self) -> bool {
        self.dirty.val == other.dirty.val && self.cash.val == other.cash.val
    }

    fn interpolate(self, other: Self, p: W15JumpJet, active: usize) -> Self {
        if self.same_mark(&other) {
            // Moving weights cancel exactly on a flat interval, including
            // when the two endpoint sensitivities differ.
            let mut out = self;
            for lane in 0..active {
                if self.dirty.d[lane] != other.dirty.d[lane] {
                    out.dirty.d[lane] =
                        (1. - p.val) * self.dirty.d[lane] + p.val * other.dirty.d[lane];
                }
                if self.cash.d[lane] != other.cash.d[lane] {
                    out.cash.d[lane] =
                        (1. - p.val) * self.cash.d[lane] + p.val * other.cash.d[lane];
                }
            }
            return out;
        }
        self.mul_active(1.0 - p, active)
            .add_active(other.mul_active(p, active), active)
    }

    fn add_active(self, rhs: Self, active_lanes: usize) -> Self {
        let mut result = Self {
            dirty: W15JumpJet::from_value(self.dirty.val + rhs.dirty.val),
            cash: W15JumpJet::from_value(self.cash.val + rhs.cash.val),
        };
        for lane in 0..active_lanes {
            result.dirty.d[lane] = self.dirty.d[lane] + rhs.dirty.d[lane];
            result.cash.d[lane] = self.cash.d[lane] + rhs.cash.d[lane];
        }
        result
    }

    fn mul_active(self, rhs: W15JumpJet, active_lanes: usize) -> Self {
        if !self.dirty.val.is_finite() || !self.cash.val.is_finite() || !rhs.val.is_finite() {
            return Self {
                dirty: self.dirty * rhs,
                cash: self.cash * rhs,
            };
        }
        let mut result = Self {
            dirty: W15JumpJet::from_value(self.dirty.val * rhs.val),
            cash: W15JumpJet::from_value(self.cash.val * rhs.val),
        };
        for lane in 0..active_lanes {
            result.dirty.d[lane] =
                (self.dirty.d[lane] * rhs.val + self.dirty.val * rhs.d[lane]) + 0.0;
            result.cash.d[lane] = (self.cash.d[lane] * rhs.val + self.cash.val * rhs.d[lane]) + 0.0;
        }
        result
    }
}

impl Add for ValuePair {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.add_active(rhs, 32)
    }
}

impl Mul<W15JumpJet> for ValuePair {
    type Output = Self;
    fn mul(self, rhs: W15JumpJet) -> Self {
        self.mul_active(rhs, 32)
    }
}

fn constrain_pair(
    pair: &mut ValuePair,
    diag: &mut W15SolverDiagnostics,
) -> Result<(), CbPricingError> {
    if !jet_finite(pair.dirty) || !jet_finite(pair.cash) {
        return Err(CbPricingError::NonFiniteResult);
    }
    diag.cash_ordering_residual = diag
        .cash_ordering_residual
        .max(ordering_violation(pair.dirty.val, pair.cash.val));
    if ordering_violation(pair.dirty.val, pair.cash.val)
        > 128.0 * f64::EPSILON * (1.0 + pair.dirty.val.abs())
    {
        return Err(invalid(
            "W15 cash/equity ordering left the nonnegative domain",
        ));
    }
    if pair.dirty.val < 0.0 || pair.cash.val < 0.0 || pair.cash.val > pair.dirty.val {
        diag.clamp_kinks.fill(true);
    } else if pair.dirty.val == 0.0 || pair.cash.val == 0.0 || pair.cash.val == pair.dirty.val {
        for lane in 0..32 {
            if (pair.dirty.val == 0.0 && pair.dirty.d[lane] != 0.0)
                || (pair.cash.val == 0.0 && pair.cash.d[lane] != 0.0)
                || (pair.cash.val == pair.dirty.val && pair.cash.d[lane] != pair.dirty.d[lane])
            {
                diag.clamp_kinks[lane] = true;
            }
        }
    }
    if pair.dirty.val < 0.0 {
        pair.dirty = W15JumpJet::from_value(0.0);
    }
    if pair.cash.val < 0.0 {
        pair.cash = W15JumpJet::from_value(0.0);
    }
    if pair.cash.val > pair.dirty.val {
        pair.cash = pair.dirty;
    }
    Ok(())
}

fn constrain_slice(
    values: &mut [ValuePair],
    diag: &mut W15SolverDiagnostics,
) -> Result<(), CbPricingError> {
    for pair in values {
        constrain_pair(pair, diag)?;
    }
    Ok(())
}
fn limit_endpoints(
    reference: W15JumpJet,
    band: W15LimitBand,
) -> Result<[W15JumpJet; 2], CbPricingError> {
    let mut bounds = [reference * (1.0 - band.down), reference * (1.0 + band.up)];
    if band.rounding == W15LimitRounding::VenueInnerTick {
        for (i, bound) in bounds.iter_mut().enumerate() {
            let units = bound.val / band.tick_size;
            // Avoid moving an exactly representable economic tick by one tick
            // merely because the preceding multiplication rounded by an ulp.
            let units = if near_tick(units) {
                units.round()
            } else {
                units
            };
            *bound = W15JumpJet::from_value(
                if i == 0 { units.ceil() } else { units.floor() } * band.tick_size,
            );
        }
    }
    if !jet_finite(bounds[0])
        || !jet_finite(bounds[1])
        || bounds[0].val <= 0.0
        || bounds[0].val > bounds[1].val
    {
        return Err(invalid(
            "W15 limit band has no positive representable support",
        ));
    }
    Ok(bounds)
}

fn near_tick(units: f64) -> bool {
    (units - units.round()).abs() <= 64.0 * f64::EPSILON * units.abs().max(1.0)
}

fn projected_spot(
    spot: W15JumpJet,
    reference: W15JumpJet,
    band: W15LimitBand,
    knots: &mut [bool; 32],
) -> Result<W15JumpJet, CbPricingError> {
    if !jet_finite(spot) || !jet_finite(reference) || reference.val <= 0.0 {
        return Err(invalid("invalid W15 limit projection coordinates"));
    }
    let [lower, upper] = limit_endpoints(reference, band)?;
    let boundary = (spot.val - lower.val)
        .abs()
        .min((spot.val - upper.val).abs())
        <= 64.0 * f64::EPSILON * (1.0 + spot.val.abs());
    let endpoint = if (spot.val - lower.val).abs() <= (spot.val - upper.val).abs() {
        lower
    } else {
        upper
    };
    let tick_jump = (spot.val <= lower.val || spot.val >= upper.val)
        && band.rounding == W15LimitRounding::VenueInnerTick
        && [1.0 - band.down, 1.0 + band.up]
            .iter()
            .any(|m| near_tick(reference.val * m / band.tick_size));
    for (lane, knot) in knots.iter_mut().enumerate() {
        *knot |= (boundary && spot.d[lane] != endpoint.d[lane])
            || (tick_jump && reference.d[lane] != 0.0);
    }
    Ok(if spot.val <= lower.val {
        lower
    } else if spot.val >= upper.val {
        upper
    } else {
        spot
    })
}

fn jet_bracket(nodes: &[W15JumpJet], target: W15JumpJet) -> (usize, usize, W15JumpJet) {
    if nodes.len() == 1 || target.val <= nodes[0].val {
        return (0, 0, W15JumpJet::from_value(0.0));
    }
    let last = nodes.len() - 1;
    if target.val >= nodes[last].val {
        return (last, last, W15JumpJet::from_value(0.0));
    }
    let hi = nodes.partition_point(|x| x.val <= target.val).min(last);
    let lo = hi - 1;
    (lo, hi, (target - nodes[lo]) / (nodes[hi] - nodes[lo]))
}

fn scatter(nodes: &[W15JumpJet], mass: &mut [W15JumpJet], target: W15JumpJet, weight: W15JumpJet) {
    let (lo, hi, p) = jet_bracket(nodes, target);
    mass[lo] += weight * (1.0 - p);
    mass[hi] += weight * p;
}

pub fn w15_limit_vwap_step(
    ctx: &W15KernelContext<'_>,
    state: &W15LimitVwapState,
    dt: f64,
) -> Result<W15LimitVwapState, CbPricingError> {
    Ok(w15_limit_vwap_step_report(ctx, state, dt)?.state)
}

/// Continuous fields are probability-weighted moments. Discrete fields select
/// the modal destination (lowest index on ties). This undated step advances
/// every owner. Dated pricing applies each observation window separately.
pub fn w15_limit_vwap_step_report(
    ctx: &W15KernelContext<'_>,
    state: &W15LimitVwapState,
    dt: f64,
) -> Result<W15LimitVwapReport, CbPricingError> {
    if !dt.is_finite()
        || dt <= 0.0
        || ctx.regime_params.len() != 5
        || state.history >= ctx.prepared.legal_history_states
        || ctx.prepared.history.next.len() != ctx.prepared.legal_history_states
    {
        return Err(invalid("invalid W15 state/time slab"));
    }
    validate_band(ctx.prepared.band)?;
    w15_validate_regime_matrix(&ctx.prepared.regime_rows)?;
    for p in ctx.regime_params {
        validate_params(*p)?;
    }
    validate_jump_bins(&ctx.prepared.jump_bins)?;
    if [
        state.spot,
        state.reference_close,
        state.u20,
        state.u1,
        state.q20,
        state.q1,
    ]
    .iter()
    .any(|x| !jet_finite(*x))
        || state.spot.val <= 0.0
        || state.reference_close.val <= 0.0
        || state.q20.val < 0.0
        || state.q1.val < 0.0
    {
        return Err(invalid("invalid W15 state coordinates"));
    }
    let [lower, upper] = limit_endpoints(state.reference_close, ctx.prepared.band)?;
    let row = &ctx.prepared.regime_rows[regime_index(state.regime)];
    let mut diag = W15SolverDiagnostics::default();
    let initial_spot = projected_spot(
        state.spot,
        state.reference_close,
        ctx.prepared.band,
        &mut diag.interpolation_knot,
    )?;
    diag.boundary_flux_residual = (state.spot.val - initial_spot.val).abs();
    let mut expected_spot = W15JumpJet::from_value(0.0);
    let mut expected_turnover = W15JumpJet::from_value(0.0);
    let mut expected_volume = 0.0;
    let mut history_mass = vec![0.0; ctx.prepared.legal_history_states];
    let strike = ctx
        .prepared
        .history
        .owners
        .first()
        .map_or(1.0, |o| ctx.prepared.history_threshold / o.rule.threshold);
    for (regime, probability) in row.iter().copied().enumerate().filter(|(_, p)| *p > 0.0) {
        let params = ctx.regime_params[regime];
        let distribution = if regime == 0 {
            session_distribution(
                state.spot,
                state.reference_close,
                &SessionLaw {
                    band: ctx.prepared.band,
                    jump_bins: &ctx.prepared.jump_bins,
                    dt,
                    sigma: W15JumpJet::from_value(params.sigma),
                    rate: W15JumpJet::from_value(market_zero_rate(ctx.market, dt)?),
                    borrow: W15JumpJet::from_value(market_borrow_rate(ctx.market, dt)?),
                    jump_intensity: W15JumpJet::from_value(params.jump_intensity),
                },
                None,
                &mut diag,
            )?
        } else {
            let spot = match regime {
                1 => upper,
                2 => lower,
                _ => state.reference_close,
            };
            vec![(spot, W15JumpJet::from_value(1.0))]
        };
        let mut regime_spot = W15JumpJet::from_value(0.0);
        for (spot, mass) in distribution {
            regime_spot += spot * mass;
            let status = if regime >= 3 {
                ObservationStatus::Suspended
            } else {
                ObservationStatus::Traded
            };
            let history =
                ctx.prepared
                    .history
                    .transition(state.history, spot.val, strike, status)?;
            history_mass[history] += probability * mass.val;
        }
        expected_spot += regime_spot * probability;
        let nu = volume_rate(regime, params);
        expected_turnover += regime_spot * (probability * nu * dt * 0.5);
        expected_volume += probability * nu * dt * 0.5;
    }
    let initial_half = 0.5
        * dt
        * volume_rate(
            regime_index(state.regime),
            ctx.regime_params[regime_index(state.regime)],
        );
    expected_turnover += initial_spot * initial_half;
    expected_volume += initial_half;
    let mode = |probabilities: &[f64]| {
        probabilities
            .iter()
            .enumerate()
            .fold(
                (0, -1.0),
                |best, (i, p)| if *p > best.1 { (i, *p) } else { best },
            )
            .0
    };
    let out = W15LimitVwapState {
        spot: expected_spot,
        reference_close: expected_spot,
        u20: state.u20 + expected_turnover,
        u1: state.u1 + expected_turnover,
        q20: state.q20 + expected_volume,
        q1: state.q1 + expected_volume,
        regime: regime_at(mode(row)),
        history: mode(&history_mass),
    };
    if [
        out.spot,
        out.reference_close,
        out.u20,
        out.u1,
        out.q20,
        out.q1,
    ]
    .iter()
    .any(|x| !jet_finite(*x))
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    let tie_lanes = std::array::from_fn(|lane| {
        [lower, upper].iter().any(|bound| {
            (state.spot.val - bound.val).abs() <= 64.0 * f64::EPSILON * (1.0 + state.spot.val.abs())
                && state.spot.d[lane] != bound.d[lane]
        })
    });
    let mut observable = ValuePair {
        dirty: out.spot,
        cash: W15JumpJet::from_value(0.0),
    };
    constrain_pair(&mut observable, &mut diag)?;
    Ok(W15LimitVwapReport {
        state: out,
        regime_mass_residual: row.iter().sum::<f64>() - 1.0,
        jump_mass_residual: diag.max_mass_residual,
        stock_moment_residual: out.spot.val
            - state.spot.val
                * ((market_zero_rate(ctx.market, dt)? - market_borrow_rate(ctx.market, dt)?) * dt)
                    .exp(),
        accumulator_moment_residual: (out.u20.val - state.u20.val - expected_turnover.val)
            .abs()
            .max((out.q20.val - state.q20.val - expected_volume).abs()),
        boundary_flux_residual: diag.boundary_flux_residual,
        cash_ordering_residual: diag.cash_ordering_residual,
        discontinuity_lanes: diag.interpolation_knot,
        tie_lanes,
    })
}
#[derive(Clone, Copy)]
struct TensorGrid<'a> {
    axes: &'a [Vec<f64>],
    strides: &'a [usize],
    spots: &'a [W15JumpJet],
    strikes: &'a [W15JumpJet],
    na: usize,
    nh: usize,
    // Pricing seeds only this prefix; public slabs retain all 32 lanes.
    active_lanes: usize,
}

impl TensorGrid<'_> {
    fn index(self, state: usize, accumulator: usize, spot: usize, strike: usize) -> usize {
        ((state * self.na + accumulator) * self.spots.len() + spot) * self.strikes.len() + strike
    }

    fn coordinate(self, accumulator: usize, axis: usize) -> f64 {
        self.axes[axis][(accumulator / self.strides[axis]) % self.axes[axis].len()]
    }

    fn cells(self) -> usize {
        5 * self.nh * self.na * self.spots.len() * self.strikes.len()
    }

    fn spot_value(
        self,
        values: &[ValuePair],
        state: usize,
        accumulator: usize,
        spot: W15JumpJet,
        strike: usize,
    ) -> ValuePair {
        let (lo, hi, p) = jet_bracket(self.spots, spot);
        values[self.index(state, accumulator, lo, strike)].interpolate(
            values[self.index(state, accumulator, hi, strike)],
            p,
            self.active_lanes,
        )
    }

    fn value(
        self,
        values: &[ValuePair],
        state: usize,
        accumulator: usize,
        spot: W15JumpJet,
        strike: W15JumpJet,
    ) -> ValuePair {
        let (lo, hi, p) = jet_bracket(self.strikes, strike);
        self.spot_value(values, state, accumulator, spot, lo)
            .interpolate(
                self.spot_value(values, state, accumulator, spot, hi),
                p,
                self.active_lanes,
            )
    }
}

fn axis_bracket(nodes: &[f64], target: W15JumpJet) -> (usize, usize, W15JumpJet) {
    if nodes.len() == 1 || target.val <= nodes[0] {
        return (0, 0, W15JumpJet::from_value(0.0));
    }
    let last = nodes.len() - 1;
    if target.val >= nodes[last] {
        return (last, last, W15JumpJet::from_value(0.0));
    }
    let hi = nodes.partition_point(|x| *x <= target.val).min(last);
    let lo = hi - 1;
    (lo, hi, (target - nodes[lo]) / (nodes[hi] - nodes[lo]))
}

fn pull_accumulators(
    values: &mut Vec<ValuePair>,
    grid: TensorGrid<'_>,
    contributions: &[AccumulatorContribution],
    date: Date,
    rates: &[f64; 5],
    diag: &mut W15SolverDiagnostics,
) -> Result<(), CbPricingError> {
    for c in contributions.iter().filter(|c| c.date == date) {
        let nodes = &grid.axes[c.axis];
        if nodes.len() == 1 {
            continue;
        }
        let mut out = values.clone();
        for (regime, nu) in rates
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, nu)| *nu != 0.0)
        {
            for a in 0..grid.na {
                let coordinate = grid.coordinate(a, c.axis);
                let base = a - ((a / grid.strides[c.axis]) % nodes.len()) * grid.strides[c.axis];
                for (si, spot) in grid.spots.iter().copied().enumerate() {
                    let target = W15JumpJet::from_value(coordinate)
                        + (spot * c.slope + c.shift) * (0.5 * nu);
                    if !jet_finite(target) {
                        return Err(CbPricingError::NonFiniteResult);
                    }
                    let (lo, hi, p) = axis_bracket(nodes, target);
                    diag.max_accumulator_moment_residual =
                        diag.max_accumulator_moment_residual.max(
                            (target.val - target.val.clamp(nodes[0], nodes[nodes.len() - 1])).abs(),
                        );
                    for state in regime * grid.nh..(regime + 1) * grid.nh {
                        for k in 0..grid.strikes.len() {
                            out[grid.index(state, a, si, k)] = values
                                [grid.index(state, base + lo * grid.strides[c.axis], si, k)]
                            .mul_active(1.0 - p, grid.active_lanes)
                            .add_active(
                                values[grid.index(state, base + hi * grid.strides[c.axis], si, k)]
                                    .mul_active(p, grid.active_lanes),
                                grid.active_lanes,
                            );
                        }
                    }
                }
            }
        }
        *values = out;
        constrain_slice(values, diag)?;
    }
    Ok(())
}

fn pull_history(
    values: &mut Vec<ValuePair>,
    grid: TensorGrid<'_>,
    history: &W15History,
    clocks: &[CloseClock],
    thresholds: &[W15JumpJet],
    status: Option<ObservationStatus>,
    diag: &mut W15SolverDiagnostics,
) -> Result<(), CbPricingError> {
    let mut out = vec![ValuePair::zero(); values.len()];
    for regime in 0..5 {
        let observation = status.unwrap_or(if regime < 3 {
            ObservationStatus::Traded
        } else {
            ObservationStatus::Suspended
        });
        for (si, spot) in grid.spots.iter().copied().enumerate() {
            for (k, strike) in grid.strikes.iter().copied().enumerate() {
                let symbol = history.symbol(spot.val, strike.val, observation, Some(clocks))?;
                if is_traded(observation) {
                    for (clock, threshold) in clocks.iter().zip(thresholds) {
                        if *clock == CloseClock::Idle {
                            continue;
                        }
                        let distance = spot - strike * *threshold;
                        if distance.val.abs() <= 64.0 * f64::EPSILON * (1.0 + spot.val.abs()) {
                            for lane in 0..grid.active_lanes {
                                diag.interpolation_knot[lane] |= distance.d[lane] != 0.0;
                            }
                        }
                    }
                }
                for h in 0..grid.nh {
                    let next = history.next[h][symbol];
                    for a in 0..grid.na {
                        out[grid.index(regime * grid.nh + h, a, si, k)] =
                            values[grid.index(regime * grid.nh + next, a, si, k)];
                    }
                }
            }
        }
    }
    *values = out;
    Ok(())
}

/// Tensor layout is `[regime * history_states + history][accumulator][spot][strike]`.
/// Accumulator axis zero is the fastest-moving accumulator coordinate.
#[derive(Clone, Copy, Debug)]
pub struct W15LimitVwapSlabGrid<'a> {
    pub accumulator_nodes: &'a [Vec<f64>],
    pub spot_nodes: &'a [W15JumpJet],
    pub strike_nodes: &'a [W15JumpJet],
    pub history_states: usize,
}

/// One backward session, in ex-action equity coordinates. Contributions contain
/// scheduled full-session amounts; both half-pulls use the forward kernel's ν_r.
/// Market coefficient jets retain the pricing caller's tangent lanes.
pub struct W15LimitVwapBackwardSlab<'a> {
    pub grid: W15LimitVwapSlabGrid<'a>,
    pub date: Date,
    /// False on non-exchange event dates: discount/default only.
    pub session_close: bool,
    pub status: Option<ObservationStatus>,
    pub regime_rows: &'a [Vec<f64>],
    /// Volume parameters; seeded market coefficients below control stock transport.
    pub regime_params: &'a [W15RegimeParams],
    pub contributions: &'a [W15LimitVwapAccumulatorContribution],
    pub jump_bins: &'a [(f64, f64)],
    pub band: W15LimitBand,
    /// Cash discount/default year fraction for this event slab.
    pub dt: f64,
    /// Time since the preceding exchange close; zero on non-exchange dates.
    pub stock_dt: f64,
    pub sigma: W15JumpJet,
    pub rate: W15JumpJet,
    pub borrow: W15JumpJet,
    pub hazard: W15JumpJet,
    pub oas: W15JumpJet,
    pub jump_intensity: W15JumpJet,
    pub recovery: W15JumpJet,
}

/// Pull a dirty/cash distribution back through one session, including both
/// turnover/volume half-shifts. Compose exchange sessions in reverse date order;
/// each starting spot is that session's reference close, not the valuation spot.
pub fn w15_limit_vwap_backward_slab(
    values: &mut Vec<W15LimitVwapValue>,
    slab: &W15LimitVwapBackwardSlab<'_>,
    diag: &mut W15LimitVwapSlabDiagnostics,
) -> Result<(), CbPricingError> {
    backward_slab(values, slab, diag, None, 32)
}

fn backward_slab(
    values: &mut Vec<W15LimitVwapValue>,
    slab: &W15LimitVwapBackwardSlab<'_>,
    diag: &mut W15LimitVwapSlabDiagnostics,
    stock_carry: Option<(W15JumpJet, W15JumpJet)>,
    active_lanes: usize,
) -> Result<(), CbPricingError> {
    validate_band(slab.band)?;
    w15_validate_regime_matrix(slab.regime_rows)?;
    validate_jump_bins(slab.jump_bins)?;
    if slab.regime_params.len() != 5
        || !slab.dt.is_finite()
        || slab.dt <= 0.0
        || !slab.stock_dt.is_finite()
        || slab.stock_dt < 0.0
        || (slab.session_close && slab.stock_dt == 0.0)
    {
        return Err(invalid("invalid W15 backward slab time/regimes"));
    }
    for p in slab.regime_params {
        validate_params(*p)?;
    }
    if [
        slab.sigma,
        slab.rate,
        slab.borrow,
        slab.hazard,
        slab.oas,
        slab.jump_intensity,
        slab.recovery,
    ]
    .iter()
    .any(|x| !jet_finite(*x))
        || slab.sigma.val < 0.0
        || slab.hazard.val < 0.0
        || slab.jump_intensity.val < 0.0
        || slab.recovery.val < 0.0
    {
        return Err(invalid("invalid W15 backward slab coefficients"));
    }
    let geometry = slab.grid;
    if geometry.history_states == 0
        || [geometry.spot_nodes, geometry.strike_nodes]
            .iter()
            .any(|nodes| {
                nodes.is_empty()
                    || nodes.iter().any(|x| !jet_finite(*x) || x.val <= 0.0)
                    || nodes.windows(2).any(|w| w[0].val >= w[1].val)
            })
        || geometry.accumulator_nodes.iter().any(|axis| {
            axis.is_empty()
                || axis.iter().any(|x| !x.is_finite())
                || axis.windows(2).any(|w| w[0] >= w[1])
        })
        || slab.contributions.iter().any(|c| {
            c.axis >= geometry.accumulator_nodes.len()
                || !jet_finite(c.slope)
                || !jet_finite(c.shift)
        })
    {
        return Err(invalid("invalid W15 backward slab geometry"));
    }
    let mut strides = Vec::new();
    let mut na = 1usize;
    for axis in geometry.accumulator_nodes {
        strides.push(na);
        na = na
            .checked_mul(axis.len())
            .ok_or_else(|| invalid("W15 accumulator size overflow"))?;
    }
    let cells = na
        .checked_mul(5)
        .and_then(|n| n.checked_mul(geometry.history_states))
        .and_then(|n| n.checked_mul(geometry.spot_nodes.len()))
        .and_then(|n| n.checked_mul(geometry.strike_nodes.len()))
        .ok_or_else(|| invalid("W15 backward slab size overflow"))?;
    if values.len() != cells {
        return Err(invalid("W15 backward slab value count mismatch"));
    }
    for spot in geometry.spot_nodes {
        limit_endpoints(*spot, slab.band)?;
    }
    let grid = TensorGrid {
        axes: geometry.accumulator_nodes,
        strides: &strides,
        spots: geometry.spot_nodes,
        strikes: geometry.strike_nodes,
        na,
        nh: geometry.history_states,
        active_lanes,
    };
    let rates = if slab.session_close {
        session_volume_rates(slab.regime_params, slab.status)
    } else {
        [0.0; 5]
    };
    let rows = session_rows(
        slab.regime_rows,
        slab.session_close,
        slab.status.filter(|_| slab.session_close),
    );
    constrain_slice(values, diag)?;
    pull_accumulators(values, grid, slab.contributions, slab.date, &rates, diag)?;
    stock_transport(values, grid, slab, &rows, diag, stock_carry)?;
    let source_rates = if slab.session_close && slab.status.is_none_or(is_traded) {
        std::array::from_fn(|r| volume_rate(r, slab.regime_params[r]))
    } else {
        [0.0; 5]
    };
    pull_accumulators(
        values,
        grid,
        slab.contributions,
        slab.date,
        &source_rates,
        diag,
    )
}

fn session_volume_rates(params: &[W15RegimeParams], status: Option<ObservationStatus>) -> [f64; 5] {
    let rates = std::array::from_fn(|r| volume_rate(r, params[r]));
    match status {
        Some(ObservationStatus::Traded) => [rates[0]; 5],
        Some(ObservationStatus::LimitHit) => {
            let mean = 0.5 * (rates[1] + rates[2]);
            [mean, rates[1], rates[2], mean, mean]
        }
        Some(_) => [0.0; 5],
        None => rates,
    }
}

struct SessionLaw<'a> {
    band: W15LimitBand,
    jump_bins: &'a [(f64, f64)],
    dt: f64,
    sigma: W15JumpJet,
    rate: W15JumpJet,
    borrow: W15JumpJet,
    jump_intensity: W15JumpJet,
}

/// Intraday diffusion and every Poisson power share one opening reference.
fn session_distribution(
    start: W15JumpJet,
    reference: W15JumpJet,
    law: &SessionLaw<'_>,
    transport_spots: Option<&[W15JumpJet]>,
    diag: &mut W15SolverDiagnostics,
) -> Result<Vec<(W15JumpJet, W15JumpJet)>, CbPricingError> {
    let kappa = validate_jump_bins(law.jump_bins)?;
    let pieces = uniformization_pieces(law.jump_intensity.val, law.dt)?;
    let h = law.dt / pieces as f64;
    let (weights, tail) = poisson_weights(law.jump_intensity * h)?;
    diag.poisson_series_error_bound += tail * pieces as f64;
    let shock = law.sigma * (3.0 * h).sqrt();
    let diffusion_mean = (shock.exp() + (-shock).exp()) / 6.0 + 2.0 / 3.0;
    let carry = law.rate - law.borrow - law.jump_intensity * kappa;
    let growth = (carry * h).exp() / diffusion_mean;
    let poisson_moment = weights
        .iter()
        .enumerate()
        .map(|(n, p)| p.val * (1.0 + kappa).powi(n as i32))
        .sum::<f64>();
    diag.max_stock_moment_residual = diag.max_stock_moment_residual.max(
        ((carry.val * h).exp() * poisson_moment - ((law.rate.val - law.borrow.val) * h).exp())
            .abs(),
    );
    let [lower, upper] = limit_endpoints(reference, law.band)?;
    let mut nodes = (0..17)
        .map(|i| lower + (upper - lower) * (i as f64 / 16.0))
        .collect::<Vec<_>>();
    let start = projected_spot(start, reference, law.band, &mut diag.interpolation_knot)?;
    nodes.push(start);
    nodes.sort_by(|a, b| a.val.total_cmp(&b.val));
    nodes.dedup_by(|a, b| a.val == b.val);
    // Knot diagnostics describe the fixed support, including zero-mass paths.
    // Record them once before seed-invariant sparsification.
    for spot in &nodes {
        for z in [shock, W15JumpJet::from_value(0.0), -shock] {
            projected_spot(
                *spot * growth * z.exp(),
                reference,
                law.band,
                &mut diag.interpolation_knot,
            )?;
        }
        for (multiplier, _) in law.jump_bins {
            projected_spot(
                *spot * *multiplier,
                reference,
                law.band,
                &mut diag.interpolation_knot,
            )?;
        }
        if let Some(spots) = transport_spots {
            let (lo, hi, w) = jet_bracket(spots, *spot);
            let leakage = spots[lo] * (1.0 - w) + spots[hi] * w - *spot;
            if leakage.val != 0.0 {
                for lane in 0..32 {
                    diag.interpolation_knot[lane] |= leakage.d[lane] != 0.0;
                }
            }
        }
    }
    let mut distribution = vec![W15JumpJet::from_value(0.0); nodes.len()];
    scatter(
        &nodes,
        &mut distribution,
        start,
        W15JumpJet::from_value(1.0),
    );
    for _ in 0..pieces {
        let mut diffused = vec![W15JumpJet::from_value(0.0); nodes.len()];
        for (spot, mass) in nodes.iter().copied().zip(distribution.iter().copied()) {
            if jet_is_identically_zero(mass) {
                continue;
            }
            for (p, z) in [
                (1.0 / 6.0, shock),
                (2.0 / 3.0, W15JumpJet::from_value(0.0)),
                (1.0 / 6.0, -shock),
            ] {
                let target = spot * growth * z.exp();
                let projected =
                    projected_spot(target, reference, law.band, &mut diag.interpolation_knot)?;
                diag.boundary_flux_residual = diag
                    .boundary_flux_residual
                    .max((target.val - projected.val).abs() * mass.val * p);
                scatter(&nodes, &mut diffused, projected, mass * p);
            }
        }
        let mut power = diffused;
        distribution = power.iter().map(|p| *p * weights[0]).collect();
        for weight in weights.iter().copied().skip(1) {
            let mut next = vec![W15JumpJet::from_value(0.0); nodes.len()];
            for (spot, mass) in nodes.iter().copied().zip(power.iter().copied()) {
                if jet_is_identically_zero(mass) {
                    continue;
                }
                for (multiplier, p) in law.jump_bins {
                    let target = spot * *multiplier;
                    let projected =
                        projected_spot(target, reference, law.band, &mut diag.interpolation_knot)?;
                    diag.boundary_flux_residual = diag
                        .boundary_flux_residual
                        .max((target.val - projected.val).abs() * mass.val * p);
                    scatter(&nodes, &mut next, projected, mass * *p);
                }
            }
            power = next;
            // Powers still feed boundary-flux diagnostics even at zero intensity.
            if jet_is_identically_zero(weight) {
                continue;
            }
            for (total, p) in distribution.iter_mut().zip(&power) {
                *total += *p * weight;
            }
        }
    }
    diag.max_mass_residual = diag
        .max_mass_residual
        .max((distribution.iter().map(|p| p.val).sum::<f64>() - 1.0).abs());
    Ok(nodes
        .into_iter()
        .zip(distribution)
        .filter(|(_, p)| !jet_is_identically_zero(*p))
        .collect())
}

fn stock_transport(
    values: &mut Vec<ValuePair>,
    grid: TensorGrid<'_>,
    slab: &W15LimitVwapBackwardSlab<'_>,
    rows: &[Vec<f64>],
    diag: &mut W15SolverDiagnostics,
    stock_carry: Option<(W15JumpJet, W15JumpJet)>,
) -> Result<(), CbPricingError> {
    let first = values[0];
    let flat = values.iter().all(|v| first.same_mark(v));
    let constant = flat
        && values
            .iter()
            .all(|v| v.dirty.d == first.dirty.d && v.cash.d == first.cash.d);
    let incoming_knots = diag.interpolation_knot;
    let law = SessionLaw {
        band: slab.band,
        jump_bins: slab.jump_bins,
        dt: slab.stock_dt,
        sigma: slab.sigma,
        rate: stock_carry.map_or(slab.rate, |x| x.0),
        borrow: stock_carry.map_or(slab.borrow, |x| x.1),
        jump_intensity: slab.jump_intensity,
    };
    let kill = slab.rate + slab.oas + slab.hazard;
    let discount = (-kill * slab.dt).exp();
    let default_cash = ValuePair::cash(slab.recovery * (slab.hazard * jet_annuity(kill, slab.dt)));
    let mut out = if constant {
        Vec::new()
    } else {
        vec![ValuePair::zero(); values.len()]
    };
    diag.transport_work = diag
        .transport_work
        .checked_add(values.len())
        .ok_or_else(|| invalid("W15 work counter overflow"))?;
    for (si, spot) in grid.spots.iter().copied().enumerate() {
        let [lower, upper] = limit_endpoints(spot, slab.band)?;
        if slab.session_close && rows.iter().any(|row| row[..3].iter().any(|p| *p > 0.0)) {
            if rows.iter().any(|r| r[1] > 0.0) {
                projected_spot(upper, spot, slab.band, &mut diag.interpolation_knot)?;
            }
            if rows.iter().any(|r| r[2] > 0.0) {
                projected_spot(lower, spot, slab.band, &mut diag.interpolation_knot)?;
            }
        }
        let open = if slab.session_close && rows.iter().any(|row| row[0] > 0.0) {
            session_distribution(spot, spot, &law, Some(grid.spots), diag)?
        } else {
            vec![(spot, W15JumpJet::from_value(1.0))]
        };
        let destinations = [
            open,
            vec![(
                if slab.session_close { upper } else { spot },
                W15JumpJet::from_value(1.0),
            )],
            vec![(
                if slab.session_close { lower } else { spot },
                W15JumpJet::from_value(1.0),
            )],
            vec![(spot, W15JumpJet::from_value(1.0))],
            vec![(spot, W15JumpJet::from_value(1.0))],
        ];
        // Aggregate interpolation weights once, rather than redistributing every
        // value/cash/accumulator/strike cell separately.
        let kernels = destinations
            .iter()
            .enumerate()
            .map(|(dest, moves)| {
                let mut mass = vec![W15JumpJet::from_value(0.0); grid.spots.len()];
                for (target, p) in moves {
                    let (lo, hi, w) = jet_bracket(grid.spots, *target);
                    let realized = grid.spots[lo] * (1.0 - w) + grid.spots[hi] * w;
                    let leakage = realized - *target;
                    if rows.iter().any(|r| r[dest] > 0.0) {
                        diag.max_stock_moment_residual = diag
                            .max_stock_moment_residual
                            .max((leakage.val * p.val).abs());
                    }
                    if leakage.val != 0.0 && rows.iter().any(|r| r[dest] > 0.0) {
                        for lane in 0..32 {
                            diag.interpolation_knot[lane] |= leakage.d[lane] != 0.0;
                        }
                    }
                    scatter(grid.spots, &mut mass, *target, *p);
                }
                mass.into_iter()
                    .enumerate()
                    .filter(|(_, m)| !jet_is_identically_zero(*m))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        for (regime, row) in rows.iter().enumerate() {
            diag.max_mass_residual = diag
                .max_mass_residual
                .max((row.iter().sum::<f64>() - 1.0).abs());
            if constant {
                continue;
            }
            for h in 0..grid.nh {
                for a in 0..grid.na {
                    for k in 0..grid.strikes.len() {
                        let mut result = ValuePair::zero();
                        for (dest, probability) in
                            row.iter().copied().enumerate().filter(|(_, p)| *p > 0.0)
                        {
                            for (target, mass) in &kernels[dest] {
                                result = result.add_active(
                                    values[grid.index(dest * grid.nh + h, a, *target, k)]
                                        .mul_active(*mass * probability, grid.active_lanes),
                                    grid.active_lanes,
                                );
                            }
                        }
                        if flat {
                            result.dirty.val = first.dirty.val;
                            result.cash.val = first.cash.val;
                        }
                        out[grid.index(regime * grid.nh + h, a, si, k)] = result
                            .mul_active(discount, grid.active_lanes)
                            .add_active(default_cash, grid.active_lanes);
                    }
                }
            }
        }
    }
    if constant {
        // Preserve a constant claim through the stochastic kernel. A one-ulp
        // mass residual can otherwise switch ownership at an exercise tie.
        values.fill(
            first
                .mul_active(discount, grid.active_lanes)
                .add_active(default_cash, grid.active_lanes),
        );
        diag.interpolation_knot = incoming_knots;
    } else {
        *values = out;
    }
    diag.peak_active_cells = diag.peak_active_cells.max(values.len());
    constrain_slice(values, diag)
}

fn session_rows(
    rows: &[Vec<f64>],
    session_close: bool,
    status: Option<ObservationStatus>,
) -> Vec<Vec<f64>> {
    if let Some(status) = status {
        let mut result = vec![vec![0.0; 5]; 5];
        for row in &mut result {
            match status {
                ObservationStatus::Traded => row[0] = 1.0,
                ObservationStatus::LimitHit => {
                    row[1] = 0.5;
                    row[2] = 0.5;
                }
                ObservationStatus::Suspended => row[3] = 1.0,
                ObservationStatus::NoTrade | ObservationStatus::Missing => row[4] = 1.0,
            }
        }
        return result;
    }
    if !session_close {
        (0..5)
            .map(|i| (0..5).map(|j| f64::from(i == j)).collect())
            .collect()
    } else {
        rows.to_vec()
    }
}
struct ResetFixingInputs<'a> {
    fixing: &'a CbVwapRollingResetFixing<'a>,
    problem: &'a CbVwapRollingResetProblem<'a>,
    current: W15JumpJet,
    u19: W15JumpJet,
    q20: W15JumpJet,
    u1: W15JumpJet,
    q1: W15JumpJet,
    audited: W15JumpJet,
    contractual: W15JumpJet,
    fraction: W15JumpJet,
}
fn reset_strike_jet(
    inputs: &ResetFixingInputs<'_>,
    diag: &mut W15SolverDiagnostics,
) -> Result<W15JumpJet, CbPricingError> {
    if inputs.q20.val <= 0.0 || inputs.q1.val <= 0.0 {
        return Err(invalid("W15 reset requires positive Q20 and Q1"));
    }
    let v20 = (inputs.u19 + inputs.u1) / inputs.q20;
    let v1 = inputs.u1 / inputs.q1;
    let mut floor = v20.max_val(v1);
    floor = floor.max_val(inputs.contractual).max_val(inputs.audited);
    let candidates = [v20, v1, inputs.contractual, inputs.audited];
    for (lane, tie) in diag.reset_ties.iter_mut().enumerate() {
        let close = candidates
            .iter()
            .filter(|candidate| {
                (candidate.val - floor.val).abs() <= 64.0 * f64::EPSILON * (1.0 + floor.val.abs())
            })
            .count();
        if close > 1
            && candidates.iter().any(|candidate| {
                (candidate.val - floor.val).abs() <= 64.0 * f64::EPSILON * (1.0 + floor.val.abs())
                    && candidate.d[lane] != floor.d[lane]
            })
        {
            *tie = true;
        }
    }
    let reset = inputs
        .problem
        .contract
        .spec
        .spec
        .resets
        .get(inputs.fixing.reset_index)
        .ok_or_else(|| invalid("W15 reset index out of range"))?;
    let candidate = match inputs.fixing.candidate {
        CbVwapRollingResetCandidate::AtFloor => floor,
        CbVwapRollingResetCandidate::FractionOfCurrent { .. } => inputs.current * inputs.fraction,
    };
    let lower_jet = W15JumpJet::from_value(reset.lower_bound.max(reset.effective_floor()).max(0.0))
        .max_val(W15JumpJet::from_value(
            inputs.problem.contract.spec.spec.conversion.initial_price
                * reset.floor_ratio.unwrap_or(0.0),
        ))
        .max_val(floor);
    let lower = lower_jet.val;
    if lower > inputs.current.val {
        return Ok(inputs.current);
    }
    let raw_upper = reset
        .upper_bound
        .unwrap_or(inputs.current.val)
        .min(inputs.current.val);
    if raw_upper + 1.0e-12 * (1.0 + raw_upper.abs().max(lower.abs())) < lower {
        return Ok(inputs.current);
    }
    let upper_jet = if raw_upper <= lower {
        lower_jet
    } else {
        inputs.current.min_val(W15JumpJet::from_value(raw_upper))
    };
    let upper = upper_jet.val;
    let mut out = if candidate.val <= lower {
        lower_jet
    } else if candidate.val >= upper {
        upper_jet
    } else {
        candidate
    };
    if let CbVwapRollingResetRounding::CeilingTick { tick_size } = inputs.fixing.rounding {
        if !tick_size.is_finite() || tick_size <= 0.0 {
            return Err(invalid("invalid W15 reset tick"));
        }
        let rounded = (out.val / tick_size).ceil() * tick_size;
        let near_tick =
            ((out.val / tick_size) - (out.val / tick_size).round()).abs() <= 64.0 * f64::EPSILON;
        if near_tick && out.d.iter().any(|lane| *lane != 0.0) {
            for (lane, tie) in diag.reset_ties.iter_mut().enumerate() {
                if out.d[lane] != 0.0 {
                    *tie = true;
                }
            }
        }
        let near_upper = (rounded - upper).abs() <= 64.0 * f64::EPSILON * (1.0 + upper.abs());
        if near_upper {
            for (lane, tie) in diag.reset_ties.iter_mut().enumerate() {
                if out.d[lane] != upper_jet.d[lane] {
                    *tie = true;
                }
            }
        }
        out = if rounded >= upper {
            upper_jet
        } else {
            W15JumpJet::from_value(rounded)
        };
    }
    Ok(out)
}

struct ContractMaps<'a> {
    problem: &'a CbVwapRollingResetProblem<'a>,
    prepared: &'a PreparedW15LimitVwap,
    request: &'a [CbVwapRollingResetRiskParameter],
}

fn corporate_strike(
    current: W15JumpJet,
    spot: W15JumpJet,
    action: &CorporateAction,
    maps: &ContractMaps<'_>,
    diag: &mut W15SolverDiagnostics,
) -> Result<W15JumpJet, CbPricingError> {
    if matches!(action, CorporateAction::PartialRedemption { .. }) {
        return Ok(current);
    }
    let spec = &maps.problem.contract.spec;
    let decimals = spec.spec.conversion_settlement.price_decimals;
    let tick = 10.0_f64.powi(-i32::from(decimals));
    let (raw, price) = if let CorporateAction::DownwardReset {
        new_price,
        effective_date,
        ..
    } = action
    {
        let mut floor = maps.prepared.reset_floor;
        let mut cap = current.val;
        for reset in &spec.spec.resets {
            floor = floor.max(reset.effective_floor());
            if reset.effective_date == *effective_date {
                floor = floor
                    .max(reset.lower_bound)
                    .max(reset.floor_ratio.unwrap_or(0.0) * current.val);
                cap = cap.min(reset.upper_bound.unwrap_or(cap));
            }
        }
        if floor > current.val || floor > cap {
            return Ok(current);
        }
        let raw = current
            .min_val(W15JumpJet::from_value((*new_price).min(cap)))
            .max_val(W15JumpJet::from_value(floor));
        for lane in 0..32 {
            if ((current.val - cap).abs().min((current.val - floor).abs())
                <= 64.0 * f64::EPSILON * (1.0 + current.val.abs()))
                && current.d[lane] != 0.0
            {
                diag.reset_ties[lane] = true;
            }
        }
        let price =
            crate::state::project_reset_price(raw.val, floor, Some(cap), current.val, decimals)
                .unwrap_or(current.val);
        if price == current.val && current.val <= (*new_price).min(cap) {
            return Ok(current);
        }
        (raw, price)
    } else {
        let (a, b, _) = corporate_action_affine(action)?;
        let raw = if let CorporateAction::Dividend {
            amount_per_share, ..
        } = action
            && spec.spec.instrument_class == InstrumentClass::Exchangeable
            && spec.spec.conversion.exchangeable_dividend_rule
                == ExchangeableDividendRule::ProportionalSpot
        {
            if spot.val <= *amount_per_share {
                return Err(invalid("W15 EB dividend exhausts the underlying spot"));
            }
            current * (spot - *amount_per_share) / spot
        } else {
            current * a + b
        };
        let mut price = current.val;
        let mut ratio = 1.0;
        crate::state::try_apply_corporate_action_to_terms(
            spec,
            &mut price,
            &mut ratio,
            action,
            Some(spot.val),
        )
        .map_err(|_| invalid("invalid W15 corporate conversion terms"))?;
        (raw, price)
    };
    if !price.is_finite() || price <= 0.0 {
        return Err(invalid("invalid W15 adjusted conversion price"));
    }
    let fraction = (raw.val / tick).fract();
    if (fraction - 0.5).abs() <= 64.0 * f64::EPSILON * (1.0 + raw.val.abs() / tick) {
        for lane in 0..32 {
            diag.reset_ties[lane] |= raw.d[lane] != 0.0;
        }
    }
    Ok(W15JumpJet::from_value(price))
}

fn strike_layers(maps: &ContractMaps<'_>) -> Result<Vec<W15JumpJet>, CbPricingError> {
    let initial = maps
        .problem
        .contract
        .current_conversion_price_on(maps.problem.market.valuation_date);
    if !initial.is_finite() || initial <= 0.0 {
        return Err(invalid("invalid W15 initial conversion price"));
    }
    let mut layers = vec![initial];
    let mut fixings = maps.problem.fixings.iter().collect::<Vec<_>>();
    fixings.sort_by_key(|f| f.effective_date);
    for fixing in fixings {
        let reset = &maps.problem.contract.spec.spec.resets[fixing.reset_index];
        layers.extend([
            reset.lower_bound.max(reset.effective_floor()),
            reset.upper_bound.unwrap_or(initial),
            fixing.audited_bps,
            fixing.contractual_price_floor,
        ]);
        if let CbVwapRollingResetCandidate::FractionOfCurrent { fraction } = fixing.candidate {
            layers.extend(layers.clone().into_iter().map(|k| {
                (k * fraction)
                    .max(
                        reset
                            .effective_floor()
                            .max(reset.lower_bound)
                            .max(fixing.audited_bps)
                            .max(fixing.contractual_price_floor),
                    )
                    .min(k)
            }));
        }
        layers.retain(|x| x.is_finite() && *x > 0.0);
        layers.sort_by(f64::total_cmp);
        layers.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        if layers.len() > maps.prepared.max_working_cells {
            return Err(CbPricingError::ResourceLimit(
                "W15 strike layer budget exceeded".into(),
            ));
        }
    }
    layers.sort_by(f64::total_cmp);
    layers.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
    let mut actions = maps
        .problem
        .contract
        .spec
        .spec
        .corporate_actions
        .iter()
        .filter(|a| a.date() > maps.problem.market.valuation_date)
        .collect::<Vec<_>>();
    actions.sort_by_key(|a| (a.date(), a.canonical_rank(), a.source_id()));
    for action in actions {
        if matches!(action, CorporateAction::PartialRedemption { .. }) {
            continue;
        }
        let mut diag = W15SolverDiagnostics::default();
        let old_layers = layers.clone();
        for k in old_layers {
            for spot in [
                maps.prepared.spot_nodes[0],
                maps.problem.market.spot,
                maps.prepared.spot_nodes[maps.prepared.spot_nodes.len() - 1],
            ] {
                layers.push(
                    corporate_strike(
                        W15JumpJet::from_value(k),
                        W15JumpJet::from_value(spot),
                        action,
                        maps,
                        &mut diag,
                    )?
                    .val,
                );
            }
        }
        layers.sort_by(f64::total_cmp);
        layers.dedup_by(|a, b| (*a - *b).abs() < 1e-12);
        if layers.len() > maps.prepared.max_working_cells {
            return Err(CbPricingError::ResourceLimit(
                "W15 strike layer budget exceeded".into(),
            ));
        }
    }
    Ok(layers.into_iter().map(W15JumpJet::from_value).collect())
}

fn apply_corporate_action_lattice(
    values: &mut Vec<ValuePair>,
    action: &CorporateAction,
    grid: TensorGrid<'_>,
    maps: &ContractMaps<'_>,
    principal: f64,
    diag: &mut W15SolverDiagnostics,
) -> Result<(), CbPricingError> {
    if let CorporateAction::PartialRedemption { fraction, .. } = action {
        let payout = ValuePair::cash(W15JumpJet::from_value(principal * fraction));
        for value in values.iter_mut() {
            *value = *value * W15JumpJet::from_value(1.0 - fraction) + payout;
        }
    } else {
        let (a, b, _) = corporate_action_affine(action)?;
        let mut out = vec![ValuePair::zero(); values.len()];
        for (si, spot) in grid.spots.iter().copied().enumerate() {
            let next_spot = spot * a + b;
            if next_spot.val <= 0.0 || !jet_finite(next_spot) {
                return Err(invalid("W15 action exhausts spot grid support"));
            }
            for (k, strike) in grid.strikes.iter().copied().enumerate() {
                let next_strike = corporate_strike(strike, spot, action, maps, diag)?;
                for state in 0..5 * grid.nh {
                    for accumulator in 0..grid.na {
                        out[grid.index(state, accumulator, si, k)] =
                            grid.value(values, state, accumulator, next_spot, next_strike);
                    }
                }
            }
        }
        *values = out;
    }
    constrain_slice(values, diag)
}

fn fixing_inputs<'a>(
    maps: &ContractMaps<'a>,
    fi: usize,
    current: W15JumpJet,
    data: &FixingData,
) -> (W15JumpJet, ResetFixingInputs<'a>) {
    let fixing = &maps.problem.fixings[fi];
    let approval = match fixing.approval {
        CbVwapRollingResetApproval::Deterministic { approved } => {
            W15JumpJet::from_value(f64::from(approved))
        }
        CbVwapRollingResetApproval::ExogenousProbability { probability } => scalar_seed(
            probability,
            maps.request,
            |p| matches!(p, CbVwapRollingResetRiskParameter::ApprovalProbability { fixing } if fixing == fi),
        ),
    };
    let audited = scalar_seed(
        fixing.audited_bps,
        maps.request,
        |p| matches!(p, CbVwapRollingResetRiskParameter::AuditedBps { fixing } if fixing == fi),
    );
    let contractual = scalar_seed(fixing.contractual_price_floor, maps.request, |p| matches!(p, CbVwapRollingResetRiskParameter::ContractualPriceFloor { fixing } if fixing == fi))
        .max_val(W15JumpJet::from_value(maps.prepared.reset_floor));
    let fraction = match fixing.candidate {
        CbVwapRollingResetCandidate::AtFloor => W15JumpJet::from_value(1.0),
        CbVwapRollingResetCandidate::FractionOfCurrent { fraction } => scalar_seed(
            fraction,
            maps.request,
            |p| matches!(p, CbVwapRollingResetRiskParameter::CandidateFraction { fixing } if fixing == fi),
        ),
    };
    let [u19, u1, q20, q1] = data.coordinates();
    (
        approval,
        ResetFixingInputs {
            fixing,
            problem: maps.problem,
            current,
            u19,
            q20,
            u1,
            q1,
            audited,
            contractual,
            fraction,
        },
    )
}

fn apply_fixing(
    values: &mut Vec<ValuePair>,
    grid: TensorGrid<'_>,
    maps: &ContractMaps<'_>,
    fi: usize,
    data: &FixingData,
    diag: &mut W15SolverDiagnostics,
) -> Result<(), CbPricingError> {
    let (approval, mut inputs) = fixing_inputs(maps, fi, grid.strikes[0], data);
    let mut out = values.clone();
    let coordinates = data.coordinates();
    for a in 0..grid.na {
        let [u19, u1, q20, q1] = std::array::from_fn(|axis| W15JumpJet {
            val: grid.coordinate(a, 4 * fi + axis),
            ..coordinates[axis]
        });
        // A path with no traded observation cannot enact a VWAP reset.
        if q20.val <= 0.0 || q1.val <= 0.0 {
            for lane in 0..32 {
                diag.interpolation_knot[lane] |= q20.d[lane] != 0.0 || q1.d[lane] != 0.0;
            }
            continue;
        }
        inputs.u19 = u19;
        inputs.u1 = u1;
        inputs.q20 = q20;
        inputs.q1 = q1;
        for (k, strike) in grid.strikes.iter().copied().enumerate() {
            inputs.current = strike;
            let next_strike = reset_strike_jet(&inputs, diag)?;
            for state in 0..5 * grid.nh {
                if !maps.prepared.history.enabled(
                    state % grid.nh,
                    ClauseOwner::Reset(inputs.fixing.reset_index),
                ) {
                    continue;
                }
                for (si, spot) in grid.spots.iter().copied().enumerate() {
                    let index = grid.index(state, a, si, k);
                    out[index] = values[index].interpolate(
                        grid.value(values, state, a, spot, next_strike),
                        approval,
                        grid.active_lanes,
                    );
                }
            }
        }
    }
    *values = out;
    constrain_slice(values, diag)
}

fn select_obstacle(
    a: ValuePair,
    b: ValuePair,
    maximum: bool,
    diag: &mut W15SolverDiagnostics,
) -> ValuePair {
    if a.dirty.val == b.dirty.val {
        for lane in 0..32 {
            diag.obstacle_ties[lane] |=
                a.dirty.d[lane] != b.dirty.d[lane] || a.cash.d[lane] != b.cash.d[lane];
        }
    }
    if (maximum && b.dirty.val > a.dirty.val) || (!maximum && b.dirty.val < a.dirty.val) {
        b
    } else {
        a
    }
}

fn apply_exercise_obstacles(
    values: &mut [ValuePair],
    grid: TensorGrid<'_>,
    maps: &ContractMaps<'_>,
    date: Date,
    diag: &mut W15SolverDiagnostics,
) -> Result<(), CbPricingError> {
    let contract = maps.problem.contract;
    let spec = &contract.spec.spec;
    let eligible = contract.conversion_is_available(date);
    let exchange_day = contract.calendar.is_business_day(date)?
        && (date == contract.valuation_date
            || contract.future_exchange_dates.binary_search(&date).is_ok());
    let mandatory = contract
        .live_events_on(date)
        .iter()
        .any(|e| matches!(e.kind, EventKind::MandatoryConversion));
    if date > spec.maturity_date && !mandatory {
        return Ok(());
    }
    // Settle one live bond before normalizing for the enclosing repayment pullback.
    let principal = contract.state.outstanding_principal;
    let live = contract
        .outstanding_principal_after_events_at((date - contract.valuation_date) as f64 / 365.);
    if live == 0. {
        return Ok(());
    }
    let remaining = live / principal;
    let accrued = contract.accrued_on_principal(date, live) / remaining;
    let interest = if contract.pays_conversion_accrual(date) {
        accrued
    } else {
        0.
    };
    let exercise_cash = |quote: f64, clean: bool| {
        ValuePair::cash(W15JumpJet::from_value(
            quote * (principal / spec.face_per_unit) + if clean { accrued } else { 0. },
        ))
    };
    let mut deliveries = Vec::with_capacity(grid.strikes.len());
    for strike in grid.strikes {
        let (whole, residual) = if eligible || mandatory {
            crate::resolve::conversion_entitlement(contract, date, 1., strike.val)?
        } else {
            (0., 0.)
        };
        // Future strike layers are fixed. At the observed strike the whole
        // share count is locally constant and the residual moves by -n dK.
        let cash = if spec.conversion.fractional_cash_in_lieu {
            W15JumpJet {
                val: residual / remaining,
                d: strike.d.map(|dk| -whole * dk / remaining),
            }
        } else {
            W15JumpJet::from_value(0.)
        };
        deliveries.push((whole / remaining, cash));
    }
    let width = grid.na * grid.spots.len() * grid.strikes.len();
    for (state, row) in values.chunks_exact_mut(width).enumerate() {
        let history = state % grid.nh;
        let call = spec
            .issuer_calls
            .iter()
            .enumerate()
            .find(|(i, c)| {
                exchange_day
                    && date >= c.observation_start(date)
                    && date <= c.end_date
                    && maps
                        .prepared
                        .history
                        .enabled(history, ClauseOwner::Call(*i))
            })
            .map(|(_, c)| exercise_cash(c.price, c.clean_price));
        let put = spec
            .holder_puts
            .iter()
            .enumerate()
            .find(|(i, p)| {
                exchange_day
                    && date >= p.start_date
                    && date <= p.end_date
                    && maps.prepared.history.enabled(history, ClauseOwner::Put(*i))
            })
            .map(|(_, p)| exercise_cash(p.price, p.clean_price));
        for a in 0..grid.na {
            for (si, spot) in grid.spots.iter().copied().enumerate() {
                for (k, (whole, fraction)) in deliveries.iter().copied().enumerate() {
                    let cell = &mut row[grid.index(0, a, si, k)];
                    let mut v = *cell;
                    let conversion = ValuePair {
                        dirty: spot * whole + fraction + interest,
                        cash: fraction + interest,
                    };
                    if mandatory {
                        *cell = conversion;
                        continue;
                    }
                    use crate::events::ExerciseConflictPriority::{HolderPut, IssuerCall};
                    for priority in contract.event_book.conflict_policy.priority.iter().rev() {
                        match (priority, call, put) {
                            (IssuerCall, Some(mut ceiling), _) => {
                                if eligible {
                                    ceiling = select_obstacle(ceiling, conversion, true, diag);
                                }
                                v = select_obstacle(v, ceiling, false, diag);
                            }
                            (HolderPut, _, Some(floor)) => {
                                v = select_obstacle(v, floor, true, diag);
                            }
                            _ => {}
                        }
                    }
                    if eligible {
                        v = select_obstacle(v, conversion, true, diag);
                    }
                    *cell = v;
                }
            }
        }
    }
    constrain_slice(values, diag)
}

fn initial_pair(
    values: &[ValuePair],
    grid: TensorGrid<'_>,
    data: &[FixingData],
    spot: W15JumpJet,
    strike: W15JumpJet,
) -> ValuePair {
    let mut corners = vec![(0usize, W15JumpJet::from_value(1.0))];
    for (axis, target) in data.iter().flat_map(FixingData::coordinates).enumerate() {
        let (lo, hi, p) = axis_bracket(&grid.axes[axis], target);
        let mut next = Vec::new();
        for (base, weight) in corners {
            next.push((base + lo * grid.strides[axis], weight * (1.0 - p)));
            if lo != hi {
                next.push((base + hi * grid.strides[axis], weight * p));
            }
        }
        corners = next;
    }
    corners.into_iter().fold(ValuePair::zero(), |sum, (a, p)| {
        sum + grid.value(values, 0, a, spot, strike) * p
    })
}

// Today the quote and closing history are observed. Interpolate each
// continuation before exercise, separately for both outcomes of a reset.
fn opening_exercise(
    values: &[ValuePair],
    grid: TensorGrid<'_>,
    maps: &ContractMaps<'_>,
    data: &[FixingData],
    spot: W15JumpJet,
    strike: W15JumpJet,
    diag: &mut W15SolverDiagnostics,
) -> Result<ValuePair, CbPricingError> {
    let today = maps.problem.market.valuation_date;
    let at =
        |k: W15JumpJet, diag: &mut W15SolverDiagnostics| -> Result<ValuePair, CbPricingError> {
            let continuation = initial_pair(values, grid, data, spot, k);
            let mut quote = [continuation];
            let opening = TensorGrid {
                spots: &[spot],
                strikes: &[k],
                na: 1,
                nh: 1,
                ..grid
            };
            apply_exercise_obstacles(&mut quote, opening, maps, today, diag)?;
            if quote[0].dirty.val == continuation.dirty.val
                && grid.spots.iter().any(|s| {
                    (spot.val - s.val).abs() <= 64.0 * f64::EPSILON * (1.0 + spot.val.abs())
                })
            {
                for lane in 0..grid.active_lanes {
                    diag.interpolation_knot[lane] |= spot.d[lane] != 0.0;
                }
            }
            Ok(quote[0])
        };
    let Some(fi) = maps.problem.fixings.iter().position(|f| {
        f.effective_date == today
            && maps
                .prepared
                .history
                .enabled(0, ClauseOwner::Reset(f.reset_index))
    }) else {
        return at(strike, diag);
    };
    let (approval, inputs) = fixing_inputs(maps, fi, strike, &data[fi]);
    let fixed = approval.d.iter().all(|d| *d == 0.);
    if fixed && approval.val == 0. {
        return at(strike, diag);
    }
    let next = reset_strike_jet(&inputs, diag)?;
    let approved = at(next, diag)?;
    if fixed && approval.val == 1. {
        return Ok(approved);
    }
    Ok(at(strike, diag)?.interpolate(approved, approval, grid.active_lanes))
}

pub fn price_w15_limit_vwap_with_tangents(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedW15LimitVwap,
    request: &CbVwapRollingResetTangentRequest<'_>,
) -> Result<CbVwapRollingResetReport, CbPricingError> {
    Ok(price_w15_limit_vwap_with_diagnostics(problem, prepared, request)?.0)
}

/// Price plus measured slab conservation diagnostics, preserving the base report type.
pub fn price_w15_limit_vwap_with_diagnostics(
    problem: &CbVwapRollingResetProblem<'_>,
    prepared: &PreparedW15LimitVwap,
    request: &CbVwapRollingResetTangentRequest<'_>,
) -> Result<(CbVwapRollingResetReport, W15LimitVwapReport), CbPricingError> {
    if request.parameters.len() > 32
        || request
            .parameters
            .iter()
            .enumerate()
            .any(|(i, p)| request.parameters[..i].contains(p))
    {
        return Err(invalid("invalid W15 tangent request"));
    }
    let mut thresholds = prepared
        .history
        .owners
        .iter()
        .map(|o| W15JumpJet::from_value(o.rule.threshold))
        .collect::<Vec<_>>();
    for (lane, parameter) in request.parameters.iter().enumerate() {
        match *parameter {
            CbVwapRollingResetRiskParameter::Rolling(
                CbRollingDeliveryRiskParameter::OwnerThresholdMultiplier(i),
            ) => {
                let owner = crate::resolve::clause_owner_for_trigger_slot(problem.contract, i)?;
                let position = prepared
                    .history
                    .owners
                    .iter()
                    .position(|o| o.owner == owner)
                    .ok_or_else(|| invalid("W15 owner selector"))?;
                thresholds[position].d[lane] = 1.0;
            }
            CbVwapRollingResetRiskParameter::AuditedBps { fixing }
            | CbVwapRollingResetRiskParameter::ContractualPriceFloor { fixing }
            | CbVwapRollingResetRiskParameter::CandidateFraction { fixing }
            | CbVwapRollingResetRiskParameter::ApprovalProbability { fixing }
                if fixing >= problem.fixings.len() =>
            {
                return Err(invalid("W15 fixing selector"));
            }
            CbVwapRollingResetRiskParameter::RealizedTurnover { fixing, session }
            | CbVwapRollingResetRiskParameter::RealizedVolume { fixing, session }
            | CbVwapRollingResetRiskParameter::FutureVolumeScale { fixing, session } => {
                let observation = problem
                    .fixings
                    .get(fixing)
                    .and_then(|f| f.sessions.get(session))
                    .ok_or_else(|| invalid("W15 session selector"))?;
                let future = matches!(
                    parameter,
                    CbVwapRollingResetRiskParameter::FutureVolumeScale { .. }
                );
                if future == observation.realized.is_some() {
                    return Err(invalid(
                        "W15 tangent does not match the session fixing status",
                    ));
                }
            }
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::MertonMean
                | JumpRiskParameter::MertonStdDev
                | JumpRiskParameter::KouUpProbability
                | JumpRiskParameter::KouUpDecay
                | JumpRiskParameter::KouDownDecay
                | JumpRiskParameter::DiscountPillar(_)
                | JumpRiskParameter::HazardPillar(_),
            )) => {
                return Err(CbPricingError::UnsupportedClause(
                    "W15 scalar slab has no shape/pillar tangent; use a dated joint law".into(),
                ));
            }
            _ => {}
        }
    }
    if problem.contract.spec.spec.conversion.settlement_lag_days != 0
        || problem
            .contract
            .spec
            .spec
            .conversion_settlement
            .settlement_lag_days
            != 0
        || problem
            .contract
            .spec
            .spec
            .issuer_calls
            .iter()
            .any(|c| c.notice_days != 0)
        || problem
            .contract
            .spec
            .spec
            .holder_puts
            .iter()
            .any(|p| p.notice_days != 0)
    {
        return Err(CbPricingError::UnsupportedClause(
            "W15 scalar obstacle does not resolve pending/notice claims".into(),
        ));
    }
    problem.market.validate_for_pricing()?;
    validate_band(prepared.band)?;
    validate_fixings(problem, prepared.band)?;
    if prepared.history.owners != W15History::owners(problem)?
        || prepared.history.clocks != W15History::clocks(problem.contract, &prepared.history.owners)
        || prepared.schedule.len() != problem.fixings.len()
        || prepared
            .schedule
            .iter()
            .zip(problem.fixings)
            .any(|((bound, dates), f)| {
                !bound.same_schedule(f)
                    || dates.iter().copied().ne(f.sessions.iter().map(|s| s.date))
            })
    {
        return Err(invalid(
            "W15 prepared trigger history or fixing schedule changed",
        ));
    }
    w15_validate_regime_matrix(&prepared.regime_rows)?;
    validate_jump_bins(&prepared.jump_bins)?;
    if prepared.spot_nodes.len() < 2
        || prepared
            .spot_nodes
            .iter()
            .any(|s| !s.is_finite() || *s <= 0.0)
        || prepared.spot_nodes.windows(2).any(|w| w[0] >= w[1])
        || prepared.spot_nodes[0] > problem.market.spot
        || prepared.spot_nodes[prepared.spot_nodes.len() - 1] < problem.market.spot
        || prepared.legal_history_states != prepared.history.next.len()
        || prepared.legal_history_states == 0
        || prepared.history_transitions.len() != prepared.legal_history_states
        || prepared
            .history_transitions
            .iter()
            .flatten()
            .any(|h| *h >= prepared.legal_history_states)
        || prepared.fixing_axes.len() != problem.fixings.len()
    {
        return Err(invalid("incompatible W15 prepared geometry"));
    }
    let maps = ContractMaps {
        problem,
        prepared,
        request: request.parameters,
    };
    let principal = problem.contract.outstanding_principal_after_events_at(0.0);
    let ratio_multiplier = problem.contract.state.conversion_ratio_multiplier();
    if !principal.is_finite()
        || principal <= 0.0
        || !ratio_multiplier.is_finite()
        || ratio_multiplier <= 0.0
    {
        return Err(invalid("invalid W15 conversion/principal terms"));
    }
    let (data, contributions) = fixing_data(problem, request.parameters)?;
    let strikes = strike_layers(&maps)?;
    let initial_strike = scalar_seed(
        problem
            .contract
            .current_conversion_price_on(problem.market.valuation_date),
        request.parameters,
        |p| p == CbVwapRollingResetRiskParameter::InitialConversionPrice,
    );
    let spot0 = scalar_seed(problem.market.spot, request.parameters, |p| {
        p == CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Spot)
    });
    let spots = prepared
        .spot_nodes
        .iter()
        .map(|s| W15JumpJet::from_value(*s))
        .collect::<Vec<_>>();
    let mut axes = prepared
        .fixing_axes
        .iter()
        .flat_map(|a| a.iter().cloned())
        .collect::<Vec<_>>();
    axes[..4].clone_from_slice(&prepared.accumulator_nodes);
    if axes
        .iter()
        .chain(&prepared.accumulator_nodes[2..])
        .any(|a| {
            a.is_empty() || a.iter().any(|x| !x.is_finite()) || a.windows(2).any(|w| w[0] >= w[1])
        })
    {
        return Err(invalid("invalid W15 accumulator grid"));
    }
    let mut strides = Vec::new();
    let mut na = 1usize;
    for axis in &axes {
        strides.push(na);
        na = na
            .checked_mul(axis.len())
            .ok_or_else(|| invalid("W15 accumulator size overflow"))?;
    }
    let cells = 5usize
        .checked_mul(prepared.legal_history_states)
        .and_then(|n| n.checked_mul(na))
        .and_then(|n| n.checked_mul(spots.len()))
        .and_then(|n| n.checked_mul(strikes.len()))
        .ok_or_else(|| invalid("W15 working-cell count overflow"))?;
    if cells > prepared.max_working_cells {
        return Err(CbPricingError::ResourceLimit(format!(
            "W15 working-cell budget exceeded: {cells} > {}",
            prepared.max_working_cells
        )));
    }
    let grid = TensorGrid {
        axes: &axes,
        strides: &strides,
        spots: &spots,
        strikes: &strikes,
        na,
        nh: prepared.legal_history_states,
        active_lanes: request.parameters.len(),
    };
    let mut diag = W15SolverDiagnostics {
        peak_active_cells: grid.cells(),
        ..W15SolverDiagnostics::default()
    };
    let market_seed = |value, parameter| {
        scalar_seed(value, request.parameters, |p| {
            p == CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                parameter,
            ))
        })
    };
    let sigma = market_seed(
        problem
            .market
            .equity_surface
            .map_or(0.0, |v| v.flat_volatility),
        JumpRiskParameter::FlatVolatility,
    );
    let rate = market_seed(
        market_zero_rate(problem.market, 0.0)?,
        JumpRiskParameter::ParallelRate,
    );
    let borrow = scalar_seed(
        market_borrow_rate(problem.market, 0.0)?,
        request.parameters,
        |p| {
            matches!(
                p,
                CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                    JumpRiskParameter::ParallelBorrow
                ))
            )
        },
    );
    let hazard = market_seed(
        problem.market.hazard_rate(0.0),
        JumpRiskParameter::ParallelHazard,
    );
    let oas = scalar_seed(problem.spreads.liquidity_oas, request.parameters, |p| {
        p == CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::LiquidityOas)
    });
    let intensity = match problem.jumps {
        Some(CcbJumpModel::Merton { lambda, .. } | CcbJumpModel::Kou { lambda, .. }) => {
            jump_bins(problem.jumps, 1)?;
            lambda
        }
        None => 0.0,
    };
    let jump_intensity = market_seed(intensity, JumpRiskParameter::JumpIntensity);
    let base_recovery = problem
        .market
        .credit_recovery
        .unwrap_or(problem.contract.spec.spec.default_terms.recovery_rate);
    if !base_recovery.is_finite() || !(0.0..=1.0).contains(&base_recovery) {
        return Err(invalid("invalid W15 pricing coefficients"));
    }
    let base_recovery_jet = scalar_seed(base_recovery, request.parameters, |p| {
        matches!(
            p,
            CbVwapRollingResetRiskParameter::Rolling(CbRollingDeliveryRiskParameter::Market(
                JumpRiskParameter::Recovery
            ))
        )
    });
    let (effective_recovery, recovery_kink) = crate::resolve::effective_recovery_rate_jet(
        base_recovery_jet,
        problem.contract.spec.spec.credit_support.secured
            || problem
                .contract
                .spec
                .spec
                .credit_support
                .guarantor
                .is_some(),
        problem.contract.spec.spec.credit_support.recovery_rate,
    );
    if recovery_kink {
        for lane in 0..grid.active_lanes {
            if base_recovery_jet.d[lane] != 0.0 {
                diag.clamp_kinks[lane] = true;
            }
        }
    }
    let recovery = effective_recovery * principal;
    if [sigma, rate, borrow, hazard, oas, jump_intensity, recovery]
        .iter()
        .any(|x| !jet_finite(*x))
        || sigma.val < 0.0
        || hazard.val < 0.0
        || recovery.val < 0.0
        || recovery.val > principal
    {
        return Err(invalid("invalid W15 pricing coefficients"));
    }
    let as_of = problem.market.valuation_date;
    let contract = problem.contract;
    let spec = &contract.spec.spec;
    let maturity = contract.calendar.adjust(
        spec.maturity_date,
        ql_time::BusinessDayConvention::Following,
    )?;
    let default_date = pending_default_date(contract)?;
    if default_date.is_some() && !spec.default_terms.policy.deterministic_supported() {
        return Err(CbPricingError::UnsupportedClause(
            "W15 requires a supported scheduled default cash settlement".into(),
        ));
    }
    let end = contract
        .event_book
        .events
        .iter()
        .filter(|e| matches!(e.kind, EventKind::MandatoryConversion))
        .map(|e| e.date)
        .chain(default_date)
        .fold(maturity, Date::min);
    if end < as_of {
        return Err(invalid("W15 contract already terminated"));
    }
    let mut coupons_by_date = BTreeMap::<Date, f64>::new();
    for coupon in &contract.coupons {
        if (as_of..=end).contains(&coupon.payment_date) {
            let amount = coupon
                .amount
                .filter(|v| v.is_finite())
                .ok_or_else(|| invalid("missing or nonfinite W15 coupon amount"))?;
            *coupons_by_date.entry(coupon.payment_date).or_default() += amount;
        }
    }
    let mut actions_by_date: BTreeMap<Date, Vec<&CorporateAction>> = BTreeMap::new();
    for action in &spec.corporate_actions {
        let date = if matches!(action, CorporateAction::PartialRedemption { .. }) {
            contract
                .calendar
                .adjust(action.date(), ql_time::BusinessDayConvention::Following)?
        } else {
            action.date()
        };
        if date > as_of && date <= end {
            actions_by_date.entry(date).or_default().push(action);
        }
    }
    for actions in actions_by_date.values_mut() {
        actions.sort_by_key(|a| (a.canonical_rank(), a.source_id()));
    }
    // The grid carries a claim per unit of outstanding principal. A partial
    // redemption scales later cash only, never the coupon paid at this close.
    let remaining_after = |date: Date| {
        contract.outstanding_principal_after_events_at((date - as_of) as f64 / 365.0) / principal
    };
    let normalized = |amount: f64, remaining: f64| {
        if remaining > 0.0 {
            amount / remaining
        } else {
            0.0
        }
    };
    let remaining = remaining_after(maturity);
    let terminal_cash = if end == maturity {
        crate::resolve::maturity_redemption_cash(spec, &contract.coupons, principal, |_| {
            normalized(1.0, remaining)
        })
    } else {
        0.0
    };
    let mut values = vec![ValuePair::cash(W15JumpJet::from_value(terminal_cash)); cells];
    constrain_slice(&mut values, &mut diag)?;
    // Settlement may roll to a later exchange date. No additional equity
    // observation or voluntary exercise belongs to the payment lag.
    let mut dates = BTreeSet::from([as_of, spec.maturity_date, end]);
    dates.extend(problem.fixings.iter().map(|f| f.effective_date));
    dates.extend(coupons_by_date.keys().copied());
    dates.extend(actions_by_date.keys().copied());
    let sessions = contract
        .future_exchange_dates
        .iter()
        .copied()
        .chain(
            problem
                .fixings
                .iter()
                .flat_map(|f| f.sessions.iter().map(|s| s.date)),
        )
        .chain(problem.future_sessions.iter().map(|s| s.date))
        .filter(|d| *d > as_of && *d <= end && *d <= spec.maturity_date)
        .collect::<BTreeSet<_>>();
    dates.extend(&sessions);
    let dates = dates
        .into_iter()
        .filter(|d| *d >= as_of && *d <= end)
        .collect::<Vec<_>>();
    let default_cash = |right: Date, before: f64| {
        let due = contract
            .live_events_on(right)
            .iter()
            .find(|e| matches!(e.kind, EventKind::Default))
            .map_or_else(
                || {
                    contract.outstanding_principal_after_events_at((right - as_of) as f64 / 365.0)
                        * spec.default_terms.recovery_rate
                },
                |e| e.cash_amount,
            );
        let paid = crate::resolve::default_settlement(contract, right, due);
        ValuePair::cash(W15JumpJet::from_value(normalized(paid, before)))
    };
    for window in dates.windows(2).rev() {
        let left = window[0];
        let right = window[1];
        let actions = actions_by_date.get(&right).map_or(&[][..], Vec::as_slice);
        // Every amortization date is a grid boundary. The left balance
        // therefore also backs the coupon paid before the next redemption.
        let before = remaining_after(left);
        if default_date == Some(right) {
            values.fill(default_cash(right, before));
        } else {
            apply_exercise_obstacles(&mut values, grid, &maps, right, &mut diag)?;
            for (fi, _) in problem
                .fixings
                .iter()
                .enumerate()
                .filter(|(_, f)| f.effective_date == right)
            {
                apply_fixing(&mut values, grid, &maps, fi, &data[fi], &mut diag)?;
            }
            if let Some(clocks) = prepared.history.clocks.get(&right) {
                pull_history(
                    &mut values,
                    grid,
                    &prepared.history,
                    clocks,
                    &thresholds,
                    status_override(problem, right),
                    &mut diag,
                )?;
            }
            // Redemption cash is paid at the close. Equity/strike ex-maps precede
            // that session's transport, so the band uses the ex-reference close.
            for action in actions
                .iter()
                .rev()
                .filter(|a| matches!(a, CorporateAction::PartialRedemption { .. }))
            {
                apply_corporate_action_lattice(
                    &mut values,
                    action,
                    grid,
                    &maps,
                    principal,
                    &mut diag,
                )?;
            }
            let coupon = coupons_by_date.get(&right).copied().unwrap_or(0.0);
            if coupon != 0.0 {
                let due = ValuePair::cash(W15JumpJet::from_value(normalized(coupon, before)));
                for v in &mut values {
                    *v = *v + due;
                }
            }
        }
        constrain_slice(&mut values, &mut diag)?;
        let session_close = sessions.contains(&right);
        let stock_dt = if session_close {
            let previous_close = sessions
                .range(..right)
                .next_back()
                .copied()
                .unwrap_or(as_of);
            (right - previous_close) as f64 / 365.0
        } else {
            0.0
        };
        let t0 = (left - as_of) as f64 / 365.0;
        let t1 = (right - as_of) as f64 / 365.0;
        let slab_rate = problem
            .market
            .forward_view(crate::market::CurveExtrapolation::FlatForward)
            .instantaneous_forward(t0, t1)?;
        let slab_borrow = problem.market.average_borrow_rate(t0, t1);
        let slab_hazard = problem.market.average_hazard_rate(t0, t1);
        if !slab_borrow.is_finite() || !slab_hazard.is_finite() {
            return Err(invalid("invalid dated W15 borrow/hazard interval"));
        }
        let stock_left = (t1 - stock_dt).max(0.0);
        let stock_rate = problem
            .market
            .forward_view(crate::market::CurveExtrapolation::FlatForward)
            .instantaneous_forward(stock_left, t1)?;
        let stock_borrow = problem.market.average_borrow_rate(stock_left, t1);
        if !stock_borrow.is_finite() {
            return Err(invalid("invalid previous-close borrow interval"));
        }
        backward_slab(
            &mut values,
            &W15LimitVwapBackwardSlab {
                grid: W15LimitVwapSlabGrid {
                    accumulator_nodes: &axes,
                    spot_nodes: &spots,
                    strike_nodes: &strikes,
                    history_states: grid.nh,
                },
                date: right,
                session_close,
                status: status_override(problem, right),
                regime_rows: &prepared.regime_rows,
                regime_params: &prepared.regime_params,
                contributions: &contributions,
                jump_bins: &prepared.jump_bins,
                band: prepared.band,
                dt: (right - left) as f64 / 365.0,
                stock_dt,
                sigma,
                rate: W15JumpJet {
                    val: slab_rate,
                    ..rate
                },
                borrow: W15JumpJet {
                    val: slab_borrow,
                    ..borrow
                },
                hazard: W15JumpJet {
                    val: slab_hazard,
                    ..hazard
                },
                oas,
                jump_intensity,
                recovery,
            },
            &mut diag,
            Some((
                W15JumpJet {
                    val: stock_rate,
                    ..rate
                },
                W15JumpJet {
                    val: stock_borrow,
                    ..borrow
                },
            )),
            grid.active_lanes,
        )?;
        for action in actions
            .iter()
            .rev()
            .filter(|a| !matches!(a, CorporateAction::PartialRedemption { .. }))
        {
            apply_corporate_action_lattice(&mut values, action, grid, &maps, principal, &mut diag)?;
        }
    }
    let mut value0 = if default_date == Some(as_of) {
        default_cash(as_of, remaining_after(as_of))
    } else {
        let opening = opening_exercise(
            &values,
            grid,
            &maps,
            &data,
            spot0,
            initial_strike,
            &mut diag,
        )?;
        let coupon = coupons_by_date.get(&as_of).copied().unwrap_or(0.);
        opening + ValuePair::cash(W15JumpJet::from_value(coupon))
    };
    constrain_pair(&mut value0, &mut diag)?;
    let share_fraction = (principal * ratio_multiplier / initial_strike.val).fract();
    let delivery_knot = share_fraction.min(1.0 - share_fraction) <= 64.0 * f64::EPSILON;
    let sensitivities = request
        .parameters
        .iter()
        .copied()
        .enumerate()
        .map(|(lane, parameter)| {
            let status = if diag.clamp_kinks[lane] {
                DeliveryDerivativeStatus::NumericalDomainBoundary
            } else if diag.obstacle_ties[lane] {
                DeliveryDerivativeStatus::ExerciseTie
            } else if diag.reset_ties[lane]
                || diag.interpolation_knot[lane]
                || (delivery_knot
                    && initial_strike.d[lane] != 0.0
                    && value0.dirty.val > value0.cash.val)
            {
                DeliveryDerivativeStatus::InterpolationKnot
            } else {
                DeliveryDerivativeStatus::SmoothBranch
            };
            CbVwapRollingResetSensitivity {
                parameter,
                status,
                dirty_value: (status == DeliveryDerivativeStatus::SmoothBranch)
                    .then_some(value0.dirty.d[lane]),
                cash_component: (status == DeliveryDerivativeStatus::SmoothBranch)
                    .then_some(value0.cash.d[lane]),
            }
        })
        .collect();
    let report = CbVwapRollingResetReport {
        dirty_value: value0.dirty.val,
        cash_component: value0.cash.val,
        sensitivities,
        history_states: grid.nh,
        peak_active_cells: diag.peak_active_cells,
        transport_work: diag.transport_work,
        pending_cohorts: 0,
        max_mass_residual: diag.max_mass_residual,
        max_stock_moment_residual: diag.max_stock_moment_residual,
        max_accumulator_moment_residual: diag.max_accumulator_moment_residual,
        poisson_series_error_bound: diag.poisson_series_error_bound,
    };
    let diagnostics = W15LimitVwapReport {
        state: W15LimitVwapState {
            spot: spot0,
            reference_close: spot0,
            u20: data[0].historical[0] + data[0].historical[1],
            q20: data[0].historical_volume[0],
            u1: data[0].historical[1],
            q1: data[0].historical_volume[1],
            history: 0,
            regime: W15SessionRegime::Open,
        },
        regime_mass_residual: diag.max_mass_residual,
        jump_mass_residual: (prepared.jump_bins.iter().map(|(_, p)| p).sum::<f64>() - 1.0).abs(),
        stock_moment_residual: diag.max_stock_moment_residual,
        accumulator_moment_residual: diag.max_accumulator_moment_residual,
        boundary_flux_residual: diag.boundary_flux_residual,
        cash_ordering_residual: diag.cash_ordering_residual,
        discontinuity_lanes: std::array::from_fn(|lane| {
            diag.clamp_kinks[lane] || diag.interpolation_knot[lane]
        }),
        tie_lanes: std::array::from_fn(|lane| diag.obstacle_ties[lane] || diag.reset_ties[lane]),
    };
    Ok((report, diagnostics))
}

pub type LimitVwapBoardBand = W15BoardBand;
pub type LimitVwapSessionRegime = W15SessionRegime;
pub type LimitVwapBand = W15LimitBand;
pub type LimitVwapRounding = W15LimitRounding;
pub type LimitVwapRegimeParams = W15RegimeParams;
pub type LimitVwapState = W15LimitVwapState;
pub type LimitVwapConfig = W15LimitVwapConfig;
pub type PreparedLimitVwapPide = PreparedW15LimitVwap;
pub type LimitVwapReport = W15LimitVwapReport;
pub type LimitVwapSlabDiagnostics = W15LimitVwapSlabDiagnostics;
pub type LimitVwapValue = W15LimitVwapValue;

pub use self::price_w15_limit_vwap_with_diagnostics as price_limit_vwap_with_diagnostics;
pub use self::price_w15_limit_vwap_with_tangents as price_limit_vwap_with_tangents;
pub use self::w15_limit_vwap_prepare as prepare_limit_vwap_pide;
