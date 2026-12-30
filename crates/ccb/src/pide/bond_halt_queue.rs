//! Dated CB execution, FIFO inventory, and positive coupled finite-state PIDE.
//! Fundamental prices are never secondary-market execution bands.
//! The public engine admits frozen finite-grid, single-credit-cohort execution
//! problems. Active rolling resets, notice/history and corporate-action charts
//! are rejected; they are not silently priced as an unconstrained CB.
//! Moment diagnostics measure the discrete forward/backward identities; they
//! do not certify continuous diffusion second moments after jump interpolation.
//! Generic policy-tie jets are selected-branch jets, not certified Hessians.

use crate::errors::CbPricingError;
use crate::events::EventKind;
use crate::pide::{CbVwapRollingResetProblem, W15SessionRegime};
use ql_ad::{Dual, Real};
use ql_time::Date;
use std::collections::BTreeSet;

#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum W16K2Error {
    #[error("invalid W16 input: {0}")]
    InvalidInput(String),
    #[error("unsupported W16 economics: {0}")]
    Unsupported(String),
    #[error("W16 numerical support is insufficient: {0}")]
    Support(String),
    #[error("nonfinite W16 arithmetic")]
    NonFinite,
    #[error("W16 probability or moment construction failed: {0}")]
    Kernel(String),
    #[error("W16 work or memory limit exceeded")]
    ResourceLimit,
    #[error("contract/market pricing error: {0}")]
    Pricing(#[from] CbPricingError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct W16ExchangeInstant {
    pub date: Date,
    pub second: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W16Venue {
    Sse,
    Szse,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W16CbRuleVersion {
    Rules20220801,
    Rules20250328,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W16PriceTick {
    pub numerator: u64,
    pub denominator: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W16DatedVenueProfile {
    pub venue: W16Venue,
    pub from: Date,
    pub through: Date,
    pub cb_version: W16CbRuleVersion,
    pub stock_band_bps: u32,
    pub stock_tick: W16PriceTick,
    pub stock_sell_lot: u64,
    pub cb_sell_lot: u64,
    pub stock_odd_lot_final_sale: bool,
    pub cb_odd_lot_final_sale: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W16TradingPhase {
    Closed,
    OpeningAuction,
    ContinuousMorning,
    Lunch,
    ContinuousAfternoon,
    ReopeningAuction,
    ClosingAuction,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W16CbTradingState {
    Open,
    AtUpperCap,
    AtLowerCap,
    Halt20 { resume: W16ExchangeInstant },
    Halt30 { resume: W16ExchangeInstant },
    AdministrativeSuspension,
    NoTrade,
}

impl W16CbTradingState {
    fn resume(self) -> Option<W16ExchangeInstant> {
        match self {
            Self::Halt20 { resume } | Self::Halt30 { resume } => Some(resume),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct W16FirstCrossings {
    pub up20: bool,
    pub down20: bool,
    pub up30: bool,
    pub down30: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W16HaltScope {
    Stock,
    Bond,
    StockAndBond,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W16HaltOverride {
    pub scope: W16HaltScope,
    pub start: W16ExchangeInstant,
    pub resume: W16ExchangeInstant,
    pub administrative: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct W16ConversionWindow {
    pub open: W16ExchangeInstant,
    pub cutoff: W16ExchangeInstant,
    pub delivery: W16ExchangeInstant,
    pub first_sale: W16ExchangeInstant,
    pub fractional_cash_date: W16ExchangeInstant,
    pub interest_cash_date: W16ExchangeInstant,
}

#[derive(Clone, Debug, PartialEq)]
pub struct W16PendingLot<T> {
    pub elected_at: W16ExchangeInstant,
    pub delivered_at: W16ExchangeInstant,
    pub first_sale: W16ExchangeInstant,
    pub whole_shares: u64,
    pub fractional_cash: T,
    pub interest_cash: T,
    pub fractional_cash_date: W16ExchangeInstant,
    pub interest_cash_date: W16ExchangeInstant,
}

#[derive(Clone, Debug, PartialEq)]
pub struct W16Inventory<T> {
    pub live_bond_units: u64,
    pub sellable_shares: u64,
    pub pending: Vec<W16PendingLot<T>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W16Queue {
    pub own_shares: u64,
    pub shares_ahead: u64,
    pub submitted_price_ticks: i64,
    pub submitted_at: W16ExchangeInstant,
    pub day_order: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct W16MatchedTrade {
    pub at: W16ExchangeInstant,
    pub price_ticks: i64,
    pub quantity: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct W16K2State<T> {
    pub at: W16ExchangeInstant,
    pub stock_fundamental: T,
    pub bond_fundamental: T,
    pub conversion_price: T,
    pub initial_conversion_price: T,
    pub accumulators: [T; 4],
    pub stock_reference_ticks: i64,
    pub bond_reference_ticks: i64,
    pub stock_last_ticks: i64,
    pub bond_last_ticks: i64,
    pub cb_best_bid_ticks: Option<i64>,
    pub cb_best_ask_ticks: Option<i64>,
    pub stock_regime: W15SessionRegime,
    pub bond_state: W16CbTradingState,
    pub stock_phase: W16TradingPhase,
    pub bond_phase: W16TradingPhase,
    pub crossings: W16FirstCrossings,
    pub legal_state: usize,
    pub liquidity_state: usize,
    pub inventory: W16Inventory<T>,
    pub queue: Option<W16Queue>,
    pub cb_trailing_matches: Vec<W16MatchedTrade>,
}

#[derive(Clone, Copy, Debug)]
pub enum W16ResidualMark {
    Fundamental,
    ExecutableBid,
}

#[derive(Clone, Copy, Debug)]
pub enum W16LiquidationMandate {
    HoldContractual,
    Liquidate {
        last_decision: W16ExchangeInstant,
        residual: W16ResidualMark,
    },
}

#[derive(Clone, Debug)]
pub struct W16K2Coordinate {
    pub name: String,
    pub value: f64,
    pub bounds: (f64, f64),
}

#[derive(Clone, Copy, Debug)]
pub struct W16K2Value<T> {
    pub dirty: T,
    pub cash: T,
}

#[derive(Clone, Debug)]
pub struct W16K2Coefficients<T> {
    pub stock_log_drift: T,
    pub bond_log_drift: T,
    pub stock_volatility: T,
    pub bond_volatility: T,
    pub correlation: T,
    pub jump_intensity: T,
    pub rate: T,
    pub live_hazard: T,
    pub pending_hazard: T,
    pub delivered_equity_hazard: T,
    pub live_recovery: W16K2Value<T>,
    pub pending_recovery: W16K2Value<T>,
    pub liquidity_spread: T,
    pub pending_borrow: T,
    pub stock_volume_rate: T,
}

#[derive(Clone, Debug)]
pub struct W16K2JumpAtom<T> {
    pub probability: T,
    pub stock_multiplier: T,
    pub bond_multiplier: T,
    pub stock_regime: W15SessionRegime,
    pub next_liquidity_state: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W16ExecutionAction {
    ObserveMarket,
    SellBond,
    SellStock,
}

#[derive(Clone, Debug)]
pub struct W16ExecutionAtom<T> {
    pub probability: T,
    pub stock_price_ticks: Option<i64>,
    pub bond_price_ticks: Option<i64>,
    pub stock_contra_shares: u64,
    pub ahead_cancellations: u64,
    pub filled_bond_units: u64,
    pub stock_matched_volume: u64,
    pub bond_matched_units: u64,
    pub next_liquidity_state: usize,
    pub fee_cash: T,
}

#[derive(Clone, Debug)]
pub struct W16K2FixingInputs<T> {
    pub audited_bps: T,
    pub contractual_floor: T,
    pub candidate_fraction: Option<T>,
    pub approval_probability: T,
    pub realized_turnover_volume: [Option<(T, T)>; 20],
    pub future_volume_scales: [T; 20],
}

pub trait W16K2Law {
    /// Financial coefficient discontinuities, separate from exchange matching times.
    fn coefficient_knots(&self) -> Vec<W16ExchangeInstant> {
        Vec::new()
    }
    /// Queue placement at an eligible first-sale instant. No priority is inherited overnight.
    fn stock_queue<T: Real>(
        &self,
        state: &W16K2State<T>,
        _x: &[T],
    ) -> Result<Option<W16Queue>, W16K2Error> {
        Ok(state.queue)
    }
    fn inputs<T: Real>(
        &self,
        base: &CbVwapRollingResetProblem<'_>,
        initial: &W16K2State<f64>,
        x: &[T],
    ) -> Result<(W16K2State<T>, Vec<W16K2FixingInputs<T>>), W16K2Error>;
    fn validate(&self, domain: &[W16K2Coordinate]) -> Result<(), W16K2Error>;
    fn coefficients<T: Real>(
        &self,
        state: &W16K2State<T>,
        x: &[T],
    ) -> Result<W16K2Coefficients<T>, W16K2Error>;
    fn jumps<T: Real>(
        &self,
        state: &W16K2State<T>,
        x: &[T],
    ) -> Result<Vec<W16K2JumpAtom<T>>, W16K2Error>;
    fn executions<T: Real>(
        &self,
        state: &W16K2State<T>,
        x: &[T],
        action: W16ExecutionAction,
    ) -> Result<Vec<W16ExecutionAtom<T>>, W16K2Error>;
}

pub struct W16K2Problem<'a, L> {
    pub base: &'a CbVwapRollingResetProblem<'a>,
    pub profiles: &'a [W16DatedVenueProfile],
    pub halt_overrides: &'a [W16HaltOverride],
    pub conversion_windows: &'a [W16ConversionWindow],
    pub issue_price_per100: f64,
    pub issue_completion_date: Date,
    pub initial: &'a W16K2State<f64>,
    pub coordinates: &'a [W16K2Coordinate],
    pub law: &'a L,
    pub mandate: W16LiquidationMandate,
}

#[derive(Clone, Debug)]
pub struct W16K2Numerics {
    pub stock_fundamental_nodes: Vec<f64>,
    pub bond_fundamental_nodes: Vec<f64>,
    pub strike_nodes: Vec<f64>,
    pub accumulator_nodes: [Vec<f64>; 4],
    pub first_hit_step_seconds: u32,
    pub uniformization_envelope: f64,
    pub poisson_tail_tolerance: f64,
    pub moment_tolerance: f64,
    pub max_uniformization_terms: usize,
    pub max_live_states: usize,
    pub max_nonzeros: usize,
    pub max_live_bytes: usize,
    pub max_transport_work: u64,
}

pub struct PreparedW16K2 {
    clock: Vec<W16ExchangeInstant>,
    states: Vec<W16K2State<f64>>,
    row_offsets: Vec<usize>,
    destinations: Vec<usize>,
    domain: Vec<W16K2Coordinate>,
    numerics: W16K2Numerics,
    layers: Vec<Vec<usize>>,
    binding: Binding,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct W16K2Work {
    pub started_rollbacks: u64,
    pub started_slabs: u64,
    pub sparse_products: u64,
    pub peak_live_bytes: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum W16K2DerivativeReason {
    Smooth,
    ExerciseTie,
    ResetTie,
    TickDiscontinuity,
    IntegerEntitlement,
    QueueExhaustion,
    HaltThreshold,
    PhaseBoundary,
    InterpolationKnot,
    NumericalSupport,
    UnsupportedDirection,
}

#[derive(Clone, Debug)]
pub struct W16K2Diagnostics {
    pub max_mass_error: f64,
    pub minimum_weight: f64,
    pub live_default_terminated_mass: [f64; 3],
    pub realized_moment_errors: [f64; 10],
    pub tangent_mass_errors: Vec<f64>,
    pub tangent_moment_errors: Vec<[f64; 10]>,
    pub adjoint_error: f64,
    pub tangent_adjoint_errors: Vec<f64>,
    pub execution_band_effect: f64,
    pub numerical_leakage: f64,
    pub poisson_tail_bound: f64,
    pub tail_moment_error: f64,
    pub pre_correction_cash_ordering_error: f64,
    pub cash_reward_error: f64,
    pub tangent_cash_reward_errors: Vec<f64>,
    pub first_hit_step_seconds: u32,
    pub first_sale: Option<W16ExchangeInstant>,
}

#[derive(Clone, Debug)]
pub struct W16K2Policy {
    selectors_by_slab: Vec<Vec<usize>>,
}

#[derive(Clone, Debug)]
pub struct W16K2Evaluation<T> {
    pub policy: W16K2Policy,
    pub value: W16K2Value<T>,
    pub encountered_boundaries: Vec<W16K2DerivativeReason>,
}

pub struct W16K2TangentRequest<'a> {
    pub columns: &'a [usize],
}

#[derive(Clone, Debug)]
pub struct W16K2Sensitivity {
    pub column: usize,
    pub derivative: Option<W16K2Value<f64>>,
    pub left: Option<W16K2Value<f64>>,
    pub right: Option<W16K2Value<f64>>,
    pub reasons: Vec<W16K2DerivativeReason>,
}

#[derive(Clone, Debug)]
pub struct W16K2Report {
    pub policy: W16K2Policy,
    pub value: W16K2Value<f64>,
    pub sensitivities: Vec<W16K2Sensitivity>,
    pub diagnostics: W16K2Diagnostics,
}

#[derive(Clone, Debug)]
pub struct W16K2Distribution<T> {
    pub state_indices: Vec<usize>,
    pub masses: Vec<T>,
}

pub type PrepareW16K2<L> =
    for<'a> fn(&W16K2Problem<'a, L>, &W16K2Numerics) -> Result<PreparedW16K2, W16K2Error>;
pub type EvaluateW16K2<L, T> = for<'a> fn(
    &W16K2Problem<'a, L>,
    &PreparedW16K2,
    &[T],
    &mut W16K2Work,
) -> Result<W16K2Evaluation<T>, W16K2Error>;
pub type PriceW16K2WithTangents<L> = for<'a> fn(
    &W16K2Problem<'a, L>,
    &PreparedW16K2,
    &W16K2TangentRequest<'_>,
    &mut W16K2Work,
) -> Result<W16K2Report, W16K2Error>;
pub type ForwardW16K2<L, T> = for<'a> fn(
    &W16K2Problem<'a, L>,
    &PreparedW16K2,
    &[T],
    &W16K2Distribution<T>,
    Option<&W16K2Policy>,
    usize,
    &mut W16K2Work,
) -> Result<W16K2Distribution<T>, W16K2Error>;

const OPEN: u32 = 9 * 3600 + 30 * 60;
const LUNCH: u32 = 11 * 3600 + 30 * 60;
const AFTERNOON: u32 = 13 * 3600;
const REOPEN: u32 = 14 * 3600 + 57 * 60;
const CLOSE: u32 = 15 * 3600;
const YEAR: f64 = 365.0 * 86400.0;

fn invalid(message: &str) -> W16K2Error {
    W16K2Error::InvalidInput(message.into())
}
fn support(message: &str) -> W16K2Error {
    W16K2Error::Support(message.into())
}
fn unsupported(message: &str) -> W16K2Error {
    W16K2Error::Unsupported(message.into())
}
fn instant_valid(t: W16ExchangeInstant) -> bool {
    t.second < 86400
}
fn elapsed(a: W16ExchangeInstant, b: W16ExchangeInstant) -> f64 {
    ((b.date - a.date) as f64 * 86400.0 + b.second as f64 - a.second as f64) / YEAR
}

/// Stock and CB phases are separate, including SSE's final continuous minutes.
pub fn w16_trading_phase(venue: W16Venue, second: u32, stock: bool) -> W16TradingPhase {
    match second {
        33300..33900 => W16TradingPhase::OpeningAuction,
        OPEN..LUNCH => W16TradingPhase::ContinuousMorning,
        LUNCH..AFTERNOON => W16TradingPhase::Lunch,
        AFTERNOON..REOPEN => W16TradingPhase::ContinuousAfternoon,
        REOPEN..CLOSE if stock || venue == W16Venue::Szse => W16TradingPhase::ClosingAuction,
        REOPEN..CLOSE => W16TradingPhase::ContinuousAfternoon,
        _ => W16TradingPhase::Closed,
    }
}

/// The caller supplies an explicit historically effective stock-board profile.
pub fn w16_profile(
    profiles: &[W16DatedVenueProfile],
    at: Date,
) -> Result<&W16DatedVenueProfile, W16K2Error> {
    let mut found = None;
    for p in profiles {
        let effective = match p.cb_version {
            W16CbRuleVersion::Rules20220801 => Date::from_ymd(2022, 8, 1).expect("literal date"),
            W16CbRuleVersion::Rules20250328 => Date::from_ymd(2025, 3, 28).expect("literal date"),
        };
        if p.from < effective
            || p.through < p.from
            || ![500, 1000, 2000].contains(&p.stock_band_bps)
            || p.stock_tick.numerator == 0
            || p.stock_tick.denominator == 0
            || p.stock_sell_lot == 0
            || p.cb_sell_lot == 0
        {
            return Err(invalid("invalid dated venue profile"));
        }
        if p.from <= at && at <= p.through {
            if found.is_some() {
                return Err(invalid("overlapping venue profiles"));
            }
            found = Some(p);
        }
    }
    found.ok_or_else(|| unsupported("trading date has no explicit venue profile"))
}

fn ratio_tick(value: i64, numerator: i64, denominator: i64) -> Result<i64, W16K2Error> {
    if value <= 0 || numerator <= 0 || denominator <= 0 {
        return Err(invalid("nonpositive price/tick ratio"));
    }
    let product = i128::from(value) * i128::from(numerator);
    let rounded = (product + i128::from(denominator / 2)) / i128::from(denominator);
    i64::try_from(rounded.max(1)).map_err(|_| invalid("tick overflow"))
}

/// Nearest exchange tick, with the one-tick minimum; CB ticks are always .001.
pub fn w16_daily_band(
    reference_ticks: i64,
    listing_day: bool,
    stock_band_bps: Option<u32>,
) -> Result<[i64; 2], W16K2Error> {
    let (lo, hi, den) = if let Some(bps) = stock_band_bps {
        if ![500, 1000, 2000].contains(&bps) {
            return Err(invalid("unsupported stock band"));
        }
        (10000 - i64::from(bps), 10000 + i64::from(bps), 10000)
    } else if listing_day {
        (567, 1573, 1000)
    } else {
        (8, 12, 10)
    };
    let lower = ratio_tick(reference_ticks, lo, den)?;
    let upper = ratio_tick(reference_ticks, hi, den)?;
    // Both venues move the rounded limit at least one tick from the
    // reference, subject to the separate one-tick absolute price floor.
    Ok([
        lower.min((reference_ticks - 1).max(1)),
        upper.max(reference_ticks.saturating_add(1)),
    ])
}

/// Integer inequalities distinguish daily bands from the listing-day order cage.
pub fn w16_cb_order_valid<T: Real>(
    state: &W16K2State<T>,
    profile: &W16DatedVenueProfile,
    issue_ticks: i64,
    listing_day: bool,
    price_ticks: i64,
) -> Result<bool, W16K2Error> {
    let reference = if listing_day {
        issue_ticks
    } else {
        state.bond_reference_ticks
    };
    let [lo, hi] = w16_daily_band(reference, listing_day, None)?;
    if price_ticks < lo || price_ticks > hi {
        return Ok(false);
    }
    if !listing_day {
        return Ok(true);
    }
    let p = i128::from(price_ticks);
    if state.bond_phase == W16TradingPhase::OpeningAuction {
        return Ok(p * 10 >= i128::from(issue_ticks) * 7 && p * 10 <= i128::from(issue_ticks) * 13);
    }
    let last = state.bond_last_ticks;
    if last <= 0 {
        return Err(invalid("missing positive last CB print"));
    }
    if profile.venue == W16Venue::Szse {
        // SZSE Art. 17 also limits the unrounded full-day order price.
        let issue = i128::from(issue_ticks);
        return Ok(p * 1000 >= issue * 567
            && p * 1000 <= issue * 1573
            && p * 10 >= i128::from(last) * 9
            && p * 10 <= i128::from(last) * 11);
    }
    // SSE Art. 17 combines the opposite side and the latest print.
    let bid = state
        .cb_best_bid_ticks
        .unwrap_or_else(|| state.cb_best_ask_ticks.unwrap_or(last).min(last));
    let ask = state
        .cb_best_ask_ticks
        .unwrap_or_else(|| state.cb_best_bid_ticks.unwrap_or(last).max(last));
    if bid <= 0 || ask < bid {
        return Err(invalid("invalid fixed/fallback CB book"));
    }
    let b = i128::from(bid);
    let a = i128::from(ask);
    Ok(p * 10 >= b * 9 && p * 20 >= (a + b) * 7 && p * 10 <= a * 11 && p * 20 <= (a + b) * 13)
}

fn halt20_resume(at: W16ExchangeInstant) -> W16ExchangeInstant {
    let mut second = (at.second + 1800).min(REOPEN);
    if (LUNCH..AFTERNOON).contains(&second) {
        second = AFTERNOON;
    }
    W16ExchangeInstant { second, ..at }
}

/// Only an eligible matched print triggers first-day halts, never a latent price.
pub fn w16_matched_cb_halt(
    at: W16ExchangeInstant,
    issue_ticks: i64,
    matched_ticks: i64,
    listing_day: bool,
    crossings: &mut W16FirstCrossings,
    current: W16CbTradingState,
) -> Result<W16CbTradingState, W16K2Error> {
    if !instant_valid(at) || issue_ticks <= 0 || matched_ticks <= 0 {
        return Err(invalid("invalid halt print"));
    }
    if !listing_day || at.second >= REOPEN {
        return Ok(current);
    }
    let p = i128::from(matched_ticks) * 10;
    let i = i128::from(issue_ticks);
    let up20 = p >= i * 12;
    let down20 = p <= i * 8;
    let up30 = p >= i * 13;
    let down30 = p <= i * 7;
    let long = up30 && !crossings.up30 || down30 && !crossings.down30;
    let short = up20 && !crossings.up20 || down20 && !crossings.down20;
    crossings.up20 |= up20;
    crossings.down20 |= down20;
    crossings.up30 |= up30;
    crossings.down30 |= down30;
    if long {
        return Ok(W16CbTradingState::Halt30 {
            resume: W16ExchangeInstant {
                date: at.date,
                second: REOPEN,
            },
        });
    }
    if short {
        return Ok(W16CbTradingState::Halt20 {
            resume: halt20_resume(at),
        });
    }
    Ok(current)
}

/// Exact FIFO *partial* matching. Capacity already excludes higher-price orders.
pub fn w16_fifo_fill(
    queue: W16Queue,
    capacity: u64,
    cancellations: u64,
    no_cancel: bool,
) -> Result<(u64, W16Queue, f64), W16K2Error> {
    if no_cancel && cancellations != 0 {
        return Err(invalid("cancellation during closing call auction"));
    }
    if cancellations > queue.shares_ahead {
        return Err(invalid("cancellations exceed queued shares"));
    }
    let ahead = queue.shares_ahead - cancellations;
    let filled = queue.own_shares.min(capacity.saturating_sub(ahead));
    let next = W16Queue {
        own_shares: queue.own_shares - filled,
        shares_ahead: ahead.saturating_sub(capacity),
        ..queue
    };
    let fraction = if queue.own_shares == 0 {
        0.0
    } else {
        filled as f64 / queue.own_shares as f64
    };
    Ok((filled, next, fraction))
}

/// Fallback VWAP is the minute ending at the last matched trade, not at 15:00.
pub fn w16_cb_fallback_close(trades: &[W16MatchedTrade], previous: i64) -> Result<i64, W16K2Error> {
    if previous <= 0
        || trades.windows(2).any(|w| w[0].at > w[1].at)
        || trades
            .iter()
            .any(|t| t.price_ticks <= 0 || t.quantity == 0 || !instant_valid(t.at))
    {
        return Err(invalid("invalid trailing CB prints"));
    }
    let Some(last) = trades.last() else {
        return Ok(previous);
    };
    let mut volume = 0u128;
    let mut amount = 0u128;
    for t in trades
        .iter()
        .filter(|t| t.at.date == last.at.date && t.at.second > last.at.second.saturating_sub(60))
    {
        volume = volume
            .checked_add(u128::from(t.quantity))
            .ok_or(W16K2Error::ResourceLimit)?;
        amount = amount
            .checked_add(
                (t.price_ticks as u128)
                    .checked_mul(u128::from(t.quantity))
                    .ok_or(W16K2Error::ResourceLimit)?,
            )
            .ok_or(W16K2Error::ResourceLimit)?;
    }
    if volume == 0 {
        return Err(invalid("empty trailing minute"));
    }
    i64::try_from(
        amount
            .checked_add(volume / 2)
            .ok_or(W16K2Error::ResourceLimit)?
            / volume,
    )
    .map_err(|_| W16K2Error::ResourceLimit)
}

impl PreparedW16K2 {
    pub fn states(&self) -> &[W16K2State<f64>] {
        &self.states
    }
    pub fn clock(&self) -> &[W16ExchangeInstant] {
        &self.clock
    }
    /// Initial barycentric state IDs are the first layer, not a modal state.
    pub fn initial_state_indices(&self) -> &[usize] {
        &self.layers[0]
    }
}

fn map_state<T: Real>(s: &W16K2State<f64>) -> W16K2State<T> {
    W16K2State {
        at: s.at,
        stock_fundamental: T::from_f64(s.stock_fundamental),
        bond_fundamental: T::from_f64(s.bond_fundamental),
        conversion_price: T::from_f64(s.conversion_price),
        initial_conversion_price: T::from_f64(s.initial_conversion_price),
        accumulators: s.accumulators.map(T::from_f64),
        stock_reference_ticks: s.stock_reference_ticks,
        bond_reference_ticks: s.bond_reference_ticks,
        stock_last_ticks: s.stock_last_ticks,
        bond_last_ticks: s.bond_last_ticks,
        cb_best_bid_ticks: s.cb_best_bid_ticks,
        cb_best_ask_ticks: s.cb_best_ask_ticks,
        stock_regime: s.stock_regime,
        bond_state: s.bond_state,
        stock_phase: s.stock_phase,
        bond_phase: s.bond_phase,
        crossings: s.crossings,
        legal_state: s.legal_state,
        liquidity_state: s.liquidity_state,
        queue: s.queue,
        cb_trailing_matches: s.cb_trailing_matches.clone(),
        inventory: W16Inventory {
            live_bond_units: s.inventory.live_bond_units,
            sellable_shares: s.inventory.sellable_shares,
            pending: s
                .inventory
                .pending
                .iter()
                .map(|p| W16PendingLot {
                    elected_at: p.elected_at,
                    delivered_at: p.delivered_at,
                    first_sale: p.first_sale,
                    whole_shares: p.whole_shares,
                    fractional_cash: T::from_f64(p.fractional_cash),
                    interest_cash: T::from_f64(p.interest_cash),
                    fractional_cash_date: p.fractional_cash_date,
                    interest_cash_date: p.interest_cash_date,
                })
                .collect(),
        },
    }
}
fn scalar_state<T: Real>(s: &W16K2State<T>) -> W16K2State<f64> {
    let mut base = W16K2State {
        at: s.at,
        stock_fundamental: s.stock_fundamental.val(),
        bond_fundamental: s.bond_fundamental.val(),
        conversion_price: s.conversion_price.val(),
        initial_conversion_price: s.initial_conversion_price.val(),
        accumulators: s.accumulators.map(Real::val),
        stock_reference_ticks: s.stock_reference_ticks,
        bond_reference_ticks: s.bond_reference_ticks,
        stock_last_ticks: s.stock_last_ticks,
        bond_last_ticks: s.bond_last_ticks,
        cb_best_bid_ticks: s.cb_best_bid_ticks,
        cb_best_ask_ticks: s.cb_best_ask_ticks,
        stock_regime: s.stock_regime,
        bond_state: s.bond_state,
        stock_phase: s.stock_phase,
        bond_phase: s.bond_phase,
        crossings: s.crossings,
        legal_state: s.legal_state,
        liquidity_state: s.liquidity_state,
        inventory: W16Inventory {
            live_bond_units: s.inventory.live_bond_units,
            sellable_shares: s.inventory.sellable_shares,
            pending: Vec::new(),
        },
        queue: s.queue,
        cb_trailing_matches: s.cb_trailing_matches.clone(),
    };
    base.inventory.pending = s
        .inventory
        .pending
        .iter()
        .map(|p| W16PendingLot {
            elected_at: p.elected_at,
            delivered_at: p.delivered_at,
            first_sale: p.first_sale,
            whole_shares: p.whole_shares,
            fractional_cash: p.fractional_cash.val(),
            interest_cash: p.interest_cash.val(),
            fractional_cash_date: p.fractional_cash_date,
            interest_cash_date: p.interest_cash_date,
        })
        .collect();
    base
}

fn zero<T: Real>() -> W16K2Value<T> {
    W16K2Value {
        dirty: T::zero(),
        cash: T::zero(),
    }
}
fn cash<T: Real>(x: T) -> W16K2Value<T> {
    W16K2Value { dirty: x, cash: x }
}
fn add<T: Real>(a: W16K2Value<T>, b: W16K2Value<T>) -> W16K2Value<T> {
    W16K2Value {
        dirty: a.dirty + b.dirty,
        cash: a.cash + b.cash,
    }
}
fn scale<T: Real>(a: W16K2Value<T>, p: T) -> W16K2Value<T> {
    W16K2Value {
        dirty: a.dirty * p,
        cash: a.cash * p,
    }
}
fn check_pair<T: Real>(v: W16K2Value<T>) -> Result<(), W16K2Error> {
    if !v.dirty.all_lanes_finite() || !v.cash.all_lanes_finite() {
        return Err(W16K2Error::NonFinite);
    }
    if v.cash.val() < 0.0 || v.dirty.val() < v.cash.val() {
        return Err(invalid("negative cash/equity component"));
    }
    Ok(())
}

/// Sparse conservative live generator; defaults are separate explicit forward outcomes.
/// Valuation uses A=L-diag(h+r+o), not the probability operator discounted twice.
#[derive(Clone, Debug)]
pub struct W16SparseGenerator<T> {
    pub off_diagonal: Vec<Vec<(usize, T)>>,
    pub hazard: Vec<T>,
    pub discount_rate: Vec<T>,
    pub recovery: Vec<W16K2Value<T>>,
}

impl<T: Real> W16SparseGenerator<T> {
    fn validate(&self, envelope: f64) -> Result<(), W16K2Error> {
        let n = self.off_diagonal.len();
        if n == 0
            || self.hazard.len() != n
            || self.discount_rate.len() != n
            || self.recovery.len() != n
            || !envelope.is_finite()
            || envelope <= 0.0
        {
            return Err(invalid("generator shape/envelope"));
        }
        for i in 0..n {
            let h = self.hazard[i];
            let c = self.discount_rate[i];
            if !h.all_lanes_finite() || h.val() < 0.0 || !c.all_lanes_finite() {
                return Err(invalid("invalid generator killing"));
            }
            let mut exit = h;
            for &(j, q) in &self.off_diagonal[i] {
                if j >= n || j == i || !q.all_lanes_finite() || q.val() < 0.0 {
                    return Err(W16K2Error::Kernel(
                        "nonpositive off-diagonal support".into(),
                    ));
                }
                exit += q;
            }
            if !exit.all_lanes_finite()
                || exit.val() > envelope
                || exit.val() + c.val().abs() > envelope
            {
                return Err(support("fixed uniformization envelope exceeded"));
            }
            check_pair(self.recovery[i])?;
        }
        Ok(())
    }
}

pub(in crate::pide) fn short_poisson_weights(
    dt: f64,
    envelope: f64,
    terms: usize,
) -> Result<Vec<f64>, W16K2Error> {
    let mean = dt * envelope;
    if !dt.is_finite() || dt < 0.0 || mean > 1.0 + 4.0 * f64::EPSILON || terms < 2 {
        return Err(invalid("uniformization requires lambda dt <= 1"));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(terms)
        .map_err(|_| W16K2Error::ResourceLimit)?;
    let mut p = (-mean).exp();
    let mut sum = 0.0;
    for n in 0..terms - 1 {
        out.push(p);
        sum += p;
        p *= mean / (n + 1) as f64;
    }
    // The final power absorbs the entire remaining tail. Computing
    // 1−sum here can erase it or even create a negative coefficient.
    let mut tail = p;
    let mut k = terms;
    loop {
        p *= mean / k as f64;
        if tail + p == tail {
            break;
        }
        tail += p;
        k += 1;
    }
    out.push(tail);
    let correction = 1. - (sum + tail);
    if correction.abs() > 8.0 * f64::EPSILON {
        return Err(W16K2Error::Kernel("Poisson mass overflow".into()));
    }
    // The leading coefficient is at least exp(−1) in this chart.
    out[0] += correction;
    Ok(out)
}

// Propagate all columns of a claim together. The final state pays the
// supplied recovery once. Discount is absent from the probability adjoint.
fn backward_columns<T: Real, const N: usize>(
    generator: &W16SparseGenerator<T>,
    mut power: Vec<[T; N]>,
    weights: &[f64],
    envelope: f64,
    discounted: bool,
    recovery: impl Fn(usize) -> [T; N],
) -> Result<Vec<[T; N]>, W16K2Error> {
    let mut next = vec![[T::zero(); N]; power.len()];
    let mut out: Vec<_> = power
        .iter()
        .map(|row| row.map(|v| v * weights[0]))
        .collect();
    for &weight in &weights[1..] {
        for (i, dest) in next.iter_mut().enumerate() {
            let h = generator.hazard[i];
            let mut exit = h;
            let mut v = [T::zero(); N];
            for &(j, q) in &generator.off_diagonal[i] {
                exit += q;
                let move_prob = q / envelope;
                for (s, x) in v.iter_mut().zip(power[j]) {
                    *s += x * move_prob;
                }
            }
            if discounted {
                exit += generator.discount_rate[i];
            }
            let stay = T::one() - exit / envelope;
            let default = h / envelope;
            let rec = recovery(i);
            *dest = std::array::from_fn(|k| v[k] + power[i][k] * stay + rec[k] * default);
        }
        std::mem::swap(&mut power, &mut next);
        for (value, p) in out.iter_mut().zip(&power) {
            for (s, &x) in value.iter_mut().zip(p) {
                *s += x * weight;
            }
        }
    }
    if out.iter().flatten().any(|x| !x.all_lanes_finite()) {
        return Err(W16K2Error::NonFinite);
    }
    Ok(out)
}

/// One positive uniformized valuation slab, including the continuous recovery source.
pub fn w16_uniformized_value<T: Real>(
    generator: &W16SparseGenerator<T>,
    terminal: &[W16K2Value<T>],
    dt: f64,
    envelope: f64,
    terms: usize,
) -> Result<Vec<W16K2Value<T>>, W16K2Error> {
    ql_ad::TapeScope::rollback_on_err(|| {
        generator.validate(envelope)?;
        let n = generator.off_diagonal.len();
        if terminal.len() != n {
            return Err(invalid("terminal shape"));
        }
        for &v in terminal {
            check_pair(v)?;
        }
        let w = short_poisson_weights(dt, envelope, terms)?;
        let pair = |v: &W16K2Value<T>| [v.dirty, v.cash];
        let out: Vec<_> = backward_columns(
            generator,
            terminal.iter().map(pair).collect(),
            &w,
            envelope,
            true,
            |i| pair(&generator.recovery[i]),
        )?
        .into_iter()
        .map(|[dirty, cash]| W16K2Value { dirty, cash })
        .collect();
        for &v in &out {
            check_pair(v)?;
        }
        Ok(out)
    })
}

/// One probability slab. The final mass slot is absorbing default, not a discounted weight.
pub fn w16_uniformized_forward<T: Real>(
    generator: &W16SparseGenerator<T>,
    mass: &[T],
    dt: f64,
    envelope: f64,
    terms: usize,
) -> Result<Vec<T>, W16K2Error> {
    ql_ad::TapeScope::rollback_on_err(|| {
        generator.validate(envelope)?;
        let n = generator.off_diagonal.len();
        if mass.len() != n + 1 || mass.iter().any(|m| !m.all_lanes_finite() || m.val() < 0.0) {
            return Err(invalid("probability shape/domain"));
        }
        let w = short_poisson_weights(dt, envelope, terms)?;
        let mut power = mass.to_vec();
        let mut next = vec![T::zero(); n + 1];
        let mut out = power.iter().map(|&p| p * w[0]).collect::<Vec<_>>();
        for &weight in &w[1..] {
            next.fill(T::zero());
            next[n] = power[n];
            for i in 0..n {
                let mut exit = generator.hazard[i];
                next[n] += power[i] * (generator.hazard[i] / envelope);
                for &(j, q) in &generator.off_diagonal[i] {
                    let p = q / envelope;
                    exit += q;
                    next[j] += power[i] * p;
                }
                next[i] += power[i] * (T::one() - exit / envelope);
            }
            std::mem::swap(&mut power, &mut next);
            for (v, &p) in out.iter_mut().zip(&power) {
                *v += p * weight;
            }
        }
        if out.iter().any(|x| !x.all_lanes_finite() || x.val() < 0.0) {
            return Err(W16K2Error::NonFinite);
        }
        Ok(out)
    })
}

#[derive(Clone, PartialEq)]
struct Binding {
    initial: W16K2State<f64>,
    ratio_multiplier: f64,
    conversion: crate::contract::ConversionTerms,
    settlement: crate::contract::ConversionSettlementTerms,
    valuation: Date,
    maturity: Date,
    listing: Date,
    face: f64,
    principal: f64,
    issue: f64,
    completed: Date,
    profiles: Vec<W16DatedVenueProfile>,
    overrides: Vec<W16HaltOverride>,
    windows: Vec<W16ConversionWindow>,
    dates: Vec<Date>,
    cashflows: Vec<(Date, &'static str, f64)>,
    default_terms: crate::contract::DefaultTerms,
}
fn binding<L>(p: &W16K2Problem<'_, L>) -> Binding {
    let c = p.base.contract;
    Binding {
        initial: p.initial.clone(),
        ratio_multiplier: c.state.conversion_ratio_multiplier(),
        conversion: c.spec.spec.conversion.clone(),
        settlement: c.spec.spec.conversion_settlement,
        valuation: c.valuation_date,
        maturity: c.spec.spec.maturity_date,
        listing: c.spec.spec.listing_date,
        face: c.spec.spec.face_per_unit,
        principal: c.state.outstanding_principal,
        issue: p.issue_price_per100,
        completed: p.issue_completion_date,
        profiles: p.profiles.to_vec(),
        overrides: p.halt_overrides.to_vec(),
        windows: p.conversion_windows.to_vec(),
        dates: c.future_exchange_dates.clone(),
        default_terms: c.spec.spec.default_terms,
        cashflows: c
            .event_book
            .events
            .iter()
            .filter(|e| {
                matches!(
                    e.kind,
                    EventKind::Coupon | EventKind::Redemption | EventKind::Default
                )
            })
            .map(|e| (e.date, e.kind.label(), e.cash_amount))
            .collect(),
    }
}

fn same_state<T: Real>(a: &W16K2State<T>, b: &W16K2State<T>) -> bool {
    scalar_state(a) == scalar_state(b)
}
fn same_topology(a: &W16K2State<f64>, b: &W16K2State<f64>) -> bool {
    a.at == b.at
        && a.stock_fundamental == b.stock_fundamental
        && a.bond_fundamental == b.bond_fundamental
        && a.stock_reference_ticks == b.stock_reference_ticks
        && a.bond_reference_ticks == b.bond_reference_ticks
        && a.stock_last_ticks == b.stock_last_ticks
        && a.bond_last_ticks == b.bond_last_ticks
        && a.cb_best_bid_ticks == b.cb_best_bid_ticks
        && a.cb_best_ask_ticks == b.cb_best_ask_ticks
        && a.stock_phase == b.stock_phase
        && a.bond_phase == b.bond_phase
        && a.stock_regime == b.stock_regime
        && a.bond_state == b.bond_state
        && a.crossings == b.crossings
        && a.legal_state == b.legal_state
        && a.liquidity_state == b.liquidity_state
        && a.queue == b.queue
        && a.cb_trailing_matches == b.cb_trailing_matches
        && a.inventory.live_bond_units == b.inventory.live_bond_units
        && a.inventory.sellable_shares == b.inventory.sellable_shares
        && a.inventory.pending.len() == b.inventory.pending.len()
        && a.inventory
            .pending
            .iter()
            .zip(&b.inventory.pending)
            .all(|(a, b)| {
                a.elected_at == b.elected_at
                    && a.delivered_at == b.delivered_at
                    && a.first_sale == b.first_sale
                    && a.whole_shares == b.whole_shares
                    && a.fractional_cash_date == b.fractional_cash_date
                    && a.interest_cash_date == b.interest_cash_date
            })
}

fn valid_placement(q: W16Queue, shares: u64, at: W16ExchangeInstant) -> bool {
    q.own_shares <= shares
        && instant_valid(q.submitted_at)
        && q.submitted_at <= at
        && (!q.day_order || q.submitted_at.date == at.date)
        && q.submitted_price_ticks > 0
}

fn validate_state<T: Real>(s: &W16K2State<T>) -> Result<(), W16K2Error> {
    if !instant_valid(s.at)
        || s.bond_state.resume().is_some_and(|t| !instant_valid(t))
        || [
            s.stock_fundamental,
            s.bond_fundamental,
            s.conversion_price,
            s.initial_conversion_price,
        ]
        .iter()
        .any(|v| !v.all_lanes_finite() || v.val() <= 0.0)
        || s.accumulators
            .iter()
            .any(|v| !v.all_lanes_finite() || v.val() < 0.0)
        || [
            s.stock_reference_ticks,
            s.bond_reference_ticks,
            s.stock_last_ticks,
            s.bond_last_ticks,
        ]
        .iter()
        .any(|&v| v <= 0)
        || s.legal_state >= usize::MAX - 1
    {
        return Err(invalid("invalid coupled state"));
    }
    for lot in &s.inventory.pending {
        if [
            lot.elected_at,
            lot.delivered_at,
            lot.first_sale,
            lot.fractional_cash_date,
            lot.interest_cash_date,
        ]
        .into_iter()
        .any(|t| !instant_valid(t))
            || lot.elected_at > s.at
            || lot.delivered_at < lot.elected_at
            || lot.first_sale < lot.delivered_at
            || lot.fractional_cash_date < lot.elected_at
            || lot.interest_cash_date < lot.elected_at
            || !lot.fractional_cash.all_lanes_finite()
            || lot.fractional_cash.val() < 0.0
            || !lot.interest_cash.all_lanes_finite()
            || lot.interest_cash.val() < 0.0
        {
            return Err(invalid("invalid pending lot"));
        }
    }
    if s.cb_best_bid_ticks.is_some_and(|p| p <= 0)
        || s.cb_best_ask_ticks.is_some_and(|p| p <= 0)
        || s.cb_best_bid_ticks
            .zip(s.cb_best_ask_ticks)
            .is_some_and(|(b, a)| b > a)
        || s.cb_trailing_matches
            .iter()
            .any(|t| t.at.date != s.at.date || t.at > s.at)
    {
        return Err(invalid("invalid CB book or trailing print time"));
    }
    w16_cb_fallback_close(&s.cb_trailing_matches, s.bond_reference_ticks)?;
    if let Some(q) = s.queue
        && !valid_placement(q, s.inventory.sellable_shares, s.at)
    {
        return Err(invalid("queue inventory/priority mismatch"));
    }
    Ok(())
}

fn resource<T: Real>(
    count: usize,
    nonzeros: usize,
    n: &W16K2Numerics,
) -> Result<usize, W16K2Error> {
    let per_state = std::mem::size_of::<T>()
        .checked_mul(64)
        .and_then(|v| {
            std::mem::size_of::<W16K2State<T>>()
                .checked_mul(2)
                .and_then(|state| v.checked_add(state))
        })
        .and_then(|v| v.checked_add(16 * std::mem::size_of::<usize>()))
        .ok_or(W16K2Error::ResourceLimit)?;
    let per_edge = std::mem::size_of::<T>()
        .checked_add(std::mem::size_of::<usize>())
        .and_then(|v| v.checked_mul(4))
        .and_then(|v| v.checked_add(std::mem::size_of::<W16K2State<T>>()))
        .ok_or(W16K2Error::ResourceLimit)?;
    let bytes = count
        .checked_mul(per_state)
        .and_then(|v| {
            nonzeros
                .checked_mul(per_edge)
                .and_then(|e| v.checked_add(e))
        })
        .ok_or(W16K2Error::ResourceLimit)?;
    if count > n.max_live_states || nonzeros > n.max_nonzeros || bytes > n.max_live_bytes {
        return Err(W16K2Error::ResourceLimit);
    }
    Ok(bytes)
}
fn uniform_axis(a: &[f64]) -> bool {
    !a.is_empty()
        && a.iter().all(|v| v.is_finite() && *v > 0.0)
        && a.windows(2).all(|w| w[1] > w[0])
        && (a.len() < 3
            || a.windows(2)
                .all(|w| ((w[1] - w[0]) - (a[1] - a[0])).abs() <= 1e-12 * a[a.len() - 1]))
}
fn bracket<T: Real>(axis: &[f64], query: T) -> Result<Vec<(usize, T)>, W16K2Error> {
    if !query.all_lanes_finite() || query.val() < axis[0] || query.val() > axis[axis.len() - 1] {
        return Err(support("fundamental remap outside immutable chart"));
    }
    if axis.len() == 1 {
        if query.val() != axis[0] {
            return Err(support("singleton chart"));
        }
        return Ok(vec![(0, T::one())]);
    }
    let hi = axis
        .partition_point(|v| *v <= query.val())
        .clamp(1, axis.len() - 1);
    let lo = hi - 1;
    let p = (query - axis[lo]) / (axis[hi] - axis[lo]);
    Ok(vec![(lo, T::one() - p), (hi, p)])
}
fn insert_grid<T: Real>(
    states: &mut Vec<W16K2State<T>>,
    state: &W16K2State<T>,
    n: &W16K2Numerics,
    reserved: usize,
) -> Result<usize, W16K2Error> {
    let mut first = None;
    for &s in &n.stock_fundamental_nodes {
        for &b in &n.bond_fundamental_nodes {
            let mut next = state.clone();
            next.stock_fundamental = T::from_f64(s);
            next.bond_fundamental = T::from_f64(b);
            let id = if let Some(i) = states.iter().position(|x| same_state(x, &next)) {
                i
            } else {
                resource::<T>(
                    states
                        .len()
                        .checked_add(1)
                        .and_then(|v| v.checked_add(reserved))
                        .ok_or(W16K2Error::ResourceLimit)?,
                    0,
                    n,
                )?;
                states.push(next);
                states.len() - 1
            };
            if first.is_none() {
                first = Some(id);
            }
        }
    }
    Ok(first.expect("validated axes"))
}
fn locate<T: Real>(states: &[W16K2State<T>], state: &W16K2State<T>) -> Result<usize, W16K2Error> {
    states
        .iter()
        .position(|x| same_state(x, state))
        .ok_or_else(|| support("unprepared joint state"))
}
fn remap<T: Real>(
    states: &[W16K2State<T>],
    s: &W16K2State<T>,
    n: &W16K2Numerics,
) -> Result<Vec<(usize, T)>, W16K2Error> {
    let a = bracket(&n.stock_fundamental_nodes, s.stock_fundamental)?;
    let b = bracket(&n.bond_fundamental_nodes, s.bond_fundamental)?;
    let mut out = Vec::with_capacity(4);
    for (i, p) in a {
        for &(j, q) in &b {
            let mut target = s.clone();
            target.stock_fundamental = T::from_f64(n.stock_fundamental_nodes[i]);
            target.bond_fundamental = T::from_f64(n.bond_fundamental_nodes[j]);
            out.push((locate(states, &target)?, p * q));
        }
    }
    Ok(out)
}
fn normalize<T: Real>(weights: &mut [T]) -> Result<(), W16K2Error> {
    if weights.is_empty()
        || weights
            .iter()
            .any(|w| !w.all_lanes_finite() || w.val() < 0.0)
    {
        return Err(invalid("invalid probability atoms"));
    }
    let total = weights.iter().copied().fold(T::zero(), |a, b| a + b);
    if !total.all_lanes_finite() || total.val() <= 0.0 {
        return Err(invalid("zero probability mass"));
    }
    // Keep small probabilities and their derivatives when the leading
    // masses already round to one. Absorb roundoff on the largest atom.
    let mut used = T::zero();
    let mut largest = 0;
    for i in 0..weights.len() {
        weights[i] /= total;
        used += weights[i];
        if weights[i].val() > weights[largest].val() {
            largest = i;
        }
    }
    weights[largest] += T::one() - used;
    if weights
        .iter()
        .any(|w| !w.all_lanes_finite() || w.val() < 0.0)
    {
        return Err(W16K2Error::Kernel("invalid normalized atom".into()));
    }
    Ok(())
}

fn coefficients<T: Real>(c: &W16K2Coefficients<T>) -> Result<(), W16K2Error> {
    let vals = [
        c.stock_log_drift,
        c.bond_log_drift,
        c.stock_volatility,
        c.bond_volatility,
        c.correlation,
        c.jump_intensity,
        c.rate,
        c.live_hazard,
        c.pending_hazard,
        c.delivered_equity_hazard,
        c.liquidity_spread,
        c.pending_borrow,
        c.stock_volume_rate,
    ];
    if vals.iter().any(|v| !v.all_lanes_finite())
        || [
            c.stock_volatility,
            c.bond_volatility,
            c.jump_intensity,
            c.live_hazard,
            c.pending_hazard,
            c.delivered_equity_hazard,
            c.stock_volume_rate,
        ]
        .iter()
        .any(|v| v.val() < 0.0)
        || c.correlation.val().abs() > 1.0
    {
        return Err(invalid("invalid coupled coefficients/covariance"));
    }
    check_pair(c.live_recovery)?;
    check_pair(c.pending_recovery)
}

fn generator<L: W16K2Law, T: Real>(
    p: &W16K2Problem<'_, L>,
    states: &mut Vec<W16K2State<T>>,
    x: &[T],
    n: &W16K2Numerics,
    reserved: usize,
) -> Result<W16SparseGenerator<T>, W16K2Error> {
    // Closure includes every zero-probability jump atom; lane content never selects support.
    let mut cursor = 0;
    while cursor < states.len() {
        for atom in p.law.jumps(&states[cursor], x)? {
            let mut next = states[cursor].clone();
            next.stock_regime = atom.stock_regime;
            next.liquidity_state = atom.next_liquidity_state;
            insert_grid(states, &next, n, reserved)?;
        }
        cursor += 1;
    }
    let mut g = W16SparseGenerator {
        off_diagonal: Vec::new(),
        hazard: Vec::new(),
        discount_rate: Vec::new(),
        recovery: Vec::new(),
    };
    for (i, s) in states.iter().enumerate() {
        let c = p.law.coefficients(s, x)?;
        coefficients(&c)?;
        if c.stock_volume_rate.val() != 0.0 {
            return Err(unsupported(
                "continuous accumulator flow requires a rolling coordinate chart",
            ));
        }
        let mut jumps = p.law.jumps(s, x)?;
        let mut probabilities = jumps.iter().map(|j| j.probability).collect::<Vec<_>>();
        if !jumps.is_empty() {
            normalize(&mut probabilities)?;
        }
        let mut compensator = T::zero();
        for (j, w) in jumps.iter_mut().zip(probabilities) {
            if !j.stock_multiplier.all_lanes_finite()
                || j.stock_multiplier.val() <= 0.0
                || !j.bond_multiplier.all_lanes_finite()
                || j.bond_multiplier.val() <= 0.0
            {
                return Err(invalid("invalid joint jump multiplier"));
            }
            j.probability = w;
            compensator += w * (j.stock_multiplier - T::one());
        }
        let ss = s.stock_fundamental;
        let bb = s.bond_fundamental;
        let vs = c.stock_volatility * c.stock_volatility * ss * ss;
        let vb = c.bond_volatility * c.bond_volatility * bb * bb;
        let cov = c.correlation * c.stock_volatility * c.bond_volatility * ss * bb;
        let drift_s = (c.stock_log_drift + c.stock_volatility * c.stock_volatility * 0.5
            - c.jump_intensity * compensator)
            * ss;
        let drift_b = (c.bond_log_drift + c.bond_volatility * c.bond_volatility * 0.5) * bb;
        let ds = if n.stock_fundamental_nodes.len() > 1 {
            n.stock_fundamental_nodes[1] - n.stock_fundamental_nodes[0]
        } else {
            1.0
        };
        let db = if n.bond_fundamental_nodes.len() > 1 {
            n.bond_fundamental_nodes[1] - n.bond_fundamental_nodes[0]
        } else {
            1.0
        };
        let ac = if cov.val() < 0.0 { -cov } else { cov };
        let qs = (vs - ac * (ds / db)) / (2.0 * ds * ds);
        let qb = (vb - ac * (db / ds)) / (2.0 * db * db);
        let qp = (ac + cov) / (4.0 * ds * db);
        let qm = (ac - cov) / (4.0 * ds * db);
        let si = n
            .stock_fundamental_nodes
            .iter()
            .position(|&v| v == ss.val())
            .expect("grid stock");
        let bi = n
            .bond_fundamental_nodes
            .iter()
            .position(|&v| v == bb.val())
            .expect("grid bond");
        let mut row = Vec::new();
        for (di, dj, q) in [
            (1, 0, qs + drift_s / (2.0 * ds)),
            (-1, 0, qs - drift_s / (2.0 * ds)),
            (0, 1, qb + drift_b / (2.0 * db)),
            (0, -1, qb - drift_b / (2.0 * db)),
            (1, 1, qp),
            (-1, -1, qp),
            (1, -1, qm),
            (-1, 1, qm),
        ] {
            if !q.all_lanes_finite() || q.val() < 0.0 {
                return Err(support("infeasible nonnegative drift/covariance stencil"));
            }
            let a = si.checked_add_signed(di);
            let b = bi.checked_add_signed(dj);
            if a.is_none_or(|a| a >= n.stock_fundamental_nodes.len())
                || b.is_none_or(|b| b >= n.bond_fundamental_nodes.len())
            {
                // Boundary coefficients must vanish throughout the law's validated domain.
                // This support decision is independent of AD seeds and derivative order.
                if q.val() != 0.0 {
                    return Err(support("nonzero boundary flux outside chart"));
                }
                continue;
            }
            let mut target = s.clone();
            target.stock_fundamental = T::from_f64(n.stock_fundamental_nodes[a.unwrap()]);
            target.bond_fundamental = T::from_f64(n.bond_fundamental_nodes[b.unwrap()]);
            row.push((locate(states, &target)?, q));
        }
        for j in jumps {
            let mut target = s.clone();
            target.stock_fundamental *= j.stock_multiplier;
            target.bond_fundamental *= j.bond_multiplier;
            target.stock_regime = j.stock_regime;
            target.liquidity_state = j.next_liquidity_state;
            for (dest, w) in remap(states, &target, n)? {
                if dest != i {
                    row.push((dest, c.jump_intensity * j.probability * w));
                }
            }
        }
        let pending = s.inventory.pending.iter().any(|lot| {
            (lot.whole_shares > 0 && s.at < lot.delivered_at)
                || lot.fractional_cash.val() > 0.0
                || lot.interest_cash.val() > 0.0
        });
        let delivered = s.inventory.sellable_shares > 0
            || s.inventory
                .pending
                .iter()
                .any(|lot| s.at >= lot.delivered_at && lot.whole_shares > 0);
        if (pending || delivered) && s.inventory.live_bond_units > 0 || pending && delivered {
            return Err(unsupported(
                "mixed live/pending/delivered credit cohorts require separate generators",
            ));
        }
        let (h, r, spread) = if s.inventory.live_bond_units > 0 {
            (
                c.live_hazard,
                scale(
                    c.live_recovery,
                    T::from_f64(s.inventory.live_bond_units as f64),
                ),
                c.liquidity_spread,
            )
        } else if pending {
            (c.pending_hazard, c.pending_recovery, c.pending_borrow)
        } else if delivered {
            (c.delivered_equity_hazard, zero(), c.pending_borrow)
        } else {
            (T::zero(), zero(), T::zero())
        };
        g.off_diagonal.push(row);
        g.hazard.push(h);
        g.recovery.push(r);
        g.discount_rate.push(c.rate + spread);
    }
    g.validate(n.uniformization_envelope)?;
    Ok(g)
}

fn executable(state: W16CbTradingState, phase: W16TradingPhase) -> bool {
    matches!(
        state,
        W16CbTradingState::Open | W16CbTradingState::AtUpperCap | W16CbTradingState::AtLowerCap
    ) && matches!(
        phase,
        W16TradingPhase::OpeningAuction
            | W16TradingPhase::ContinuousMorning
            | W16TradingPhase::ContinuousAfternoon
            | W16TradingPhase::ReopeningAuction
            | W16TradingPhase::ClosingAuction
    )
}
fn issue_ticks(price: f64) -> Result<i64, W16K2Error> {
    if !price.is_finite()
        || (price * 1000.).round() < 1.
        || price * 1000.0 >= i64::MAX as f64
        || (price * 1000.0 - (price * 1000.0).round()).abs() > 1e-8
    {
        return Err(invalid("issue price must be positive .001 ticks"));
    }
    Ok((price * 1000.0).round() as i64)
}
fn due<T: Real, L>(
    p: &W16K2Problem<'_, L>,
    s: &mut W16K2State<T>,
    at: W16ExchangeInstant,
) -> Result<T, W16K2Error> {
    let previous = s.at;
    s.at = at;
    let profile = w16_profile(p.profiles, at.date)?;
    let mut reward = T::zero();
    for lot in &mut s.inventory.pending {
        if at >= lot.first_sale {
            s.inventory.sellable_shares = s
                .inventory
                .sellable_shares
                .checked_add(lot.whole_shares)
                .ok_or(W16K2Error::ResourceLimit)?;
            lot.whole_shares = 0;
        }
        if at >= lot.fractional_cash_date {
            reward += lot.fractional_cash;
            lot.fractional_cash = T::zero();
        }
        if at >= lot.interest_cash_date {
            reward += lot.interest_cash;
            lot.interest_cash = T::zero();
        }
    }
    s.inventory.pending.retain(|lot| {
        lot.whole_shares != 0 || at < lot.fractional_cash_date || at < lot.interest_cash_date
    });
    if at.date != previous.date {
        s.crossings = W16FirstCrossings::default();
        s.stock_reference_ticks = s.stock_last_ticks;
        s.bond_reference_ticks =
            w16_cb_fallback_close(&s.cb_trailing_matches, s.bond_reference_ticks)?;
        s.cb_trailing_matches.clear();
        s.accumulators[1] = T::zero();
        s.accumulators[3] = T::zero();
        if s.queue.is_some_and(|q| q.day_order) {
            s.queue = None;
        }
        if !matches!(s.bond_state, W16CbTradingState::AdministrativeSuspension) {
            s.bond_state = W16CbTradingState::Open;
        }
    }
    let exchange_day = p
        .base
        .contract
        .calendar
        .is_business_day(at.date)
        .map_err(CbPricingError::from)?;
    s.stock_phase = if exchange_day {
        w16_trading_phase(profile.venue, at.second, true)
    } else {
        W16TradingPhase::Closed
    };
    s.bond_phase = if exchange_day {
        w16_trading_phase(profile.venue, at.second, false)
    } else {
        W16TradingPhase::Closed
    };
    // At the close node the final matching takes place before the closed phase.
    if exchange_day && at.second == CLOSE {
        s.stock_phase = W16TradingPhase::ClosingAuction;
        s.bond_phase = if profile.venue == W16Venue::Sse {
            W16TradingPhase::ContinuousAfternoon
        } else {
            W16TradingPhase::ClosingAuction
        };
    }
    if s.bond_state.resume().is_some_and(|resume| at >= resume) {
        s.bond_state = W16CbTradingState::Open;
        if profile.venue == W16Venue::Szse && at.second == REOPEN {
            s.bond_phase = W16TradingPhase::ReopeningAuction;
        }
    }
    // Release expired scopes before applying all current scopes, so a
    // stock-only release cannot reopen the bond or cancel a longer halt.
    let stock =
        |h: &W16HaltOverride| matches!(h.scope, W16HaltScope::Stock | W16HaltScope::StockAndBond);
    let bond = |h: &W16HaltOverride| {
        matches!(h.scope, W16HaltScope::Bond | W16HaltScope::StockAndBond)
            || h.administrative && profile.venue == W16Venue::Szse
    };
    for h in p
        .halt_overrides
        .iter()
        .filter(|h| previous < h.resume && at >= h.resume)
    {
        if stock(h) {
            s.stock_regime = W15SessionRegime::Open;
        }
        if bond(h)
            && h.administrative
            && s.bond_state == W16CbTradingState::AdministrativeSuspension
        {
            s.bond_state = if p.initial.bond_state.resume().is_some_and(|t| t > at) {
                p.initial.bond_state
            } else {
                W16CbTradingState::Open
            };
        }
    }
    for h in p
        .halt_overrides
        .iter()
        .filter(|h| at >= h.start && at < h.resume)
    {
        if stock(h) {
            s.stock_regime = W15SessionRegime::Suspended;
        }
        if bond(h) {
            if h.administrative {
                s.bond_state = W16CbTradingState::AdministrativeSuspension;
            } else if s.bond_state != W16CbTradingState::AdministrativeSuspension
                && s.bond_state.resume().is_none_or(|t| t < h.resume)
            {
                s.bond_state = W16CbTradingState::Halt30 { resume: h.resume };
            }
        }
    }
    if previous < at && at.second == CLOSE {
        let c = p.base.contract;
        let events = c.live_events_on(at.date);
        let units = s.inventory.live_bond_units as f64;
        if let Some(default) = events.iter().find(|e| matches!(e.kind, EventKind::Default)) {
            reward += T::from_f64(
                crate::resolve::default_settlement(c, at.date, default.cash_amount) * units,
            );
            s.inventory.live_bond_units = 0;
        } else {
            for e in events {
                if matches!(e.kind, EventKind::Coupon | EventKind::Redemption) {
                    reward += T::from_f64(e.cash_amount * units);
                    if matches!(e.kind, EventKind::Redemption) {
                        s.inventory.live_bond_units = 0;
                    }
                }
            }
        }
    }
    Ok(reward)
}

#[derive(Clone)]
struct Outcome<T> {
    probability: T,
    state: W16K2State<T>,
    reward: W16K2Value<T>,
}
struct Boundary<T> {
    reason: W16K2DerivativeReason,
    dirty: T,
    cash: T,
}
fn event_actions<L: W16K2Law, T: Real>(
    p: &W16K2Problem<'_, L>,
    s: &W16K2State<T>,
    x: &[T],
    at: W16ExchangeInstant,
    boundaries: &mut Vec<Boundary<T>>,
) -> Result<Vec<Vec<Outcome<T>>>, W16K2Error> {
    let mut start = s.clone();
    let paid = due(p, &mut start, at)?;
    let profile = w16_profile(p.profiles, at.date)?;
    let listing = at.date == p.base.contract.spec.spec.listing_date;
    let mut choices = Vec::new();
    let liquidation = matches!(p.mandate, W16LiquidationMandate::Liquidate { .. });
    for action in [
        W16ExecutionAction::ObserveMarket,
        W16ExecutionAction::SellBond,
        W16ExecutionAction::SellStock,
    ] {
        if !liquidation && action != W16ExecutionAction::ObserveMarket {
            continue;
        }
        let mut atoms = p.law.executions(&start, x, action)?;
        let mut probabilities = atoms.iter().map(|a| a.probability).collect::<Vec<_>>();
        normalize(&mut probabilities)?;
        let mut outcomes = Vec::new();
        for (atom, w) in atoms.iter_mut().zip(probabilities) {
            atom.probability = w;
            if !atom.fee_cash.all_lanes_finite() || atom.fee_cash.val() < 0.0 {
                return Err(invalid("invalid execution fee"));
            }
            let mut next = start.clone();
            next.liquidity_state = atom.next_liquidity_state;
            let mut proceeds = T::zero();
            let cb_open = executable(start.bond_state, start.bond_phase)
                && (start.bond_phase != W16TradingPhase::ClosingAuction || at.second == CLOSE);
            let valid_cb = if let Some(price) = atom.bond_price_ticks {
                cb_open
                    && w16_cb_order_valid(
                        &start,
                        profile,
                        issue_ticks(p.issue_price_per100)?,
                        listing,
                        price,
                    )?
            } else {
                false
            };
            if atom.filled_bond_units > start.inventory.live_bond_units {
                return Err(invalid("CB fill exceeds owned units"));
            }
            if valid_cb {
                let ticks = atom.bond_price_ticks.expect("valid print");
                if atom.bond_matched_units > 0
                    || action == W16ExecutionAction::SellBond && atom.filled_bond_units > 0
                {
                    next.bond_last_ticks = ticks;
                    let quantity = atom.bond_matched_units.max(atom.filled_bond_units);
                    next.cb_trailing_matches.push(W16MatchedTrade {
                        at,
                        price_ticks: ticks,
                        quantity,
                    });
                    next.bond_state = w16_matched_cb_halt(
                        at,
                        issue_ticks(p.issue_price_per100)?,
                        ticks,
                        listing,
                        &mut next.crossings,
                        start.bond_state,
                    )?;
                }
                if action == W16ExecutionAction::SellBond {
                    let units = start.inventory.live_bond_units;
                    if !units.is_multiple_of(profile.cb_sell_lot) && !profile.cb_odd_lot_final_sale
                    {
                        return Err(invalid("CB submission lot"));
                    }
                    next.inventory.live_bond_units -= atom.filled_bond_units;
                    proceeds += T::from_f64(
                        atom.filled_bond_units as f64
                            * ticks as f64
                            * 0.001
                            * p.base.contract.spec.spec.face_per_unit
                            / 100.0,
                    );
                }
            }
            let stock_open = !matches!(
                start.stock_regime,
                W15SessionRegime::Suspended | W15SessionRegime::NoTrade
            ) && matches!(
                start.stock_phase,
                W16TradingPhase::OpeningAuction
                    | W16TradingPhase::ContinuousMorning
                    | W16TradingPhase::ContinuousAfternoon
                    | W16TradingPhase::ClosingAuction
            );
            let stock_open = stock_open
                && (start.stock_phase != W16TradingPhase::ClosingAuction || at.second == CLOSE);
            if let Some(ticks) = atom.stock_price_ticks {
                let [lo, hi] = w16_daily_band(
                    start.stock_reference_ticks,
                    false,
                    Some(profile.stock_band_bps),
                )?;
                if stock_open && ticks >= lo && ticks <= hi {
                    if atom.stock_matched_volume > 0 {
                        next.stock_last_ticks = ticks;
                    }
                    if action == W16ExecutionAction::SellStock
                        && start.inventory.sellable_shares > 0
                    {
                        let shares = start.inventory.sellable_shares;
                        if !shares.is_multiple_of(profile.stock_sell_lot)
                            && !profile.stock_odd_lot_final_sale
                        {
                            return Err(invalid("stock submission lot"));
                        }
                        let q = p.law.stock_queue(&start, x)?.unwrap_or(W16Queue {
                            own_shares: shares,
                            shares_ahead: 0,
                            submitted_price_ticks: ticks,
                            submitted_at: at,
                            day_order: true,
                        });
                        if !valid_placement(q, shares, at) {
                            return Err(invalid("invalid eligible queue placement"));
                        }
                        if ticks >= q.submitted_price_ticks {
                            let (filled, queue, _) = w16_fifo_fill(
                                q,
                                atom.stock_contra_shares,
                                atom.ahead_cancellations,
                                start.stock_phase == W16TradingPhase::ClosingAuction,
                            )?;
                            next.inventory.sellable_shares -= filled;
                            if filled > 0 {
                                next.stock_last_ticks = ticks;
                            }
                            next.queue = (queue.own_shares > 0).then_some(queue);
                            proceeds += T::from_f64(
                                filled as f64 * ticks as f64 * profile.stock_tick.numerator as f64
                                    / profile.stock_tick.denominator as f64,
                            );
                        }
                    }
                }
            }
            if atom.ahead_cancellations > 0 && start.stock_phase == W16TradingPhase::ClosingAuction
            {
                return Err(invalid("no cancellation in closing auction"));
            }
            if atom.fee_cash.val() > proceeds.val() {
                return Err(invalid("fees exceed nonnegative execution proceeds"));
            }
            outcomes.push(Outcome {
                probability: w,
                state: next,
                reward: cash(paid + proceeds - atom.fee_cash),
            });
        }
        choices.push(outcomes);
    }
    let channel_open = !matches!(
        start.bond_state,
        W16CbTradingState::AdministrativeSuspension
    ) && p.base.contract.conversion_is_available(at.date)
        && p.base
            .contract
            .calendar
            .is_business_day(at.date)
            .map_err(CbPricingError::from)?;
    if channel_open
        && start.inventory.live_bond_units as f64
            >= p.base.contract.spec.spec.conversion.minimum_units
        && let Some(window) = p
            .conversion_windows
            .iter()
            .find(|w| w.open <= at && at <= w.cutoff)
    {
        check_share_dates(p.base.contract, at, window.delivery, window.first_sale)?;
        let mut next = start.clone();
        let units = next.inventory.live_bond_units;
        let amount = p.base.contract.state.outstanding_principal
            * units as f64
            * p.base.contract.state.conversion_ratio_multiplier();
        let shares = T::from_f64(amount) / next.conversion_price;
        if !shares.all_lanes_finite() || shares.val() < 0.0 || shares.val() >= u64::MAX as f64 {
            return Err(invalid("conversion entitlement overflow"));
        }
        let (whole, exact_fraction) = crate::resolve::conversion_entitlement(
            p.base.contract,
            at.date,
            units as f64,
            next.conversion_price.val(),
        )?;
        let whole = whole as u64;
        if shares.val() == whole as f64 {
            boundaries.push(Boundary {
                reason: W16K2DerivativeReason::IntegerEntitlement,
                dirty: shares,
                cash: T::zero(),
            });
        }
        let fraction = if p.base.contract.spec.spec.conversion.fractional_cash_in_lieu {
            let raw = (shares - whole as f64) * next.conversion_price;
            T::from_f64(exact_fraction) + (raw - raw.val())
        } else {
            T::zero()
        };
        let interest = p.base.contract.conversion_accrual(at.date) * units as f64;
        next.inventory.live_bond_units = 0;
        next.inventory.pending.push(W16PendingLot {
            elected_at: at,
            delivered_at: window.delivery,
            first_sale: window.first_sale,
            whole_shares: whole,
            fractional_cash: fraction,
            interest_cash: T::from_f64(interest),
            fractional_cash_date: window.fractional_cash_date,
            interest_cash_date: window.interest_cash_date,
        });
        let immediate = due(p, &mut next, at)?;
        choices.push(vec![Outcome {
            probability: T::one(),
            state: next,
            reward: cash(paid + immediate),
        }]);
    }
    Ok(choices)
}

struct Edge<T> {
    target: usize,
    weight: T,
    reward: W16K2Value<T>,
}
struct Stage<T> {
    generator: W16SparseGenerator<T>,
    actions: Vec<Vec<Vec<Edge<T>>>>,
    dt: f64,
}
struct Graph<T> {
    initial: W16K2State<T>,
    initial_row: Vec<(usize, T)>,
    states: Vec<W16K2State<T>>,
    layers: Vec<Vec<usize>>,
    stages: Vec<Stage<T>>,
    boundaries: Vec<Boundary<T>>,
    bytes: usize,
}
fn build<L: W16K2Law, T: Real>(
    p: &W16K2Problem<'_, L>,
    n: &W16K2Numerics,
    clock: &[W16ExchangeInstant],
    x: &[T],
    work: &mut W16K2Work,
) -> Result<Graph<T>, W16K2Error> {
    let (initial, fixings) = p.law.inputs(p.base, p.initial, x)?;
    validate_state(&initial)?;
    let mut metadata = scalar_state(&initial);
    metadata.stock_fundamental = p.initial.stock_fundamental;
    metadata.bond_fundamental = p.initial.bond_fundamental;
    if !same_topology(&metadata, p.initial) || fixings.len() != p.base.fixings.len() {
        return Err(invalid("law rewrote discrete initial ownership/calendar"));
    }
    if !fixings.is_empty() {
        return Err(unsupported(
            "active rolling fixing coordinates are not admitted by this finite-state execution chart",
        ));
    }
    let mut current = Vec::new();
    insert_grid(&mut current, &initial, n, 0)?;
    let mut graph = Graph {
        initial_row: remap(&current, &initial, n)?,
        initial,
        states: Vec::new(),
        layers: Vec::new(),
        stages: Vec::new(),
        boundaries: Vec::new(),
        bytes: 0,
    };
    let mut nonzeros = 0usize;
    for dates in clock.windows(2) {
        work.started_slabs = work
            .started_slabs
            .checked_add(1)
            .ok_or(W16K2Error::ResourceLimit)?;
        let g = generator(p, &mut current, x, n, graph.states.len())?;
        let start = graph.states.len();
        let end = start
            .checked_add(current.len())
            .ok_or(W16K2Error::ResourceLimit)?;
        resource::<T>(end, nonzeros, n)?;
        graph.layers.push((start..end).collect());
        graph.states.extend(current.iter().cloned());
        let mut next = Vec::new();
        let mut raw = Vec::new();
        for s in &current {
            let actions = event_actions(p, s, x, dates[1], &mut graph.boundaries)?;
            for a in &actions {
                for outcome in a {
                    check_pair(outcome.reward)?;
                    insert_grid(&mut next, &outcome.state, n, graph.states.len())?;
                }
            }
            raw.push(actions);
        }
        let mut actions = Vec::new();
        for row in raw {
            let mut a = Vec::new();
            for outcomes in row {
                let mut edges = Vec::new();
                for outcome in outcomes {
                    for (target, w) in remap(&next, &outcome.state, n)? {
                        edges.push(Edge {
                            target,
                            weight: outcome.probability * w,
                            reward: outcome.reward,
                        });
                    }
                }
                nonzeros = nonzeros
                    .checked_add(edges.len())
                    .ok_or(W16K2Error::ResourceLimit)?;
                a.push(edges);
            }
            actions.push(a);
        }
        nonzeros = nonzeros
            .checked_add(g.off_diagonal.iter().map(Vec::len).sum::<usize>())
            .ok_or(W16K2Error::ResourceLimit)?;
        graph.bytes = resource::<T>(
            graph
                .states
                .len()
                .checked_add(next.len())
                .ok_or(W16K2Error::ResourceLimit)?,
            nonzeros,
            n,
        )?;
        graph.stages.push(Stage {
            generator: g,
            actions,
            dt: elapsed(dates[0], dates[1]),
        });
        current = next;
    }
    let start = graph.states.len();
    let end = start
        .checked_add(current.len())
        .ok_or(W16K2Error::ResourceLimit)?;
    resource::<T>(
        end.checked_add(1).ok_or(W16K2Error::ResourceLimit)?,
        nonzeros,
        n,
    )?;
    graph.layers.push((start..end).collect());
    graph.states.extend(current);
    let mut absorbed = graph.initial.clone();
    absorbed.at = *clock.last().expect("clock");
    absorbed.legal_state = usize::MAX;
    absorbed.inventory.live_bond_units = 0;
    absorbed.inventory.sellable_shares = 0;
    absorbed.inventory.pending.clear();
    absorbed.queue = None;
    graph.states.push(absorbed);
    graph.bytes = resource::<T>(graph.states.len(), nonzeros, n)?;
    Ok(graph)
}

fn clock_for<L: W16K2Law>(
    p: &W16K2Problem<'_, L>,
    n: &W16K2Numerics,
) -> Result<Vec<W16ExchangeInstant>, W16K2Error> {
    let mut end = match p.mandate {
        W16LiquidationMandate::Liquidate { last_decision, .. } => last_decision,
        W16LiquidationMandate::HoldContractual => W16ExchangeInstant {
            date: p
                .base
                .contract
                .event_book
                .events
                .iter()
                .map(|e| e.date)
                .max()
                .unwrap_or(p.base.contract.spec.spec.maturity_date),
            second: CLOSE,
        },
    };
    if matches!(p.mandate, W16LiquidationMandate::HoldContractual) {
        for w in p.conversion_windows {
            end = end
                .max(w.first_sale)
                .max(w.fractional_cash_date)
                .max(w.interest_cash_date);
        }
        for lot in &p.initial.inventory.pending {
            end = end
                .max(lot.first_sale)
                .max(lot.fractional_cash_date)
                .max(lot.interest_cash_date);
        }
    }
    if end < p.initial.at || !instant_valid(end) {
        return Err(invalid("invalid decision horizon"));
    }
    let mut times = BTreeSet::from([p.initial.at, end]);
    for t in p.law.coefficient_knots() {
        if !instant_valid(t) {
            return Err(invalid("invalid financial coefficient knot"));
        }
        if t >= p.initial.at && t <= end {
            times.insert(t);
        }
    }
    let mut dates = BTreeSet::from([p.initial.at.date, end.date]);
    dates.extend(
        p.base
            .contract
            .future_exchange_dates
            .iter()
            .copied()
            .filter(|&d| d >= p.initial.at.date && d <= end.date),
    );
    for d in dates {
        if !p
            .base
            .contract
            .calendar
            .is_business_day(d)
            .map_err(CbPricingError::from)?
        {
            continue;
        }
        w16_profile(p.profiles, d)?;
        for second in [33300, 33900, OPEN, LUNCH, AFTERNOON, REOPEN, CLOSE] {
            let t = W16ExchangeInstant { date: d, second };
            if t >= p.initial.at && t <= end {
                times.insert(t);
            }
        }
        for (start, finish) in [(OPEN, LUNCH), (AFTERNOON, CLOSE)] {
            let mut second = start;
            while second < finish {
                let t = W16ExchangeInstant { date: d, second };
                if t >= p.initial.at && t <= end {
                    times.insert(t);
                }
                second = second
                    .checked_add(n.first_hit_step_seconds)
                    .ok_or(W16K2Error::ResourceLimit)?;
                if times.len() > n.max_live_states {
                    return Err(W16K2Error::ResourceLimit);
                }
            }
        }
    }
    for w in p.conversion_windows {
        for t in [
            w.open,
            w.cutoff,
            w.delivery,
            w.first_sale,
            w.fractional_cash_date,
            w.interest_cash_date,
        ] {
            if t >= p.initial.at && t <= end {
                times.insert(t);
            }
        }
    }
    for lot in &p.initial.inventory.pending {
        for t in [
            lot.delivered_at,
            lot.first_sale,
            lot.fractional_cash_date,
            lot.interest_cash_date,
        ] {
            if t >= p.initial.at && t <= end {
                times.insert(t);
            }
        }
    }
    if let Some(t) = p.initial.bond_state.resume()
        && t >= p.initial.at
        && t <= end
    {
        times.insert(t);
    }
    for h in p.halt_overrides {
        for t in [h.start, h.resume] {
            if t >= p.initial.at && t <= end {
                times.insert(t);
            }
        }
    }
    // Every possible first-hit timer release is a prepared clock node.
    loop {
        let before = times.len();
        for t in times.iter().copied().collect::<Vec<_>>() {
            if (33300..33900).contains(&t.second) || (OPEN..REOPEN).contains(&t.second) {
                let release = halt20_resume(t);
                if release <= end {
                    times.insert(release);
                }
            }
        }
        if times.len() > n.max_live_states {
            return Err(W16K2Error::ResourceLimit);
        }
        if times.len() == before {
            break;
        }
    }
    let mut clock = times.into_iter().collect::<Vec<_>>();
    // An initial zero-time decision is necessary for a same-day T+0 sale/election.
    clock.insert(0, p.initial.at);
    Ok(clock)
}

fn check_share_dates(
    c: &crate::resolve::ResolvedConvertibleBond,
    elected: W16ExchangeInstant,
    delivery: W16ExchangeInstant,
    sale: W16ExchangeInstant,
) -> Result<(), W16K2Error> {
    let lag = c
        .effective_conversion_settlement_lag()
        .map_err(CbPricingError::from)?;
    let advance = |days| {
        c.calendar
            .advance_business_days(elected.date, days)
            .map_err(CbPricingError::from)
    };
    if !c
        .calendar
        .is_business_day(elected.date)
        .map_err(CbPricingError::from)?
        || !c
            .calendar
            .is_business_day(delivery.date)
            .map_err(CbPricingError::from)?
        || !c
            .calendar
            .is_business_day(sale.date)
            .map_err(CbPricingError::from)?
        || delivery.date < advance(lag)?
        || sale.date < advance(1)?
    {
        return Err(invalid("conversion delivery lag or first-sale date"));
    }
    Ok(())
}

fn admit<L: W16K2Law>(p: &W16K2Problem<'_, L>, n: &W16K2Numerics) -> Result<(), W16K2Error> {
    validate_state(p.initial)?;
    for lot in &p.initial.inventory.pending {
        if lot.whole_shares > 0 {
            check_share_dates(
                p.base.contract,
                lot.elected_at,
                lot.delivered_at,
                lot.first_sale,
            )?;
        }
    }
    issue_ticks(p.issue_price_per100)?;
    if p.initial.at.date != p.base.contract.valuation_date
        || p.base.market.valuation_date != p.initial.at.date
        || !uniform_axis(&n.stock_fundamental_nodes)
        || !uniform_axis(&n.bond_fundamental_nodes)
        || n.first_hit_step_seconds == 0
        || !n.uniformization_envelope.is_finite()
        || n.uniformization_envelope <= 0.0
        || !n.poisson_tail_tolerance.is_finite()
        || n.poisson_tail_tolerance <= 0.0
        || n.poisson_tail_tolerance >= 1.0
        || !n.moment_tolerance.is_finite()
        || n.moment_tolerance <= 0.0
        || n.max_uniformization_terms < 2
        || poisson_tail(n.max_uniformization_terms) > n.poisson_tail_tolerance
        || n.max_live_states == 0
        || n.max_live_bytes == 0
        || n.max_nonzeros == 0
    {
        return Err(invalid("invalid W16 domain/numerics"));
    }
    let mut names = BTreeSet::new();
    for c in p.coordinates {
        if c.name.is_empty()
            || !names.insert(c.name.as_str())
            || !c.value.is_finite()
            || !c.bounds.0.is_finite()
            || !c.bounds.1.is_finite()
            || c.bounds.0 > c.value
            || c.value > c.bounds.1
        {
            return Err(invalid("invalid coordinate/domain"));
        }
    }
    for pair in p.profiles.windows(2) {
        if pair[0].through >= pair[1].from {
            return Err(invalid("profile intervals overlap or are unordered"));
        }
    }
    w16_profile(p.profiles, p.initial.at.date)?;
    for h in p.halt_overrides {
        if !instant_valid(h.start) || !instant_valid(h.resume) || h.resume <= h.start {
            return Err(invalid("invalid halt override"));
        }
    }
    for w in p.conversion_windows {
        if [
            w.open,
            w.cutoff,
            w.delivery,
            w.first_sale,
            w.fractional_cash_date,
            w.interest_cash_date,
        ]
        .iter()
        .any(|&t| !instant_valid(t))
            || w.cutoff < w.open
            || w.delivery < w.cutoff
            || w.first_sale < w.delivery
            || w.fractional_cash_date < w.cutoff
            || w.interest_cash_date < w.cutoff
            || !p
                .base
                .contract
                .calendar
                .is_business_day(w.first_sale.date)
                .map_err(CbPricingError::from)?
        {
            return Err(invalid("invalid resolved conversion window"));
        }
        // Ordinary public-CB election is not a listing-day execution privilege.
        if p.base.contract.spec.spec.instrument_class
            == crate::contract::InstrumentClass::PublicOffering
            && w.open.date < p.issue_completion_date.add_months(6, false)
        {
            return Err(unsupported(
                "conversion window before ordinary six-month eligibility",
            ));
        }
    }
    let spec = &p.base.contract.spec.spec;
    if !spec.issuer_calls.is_empty()
        || !spec.holder_puts.is_empty()
        || !spec.corporate_actions.is_empty()
        || !p.base.fixings.is_empty()
        || !p.base.contract.trigger_audit.is_empty()
    {
        return Err(unsupported(
            "notice/history/action/reset topology needs a richer prepared legal chart",
        ));
    }
    if p.initial.inventory.live_bond_units > 0 {
        let c = p.base.contract;
        if c.closed_lifecycle() {
            return Err(invalid("live units for a closed contract"));
        }
        for e in &c.event_book.events {
            let at = W16ExchangeInstant {
                date: e.date,
                second: CLOSE,
            };
            if at <= p.initial.at
                || matches!(p.mandate, W16LiquidationMandate::Liquidate {last_decision,..} if at > last_decision)
            {
                continue;
            }
            match e.kind {
                EventKind::Coupon | EventKind::Redemption => {}
                EventKind::Default if spec.default_terms.policy.deterministic_supported() => {}
                _ => {
                    return Err(unsupported(
                        "live legal event outside fixed execution chart",
                    ));
                }
            }
        }
    }
    p.law.validate(p.coordinates)
}

fn graph_topology<T: Real>(g: &Graph<T>) -> (Vec<usize>, Vec<usize>) {
    let mut offsets = vec![0];
    let mut destinations = Vec::new();
    for stage in &g.stages {
        for row in &stage.generator.off_diagonal {
            destinations.extend(row.iter().map(|&(j, _)| j));
            offsets.push(destinations.len());
        }
        for row in &stage.actions {
            for action in row {
                destinations.extend(action.iter().map(|e| e.target));
                offsets.push(destinations.len());
            }
        }
    }
    (offsets, destinations)
}

pub fn prepare_w16_k2<L: W16K2Law>(
    p: &W16K2Problem<'_, L>,
    n: &W16K2Numerics,
) -> Result<PreparedW16K2, W16K2Error> {
    admit(p, n)?;
    let clock = clock_for(p, n)?;
    let x = p.coordinates.iter().map(|c| c.value).collect::<Vec<_>>();
    let g = build(p, n, &clock, &x, &mut W16K2Work::default())?;
    let (row_offsets, destinations) = graph_topology(&g);
    Ok(PreparedW16K2 {
        clock,
        states: g.states,
        row_offsets,
        destinations,
        domain: p.coordinates.to_vec(),
        numerics: n.clone(),
        layers: g.layers,
        binding: binding(p),
    })
}
fn rebind<L: W16K2Law, T: Real>(
    p: &W16K2Problem<'_, L>,
    prepared: &PreparedW16K2,
    x: &[T],
    work: &mut W16K2Work,
) -> Result<Graph<T>, W16K2Error> {
    admit(p, &prepared.numerics)?;
    if binding(p) != prepared.binding
        || clock_for(p, &prepared.numerics)? != prepared.clock
        || x.len() != prepared.domain.len()
        || p.coordinates.len() != x.len()
        || x.iter()
            .zip(&prepared.domain)
            .any(|(v, c)| !v.all_lanes_finite() || v.val() < c.bounds.0 || v.val() > c.bounds.1)
        || p.coordinates
            .iter()
            .zip(&prepared.domain)
            .any(|(a, b)| a.name != b.name || a.bounds != b.bounds)
    {
        return Err(invalid("prepared structural/domain binding mismatch"));
    }
    resource::<T>(
        prepared.states.len(),
        prepared.destinations.len(),
        &prepared.numerics,
    )?;
    work.started_rollbacks = work
        .started_rollbacks
        .checked_add(1)
        .ok_or(W16K2Error::ResourceLimit)?;
    if work.sparse_products > prepared.numerics.max_transport_work {
        return Err(W16K2Error::ResourceLimit);
    }
    let g = build(p, &prepared.numerics, &prepared.clock, x, work)?;
    work.peak_live_bytes = work.peak_live_bytes.max(g.bytes);
    let (offsets, destinations) = graph_topology(&g);
    if offsets != prepared.row_offsets
        || destinations != prepared.destinations
        || g.states.len() != prepared.states.len()
        || g.states
            .iter()
            .zip(&prepared.states)
            .any(|(a, b)| !same_topology(&scalar_state(a), b))
    {
        return Err(support(
            "parameter update changes prepared discrete topology",
        ));
    }
    Ok(g)
}
fn charge(work: &mut W16K2Work, n: &W16K2Numerics, count: usize) -> Result<(), W16K2Error> {
    let used = work
        .sparse_products
        .checked_add(u64::try_from(count).map_err(|_| W16K2Error::ResourceLimit)?)
        .ok_or(W16K2Error::ResourceLimit)?;
    if used > n.max_transport_work {
        return Err(W16K2Error::ResourceLimit);
    }
    work.sparse_products = used;
    Ok(())
}
fn terminal<T: Real, L>(
    p: &W16K2Problem<'_, L>,
    s: &W16K2State<T>,
) -> Result<W16K2Value<T>, W16K2Error> {
    let bond = if s.inventory.live_bond_units == 0 {
        T::zero()
    } else {
        match p.mandate {
            W16LiquidationMandate::Liquidate {
                residual: W16ResidualMark::Fundamental,
                ..
            } => {
                s.bond_fundamental
                    * (s.inventory.live_bond_units as f64 * p.base.contract.spec.spec.face_per_unit
                        / 100.0)
            }
            W16LiquidationMandate::Liquidate {
                residual: W16ResidualMark::ExecutableBid,
                ..
            } => T::from_f64(
                s.cb_best_bid_ticks.unwrap_or(s.bond_last_ticks) as f64
                    * 0.001
                    * s.inventory.live_bond_units as f64
                    * p.base.contract.spec.spec.face_per_unit
                    / 100.0,
            ),
            W16LiquidationMandate::HoldContractual => {
                return Err(support("live bond remains beyond contractual cash horizon"));
            }
        }
    };
    let profile = w16_profile(p.profiles, s.at.date)?;
    let stock = match p.mandate {
        W16LiquidationMandate::Liquidate {
            residual: W16ResidualMark::ExecutableBid,
            ..
        } => T::from_f64(
            s.stock_last_ticks as f64 * profile.stock_tick.numerator as f64
                / profile.stock_tick.denominator as f64,
        ),
        _ => s.stock_fundamental,
    };
    let mut v = W16K2Value {
        dirty: bond + stock * s.inventory.sellable_shares as f64,
        cash: T::zero(),
    };
    for lot in &s.inventory.pending {
        if s.at < lot.first_sale || s.at < lot.fractional_cash_date || s.at < lot.interest_cash_date
        {
            return Err(support("horizon truncates a frozen pending claim"));
        }
        v = add(
            v,
            W16K2Value {
                dirty: stock * lot.whole_shares as f64 + lot.fractional_cash + lot.interest_cash,
                cash: lot.fractional_cash + lot.interest_cash,
            },
        );
    }
    check_pair(v)?;
    Ok(v)
}
fn run<L: W16K2Law, T: Real>(
    p: &W16K2Problem<'_, L>,
    prepared: &PreparedW16K2,
    x: &[T],
    work: &mut W16K2Work,
) -> Result<(W16K2Evaluation<T>, Graph<T>), W16K2Error> {
    let mut g = rebind(p, prepared, x, work)?;
    let n = &prepared.numerics;
    let mut values = g
        .layers
        .last()
        .expect("layers")
        .iter()
        .map(|&i| terminal(p, &g.states[i]))
        .collect::<Result<Vec<_>, _>>()?;
    let mut selectors = vec![Vec::new(); g.stages.len()];
    for (k, stage) in g.stages.iter().enumerate().rev() {
        work.started_slabs = work
            .started_slabs
            .checked_add(1)
            .ok_or(W16K2Error::ResourceLimit)?;
        let mut next = Vec::with_capacity(stage.actions.len());
        let mut selected = Vec::with_capacity(stage.actions.len());
        for actions in &stage.actions {
            let mut best = None;
            for (index, edges) in actions.iter().enumerate() {
                let v = edges.iter().fold(zero(), |a, e| {
                    add(a, scale(add(values[e.target], e.reward), e.weight))
                });
                check_pair(v)?;
                if let Some((_, old)) = best {
                    let old: W16K2Value<T> = old;
                    if v.dirty.val() == old.dirty.val() {
                        g.boundaries.push(Boundary {
                            reason: W16K2DerivativeReason::ExerciseTie,
                            dirty: v.dirty - old.dirty,
                            cash: v.cash - old.cash,
                        });
                    }
                    if v.dirty.val() > old.dirty.val()
                        || v.dirty.val() == old.dirty.val() && v.cash.val() > old.cash.val()
                    {
                        best = Some((index, v));
                    }
                } else {
                    best = Some((index, v));
                }
            }
            let (i, v) = best.ok_or_else(|| invalid("empty legal action list"))?;
            selected.push(i);
            next.push(v);
        }
        selectors[k] = selected;
        let pieces = (stage.dt * n.uniformization_envelope).ceil().max(1.0) as usize;
        if pieces > n.max_transport_work as usize {
            return Err(W16K2Error::ResourceLimit);
        }
        // Negative discount rates amplify the valuation tail, not probability mass.
        let growth = stage
            .generator
            .discount_rate
            .iter()
            .map(|r| -r.val())
            .fold(0.0, f64::max);
        let step = stage.dt / pieces as f64;
        let valuation_tail = 2.0
            * (growth * step).exp()
            * poisson_tail_at(
                (n.uniformization_envelope + growth) * step,
                n.max_uniformization_terms,
            );
        if valuation_tail > n.poisson_tail_tolerance {
            return Err(support(
                "valuation Poisson tail exceeds the prepared tolerance",
            ));
        }
        for _ in 0..pieces {
            charge(
                work,
                n,
                n.max_uniformization_terms
                    .checked_mul(stage.generator.off_diagonal.len())
                    .ok_or(W16K2Error::ResourceLimit)?,
            )?;
            next = w16_uniformized_value(
                &stage.generator,
                &next,
                stage.dt / pieces as f64,
                n.uniformization_envelope,
                n.max_uniformization_terms,
            )?;
        }
        values = next;
    }
    let initial = &g.initial;
    let first = &g.states[..g.layers[0].len()];
    let mut value = zero();
    for &(i, w) in &g.initial_row {
        value = add(value, scale(values[i], w));
    }
    check_pair(value)?;
    for (axis, query) in [
        (&n.stock_fundamental_nodes, initial.stock_fundamental),
        (&n.bond_fundamental_nodes, initial.bond_fundamental),
    ]
    .into_iter()
    .enumerate()
    {
        let (nodes, query) = query;
        if let Some(knot) = nodes.iter().position(|&v| v == query.val()) {
            let displacement = query - query.val();
            if knot == 0 || knot + 1 == nodes.len() {
                g.boundaries.push(Boundary {
                    reason: W16K2DerivativeReason::NumericalSupport,
                    dirty: displacement,
                    cash: T::zero(),
                });
            } else {
                let sample = |index: usize| -> Result<W16K2Value<T>, W16K2Error> {
                    let mut point = initial.clone();
                    if axis == 0 {
                        point.stock_fundamental = T::from_f64(nodes[index]);
                    } else {
                        point.bond_fundamental = T::from_f64(nodes[index]);
                    }
                    Ok(remap(first, &point, n)?
                        .into_iter()
                        .fold(zero(), |sum, (i, w)| add(sum, scale(values[i], w))))
                };
                let left = sample(knot - 1)?;
                let center = sample(knot)?;
                let right = sample(knot + 1)?;
                let dirty_gap = (right.dirty - center.dirty) / (nodes[knot + 1] - nodes[knot])
                    - (center.dirty - left.dirty) / (nodes[knot] - nodes[knot - 1]);
                let cash_gap = (right.cash - center.cash) / (nodes[knot + 1] - nodes[knot])
                    - (center.cash - left.cash) / (nodes[knot] - nodes[knot - 1]);
                g.boundaries.push(Boundary {
                    reason: W16K2DerivativeReason::InterpolationKnot,
                    dirty: displacement * dirty_gap,
                    cash: displacement * cash_gap,
                });
            }
        }
    }
    let mut reasons = Vec::new();
    for b in &g.boundaries {
        if !reasons.contains(&b.reason) {
            reasons.push(b.reason.clone());
        }
    }
    Ok((
        W16K2Evaluation {
            policy: W16K2Policy {
                selectors_by_slab: selectors,
            },
            value,
            encountered_boundaries: reasons,
        },
        g,
    ))
}
pub fn evaluate_w16_k2<L: W16K2Law, T: Real>(
    p: &W16K2Problem<'_, L>,
    prepared: &PreparedW16K2,
    x: &[T],
    work: &mut W16K2Work,
) -> Result<W16K2Evaluation<T>, W16K2Error> {
    ql_ad::TapeScope::rollback_on_err(|| Ok(run(p, prepared, x, work)?.0))
}

fn stage_forward<T: Real>(
    stage: &Stage<T>,
    selectors: Option<&[usize]>,
    mut mass: Vec<T>,
    targets: usize,
    n: &W16K2Numerics,
    work: &mut W16K2Work,
    record_receipts: bool,
) -> Result<(Vec<T>, T, f64), W16K2Error> {
    work.started_slabs = work
        .started_slabs
        .checked_add(1)
        .ok_or(W16K2Error::ResourceLimit)?;
    let pieces = (stage.dt * n.uniformization_envelope).ceil().max(1.0) as usize;
    let dt = stage.dt / pieces as f64;
    let terms = n.max_uniformization_terms;
    let count = terms
        .checked_mul(stage.actions.len())
        .ok_or(W16K2Error::ResourceLimit)?;
    for _ in 0..pieces {
        charge(work, n, count)?;
        mass = w16_uniformized_forward(
            &stage.generator,
            &mass,
            dt,
            n.uniformization_envelope,
            terms,
        )?;
    }
    let mut out = vec![T::zero(); targets + 1];
    let mut received = T::zero();
    out[targets] = mass[stage.actions.len()];
    for (i, actions) in stage.actions.iter().enumerate() {
        let selected = selectors.map_or(0, |row| row[i]);
        for e in &actions[selected] {
            let moved = mass[i] * e.weight;
            out[e.target] += moved;
            if record_receipts {
                received += moved * e.reward.cash;
            }
        }
    }
    if out.iter().any(|x| !x.all_lanes_finite() || x.val() < 0.0) || !received.all_lanes_finite() {
        return Err(W16K2Error::NonFinite);
    }
    let tail = pieces as f64 * poisson_tail_at(n.uniformization_envelope * dt, terms);
    Ok((out, received, tail))
}

pub fn forward_w16_k2<L: W16K2Law, T: Real>(
    p: &W16K2Problem<'_, L>,
    prepared: &PreparedW16K2,
    x: &[T],
    distribution: &W16K2Distribution<T>,
    policy: Option<&W16K2Policy>,
    slab: usize,
    work: &mut W16K2Work,
) -> Result<W16K2Distribution<T>, W16K2Error> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let g = rebind(p, prepared, x, work)?;
        let stage = g.stages.get(slab).ok_or_else(|| invalid("slab index"))?;
        if distribution.state_indices.len() != distribution.masses.len() {
            return Err(invalid("distribution shape"));
        }
        let n = g.layers[slab].len();
        let mut mass = vec![T::zero(); n + 1];
        // The final prepared state is the explicit absorbing default outcome.
        for (&id, &m) in distribution.state_indices.iter().zip(&distribution.masses) {
            if !m.all_lanes_finite() || m.val() < 0.0 {
                return Err(invalid("invalid mass"));
            }
            let i = if id == prepared.states.len() - 1 {
                n
            } else {
                g.layers[slab]
                    .iter()
                    .position(|&i| i == id)
                    .ok_or_else(|| invalid("state is not in this slab"))?
            };
            mass[i] += m;
        }
        if let Some(pol) = policy
            && (pol.selectors_by_slab.len() != g.stages.len()
                || pol.selectors_by_slab.iter().zip(&g.stages).any(|(row, s)| {
                    row.len() != s.actions.len()
                        || row.iter().zip(&s.actions).any(|(&a, b)| a >= b.len())
                }))
        {
            return Err(invalid("policy shape/admissibility"));
        }
        let (out, _, _) = stage_forward(
            stage,
            policy.map(|p| p.selectors_by_slab[slab].as_slice()),
            mass,
            g.layers[slab + 1].len(),
            &prepared.numerics,
            work,
            false,
        )?;
        let mut indices = g.layers[slab + 1].clone();
        indices.push(prepared.states.len() - 1);
        Ok(W16K2Distribution {
            state_indices: indices,
            masses: out,
        })
    })
}

pub fn price_w16_k2_with_tangents<L: W16K2Law>(
    p: &W16K2Problem<'_, L>,
    prepared: &PreparedW16K2,
    request: &W16K2TangentRequest<'_>,
    work: &mut W16K2Work,
) -> Result<W16K2Report, W16K2Error> {
    let mut seen = BTreeSet::new();
    for &j in request.columns {
        if j >= p.coordinates.len() || !seen.insert(j) {
            return Err(invalid("invalid/duplicate tangent column"));
        }
    }
    let x = p.coordinates.iter().map(|c| c.value).collect::<Vec<_>>();
    let (scalar, g) = run(p, prepared, &x, work)?;
    let measured = measure(p, prepared, &g, &scalar.policy, work)?;
    drop(g);
    let mut sensitivities = Vec::new();
    let mut tangent_mass_errors = Vec::new();
    let mut tangent_moment_errors = Vec::new();
    let mut tangent_adjoint_errors = Vec::new();
    let mut tangent_cash_reward_errors = Vec::new();
    for &column in request.columns {
        let jets = x
            .iter()
            .enumerate()
            .map(|(j, &v)| {
                if j == column {
                    Dual::<1>::variable(v, 0)
                } else {
                    Dual::from_value(v)
                }
            })
            .collect::<Vec<_>>();
        let (result, g) = run(p, prepared, &jets, work)?;
        if result.value.dirty.val.to_bits() != scalar.value.dirty.to_bits()
            || result.value.cash.val.to_bits() != scalar.value.cash.to_bits()
        {
            return Err(W16K2Error::Kernel("seed-dependent primal".into()));
        }
        let m = measure(p, prepared, &g, &scalar.policy, work)?;
        let mut reasons = Vec::new();
        for b in g.boundaries {
            if (b.dirty.d[0] != 0.0 || b.cash.d[0] != 0.0) && !reasons.contains(&b.reason) {
                reasons.push(b.reason);
            }
        }
        let derivative = if reasons.is_empty() {
            reasons.push(W16K2DerivativeReason::Smooth);
            Some(W16K2Value {
                dirty: result.value.dirty.d[0],
                cash: result.value.cash.d[0],
            })
        } else {
            None
        };
        sensitivities.push(W16K2Sensitivity {
            column,
            derivative,
            left: None,
            right: None,
            reasons,
        });
        tangent_mass_errors.push(m.mass_gaps.iter().map(|v| v.d[0].abs()).fold(0.0, f64::max));
        tangent_moment_errors.push(m.gaps.map(|v| v.d[0].abs()));
        tangent_adjoint_errors.push(m.gaps.iter().map(|v| v.d[0].abs()).fold(0.0, f64::max));
        tangent_cash_reward_errors.push(m.reward.d[0].abs());
    }
    let diagnostics = W16K2Diagnostics {
        max_mass_error: measured
            .mass_gaps
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0, f64::max),
        minimum_weight: measured.minimum,
        live_default_terminated_mass: measured.classified,
        realized_moment_errors: measured.gaps.map(f64::abs),
        tangent_mass_errors,
        tangent_moment_errors,
        adjoint_error: measured
            .gaps
            .iter()
            .copied()
            .map(f64::abs)
            .fold(0.0, f64::max),
        tangent_adjoint_errors,
        execution_band_effect: measured.band,
        numerical_leakage: measured.leakage.abs(),
        poisson_tail_bound: measured.tail,
        tail_moment_error: 2.0
            * measured.tail
            * prepared
                .states
                .iter()
                .map(|s| s.stock_fundamental.max(s.bond_fundamental))
                .fold(1.0, f64::max),
        pre_correction_cash_ordering_error: (scalar.value.cash - scalar.value.dirty)
            .max(-scalar.value.cash)
            .max(0.0),
        cash_reward_error: measured.reward.abs(),
        tangent_cash_reward_errors,
        first_hit_step_seconds: prepared.numerics.first_hit_step_seconds,
        first_sale: p
            .conversion_windows
            .iter()
            .map(|w| w.first_sale)
            .chain(p.initial.inventory.pending.iter().map(|lot| lot.first_sale))
            .min(),
    };
    Ok(W16K2Report {
        policy: scalar.policy,
        value: scalar.value,
        sensitivities,
        diagnostics,
    })
}
fn poisson_tail(terms: usize) -> f64 {
    poisson_tail_at(1.0, terms)
}
fn poisson_tail_at(mean: f64, terms: usize) -> f64 {
    if terms as f64 <= mean {
        return f64::INFINITY;
    }
    let mut p = (-mean).exp();
    for k in 1..terms {
        p *= mean / k as f64;
        if p == 0. {
            return 0.;
        }
    }
    p / (1.0 - mean / terms as f64)
}

/// Named affine coefficient loadings for the small dated joint-law model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum W16LawParameter {
    StockReturn,
    BondReturn,
    StockVolatility,
    BondVolatility,
    Correlation,
    JumpIntensity,
    Rate,
    LiveHazard,
    PendingHazard,
    EquityHazard,
    LiquiditySpread,
    PendingBorrow,
    LiveRecovery,
    PendingRecovery,
    Spot,
    BondSpot,
    ConversionPrice,
    JumpWeight(usize),
    StockJump(usize),
    BondJump(usize),
    ExecutionWeight(W16ExecutionAction, usize),
}
#[derive(Clone, Debug)]
pub struct W16LawLoading {
    pub column: usize,
    pub parameter: W16LawParameter,
    pub amount: f64,
}
#[derive(Clone, Debug)]
pub struct W16DatedJointRow {
    pub from: W16ExchangeInstant,
    pub through: W16ExchangeInstant,
    pub regime: W15SessionRegime,
    pub liquidity_state: usize,
    /// Log drifts here are interpreted as uncompensated arithmetic returns.
    pub coefficients: W16K2Coefficients<f64>,
    pub jumps: Vec<W16K2JumpAtom<f64>>,
    pub executions: [Vec<W16ExecutionAtom<f64>>; 3],
}
/// Fixed/fallback-book model. Integer depths are atom outcomes, not differentiable quantities.
#[derive(Clone, Debug)]
pub struct W16DatedJointLaw {
    pub rows: Vec<W16DatedJointRow>,
    pub loadings: Vec<W16LawLoading>,
    /// Absorbing fundamental boundaries: volatility and return taper continuously to zero.
    pub fundamental_bounds: [(f64, f64); 2],
}
impl W16DatedJointLaw {
    fn check_coordinates<T: Real>(&self, x: &[T]) -> Result<(), W16K2Error> {
        if self
            .loadings
            .iter()
            .any(|l| !l.amount.is_finite() || x.get(l.column).is_none_or(|v| !v.all_lanes_finite()))
        {
            return Err(invalid("law coordinate shape or value"));
        }
        Ok(())
    }
    fn row<T: Real>(&self, s: &W16K2State<T>, x: &[T]) -> Result<&W16DatedJointRow, W16K2Error> {
        self.check_coordinates(x)?;
        let mut matches = self.rows.iter().filter(|r| {
            r.from <= s.at
                && s.at <= r.through
                && r.regime == s.stock_regime
                && r.liquidity_state == s.liquidity_state
        });
        let row = matches
            .next()
            .ok_or_else(|| unsupported("uncovered dated joint-law state"))?;
        if matches.next().is_some() {
            return Err(invalid("overlapping dated joint-law rows"));
        }
        Ok(row)
    }
    fn parameter<T: Real>(&self, value: f64, parameter: W16LawParameter, x: &[T]) -> T {
        self.loadings
            .iter()
            .filter(|l| l.parameter == parameter)
            .fold(T::from_f64(value), |v, l| v + x[l.column] * l.amount)
    }
}
impl W16K2Law for W16DatedJointLaw {
    fn coefficient_knots(&self) -> Vec<W16ExchangeInstant> {
        self.rows.iter().map(|r| r.from).collect()
    }
    fn validate(&self, domain: &[W16K2Coordinate]) -> Result<(), W16K2Error> {
        if self.rows.is_empty()
            || self
                .rows
                .iter()
                .any(|r| !instant_valid(r.from) || !instant_valid(r.through) || r.through < r.from)
            || self
                .fundamental_bounds
                .iter()
                .any(|&(a, b)| !a.is_finite() || !b.is_finite() || a <= 0.0 || a >= b)
            || self
                .loadings
                .iter()
                .any(|l| l.column >= domain.len() || !l.amount.is_finite())
        {
            return Err(invalid("invalid dated joint law"));
        }
        for l in &self.loadings {
            for r in &self.rows {
                let bad = match l.parameter {
                    W16LawParameter::JumpWeight(i)
                    | W16LawParameter::StockJump(i)
                    | W16LawParameter::BondJump(i) => i >= r.jumps.len(),
                    W16LawParameter::ExecutionWeight(a, i) => {
                        i >= r.executions[action_index(a)].len()
                    }
                    _ => false,
                };
                if bad {
                    return Err(invalid("law loading atom selector"));
                }
            }
        }
        Ok(())
    }
    fn inputs<T: Real>(
        &self,
        base: &CbVwapRollingResetProblem<'_>,
        initial: &W16K2State<f64>,
        x: &[T],
    ) -> Result<(W16K2State<T>, Vec<W16K2FixingInputs<T>>), W16K2Error> {
        self.check_coordinates(x)?;
        let mut s = map_state(initial);
        s.stock_fundamental = self.parameter(initial.stock_fundamental, W16LawParameter::Spot, x);
        s.bond_fundamental = self.parameter(initial.bond_fundamental, W16LawParameter::BondSpot, x);
        s.conversion_price = self.parameter(
            initial.conversion_price,
            W16LawParameter::ConversionPrice,
            x,
        );
        if !base.fixings.is_empty() {
            return Err(unsupported("dated fixture has no rolling fixing input map"));
        }
        Ok((s, Vec::new()))
    }
    fn coefficients<T: Real>(
        &self,
        s: &W16K2State<T>,
        x: &[T],
    ) -> Result<W16K2Coefficients<T>, W16K2Error> {
        use W16LawParameter::*;
        let r = &self.row(s, x)?.coefficients;
        let taper = |v: T, (lo, hi): (f64, f64)| {
            (v - lo) * (T::from_f64(hi) - v) * (4.0 / (hi - lo).powi(2))
        };
        let a = taper(s.stock_fundamental, self.fundamental_bounds[0]);
        let b = taper(s.bond_fundamental, self.fundamental_bounds[1]);
        let sv = self.parameter(r.stock_volatility, StockVolatility, x) * a;
        let bv = self.parameter(r.bond_volatility, BondVolatility, x) * b;
        Ok(W16K2Coefficients {
            stock_log_drift: self.parameter(r.stock_log_drift, StockReturn, x) * a - sv * sv * 0.5,
            bond_log_drift: self.parameter(r.bond_log_drift, BondReturn, x) * b - bv * bv * 0.5,
            stock_volatility: sv,
            bond_volatility: bv,
            correlation: self.parameter(r.correlation, Correlation, x),
            jump_intensity: self.parameter(r.jump_intensity, JumpIntensity, x),
            rate: self.parameter(r.rate, Rate, x),
            live_hazard: self.parameter(r.live_hazard, LiveHazard, x),
            pending_hazard: self.parameter(r.pending_hazard, PendingHazard, x),
            delivered_equity_hazard: self.parameter(r.delivered_equity_hazard, EquityHazard, x),
            live_recovery: W16K2Value {
                dirty: self.parameter(r.live_recovery.dirty, LiveRecovery, x),
                cash: self.parameter(r.live_recovery.cash, LiveRecovery, x),
            },
            pending_recovery: W16K2Value {
                dirty: self.parameter(r.pending_recovery.dirty, PendingRecovery, x),
                cash: self.parameter(r.pending_recovery.cash, PendingRecovery, x),
            },
            liquidity_spread: self.parameter(r.liquidity_spread, LiquiditySpread, x),
            pending_borrow: self.parameter(r.pending_borrow, PendingBorrow, x),
            stock_volume_rate: T::from_f64(r.stock_volume_rate),
        })
    }
    fn jumps<T: Real>(
        &self,
        s: &W16K2State<T>,
        x: &[T],
    ) -> Result<Vec<W16K2JumpAtom<T>>, W16K2Error> {
        Ok(self
            .row(s, x)?
            .jumps
            .iter()
            .enumerate()
            .map(|(i, j)| W16K2JumpAtom {
                probability: self.parameter(j.probability, W16LawParameter::JumpWeight(i), x),
                stock_multiplier: self.parameter(
                    j.stock_multiplier,
                    W16LawParameter::StockJump(i),
                    x,
                ),
                bond_multiplier: self.parameter(j.bond_multiplier, W16LawParameter::BondJump(i), x),
                stock_regime: j.stock_regime,
                next_liquidity_state: j.next_liquidity_state,
            })
            .collect())
    }
    fn executions<T: Real>(
        &self,
        s: &W16K2State<T>,
        x: &[T],
        action: W16ExecutionAction,
    ) -> Result<Vec<W16ExecutionAtom<T>>, W16K2Error> {
        Ok(self.row(s, x)?.executions[action_index(action)]
            .iter()
            .enumerate()
            .map(|(i, a)| W16ExecutionAtom {
                probability: self.parameter(
                    a.probability,
                    W16LawParameter::ExecutionWeight(action, i),
                    x,
                ),
                stock_price_ticks: a.stock_price_ticks,
                bond_price_ticks: a.bond_price_ticks,
                stock_contra_shares: a.stock_contra_shares,
                ahead_cancellations: a.ahead_cancellations,
                filled_bond_units: if action == W16ExecutionAction::SellBond {
                    a.filled_bond_units.min(s.inventory.live_bond_units)
                } else {
                    0
                },
                stock_matched_volume: a.stock_matched_volume,
                bond_matched_units: a.bond_matched_units,
                next_liquidity_state: a.next_liquidity_state,
                fee_cash: T::from_f64(a.fee_cash),
            })
            .collect())
    }
}
fn action_index(a: W16ExecutionAction) -> usize {
    match a {
        W16ExecutionAction::ObserveMarket => 0,
        W16ExecutionAction::SellBond => 1,
        W16ExecutionAction::SellStock => 2,
    }
}

fn observables<T: Real>(s: &W16K2State<T>, profile: &W16DatedVenueProfile) -> [T; 10] {
    [
        T::one(),
        s.stock_fundamental,
        s.bond_fundamental,
        T::from_f64(
            s.stock_last_ticks as f64 * profile.stock_tick.numerator as f64
                / profile.stock_tick.denominator as f64,
        ),
        T::from_f64(s.bond_last_ticks as f64 * 0.001),
        s.accumulators[0],
        s.accumulators[1],
        s.accumulators[2],
        s.accumulators[3],
        T::from_f64(
            s.inventory.sellable_shares as f64
                + s.inventory
                    .pending
                    .iter()
                    .map(|p| p.whole_shares as f64)
                    .sum::<f64>(),
        ),
    ]
}
struct Measurements<T> {
    gaps: [T; 10],
    mass_gaps: Vec<T>,
    minimum: f64,
    classified: [T; 3],
    band: T,
    leakage: T,
    reward: T,
    tail: f64,
}
fn measure<L: W16K2Law, T: Real>(
    p: &W16K2Problem<'_, L>,
    prepared: &PreparedW16K2,
    g: &Graph<T>,
    policy: &W16K2Policy,
    work: &mut W16K2Work,
) -> Result<Measurements<T>, W16K2Error> {
    let n = &prepared.numerics;
    let first = &g.states[..g.layers[0].len()];
    let initial_row = &g.initial_row;
    let mut mass = vec![T::zero(); first.len() + 1];
    let mut realized = T::zero();
    for &(i, w) in initial_row {
        mass[i] += w;
        realized += w * first[i].stock_fundamental;
    }
    let leakage = realized - g.initial.stock_fundamental;
    let mut minimum = 1.0_f64;
    let mut mass_gaps = Vec::new();
    let mut reward = T::zero();
    let mut tail = 0.0;
    for (k, stage) in g.stages.iter().enumerate() {
        let (next, receipts, slab_tail) = stage_forward(
            stage,
            Some(&policy.selectors_by_slab[k]),
            mass,
            g.layers[k + 1].len(),
            n,
            work,
            true,
        )?;
        reward += receipts;
        tail += slab_tail;
        minimum = next.iter().fold(minimum, |a, b| a.min(b.val()));
        mass_gaps.push(next.iter().copied().fold(T::zero(), |a, b| a + b) - T::one());
        mass = next;
    }
    let final_indices = g.layers.last().expect("final layer");
    let mut moments = [T::zero(); 10];
    let mut classified = [T::zero(); 3];
    let mut values = Vec::with_capacity(final_indices.len());
    for (&i, &m) in final_indices.iter().zip(&mass) {
        let s = &g.states[i];
        let f = observables(s, w16_profile(p.profiles, s.at.date)?);
        let mut terminal = [T::zero(); 11];
        terminal[..10].copy_from_slice(&f);
        values.push(terminal);
        for (v, a) in moments.iter_mut().zip(f) {
            *v += m * a;
        }
        let bucket = usize::from(
            s.inventory.live_bond_units == 0
                && s.inventory.sellable_shares == 0
                && s.inventory.pending.is_empty(),
        ) * 2;
        classified[bucket] += m;
    }
    classified[1] = mass[mass.len() - 1];
    moments[0] += classified[1];
    // The eleventh column is a backward claim on actual execution and
    // settlement cash. Compare it with the receipts accumulated forward.
    let mut default = [T::zero(); 11];
    default[0] = T::one();
    for (k, stage) in g.stages.iter().enumerate().rev() {
        let mut continuation = Vec::with_capacity(stage.actions.len());
        for (i, actions) in stage.actions.iter().enumerate() {
            let mut total = [T::zero(); 11];
            for e in &actions[policy.selectors_by_slab[k][i]] {
                let mut payoff = values[e.target];
                payoff[10] += e.reward.dirty;
                for (s, x) in total.iter_mut().zip(payoff) {
                    *s += x * e.weight;
                }
            }
            continuation.push(total);
        }
        let pieces = (stage.dt * n.uniformization_envelope).ceil().max(1.0) as usize;
        let dt = stage.dt / pieces as f64;
        let count = n
            .max_uniformization_terms
            .checked_mul(continuation.len())
            .and_then(|v| v.checked_mul(11))
            .ok_or(W16K2Error::ResourceLimit)?;
        let weights =
            short_poisson_weights(dt, n.uniformization_envelope, n.max_uniformization_terms)?;
        for _ in 0..pieces {
            charge(work, n, count)?;
            continuation = backward_columns(
                &stage.generator,
                continuation,
                &weights,
                n.uniformization_envelope,
                false,
                |_| default,
            )?;
        }
        values = continuation;
    }
    let backward = |j: usize| {
        initial_row
            .iter()
            .fold(T::zero(), |sum, &(i, w)| sum + w * values[i][j])
    };
    let gaps = std::array::from_fn(|j| backward(j) - moments[j]);
    reward -= backward(10);
    if !reward.all_lanes_finite() || gaps.iter().any(|x| !x.all_lanes_finite()) {
        return Err(W16K2Error::NonFinite);
    }
    Ok(Measurements {
        gaps,
        mass_gaps,
        minimum,
        classified,
        band: moments[1] - moments[3],
        leakage,
        reward,
        tail,
    })
}

/// Inspect the same live generator used by a prepared slab. Destination indices
/// are local to the returned state-ID vector; default intensities are separate.
pub fn w16_k2_generator<L: W16K2Law, T: Real>(
    problem: &W16K2Problem<'_, L>,
    prepared: &PreparedW16K2,
    x: &[T],
    slab: usize,
    work: &mut W16K2Work,
) -> Result<(Vec<usize>, W16SparseGenerator<T>), W16K2Error> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let graph = rebind(problem, prepared, x, work)?;
        let ids = graph
            .layers
            .get(slab)
            .ok_or_else(|| invalid("generator slab index"))?
            .clone();
        let stage = graph
            .stages
            .into_iter()
            .nth(slab)
            .ok_or_else(|| invalid("generator slab index"))?;
        Ok((ids, stage.generator))
    })
}

/// Certify full second-order branch agreement, including mixed and cash jets.
/// A generic evaluation alone returns selected-policy jets at a tie.
pub fn evaluate_w16_k2_second_order<L: W16K2Law, const N: usize>(
    problem: &W16K2Problem<'_, L>,
    prepared: &PreparedW16K2,
    x: &[ql_ad::Dual2<N>],
    work: &mut W16K2Work,
) -> Result<W16K2Evaluation<ql_ad::Dual2<N>>, W16K2Error> {
    let (value, graph) = run(problem, prepared, x, work)?;
    for boundary in graph.boundaries {
        let disagrees = |v: ql_ad::Dual2<N>| {
            v.d1.iter().any(|&d| d != 0.0) || v.d2.iter().flatten().any(|&d| d != 0.0)
        };
        if disagrees(boundary.dirty)
            || disagrees(boundary.cash)
            || boundary.reason == W16K2DerivativeReason::ExerciseTie && boundary.cash.val != 0.0
        {
            return Err(unsupported("second-order branch jets do not agree"));
        }
    }
    Ok(value)
}

pub type BondHaltQueuePideError = W16K2Error;
pub type BondHaltExchangeInstant = W16ExchangeInstant;
pub type BondHaltDatedVenueProfile = W16DatedVenueProfile;
pub type BondHaltExecutionAction = W16ExecutionAction;
pub type BondHaltExecutionAtom<T> = W16ExecutionAtom<T>;
pub type BondHaltQueuePideFixingInputs<T> = W16K2FixingInputs<T>;
pub type BondHaltQueuePideCoefficients<T> = W16K2Coefficients<T>;
pub type BondHaltQueuePideJumpAtom<T> = W16K2JumpAtom<T>;
pub use self::W16K2Law as BondHaltQueuePideLaw;
pub type BondHaltQueueProblem<'a, L> = W16K2Problem<'a, L>;
pub type PreparedBondHaltQueuePide = PreparedW16K2;
pub type BondHaltQueuePideState<T> = W16K2State<T>;
pub type BondHaltQueuePideCoordinate = W16K2Coordinate;
pub type BondHaltQueuePideValue<T> = W16K2Value<T>;
pub type BondHaltQueuePideNumerics = W16K2Numerics;
pub type BondHaltQueuePideWork = W16K2Work;
pub type BondHaltQueuePideDiagnostics = W16K2Diagnostics;
pub type BondHaltQueuePidePolicy = W16K2Policy;
pub type BondHaltQueuePideEvaluation<T> = W16K2Evaluation<T>;
pub type BondHaltQueuePideTangentRequest<'a> = W16K2TangentRequest<'a>;
pub type BondHaltQueuePideSensitivity = W16K2Sensitivity;
pub type BondHaltQueuePideReport = W16K2Report;
pub type BondHaltQueuePideDistribution<T> = W16K2Distribution<T>;

pub use self::evaluate_w16_k2 as evaluate_bond_halt_queue_pide;
pub use self::evaluate_w16_k2_second_order as evaluate_bond_halt_queue_second_order;
pub use self::forward_w16_k2 as forward_bond_halt_queue;
pub use self::prepare_w16_k2 as prepare_bond_halt_queue_pide;
pub use self::price_w16_k2_with_tangents as price_bond_halt_queue_with_tangents;
