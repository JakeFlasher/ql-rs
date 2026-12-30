//! Clause lifecycle boundaries, put-protection window and reset games, call redemption risk, downward-reset games, final trading days and settlement timelines, and conversion share supply-shock feedback spirals.

use super::{
    CbAnalyticsContext, accrued_interest_per_100, evaluate_cb_unified_contract_analytics_bridge,
    parity_per_100,
};
use crate::analytics::common::{
    all_finite, analytics_spot, barrier_probabilities, reported_call, upcoming_events,
};
use crate::contract::{HolderPutWindow, IssuerCallWindow, ResetRule};
use crate::errors::CbPricingError;
use crate::events::EventKind;
use crate::market::ConvertibleMarketSnapshot;
use crate::resolve::{ClauseOwner, ResolvedConvertibleBond, clause_owner, frozen_clause_active};
use crate::risk::cash_to_per_100;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CbPutWindowGameSpec {
    pub spot_price: f64,
    pub current_conversion_price: f64,
    pub audited_bps_floor: f64,
    pub sma20_stock_price: f64,
    pub prev_day_avg_stock_price: f64,
    pub remaining_maturity_years: f64,
    pub put_window_start_remaining_years: f64,
    pub put_trigger_ratio: f64,
    pub put_price_dirty: f64,
    pub straight_bond_floor_value: f64,
    pub stock_volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub outstanding_par_cny: f64,
    pub issuer_unrestricted_cash_cny: f64,
    pub already_accumulated_below_put_days: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CbPutWindowGameReport {
    pub in_active_put_protection_window: bool,
    pub years_until_put_window_opens: f64,
    pub put_trigger_stock_price: f64,
    pub current_conversion_parity: f64,
    pub first_passage_put_touch_probability: f64,
    pub effective_put_trigger_probability: f64,
    pub statutory_reset_floor_conversion_price: f64,
    pub post_max_reset_conversion_parity: f64,
    pub is_bps_trapped_in_put_zone: bool,
    pub issuer_cash_shortfall_ratio: f64,
    pub issuer_proactive_reset_probability: f64,
    pub expected_put_or_reset_floor_value: f64,
}

/// Evaluate the conditional put window and the issuer's reset-versus-payout
/// game under a first-passage stock-price barrier model.
pub fn evaluate_cb_put_protection_window_and_reset_game(
    spec: &CbPutWindowGameSpec,
) -> Result<CbPutWindowGameReport, crate::errors::CcbError> {
    let floating_values = [
        spec.spot_price,
        spec.current_conversion_price,
        spec.audited_bps_floor,
        spec.sma20_stock_price,
        spec.prev_day_avg_stock_price,
        spec.remaining_maturity_years,
        spec.put_window_start_remaining_years,
        spec.put_trigger_ratio,
        spec.put_price_dirty,
        spec.straight_bond_floor_value,
        spec.stock_volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.outstanding_par_cny,
        spec.issuer_unrestricted_cash_cny,
    ];
    if !all_finite(&floating_values) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "put-window game values must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.current_conversion_price <= 0.0
        || spec.audited_bps_floor <= 0.0
        || spec.sma20_stock_price <= 0.0
        || spec.prev_day_avg_stock_price <= 0.0
        || spec.remaining_maturity_years <= 0.0
        || spec.remaining_maturity_years > 10.0
        || spec.put_window_start_remaining_years <= 0.0
        || spec.put_window_start_remaining_years > 6.0
        || spec.put_trigger_ratio <= 0.40
        || spec.put_trigger_ratio >= 1.0
        || spec.put_price_dirty <= 80.0
        || spec.straight_bond_floor_value <= 0.0
        || spec.stock_volatility <= 0.0
        || spec.stock_volatility >= 3.0
        || spec.outstanding_par_cny <= 0.0
        || spec.issuer_unrestricted_cash_cny < 0.0
        || spec.already_accumulated_below_put_days > 30
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "put-window game values violate domain constraints".into(),
        ));
    }

    let in_active_put_protection_window =
        spec.remaining_maturity_years <= spec.put_window_start_remaining_years;
    let years_until_put_window_opens =
        (spec.remaining_maturity_years - spec.put_window_start_remaining_years).max(0.0);
    let put_trigger_stock_price = spec.put_trigger_ratio * spec.current_conversion_price;
    let current_conversion_parity = 100.0 * spec.spot_price / spec.current_conversion_price;
    let distance = ql_math::scaled_math::log_ratio(spec.spot_price, put_trigger_stock_price);
    let drift = spec.risk_free_rate
        - spec.dividend_yield
        - 0.5 * spec.stock_volatility * spec.stock_volatility;
    let (_, first_passage_put_touch_probability, _) = barrier_probabilities(
        distance,
        drift,
        spec.stock_volatility,
        spec.remaining_maturity_years,
    )
    .map_err(|_| {
        CbPricingError::InvalidRequest("first-passage barrier inputs are non-finite".into())
    })?;
    let window_discount = (-0.5 * years_until_put_window_opens).exp();
    let accumulation_progress =
        (spec.already_accumulated_below_put_days as f64 / 30.0).clamp(0.0, 1.0);
    let thirty_day_dwell_factor = 0.65 + 0.35 * accumulation_progress;
    let effective_put_trigger_probability =
        (first_passage_put_touch_probability * window_discount * thirty_day_dwell_factor)
            .clamp(0.0, 1.0);
    let statutory_reset_floor_conversion_price = spec
        .audited_bps_floor
        .max(spec.sma20_stock_price.max(spec.prev_day_avg_stock_price));
    let post_max_reset_conversion_parity =
        100.0 * spec.spot_price / statutory_reset_floor_conversion_price;
    let is_bps_trapped_in_put_zone =
        post_max_reset_conversion_parity <= 100.0 * spec.put_trigger_ratio * 1.05;
    let issuer_cash_shortfall_ratio =
        ((spec.outstanding_par_cny - spec.issuer_unrestricted_cash_cny) / spec.outstanding_par_cny)
            .clamp(0.0, 1.0);
    let reset_effectiveness = if is_bps_trapped_in_put_zone {
        0.25
    } else {
        1.0
    };
    let issuer_proactive_reset_probability = (effective_put_trigger_probability
        * (0.40 + 0.60 * issuer_cash_shortfall_ratio)
        * reset_effectiveness)
        .clamp(0.0, 1.0);
    let put_present_value =
        spec.put_price_dirty * (-spec.risk_free_rate * years_until_put_window_opens).exp();
    let reset_package_value =
        post_max_reset_conversion_parity.max(spec.straight_bond_floor_value) + 8.0;
    let expected_put_or_reset_floor_value = (1.0 - effective_put_trigger_probability)
        * spec
            .straight_bond_floor_value
            .max(current_conversion_parity)
        + effective_put_trigger_probability
            * (issuer_proactive_reset_probability * reset_package_value
                + (1.0 - issuer_proactive_reset_probability) * put_present_value);
    let report = CbPutWindowGameReport {
        in_active_put_protection_window,
        years_until_put_window_opens,
        put_trigger_stock_price,
        current_conversion_parity,
        first_passage_put_touch_probability,
        effective_put_trigger_probability,
        statutory_reset_floor_conversion_price,
        post_max_reset_conversion_parity,
        is_bps_trapped_in_put_zone,
        issuer_cash_shortfall_ratio,
        issuer_proactive_reset_probability,
        expected_put_or_reset_floor_value,
    };
    if [
        report.years_until_put_window_opens,
        report.put_trigger_stock_price,
        report.current_conversion_parity,
        report.first_passage_put_touch_probability,
        report.effective_put_trigger_probability,
        report.statutory_reset_floor_conversion_price,
        report.post_max_reset_conversion_parity,
        report.issuer_cash_shortfall_ratio,
        report.issuer_proactive_reset_probability,
        report.expected_put_or_reset_floor_value,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "put-window game report is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Issuer action suggested by the current Chinese convertible-bond clause
/// state.  The action is deliberately descriptive: it does not mutate the
/// resolved contract or approve a corporate action.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbIssuerClauseAction {
    ForceCallRedemption,
    ResetToDefendPut,
    PreparePutCashOutflow,
    ProactiveResetForEquityConversion,
    HoldAndObserve,
}

/// Point-in-time lifecycle boundaries and put-defence feasibility report.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbClauseLifecycleReport {
    pub days_to_conversion_open: i32,
    pub conversion_open: bool,
    pub days_to_call_window: Option<i32>,
    pub call_trigger_spot: Option<f64>,
    pub spot_distance_to_call_pct: Option<f64>,
    pub days_to_reset_window: Option<i32>,
    pub reset_trigger_spot: Option<f64>,
    pub spot_distance_to_reset_pct: Option<f64>,
    pub days_to_put_window: Option<i32>,
    pub put_trigger_spot: Option<f64>,
    pub effective_put_price_100: Option<f64>,
    pub put_defense_target_conversion_price: Option<f64>,
    pub csrc_statutory_floor: f64,
    pub put_defense_feasible_above_csrc_floor: Option<bool>,
    pub issuer_optimal_action: CbIssuerClauseAction,
}

#[derive(Default)]
struct UpcomingClauses<'a> {
    call: Option<(i32, &'a IssuerCallWindow)>,
    put: Option<(i32, &'a HolderPutWindow, f64)>,
    reset: Option<(i32, &'a ResetRule)>,
}

fn upcoming_clauses(
    contract: &ResolvedConvertibleBond,
) -> Result<UpcomingClauses<'_>, CbPricingError> {
    let spec = &contract.spec.spec;
    let mut next = UpcomingClauses::default();
    for event in upcoming_events(contract) {
        let needed = match event.kind {
            EventKind::IssuerCall { .. } => next.call.is_none(),
            EventKind::HolderPut { .. } => next.put.is_none(),
            EventKind::Reset { .. } => next.reset.is_none(),
            _ => false,
        };
        if !needed {
            continue;
        }
        let days = event.date - contract.valuation_date;
        match clause_owner(contract, event)? {
            ClauseOwner::Call(i) => next.call = spec.issuer_calls.get(i).map(|call| (days, call)),
            ClauseOwner::Put(i) => {
                next.put = spec
                    .holder_puts
                    .get(i)
                    .map(|put| (days, put, event.cash_amount))
            }
            ClauseOwner::Reset(i) => next.reset = spec.resets.get(i).map(|reset| (days, reset)),
        }
    }
    Ok(next)
}

// Parity per 100 times the prevailing conversion price. A reset scales the
// existing share entitlement and preserves independently quoted ratios.
fn parity_times_strike(contract: &ResolvedConvertibleBond, spot: f64) -> f64 {
    let face = contract.spec.spec.face_per_unit;
    100. * spot * (contract.state.conversion_ratio / (face / contract.state.conversion_price))
}

/// Evaluate conversion, call, reset, and put boundaries together with the
/// issuer's deterministic put-defence decision rule. Each boundary uses the
/// next eligible exchange date. Trigger tests use the current spot as a proxy
/// for prospective observations, without replaying the full qualifying window.
pub fn evaluate_cb_clause_lifecycle_boundaries(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    ma20_spot: f64,
    prev_close: f64,
    audited_bps: f64,
    par_floor: f64,
    put_defense_horizon_days: u32,
) -> Result<CbClauseLifecycleReport, crate::errors::CbPricingError> {
    let spot = analytics_spot(market);
    if !spot.is_finite()
        || spot <= 0.0
        || !ma20_spot.is_finite()
        || ma20_spot <= 0.0
        || !prev_close.is_finite()
        || prev_close <= 0.0
        || !audited_bps.is_finite()
        || audited_bps < 0.0
        || !par_floor.is_finite()
        || par_floor < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "clause-lifecycle market and statutory inputs are outside their finite domain".into(),
        ));
    }
    let valuation_date = contract.valuation_date;
    let days_to_conversion_open =
        (contract.spec.spec.conversion.window_start - valuation_date).max(0);
    let conversion_open = contract.conversion_is_available(valuation_date);
    let conv_price = contract.state.conversion_price;

    let next = upcoming_clauses(contract)?;
    let days_to_call_window = next.call.map(|(days, _)| days);
    let call_trigger = next.call.and_then(|(_, call)| call.trigger);
    let call_trigger_spot = call_trigger.map(|rule| rule.threshold * conv_price);
    let spot_distance_to_call_pct = call_trigger_spot.map(|call_spot| (call_spot - spot) / spot);
    let days_to_reset_window = next.reset.map(|(days, _)| days);
    let reset_trigger = next.reset.and_then(|(_, reset)| reset.trigger);
    let reset_trigger_spot = reset_trigger.map(|rule| rule.threshold * conv_price);
    let spot_distance_to_reset_pct =
        reset_trigger_spot.map(|reset_spot| (spot - reset_spot) / spot);
    let days_to_put_window = next.put.map(|(days, _, _)| days);
    let put_trigger = next.put.and_then(|(_, put, _)| put.trigger);
    let put_trigger_spot = put_trigger.map(|rule| rule.threshold * conv_price);
    // The resolved exercise ledger includes the scheduled balance and clean accrual.
    let effective_put_price_100 = next
        .put
        .map(|(_, _, amount)| cash_to_per_100(contract, amount));
    let put_defense_target_conversion_price = effective_put_price_100.map(|put_100| {
        let parity_limit = parity_times_strike(contract, spot) / put_100;
        put_trigger.map_or(parity_limit, |rule| parity_limit.min(spot / rule.threshold))
    });
    let csrc_statutory_floor = ma20_spot.max(prev_close).max(audited_bps).max(par_floor);
    let put_defense_feasible_above_csrc_floor =
        put_defense_target_conversion_price.map(|target| target >= csrc_statutory_floor);

    let call_ready = days_to_call_window == Some(0)
        && call_trigger.is_none_or(|rule| rule.qualifies(spot, conv_price));
    let parity_100 = parity_per_100(
        contract.state.conversion_ratio,
        contract.spec.spec.face_per_unit,
        spot,
    );
    if !parity_100.is_finite()
        || ![
            call_trigger_spot,
            spot_distance_to_call_pct,
            reset_trigger_spot,
            spot_distance_to_reset_pct,
            put_trigger_spot,
            effective_put_price_100,
            put_defense_target_conversion_price,
        ]
        .into_iter()
        .flatten()
        .all(f64::is_finite)
    {
        return Err(CbPricingError::NonFiniteResult);
    }
    let horizon = i32::try_from(put_defense_horizon_days).unwrap_or(i32::MAX);
    let put_threatened = days_to_put_window.is_some_and(|days| days <= horizon)
        && (put_trigger.is_some_and(|rule| rule.qualifies(spot, conv_price))
            || effective_put_price_100.is_some_and(|put_100| parity_100 < put_100));
    let issuer_optimal_action = if call_ready {
        CbIssuerClauseAction::ForceCallRedemption
    } else if put_threatened {
        if put_defense_feasible_above_csrc_floor == Some(true) {
            CbIssuerClauseAction::ResetToDefendPut
        } else {
            CbIssuerClauseAction::PreparePutCashOutflow
        }
    } else if reset_trigger.is_some_and(|rule| rule.qualifies(spot, conv_price))
        && csrc_statutory_floor < conv_price
    {
        CbIssuerClauseAction::ProactiveResetForEquityConversion
    } else {
        CbIssuerClauseAction::HoldAndObserve
    };

    Ok(CbClauseLifecycleReport {
        days_to_conversion_open,
        conversion_open,
        days_to_call_window,
        call_trigger_spot,
        spot_distance_to_call_pct,
        days_to_reset_window,
        reset_trigger_spot,
        spot_distance_to_reset_pct,
        days_to_put_window,
        put_trigger_spot,
        effective_put_price_100,
        put_defense_target_conversion_price,
        csrc_statutory_floor,
        put_defense_feasible_above_csrc_floor,
        issuer_optimal_action,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CallRedemptionRiskReport {
    pub call_trigger_spot: Option<f64>,
    pub current_qualifying_days: usize,
    pub required_days: usize,
    pub remaining_qualifying_days: usize,
    /// Aggregate disclosure across all call windows.
    pub in_call_waiver: bool,
    /// Eligibility of the live call only, including its own trigger history.
    pub call_active: bool,
    pub effective_call_price_100: f64,
    pub parity_100: f64,
    pub call_redemption_loss_pct: f64,
    pub forced_conversion_loss_pct: f64,
    pub notice_days: u32,
}

/// Evaluate how close the current state is to an issuer call and the losses
/// implied by accepting redemption or being forced into conversion.
pub fn evaluate_call_redemption_risk(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    dirty_market_price: f64,
    current_qualifying_days: usize,
) -> Result<CallRedemptionRiskReport, crate::errors::CbPricingError> {
    if !dirty_market_price.is_finite()
        || dirty_market_price <= 0.0
        || !analytics_spot(market).is_finite()
        || analytics_spot(market) <= 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "dirty market price and spot must be finite and positive".into(),
        ));
    }
    let (active_call, event) = reported_call(contract)?;
    let trigger = active_call.and_then(|call| call.trigger);
    let call_trigger_spot = trigger.map(|rule| rule.threshold * contract.state.conversion_price);
    let required_days = trigger.map_or(0, |rule| rule.required_days);
    let remaining_qualifying_days = required_days.saturating_sub(current_qualifying_days);
    let in_call_waiver = contract.state.in_call_waiver;
    let call_active = if let Some(event) = event {
        trigger.is_none()
            || current_qualifying_days >= required_days
            || frozen_clause_active(contract, event)?
    } else {
        false
    };
    // Live windows have a dated exercise amount. A scenario-only quote
    // retains the current-accrual convention when no decision is available.
    let effective_call_price_100 = if let Some(e) = event {
        cash_to_per_100(contract, e.cash_amount)
    } else if let Some(call) = active_call {
        call.price * 100. / contract.spec.spec.face_per_unit
            + if call.clean_price {
                accrued_interest_per_100(contract)
            } else {
                0.0
            }
    } else {
        dirty_market_price
    };
    let parity_100 = parity_per_100(
        contract.state.conversion_ratio,
        contract.spec.spec.face_per_unit,
        analytics_spot(market),
    );
    let report = CallRedemptionRiskReport {
        call_trigger_spot,
        current_qualifying_days,
        required_days,
        remaining_qualifying_days,
        in_call_waiver,
        call_active,
        effective_call_price_100,
        parity_100,
        call_redemption_loss_pct: (effective_call_price_100 - dirty_market_price)
            / dirty_market_price,
        forced_conversion_loss_pct: (parity_100 - dirty_market_price) / dirty_market_price,
        notice_days: active_call.map_or(0, |call| call.notice_days),
    };
    if !report.call_trigger_spot.is_none_or(f64::is_finite)
        || ![
            report.effective_call_price_100,
            report.parity_100,
            report.call_redemption_loss_pct,
            report.forced_conversion_loss_pct,
        ]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct DownwardResetGameReport {
    pub reset_trigger_spot: Option<f64>,
    pub current_qualifying_days: usize,
    pub required_days: usize,
    pub remaining_qualifying_days: usize,
    pub days_to_put_window: Option<i32>,
    pub csrc_statutory_floor: f64,
    pub is_below_bps: bool,
    pub current_parity_100: f64,
    pub max_post_reset_parity_100: f64,
    pub parity_uplift_100: f64,
}

/// Report the reset trigger progress, statutory floor, and maximum parity
/// uplift available if the issuer accepts a downward reset.
pub fn evaluate_downward_reset_game(
    contract: &ResolvedConvertibleBond,
    market: &ConvertibleMarketSnapshot,
    current_qualifying_days: usize,
    ma20_spot: f64,
    prev_close: f64,
    audited_bps: f64,
    par_floor: f64,
) -> Result<DownwardResetGameReport, crate::errors::CbPricingError> {
    if !analytics_spot(market).is_finite()
        || analytics_spot(market) <= 0.0
        || !ma20_spot.is_finite()
        || !prev_close.is_finite()
        || !audited_bps.is_finite()
        || !par_floor.is_finite()
        || par_floor < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "reset-game inputs must be finite and in domain".into(),
        ));
    }
    let next = upcoming_clauses(contract)?;
    let trigger = next.reset.and_then(|(_, reset)| reset.trigger);
    let reset_trigger_spot = trigger.map(|rule| rule.threshold * contract.state.conversion_price);
    let required_days = trigger.map_or(0, |rule| rule.required_days);
    let remaining_qualifying_days = required_days.saturating_sub(current_qualifying_days);
    let days_to_put_window = next.put.map(|(days, _, _)| days);
    let csrc_statutory_floor = ma20_spot.max(prev_close).max(audited_bps).max(par_floor);
    let current_parity_100 = parity_per_100(
        contract.state.conversion_ratio,
        contract.spec.spec.face_per_unit,
        analytics_spot(market),
    );
    let effective_new_price = csrc_statutory_floor.min(contract.state.conversion_price);
    let max_post_reset_parity_100 =
        parity_times_strike(contract, analytics_spot(market)) / effective_new_price;
    let report = DownwardResetGameReport {
        reset_trigger_spot,
        current_qualifying_days,
        required_days,
        remaining_qualifying_days,
        days_to_put_window,
        csrc_statutory_floor,
        is_below_bps: analytics_spot(market) < audited_bps,
        current_parity_100,
        max_post_reset_parity_100,
        parity_uplift_100: (max_post_reset_parity_100 - current_parity_100).max(0.0),
    };
    if !report.reset_trigger_spot.is_none_or(f64::is_finite)
        || ![
            report.csrc_statutory_floor,
            report.current_parity_100,
            report.max_post_reset_parity_100,
            report.parity_uplift_100,
        ]
        .iter()
        .all(|value| value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

/// Inputs for the final-trading-days and settlement-timeline analysis of a
/// Chinese convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFinalTradingDaysSpec {
    pub trading_days_until_redemption_date: usize,
    pub spot_price: f64,
    pub conversion_price: f64,
    pub bond_clean_price: f64,
    pub accrued_interest: f64,
    pub forced_redemption_payout_dirty: f64,
    pub daily_stock_volatility: f64,
    pub stock_borrow_able_for_t0_lock: bool,
    pub annualized_borrow_or_lock_cost_rate: f64,
    pub round_trip_commission_and_stamp_tax_rate: f64,
    pub unconverted_retail_holder_ratio: f64,
    pub remaining_outstanding_par_cny: f64,
}

impl CbFinalTradingDaysSpec {
    /// Bridge spot, conversion terms, clean quote and accrual. Remaining time
    /// uses a 252-day-year maturity proxy, not an announced early-call date.
    /// Redemption uses the stated maturity percentage; aggregate par, retail
    /// participation, fees and borrow availability are illustrative defaults.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            trading_days_until_redemption_date: (bridge.remaining_maturity_years * 252.0).ceil()
                as usize,
            spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            bond_clean_price: bridge.effective_clean_price_per_100,
            accrued_interest: bridge.accrued_interest_per_100,
            forced_redemption_payout_dirty: ctx.contract.spec.spec.maturity_redemption_pct,
            daily_stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility)
                / 252.0_f64.sqrt(),
            stock_borrow_able_for_t0_lock: false,
            annualized_borrow_or_lock_cost_rate: 0.03,
            round_trip_commission_and_stamp_tax_rate: 0.001,
            unconverted_retail_holder_ratio: 0.10,
            remaining_outstanding_par_cny: 1_000_000_000.0,
        };
        evaluate_cb_final_trading_days_and_settlement_timeline(&spec)?;
        Ok(spec)
    }
}

/// Timeline, forced-redemption, and conversion-arbitrage analytics for a
/// Chinese convertible bond approaching stated maturity or a forced call.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFinalTradingDaysReport {
    pub bond_dirty_price: f64,
    pub conversion_ratio: f64,
    pub conversion_parity: f64,
    pub conversion_premium_rate: f64,
    pub is_trading_suspended_conversion_only_window: bool,
    pub remaining_secondary_trading_days: usize,
    pub remaining_conversion_days: usize,
    pub forced_redemption_loss_per_bond: f64,
    pub forced_redemption_loss_rate: f64,
    pub aggregate_unconverted_retail_loss_cny: f64,
    pub gross_discount_conversion_spread: f64,
    pub net_arbitrage_profit_per_bond: f64,
    pub overnight_unhedged_va_r_99_per_bond: f64,
    pub risk_adjusted_arbitrage_edge_per_bond: f64,
}

/// Evaluate the T-3 final-trading-day rule, forced-redemption loss, and
/// discount-conversion arbitrage economics.
pub fn evaluate_cb_final_trading_days_and_settlement_timeline(
    spec: &CbFinalTradingDaysSpec,
) -> Result<CbFinalTradingDaysReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.spot_price,
        spec.conversion_price,
        spec.bond_clean_price,
        spec.accrued_interest,
        spec.forced_redemption_payout_dirty,
        spec.daily_stock_volatility,
        spec.annualized_borrow_or_lock_cost_rate,
        spec.round_trip_commission_and_stamp_tax_rate,
        spec.unconverted_retail_holder_ratio,
        spec.remaining_outstanding_par_cny,
    ];
    if !all_finite(&finite_inputs)
        || spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.bond_clean_price <= 0.0
        || spec.accrued_interest < 0.0
        || spec.forced_redemption_payout_dirty <= 0.0
        || spec.daily_stock_volatility < 0.0
        || spec.annualized_borrow_or_lock_cost_rate < 0.0
        || spec.round_trip_commission_and_stamp_tax_rate < 0.0
        || spec.round_trip_commission_and_stamp_tax_rate >= 0.05
        || !(0.0..=1.0).contains(&spec.unconverted_retail_holder_ratio)
        || spec.remaining_outstanding_par_cny <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "final-trading-days inputs must be finite and satisfy their domain constraints".into(),
        ));
    }

    let bond_dirty_price = spec.bond_clean_price + spec.accrued_interest;
    let conversion_ratio = 100.0 / spec.conversion_price;
    let conversion_parity = conversion_ratio * spec.spot_price;
    let conversion_premium_rate = (bond_dirty_price - conversion_parity) / conversion_parity;
    let is_trading_suspended_conversion_only_window = spec.trading_days_until_redemption_date < 3;
    let remaining_secondary_trading_days =
        spec.trading_days_until_redemption_date.saturating_sub(3);
    let remaining_conversion_days = spec.trading_days_until_redemption_date;

    let reference_market_value = bond_dirty_price.max(conversion_parity);
    let forced_redemption_loss_per_bond =
        (reference_market_value - spec.forced_redemption_payout_dirty).max(0.0);
    let forced_redemption_loss_rate = forced_redemption_loss_per_bond / reference_market_value;
    let aggregate_unconverted_retail_loss_cny = (spec.remaining_outstanding_par_cny / 100.0)
        * spec.unconverted_retail_holder_ratio
        * (conversion_parity - spec.forced_redemption_payout_dirty).max(0.0);

    let gross_discount_conversion_spread = conversion_parity - bond_dirty_price;
    let lock_cost_per_bond = if spec.stock_borrow_able_for_t0_lock {
        conversion_parity * spec.annualized_borrow_or_lock_cost_rate / 252.0
    } else {
        0.0
    };
    let net_arbitrage_profit_per_bond = conversion_parity
        * (1.0 - spec.round_trip_commission_and_stamp_tax_rate)
        - bond_dirty_price
        - lock_cost_per_bond;
    let overnight_unhedged_va_r_99_per_bond = if spec.stock_borrow_able_for_t0_lock {
        0.0
    } else {
        2.326_347_874_040_840_8 * spec.daily_stock_volatility * conversion_parity
    };
    let risk_adjusted_arbitrage_edge_per_bond =
        net_arbitrage_profit_per_bond - 0.5 * overnight_unhedged_va_r_99_per_bond;

    let report = CbFinalTradingDaysReport {
        bond_dirty_price,
        conversion_ratio,
        conversion_parity,
        conversion_premium_rate,
        is_trading_suspended_conversion_only_window,
        remaining_secondary_trading_days,
        remaining_conversion_days,
        forced_redemption_loss_per_bond,
        forced_redemption_loss_rate,
        aggregate_unconverted_retail_loss_cny,
        gross_discount_conversion_spread,
        net_arbitrage_profit_per_bond,
        overnight_unhedged_va_r_99_per_bond,
        risk_adjusted_arbitrage_edge_per_bond,
    };
    if [
        report.bond_dirty_price,
        report.conversion_ratio,
        report.conversion_parity,
        report.conversion_premium_rate,
        report.forced_redemption_loss_per_bond,
        report.forced_redemption_loss_rate,
        report.aggregate_unconverted_retail_loss_cny,
        report.gross_discount_conversion_spread,
        report.net_arbitrage_profit_per_bond,
        report.overnight_unhedged_va_r_99_per_bond,
        report.risk_adjusted_arbitrage_edge_per_bond,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "final-trading-days result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for the post-conversion unrestricted-float supply shock and
/// stock/convertible-bond negative-feedback spiral analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionSupplyShockSpiralSpec {
    pub converted_cb_par_batch_million_yuan: f64,
    pub remaining_unconverted_cb_par_million_yuan: f64,
    pub conversion_price: f64,
    pub pre_shock_stock_price: f64,
    pub pre_shock_free_float_shares_million: f64,
    pub stock_average_daily_volume_shares_million: f64,
    pub immediate_t1_sell_fraction_of_new_shares: f64,
    pub permanent_impact_gamma_per_float_fraction: f64,
    pub temporary_impact_eta_per_adv_sqrt: f64,
    pub remaining_cb_effective_delta: f64,
}

/// Supply, price-impact, parity-erosion, and residual convertible-bond
/// mark-to-market spillover from a conversion batch.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionSupplyShockSpiralReport {
    pub newly_created_unrestricted_shares_million: f64,
    pub post_conversion_free_float_shares_million: f64,
    pub free_float_expansion_ratio: f64,
    pub immediate_t1_selling_volume_shares_million: f64,
    pub t1_sell_volume_to_adv_multiple: f64,
    pub permanent_stock_price_drop_ratio: f64,
    pub temporary_t1_stock_price_drop_ratio: f64,
    pub total_t1_stock_price_drop_ratio: f64,
    pub post_shock_t1_stock_price: f64,
    pub pre_shock_conversion_parity_100: f64,
    pub post_shock_t1_conversion_parity_100: f64,
    pub parity_erosion_per_100_par: f64,
    pub remaining_cb_mark_to_market_spillover_loss_million_yuan: f64,
}

/// Quantify T+1 unrestricted-share supply, deterministic stock-price impact,
/// and the resulting stock-CB feedback spiral.
pub fn evaluate_cb_conversion_share_supply_shock_and_feedback_spiral(
    spec: &CbConversionSupplyShockSpiralSpec,
) -> Result<CbConversionSupplyShockSpiralReport, crate::errors::CcbError> {
    let valid = spec.converted_cb_par_batch_million_yuan.is_finite()
        && spec.converted_cb_par_batch_million_yuan > 1.0
        && spec.converted_cb_par_batch_million_yuan <= 20_000.0
        && spec.remaining_unconverted_cb_par_million_yuan.is_finite()
        && (0.0..=50_000.0).contains(&spec.remaining_unconverted_cb_par_million_yuan)
        && spec.conversion_price.is_finite()
        && spec.conversion_price > 0.0
        && spec.pre_shock_stock_price.is_finite()
        && spec.pre_shock_stock_price > 0.0
        && spec.pre_shock_free_float_shares_million.is_finite()
        && spec.pre_shock_free_float_shares_million > 0.0
        && spec.stock_average_daily_volume_shares_million.is_finite()
        && spec.stock_average_daily_volume_shares_million > 0.0
        && spec.immediate_t1_sell_fraction_of_new_shares.is_finite()
        && (0.0..=1.0).contains(&spec.immediate_t1_sell_fraction_of_new_shares)
        && spec.permanent_impact_gamma_per_float_fraction.is_finite()
        && (0.0..=2.0).contains(&spec.permanent_impact_gamma_per_float_fraction)
        && spec.temporary_impact_eta_per_adv_sqrt.is_finite()
        && (0.0..=0.50).contains(&spec.temporary_impact_eta_per_adv_sqrt)
        && spec.remaining_cb_effective_delta.is_finite()
        && (0.0..=1.0).contains(&spec.remaining_cb_effective_delta);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond conversion supply-shock fields are outside their finite domains"
                .into(),
        ));
    }

    let newly_created_unrestricted_shares_million =
        spec.converted_cb_par_batch_million_yuan / spec.conversion_price;
    let post_conversion_free_float_shares_million =
        spec.pre_shock_free_float_shares_million + newly_created_unrestricted_shares_million;
    let free_float_expansion_ratio =
        newly_created_unrestricted_shares_million / spec.pre_shock_free_float_shares_million;
    let immediate_t1_selling_volume_shares_million =
        newly_created_unrestricted_shares_million * spec.immediate_t1_sell_fraction_of_new_shares;
    let t1_sell_volume_to_adv_multiple =
        immediate_t1_selling_volume_shares_million / spec.stock_average_daily_volume_shares_million;
    let permanent_stock_price_drop_ratio =
        (spec.permanent_impact_gamma_per_float_fraction * free_float_expansion_ratio).min(0.40);
    let temporary_t1_stock_price_drop_ratio =
        (spec.temporary_impact_eta_per_adv_sqrt * t1_sell_volume_to_adv_multiple.sqrt()).min(0.30);
    let total_t1_stock_price_drop_ratio =
        (permanent_stock_price_drop_ratio + temporary_t1_stock_price_drop_ratio).min(0.60);
    let post_shock_t1_stock_price =
        spec.pre_shock_stock_price * (1.0 - total_t1_stock_price_drop_ratio);
    let pre_shock_conversion_parity_100 =
        parity_per_100(1., spec.conversion_price, spec.pre_shock_stock_price);
    let post_shock_t1_conversion_parity_100 =
        parity_per_100(1., spec.conversion_price, post_shock_t1_stock_price);
    let parity_erosion_per_100_par =
        pre_shock_conversion_parity_100 * total_t1_stock_price_drop_ratio;
    let remaining_cb_mark_to_market_spillover_loss_million_yuan =
        (ql_ad::ScaledJetCoeff::from_f64(parity_erosion_per_100_par)
            * spec.remaining_unconverted_cb_par_million_yuan
            * spec.remaining_cb_effective_delta
            / 100.)
            .to_f64();
    let report = CbConversionSupplyShockSpiralReport {
        newly_created_unrestricted_shares_million,
        post_conversion_free_float_shares_million,
        free_float_expansion_ratio,
        immediate_t1_selling_volume_shares_million,
        t1_sell_volume_to_adv_multiple,
        permanent_stock_price_drop_ratio,
        temporary_t1_stock_price_drop_ratio,
        total_t1_stock_price_drop_ratio,
        post_shock_t1_stock_price,
        pre_shock_conversion_parity_100,
        post_shock_t1_conversion_parity_100,
        parity_erosion_per_100_par,
        remaining_cb_mark_to_market_spillover_loss_million_yuan,
    };
    if [
        report.newly_created_unrestricted_shares_million,
        report.post_conversion_free_float_shares_million,
        report.free_float_expansion_ratio,
        report.immediate_t1_selling_volume_shares_million,
        report.t1_sell_volume_to_adv_multiple,
        report.permanent_stock_price_drop_ratio,
        report.temporary_t1_stock_price_drop_ratio,
        report.total_t1_stock_price_drop_ratio,
        report.post_shock_t1_stock_price,
        report.pre_shock_conversion_parity_100,
        report.post_shock_t1_conversion_parity_100,
        report.parity_erosion_per_100_par,
        report.remaining_cb_mark_to_market_spillover_loss_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond conversion supply-shock result is non-finite".into(),
        ));
    }
    Ok(report)
}
