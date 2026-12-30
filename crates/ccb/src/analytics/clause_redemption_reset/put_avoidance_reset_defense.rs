//! Put-avoidance precision resets vs floor resets, pre-put and put-counter reset defenses, put-triggered cash preservation, and final-two-year put calendar boundary reset evasion.

use crate::analytics::CbAnalyticsContext;
use crate::analytics::common::{all_finite, cash_products, validated_bridge};
use ql_math::scaled_math::{log_ratio, mul_ratio};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutAvoidancePrecisionResetSpec {
    pub stock_spot_price: f64,
    pub current_conversion_price: f64,
    pub legal_floor_conversion_price: f64,
    pub put_trigger_parity_threshold_100: f64,
    pub board_target_safety_buffer_above_put_parity_100: f64,
    pub pure_bond_floor_100: f64,
    pub option_delta_to_parity: f64,
    pub stock_annualized_volatility: f64,
}

impl CbPutAvoidancePrecisionResetSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        legal_floor_conversion_price: f64,
        put_trigger_parity_threshold_100: f64,
        board_target_safety_buffer_above_put_parity_100: f64,
        option_delta_to_parity: f64,
        stock_annualized_volatility: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let current_conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            stock_spot_price: ctx.market.spot,
            current_conversion_price,
            legal_floor_conversion_price,
            put_trigger_parity_threshold_100,
            board_target_safety_buffer_above_put_parity_100,
            pure_bond_floor_100: bridge.engine_bond_floor_per_100.clamp(0.01, 120.0),
            option_delta_to_parity,
            stock_annualized_volatility,
        };
        let _ = evaluate_cb_put_avoidance_precision_reset_vs_floor_reset(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutAvoidancePrecisionResetReport {
    pub pre_reset_parity_100: f64,
    pub full_floor_reset_parity_100: f64,
    pub target_precision_reset_parity_100: f64,
    pub precision_reset_conversion_price: f64,
    pub achieved_precision_reset_parity_100: f64,
    pub reset_depth_utilization_ratio: f64,
    pub parity_shortfall_vs_full_floor_reset_100: f64,
    pub cb_valuation_disappointment_gap_100: f64,
    pub stock_drawdown_buffer_before_put_retrigger_ratio: f64,
    pub one_month_put_retrigger_probability: f64,
}

pub fn evaluate_cb_put_avoidance_precision_reset_vs_floor_reset(
    spec: &CbPutAvoidancePrecisionResetSpec,
) -> Result<CbPutAvoidancePrecisionResetReport, crate::errors::CcbError> {
    if !spec.stock_spot_price.is_finite() || spec.stock_spot_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "stock spot price must be finite and positive".into(),
        ));
    }
    if !spec.current_conversion_price.is_finite() || spec.current_conversion_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "current conversion price must be finite and positive".into(),
        ));
    }
    if !spec.legal_floor_conversion_price.is_finite()
        || spec.legal_floor_conversion_price <= 0.0
        || spec.legal_floor_conversion_price > spec.current_conversion_price
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "legal floor conversion price must be finite, positive, and no greater than current price".into(),
        ));
    }
    if !spec.put_trigger_parity_threshold_100.is_finite()
        || !(50.0..=85.0).contains(&spec.put_trigger_parity_threshold_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put trigger parity threshold must be finite and in [50, 85]".into(),
        ));
    }
    if !spec
        .board_target_safety_buffer_above_put_parity_100
        .is_finite()
        || !(1.0..=25.0).contains(&spec.board_target_safety_buffer_above_put_parity_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "board safety buffer must be finite and in [1, 25]".into(),
        ));
    }
    if !spec.pure_bond_floor_100.is_finite()
        || spec.pure_bond_floor_100 <= 0.0
        || spec.pure_bond_floor_100 > 120.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pure bond floor must be finite, positive, and no greater than 120".into(),
        ));
    }
    if !spec.option_delta_to_parity.is_finite()
        || spec.option_delta_to_parity <= 0.0
        || spec.option_delta_to_parity > 1.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "option delta to parity must be finite and in (0, 1]".into(),
        ));
    }
    if !spec.stock_annualized_volatility.is_finite()
        || spec.stock_annualized_volatility <= 0.0
        || spec.stock_annualized_volatility > 3.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "stock annualized volatility must be finite and in (0, 3]".into(),
        ));
    }

    let pre_reset_parity_100 =
        mul_ratio(100., spec.stock_spot_price, spec.current_conversion_price);
    let full_floor_reset_parity_100 = mul_ratio(
        100.,
        spec.stock_spot_price,
        spec.legal_floor_conversion_price,
    );
    let target_precision_reset_parity_100 = spec.put_trigger_parity_threshold_100
        + spec.board_target_safety_buffer_above_put_parity_100;
    let raw_precision_conversion_price = mul_ratio(
        100.,
        spec.stock_spot_price,
        target_precision_reset_parity_100,
    );
    let precision_reset_conversion_price = raw_precision_conversion_price.clamp(
        spec.legal_floor_conversion_price,
        spec.current_conversion_price,
    );
    let achieved_precision_reset_parity_100 = mul_ratio(
        100.,
        spec.stock_spot_price,
        precision_reset_conversion_price,
    );
    let reset_depth_utilization_ratio = super::reset_depth(
        spec.current_conversion_price,
        precision_reset_conversion_price,
        spec.legal_floor_conversion_price,
    );
    let parity_shortfall_vs_full_floor_reset_100 = mul_ratio(
        full_floor_reset_parity_100,
        precision_reset_conversion_price - spec.legal_floor_conversion_price,
        precision_reset_conversion_price,
    );
    let cb_valuation_disappointment_gap_100 =
        parity_shortfall_vs_full_floor_reset_100 * spec.option_delta_to_parity;
    let stock_drawdown_buffer_before_put_retrigger_ratio = ((achieved_precision_reset_parity_100
        - spec.put_trigger_parity_threshold_100)
        / achieved_precision_reset_parity_100)
        .max(0.0);
    let dt = 30.0 / 252.0;
    let one_month_put_retrigger_probability = if achieved_precision_reset_parity_100
        <= spec.put_trigger_parity_threshold_100
    {
        1.0
    } else {
        let z =
            (log_ratio(
                spec.put_trigger_parity_threshold_100,
                achieved_precision_reset_parity_100,
            ) + 0.5 * spec.stock_annualized_volatility * spec.stock_annualized_volatility * dt)
                / (spec.stock_annualized_volatility * dt.sqrt());
        ql_math::distributions::norm_cdf(z)
    };

    let report = CbPutAvoidancePrecisionResetReport {
        pre_reset_parity_100,
        full_floor_reset_parity_100,
        target_precision_reset_parity_100,
        precision_reset_conversion_price,
        achieved_precision_reset_parity_100,
        reset_depth_utilization_ratio,
        parity_shortfall_vs_full_floor_reset_100,
        cb_valuation_disappointment_gap_100,
        stock_drawdown_buffer_before_put_retrigger_ratio,
        one_month_put_retrigger_probability,
    };
    if [
        report.pre_reset_parity_100,
        report.full_floor_reset_parity_100,
        report.target_precision_reset_parity_100,
        report.precision_reset_conversion_price,
        report.achieved_precision_reset_parity_100,
        report.reset_depth_utilization_ratio,
        report.parity_shortfall_vs_full_floor_reset_100,
        report.cb_valuation_disappointment_gap_100,
        report.stock_drawdown_buffer_before_put_retrigger_ratio,
        report.one_month_put_retrigger_probability,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put-avoidance precision reset result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrePutResetDefenseSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub available_unrestricted_cash_million_yuan: f64,
    pub current_stock_price: f64,
    pub current_conversion_price: f64,
    pub put_trigger_ratio: f64,
    pub put_price_per_100_par: f64,
    pub cb_market_clean_price_before_announcement: f64,
    pub statutory_floor_conversion_price: f64,
    pub target_safety_buffer_above_put_trigger: f64,
    pub post_reset_expected_conversion_premium_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrePutResetDefenseReport {
    pub current_parity_100: f64,
    pub current_put_trigger_stock_price: f64,
    pub maximum_put_cash_drain_million_yuan: f64,
    pub cash_shortfall_if_put_triggered_million_yuan: f64,
    pub minimum_reset_conversion_price_to_defuse_put: f64,
    pub feasible_reset_conversion_price: f64,
    pub can_reset_fully_defuse_put_above_floor: bool,
    pub post_reset_parity_100: f64,
    pub post_reset_theoretical_cb_price: f64,
    pub expected_event_holding_return_ratio: f64,
}

pub fn evaluate_cb_pre_put_window_reset_defense_and_event_return(
    spec: &CbPrePutResetDefenseSpec,
) -> Result<CbPrePutResetDefenseReport, crate::errors::CcbError> {
    let valid = spec.outstanding_cb_par_million_yuan.is_finite()
        && spec.outstanding_cb_par_million_yuan > 1.0
        && spec.outstanding_cb_par_million_yuan <= 50_000.0
        && spec.available_unrestricted_cash_million_yuan.is_finite()
        && (0.0..=100_000.0).contains(&spec.available_unrestricted_cash_million_yuan)
        && spec.current_stock_price.is_finite()
        && spec.current_stock_price > 0.0
        && spec.current_conversion_price.is_finite()
        && spec.current_conversion_price > 0.0
        && spec.put_trigger_ratio.is_finite()
        && (0.50..=0.85).contains(&spec.put_trigger_ratio)
        && spec.current_stock_price < spec.put_trigger_ratio * spec.current_conversion_price
        && spec.put_price_per_100_par.is_finite()
        && (95.0..=115.0).contains(&spec.put_price_per_100_par)
        && spec.cb_market_clean_price_before_announcement.is_finite()
        && (70.0..=130.0).contains(&spec.cb_market_clean_price_before_announcement)
        && spec.statutory_floor_conversion_price.is_finite()
        && spec.statutory_floor_conversion_price > 0.0
        && spec.statutory_floor_conversion_price <= spec.current_conversion_price
        && spec.target_safety_buffer_above_put_trigger.is_finite()
        && (0.05..=0.50).contains(&spec.target_safety_buffer_above_put_trigger)
        && spec
            .post_reset_expected_conversion_premium_ratio
            .is_finite()
        && (0.0..=0.60).contains(&spec.post_reset_expected_conversion_premium_ratio);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond pre-put reset defense fields are outside their finite domains".into(),
        ));
    }

    let current_parity_100 = 100.0 * spec.current_stock_price / spec.current_conversion_price;
    let current_put_trigger_stock_price = spec.put_trigger_ratio * spec.current_conversion_price;
    let maximum_put_cash_drain_million_yuan =
        spec.outstanding_cb_par_million_yuan * (spec.put_price_per_100_par / 100.0);
    let cash_shortfall_if_put_triggered_million_yuan = (maximum_put_cash_drain_million_yuan
        - spec.available_unrestricted_cash_million_yuan)
        .max(0.0);
    let minimum_reset_conversion_price_to_defuse_put = spec.current_stock_price
        / (spec.put_trigger_ratio * (1.0 + spec.target_safety_buffer_above_put_trigger));
    let feasible_reset_conversion_price = minimum_reset_conversion_price_to_defuse_put
        .max(spec.statutory_floor_conversion_price)
        .min(spec.current_conversion_price);
    let can_reset_fully_defuse_put_above_floor =
        minimum_reset_conversion_price_to_defuse_put >= spec.statutory_floor_conversion_price;
    let post_reset_parity_100 = 100.0 * spec.current_stock_price / feasible_reset_conversion_price;
    let post_reset_theoretical_cb_price = (post_reset_parity_100
        * (1.0 + spec.post_reset_expected_conversion_premium_ratio))
        .max(spec.put_price_per_100_par);
    let expected_event_holding_return_ratio = (post_reset_theoretical_cb_price
        - spec.cb_market_clean_price_before_announcement)
        / spec.cb_market_clean_price_before_announcement;
    let report = CbPrePutResetDefenseReport {
        current_parity_100,
        current_put_trigger_stock_price,
        maximum_put_cash_drain_million_yuan,
        cash_shortfall_if_put_triggered_million_yuan,
        minimum_reset_conversion_price_to_defuse_put,
        feasible_reset_conversion_price,
        can_reset_fully_defuse_put_above_floor,
        post_reset_parity_100,
        post_reset_theoretical_cb_price,
        expected_event_holding_return_ratio,
    };
    if [
        report.current_parity_100,
        report.current_put_trigger_stock_price,
        report.maximum_put_cash_drain_million_yuan,
        report.cash_shortfall_if_put_triggered_million_yuan,
        report.minimum_reset_conversion_price_to_defuse_put,
        report.feasible_reset_conversion_price,
        report.post_reset_parity_100,
        report.post_reset_theoretical_cb_price,
        report.expected_event_holding_return_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond pre-put reset defense result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConditionalPutCounterResetDefenseSpec {
    pub current_consecutive_days_below_put_trigger: usize,
    pub required_consecutive_days_for_put: usize,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub conditional_put_trigger_ratio: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub put_exercise_price_per_100: f64,
    pub stock_daily_turnover_value_million_yuan: f64,
    pub order_book_illiquidity_impact_elasticity: f64,
    pub issuer_short_term_borrowing_annual_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConditionalPutCounterResetDefenseReport {
    pub put_trigger_stock_price_yuan: f64,
    pub remaining_days_until_put_triggered: usize,
    pub single_day_stock_return_needed_to_reset_counter: f64,
    pub is_achievable_within_ten_percent_daily_price_limit: bool,
    pub estimated_buying_capital_to_lift_stock_million_yuan: f64,
    pub avoided_immediate_put_cash_outflow_million_yuan: f64,
    pub newly_gained_buffer_trading_days_after_reset: usize,
    pub saved_bridge_financing_interest_million_yuan: f64,
    pub defense_benefit_to_intervention_cost_multiple: f64,
}

pub fn evaluate_cb_conditional_put_counter_reset_defense_and_buffer_extension(
    spec: &CbConditionalPutCounterResetDefenseSpec,
) -> Result<CbConditionalPutCounterResetDefenseReport, crate::errors::CcbError> {
    let finite_domain = spec.current_stock_price_yuan.is_finite()
        && spec.current_conversion_price_yuan.is_finite()
        && spec.conditional_put_trigger_ratio.is_finite()
        && spec.outstanding_cb_par_million_yuan.is_finite()
        && spec.put_exercise_price_per_100.is_finite()
        && spec.stock_daily_turnover_value_million_yuan.is_finite()
        && spec.order_book_illiquidity_impact_elasticity.is_finite()
        && spec.issuer_short_term_borrowing_annual_rate.is_finite()
        && (15..=40).contains(&spec.required_consecutive_days_for_put)
        && spec.current_consecutive_days_below_put_trigger >= 1
        && spec.current_consecutive_days_below_put_trigger < spec.required_consecutive_days_for_put
        && spec.current_stock_price_yuan > 0.5
        && spec.current_stock_price_yuan <= 1_000.0
        && spec.current_conversion_price_yuan > 0.5
        && spec.current_conversion_price_yuan <= 1_000.0
        && (0.50..=0.85).contains(&spec.conditional_put_trigger_ratio)
        && spec.current_stock_price_yuan
            < spec.conditional_put_trigger_ratio * spec.current_conversion_price_yuan
        && spec.outstanding_cb_par_million_yuan > 1.0
        && spec.outstanding_cb_par_million_yuan <= 50_000.0
        && (100.0..=115.0).contains(&spec.put_exercise_price_per_100)
        && spec.stock_daily_turnover_value_million_yuan > 1.0
        && spec.stock_daily_turnover_value_million_yuan <= 50_000.0
        && (0.10..=5.0).contains(&spec.order_book_illiquidity_impact_elasticity)
        && (0.01..=0.25).contains(&spec.issuer_short_term_borrowing_annual_rate);
    if !finite_domain {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conditional-put counter-reset defense input is invalid".into(),
        ));
    }

    let put_trigger_stock_price_yuan =
        spec.conditional_put_trigger_ratio * spec.current_conversion_price_yuan;
    let remaining_days_until_put_triggered =
        spec.required_consecutive_days_for_put - spec.current_consecutive_days_below_put_trigger;
    let single_day_stock_return_needed_to_reset_counter = cash_products([
        [
            spec.conditional_put_trigger_ratio,
            spec.current_conversion_price_yuan,
        ],
        [-1., spec.current_stock_price_yuan],
    ]) / spec.current_stock_price_yuan;
    let is_achievable_within_ten_percent_daily_price_limit =
        single_day_stock_return_needed_to_reset_counter <= 0.10;
    let estimated_buying_capital_to_lift_stock_million_yuan = spec
        .stock_daily_turnover_value_million_yuan
        * (single_day_stock_return_needed_to_reset_counter
            / spec.order_book_illiquidity_impact_elasticity)
            .max(0.01);
    let avoided_immediate_put_cash_outflow_million_yuan =
        spec.outstanding_cb_par_million_yuan * (spec.put_exercise_price_per_100 / 100.0);
    let newly_gained_buffer_trading_days_after_reset = spec.required_consecutive_days_for_put;
    let saved_bridge_financing_interest_million_yuan =
        avoided_immediate_put_cash_outflow_million_yuan
            * spec.issuer_short_term_borrowing_annual_rate
            * (newly_gained_buffer_trading_days_after_reset as f64 / 252.0);
    let defense_benefit_to_intervention_cost_multiple =
        avoided_immediate_put_cash_outflow_million_yuan
            / estimated_buying_capital_to_lift_stock_million_yuan;

    let report = CbConditionalPutCounterResetDefenseReport {
        put_trigger_stock_price_yuan,
        remaining_days_until_put_triggered,
        single_day_stock_return_needed_to_reset_counter,
        is_achievable_within_ten_percent_daily_price_limit,
        estimated_buying_capital_to_lift_stock_million_yuan,
        avoided_immediate_put_cash_outflow_million_yuan,
        newly_gained_buffer_trading_days_after_reset,
        saved_bridge_financing_interest_million_yuan,
        defense_benefit_to_intervention_cost_multiple,
    };
    let numeric_fields = [
        report.put_trigger_stock_price_yuan,
        report.single_day_stock_return_needed_to_reset_counter,
        report.estimated_buying_capital_to_lift_stock_million_yuan,
        report.avoided_immediate_put_cash_outflow_million_yuan,
        report.saved_bridge_financing_interest_million_yuan,
        report.defense_benefit_to_intervention_cost_multiple,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conditional-put counter-reset defense result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Conditional-put and defensive-reset scenario. Eligibility, AGM delay, and
/// the applicable statutory/prospectus floor are supplied, not inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutTriggeredDownwardResetDefenseAndCashPreservationSpec {
    pub in_put_eligible_final_two_years: bool,
    pub current_stock_spot_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub put_trigger_ratio_of_conversion_price: f64,
    pub days_below_put_trigger_so_far: usize,
    pub agm_notice_and_execution_trading_days: usize,
    pub proposed_defensive_conversion_price_yuan: f64,
    pub statutory_reset_floor_price_yuan: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub put_payout_per_100_par: f64,
    pub expected_put_exercise_rate_if_triggered: f64,
    pub issuer_unrestricted_cash_million_yuan: f64,
    pub emergency_liquidity_cost_rate: f64,
    pub pre_conversion_shares_million: f64,
}

impl CbPutTriggeredDownwardResetDefenseAndCashPreservationSpec {
    /// Derive spot, resolved conversion price, outstanding par and a
    /// par-plus-nonnegative-accrued payout. Put eligibility remains supplied;
    /// out-of-domain market and contract values are rejected, not clamped.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        in_put_eligible_final_two_years: bool,
        put_trigger_ratio_of_conversion_price: f64,
        days_below_put_trigger_so_far: usize,
        agm_notice_and_execution_trading_days: usize,
        proposed_defensive_conversion_price_yuan: f64,
        statutory_reset_floor_price_yuan: f64,
        expected_put_exercise_rate_if_triggered: f64,
        issuer_unrestricted_cash_million_yuan: f64,
        emergency_liquidity_cost_rate: f64,
        pre_conversion_shares_million: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let candidate = Self {
            in_put_eligible_final_two_years,
            current_stock_spot_yuan: ctx.market.spot,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            put_trigger_ratio_of_conversion_price,
            days_below_put_trigger_so_far,
            agm_notice_and_execution_trading_days,
            proposed_defensive_conversion_price_yuan,
            statutory_reset_floor_price_yuan,
            outstanding_cb_par_million_yuan: ctx.contract.state.outstanding_principal,
            put_payout_per_100_par: 100.0 + bridge.accrued_interest_per_100.max(0.0),
            expected_put_exercise_rate_if_triggered,
            issuer_unrestricted_cash_million_yuan,
            emergency_liquidity_cost_rate,
            pre_conversion_shares_million,
        };
        evaluate_cb_put_triggered_downward_reset_defense_and_cash_preservation(&candidate)?;
        Ok(candidate)
    }
}

/// Put liquidity exposure versus full-conversion dilution cost. Net benefit is
/// a window-conditional comparison, not gated by preemption feasibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutTriggeredDownwardResetDefenseAndCashPreservationReport {
    pub current_put_trigger_price_yuan: f64,
    pub post_reset_put_trigger_price_yuan: f64,
    pub is_currently_accumulating_put_days: bool,
    pub can_defensive_reset_preempt_put_trigger: bool,
    pub unhedged_put_cash_outflow_million_yuan: f64,
    pub put_liquidity_shortfall_million_yuan: f64,
    pub put_distress_financing_cost_million_yuan: f64,
    pub pre_reset_full_conversion_dilution_ratio: f64,
    pub post_reset_full_conversion_dilution_ratio: f64,
    pub incremental_defensive_reset_dilution_ratio: f64,
    pub incremental_dilution_equity_cost_million_yuan: f64,
    pub net_issuer_defensive_reset_benefit_million_yuan: f64,
}

/// Compare a strictly-before-day-30 defensive reset against the supplied
/// conditional-put cash outflow and incremental full-conversion equity dilution.
pub fn evaluate_cb_put_triggered_downward_reset_defense_and_cash_preservation(
    spec: &CbPutTriggeredDownwardResetDefenseAndCashPreservationSpec,
) -> Result<CbPutTriggeredDownwardResetDefenseAndCashPreservationReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb put triggered downward reset defense and cash preservation spec"
                .to_string(),
        )
    };
    if [
        spec.current_stock_spot_yuan,
        spec.current_conversion_price_yuan,
        spec.put_trigger_ratio_of_conversion_price,
        spec.proposed_defensive_conversion_price_yuan,
        spec.statutory_reset_floor_price_yuan,
        spec.outstanding_cb_par_million_yuan,
        spec.put_payout_per_100_par,
        spec.expected_put_exercise_rate_if_triggered,
        spec.issuer_unrestricted_cash_million_yuan,
        spec.emergency_liquidity_cost_rate,
        spec.pre_conversion_shares_million,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(1.0..=300.0).contains(&spec.current_stock_spot_yuan)
        || !(2.0..=500.0).contains(&spec.current_conversion_price_yuan)
        || !(0.50..=0.85).contains(&spec.put_trigger_ratio_of_conversion_price)
        || spec.days_below_put_trigger_so_far > 30
        || !(5..=25).contains(&spec.agm_notice_and_execution_trading_days)
        || !(1.0..=500.0).contains(&spec.proposed_defensive_conversion_price_yuan)
        || !(1.0..=500.0).contains(&spec.statutory_reset_floor_price_yuan)
        || spec.proposed_defensive_conversion_price_yuan > spec.current_conversion_price_yuan
        || spec.proposed_defensive_conversion_price_yuan < spec.statutory_reset_floor_price_yuan
        || !(10.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        || !(100.0..=110.0).contains(&spec.put_payout_per_100_par)
        || !(0.05..=1.0).contains(&spec.expected_put_exercise_rate_if_triggered)
        || !(0.0..=50_000.0).contains(&spec.issuer_unrestricted_cash_million_yuan)
        || !(0.02..=0.30).contains(&spec.emergency_liquidity_cost_rate)
        || !(10.0..=50_000.0).contains(&spec.pre_conversion_shares_million)
    {
        return Err(invalid());
    }
    let current_put_trigger_price_yuan =
        spec.current_conversion_price_yuan * spec.put_trigger_ratio_of_conversion_price;
    let post_reset_put_trigger_price_yuan =
        spec.proposed_defensive_conversion_price_yuan * spec.put_trigger_ratio_of_conversion_price;
    let is_currently_accumulating_put_days = spec.in_put_eligible_final_two_years
        && spec.current_stock_spot_yuan < current_put_trigger_price_yuan;
    let can_defensive_reset_preempt_put_trigger = spec.in_put_eligible_final_two_years
        && spec.days_below_put_trigger_so_far + spec.agm_notice_and_execution_trading_days < 30
        && post_reset_put_trigger_price_yuan <= spec.current_stock_spot_yuan;
    let unhedged_put_cash_outflow_million_yuan = if spec.in_put_eligible_final_two_years {
        spec.outstanding_cb_par_million_yuan * spec.put_payout_per_100_par / 100.0
            * spec.expected_put_exercise_rate_if_triggered
    } else {
        0.0
    };
    let put_liquidity_shortfall_million_yuan = (unhedged_put_cash_outflow_million_yuan
        - spec.issuer_unrestricted_cash_million_yuan)
        .max(0.0);
    let put_distress_financing_cost_million_yuan = (unhedged_put_cash_outflow_million_yuan
        + put_liquidity_shortfall_million_yuan)
        * spec.emergency_liquidity_cost_rate;
    let shares_pre_million =
        spec.outstanding_cb_par_million_yuan / spec.current_conversion_price_yuan;
    let shares_post_million =
        spec.outstanding_cb_par_million_yuan / spec.proposed_defensive_conversion_price_yuan;
    let pre_reset_full_conversion_dilution_ratio =
        shares_pre_million / (spec.pre_conversion_shares_million + shares_pre_million);
    let post_reset_full_conversion_dilution_ratio =
        shares_post_million / (spec.pre_conversion_shares_million + shares_post_million);
    let (added, incremental_defensive_reset_dilution_ratio) = super::reset_increments(
        spec.pre_conversion_shares_million,
        shares_pre_million,
        shares_post_million,
        spec.current_conversion_price_yuan,
        spec.proposed_defensive_conversion_price_yuan,
    );
    let incremental_dilution_equity_cost_million_yuan =
        added * spec.current_stock_spot_yuan * (1.0 - post_reset_full_conversion_dilution_ratio);
    let net_issuer_defensive_reset_benefit_million_yuan = if spec.in_put_eligible_final_two_years {
        put_distress_financing_cost_million_yuan - incremental_dilution_equity_cost_million_yuan
    } else {
        0.0
    };
    let report = CbPutTriggeredDownwardResetDefenseAndCashPreservationReport {
        current_put_trigger_price_yuan,
        post_reset_put_trigger_price_yuan,
        is_currently_accumulating_put_days,
        can_defensive_reset_preempt_put_trigger,
        unhedged_put_cash_outflow_million_yuan,
        put_liquidity_shortfall_million_yuan,
        put_distress_financing_cost_million_yuan,
        pre_reset_full_conversion_dilution_ratio,
        post_reset_full_conversion_dilution_ratio,
        incremental_defensive_reset_dilution_ratio,
        incremental_dilution_equity_cost_million_yuan,
        net_issuer_defensive_reset_benefit_million_yuan,
    };
    if [
        report.current_put_trigger_price_yuan,
        report.post_reset_put_trigger_price_yuan,
        report.unhedged_put_cash_outflow_million_yuan,
        report.put_liquidity_shortfall_million_yuan,
        report.put_distress_financing_cost_million_yuan,
        report.pre_reset_full_conversion_dilution_ratio,
        report.post_reset_full_conversion_dilution_ratio,
        report.incremental_defensive_reset_dilution_ratio,
        report.incremental_dilution_equity_cost_million_yuan,
        report.net_issuer_defensive_reset_benefit_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Final-two-interest-years put scenario. Observed counters are supplied by the
/// caller; this diagnostic does not maintain an exercise or reset event ledger.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionSpec {
    pub current_interest_bearing_year: usize,
    pub total_maturity_interest_years: usize,
    pub accumulated_below_70pct_days_in_current_window: usize,
    pub trading_days_remaining_in_current_interest_year: usize,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub put_trigger_threshold_ratio: f64,
    pub put_clean_price_per_100: f64,
    pub current_accrued_interest_per_100: f64,
    pub pure_bond_floor_without_put_per_100: f64,
    pub issuer_unrestricted_cash_to_outstanding_cb_ratio: f64,
    pub downward_reset_board_evasion_probability: f64,
}

impl CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionSpec {
    /// Approximate the interest year from remaining maturity on a six-year
    /// template; explicit counters and issuer assumptions are evaluator-owned.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        accumulated_below_70pct_days_in_current_window: usize,
        trading_days_remaining_in_current_interest_year: usize,
        put_trigger_threshold_ratio: f64,
        put_clean_price_per_100: f64,
        issuer_unrestricted_cash_to_outstanding_cb_ratio: f64,
        downward_reset_board_evasion_probability: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let total_maturity_interest_years = 6usize;
        let rem_years = bridge.remaining_maturity_years.clamp(0.05, 6.0);
        let elapsed_years = (6.0 - rem_years).clamp(0.0, 5.99);
        let current_interest_bearing_year = (elapsed_years.floor() as usize + 1).clamp(1, 6);
        let current_stock_price_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let current_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let current_accrued_interest_per_100 = bridge.accrued_interest_per_100.clamp(0.0, 5.0);
        let pure_bond_floor_without_put_per_100 =
            bridge.engine_bond_floor_per_100.clamp(60.0, 120.0);
        Ok(Self {
            current_interest_bearing_year,
            total_maturity_interest_years,
            accumulated_below_70pct_days_in_current_window,
            trading_days_remaining_in_current_interest_year,
            current_stock_price_yuan,
            current_conversion_price_yuan,
            put_trigger_threshold_ratio,
            put_clean_price_per_100,
            current_accrued_interest_per_100,
            pure_bond_floor_without_put_per_100,
            issuer_unrestricted_cash_to_outstanding_cb_ratio,
            downward_reset_board_evasion_probability,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionReport {
    pub is_inside_final_two_interest_years_put_window: bool,
    pub effective_valid_put_counter_days: usize,
    pub remaining_days_needed_to_trigger_put: usize,
    pub can_complete_30day_count_before_interest_year_rollover: bool,
    pub current_put_trigger_stock_price_yuan: f64,
    pub full_put_exercise_dirty_payout_per_100: f64,
    pub standalone_put_floor_uplift_over_bond_floor_per_100: f64,
    pub probability_weighted_effective_put_protection_per_100: f64,
    pub effective_put_supported_cb_floor_per_100: f64,
    pub minimum_conversion_price_reset_to_clear_70pct_trigger_yuan: f64,
    pub is_counter_wiped_by_interest_year_boundary_rollover: bool,
}

/// Apply the supplied window/progress and reset-evasion weights. A rollover flag
/// describes future counter expiry. The weighted support is a scenario score
/// and can stay positive even when this year's right cannot vest.
/// The reset price reaches equality with the strict below-threshold condition.
pub fn evaluate_cb_put_trigger_final_two_years_calendar_boundary_and_reset_evasion(
    spec: &CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionSpec,
) -> Result<CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionReport, crate::errors::CcbError>
{
    let domains = [
        (spec.current_stock_price_yuan, 1.0, 500.0),
        (spec.current_conversion_price_yuan, 1.0, 500.0),
        (spec.put_trigger_threshold_ratio, 0.50, 0.80),
        (spec.put_clean_price_per_100, 100.0, 105.0),
        (spec.current_accrued_interest_per_100, 0.0, 5.0),
        (spec.pure_bond_floor_without_put_per_100, 50.0, 125.0),
        (
            spec.issuer_unrestricted_cash_to_outstanding_cb_ratio,
            0.0,
            5.0,
        ),
        (spec.downward_reset_board_evasion_probability, 0.0, 1.0),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
        || !(5..=6).contains(&spec.total_maturity_interest_years)
        || !(1..=spec.total_maturity_interest_years).contains(&spec.current_interest_bearing_year)
        || spec.accumulated_below_70pct_days_in_current_window > 30
        || !(1..=250).contains(&spec.trading_days_remaining_in_current_interest_year)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB final-two-interest-years put boundary and reset evasion specification"
                .into(),
        ));
    }
    let is_inside_final_two_interest_years_put_window =
        spec.current_interest_bearing_year + 1 >= spec.total_maturity_interest_years;
    let effective_valid_put_counter_days = if is_inside_final_two_interest_years_put_window {
        spec.accumulated_below_70pct_days_in_current_window
    } else {
        0
    };
    let remaining_days_needed_to_trigger_put =
        30usize.saturating_sub(effective_valid_put_counter_days);
    let can_complete_30day_count_before_interest_year_rollover =
        is_inside_final_two_interest_years_put_window
            && spec.trading_days_remaining_in_current_interest_year
                >= remaining_days_needed_to_trigger_put;
    let is_counter_wiped_by_interest_year_boundary_rollover =
        !is_inside_final_two_interest_years_put_window
            || (remaining_days_needed_to_trigger_put > 0
                && spec.trading_days_remaining_in_current_interest_year
                    < remaining_days_needed_to_trigger_put);
    let current_put_trigger_stock_price_yuan =
        spec.put_trigger_threshold_ratio * spec.current_conversion_price_yuan;
    let full_put_exercise_dirty_payout_per_100 =
        spec.put_clean_price_per_100 + spec.current_accrued_interest_per_100;
    let standalone_put_floor_uplift_over_bond_floor_per_100 =
        (full_put_exercise_dirty_payout_per_100 - spec.pure_bond_floor_without_put_per_100)
            .max(0.0);
    let progress_weight = if !is_inside_final_two_interest_years_put_window {
        0.15
    } else if can_complete_30day_count_before_interest_year_rollover {
        0.50 + 0.50 * (effective_valid_put_counter_days as f64 / 30.0)
    } else {
        0.25
    };
    let cash_credibility_factor = spec
        .issuer_unrestricted_cash_to_outstanding_cb_ratio
        .min(1.0);
    let effective_survival_of_put_right = progress_weight
        * (1.0 - 0.50 * spec.downward_reset_board_evasion_probability)
        * (0.50 + 0.50 * cash_credibility_factor);
    let probability_weighted_effective_put_protection_per_100 =
        standalone_put_floor_uplift_over_bond_floor_per_100 * effective_survival_of_put_right;
    let effective_put_supported_cb_floor_per_100 = spec.pure_bond_floor_without_put_per_100
        + probability_weighted_effective_put_protection_per_100;
    let minimum_conversion_price_reset_to_clear_70pct_trigger_yuan =
        (spec.current_stock_price_yuan / spec.put_trigger_threshold_ratio)
            .min(spec.current_conversion_price_yuan);
    let report = CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionReport {
        is_inside_final_two_interest_years_put_window,
        effective_valid_put_counter_days,
        remaining_days_needed_to_trigger_put,
        can_complete_30day_count_before_interest_year_rollover,
        current_put_trigger_stock_price_yuan,
        full_put_exercise_dirty_payout_per_100,
        standalone_put_floor_uplift_over_bond_floor_per_100,
        probability_weighted_effective_put_protection_per_100,
        effective_put_supported_cb_floor_per_100,
        minimum_conversion_price_reset_to_clear_70pct_trigger_yuan,
        is_counter_wiped_by_interest_year_boundary_rollover,
    };
    if [
        report.current_put_trigger_stock_price_yuan,
        report.full_put_exercise_dirty_payout_per_100,
        report.standalone_put_floor_uplift_over_bond_floor_per_100,
        report.probability_weighted_effective_put_protection_per_100,
        report.effective_put_supported_cb_floor_per_100,
        report.minimum_conversion_price_reset_to_clear_70pct_trigger_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB final-two-interest-years put boundary and reset evasion result is non-finite"
                .into(),
        ));
    }
    Ok(report)
}
