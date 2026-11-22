//! Market-maker quote obligations, DMA price-cage latency, intraday order-book execution, margin/lending rules, bondholder governance, Campisi Greeks, and odd-lot conversion.

use super::common::all_finite;
use super::*;
use serde::{Deserialize, Serialize};

/// Shanghai and Shenzhen convertible-bond trading venues.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChineseCbExchangeVenue {
    ShanghaiSse,
    ShenzhenSzse,
}

/// Intraday circuit-breaker status for Chinese convertible bonds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CbTradingRegimeStatus {
    NormalContinuousTrading,
    FirstSuspension30MinAt20Pct,
    SuspendedUntil1457At30Pct,
    LockedAtDailyLimit,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMicrostructureSpec {
    pub venue: ChineseCbExchangeVenue,
    pub is_ipo_first_day: bool,
    pub previous_close_clean_price: f64,
    pub current_clean_price: f64,
    pub accrued_interest: f64,
    pub current_spot_price: f64,
    pub conversion_price: f64,
    pub cb_commission_rate: f64,
    pub equity_commission_rate: f64,
    pub equity_stamp_duty_rate: f64,
    pub overnight_equity_volatility_daily: f64,
}

impl CbMicrostructureSpec {
    /// Use bridge clean price/accrual and resolved spot/conversion price.
    /// Previous close, venue, listing status and trading costs remain explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        venue: ChineseCbExchangeVenue,
        is_ipo_first_day: bool,
        previous_close_clean_price: f64,
        cb_commission_rate: f64,
        equity_commission_rate: f64,
        equity_stamp_duty_rate: f64,
        overnight_equity_volatility_daily: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            venue,
            is_ipo_first_day,
            previous_close_clean_price,
            current_clean_price: bridge.effective_clean_price_per_100,
            accrued_interest: bridge.accrued_interest_per_100,
            current_spot_price: ctx.market.spot,
            conversion_price: ctx.contract.state.conversion_price,
            cb_commission_rate,
            equity_commission_rate,
            equity_stamp_duty_rate,
            overnight_equity_volatility_daily,
        };
        let _ = evaluate_chinese_cb_trading_microstructure(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMicrostructureReport {
    pub daily_lower_limit_price: f64,
    pub daily_upper_limit_price: f64,
    pub first_upward_suspension_price: f64,
    pub second_upward_suspension_price: f64,
    pub first_downward_suspension_price: f64,
    pub second_downward_suspension_price: f64,
    pub order_cage_lower_price: f64,
    pub order_cage_upper_price: f64,
    pub trading_regime_status: CbTradingRegimeStatus,
    pub t0_round_trip_breakeven_rmb: f64,
    pub raw_conversion_discount_bps: f64,
    pub net_locked_conversion_arb_edge_bps: f64,
    pub unhedged_t1_delivery_var95_bps: f64,
}

/// Evaluate Chinese CB price cages, temporary suspensions, and conversion
/// arbitrage frictions for an SSE or SZSE quote.
pub fn evaluate_chinese_cb_trading_microstructure(
    spec: &CbMicrostructureSpec,
) -> Result<CbMicrostructureReport, crate::errors::CcbError> {
    let finite = [
        spec.previous_close_clean_price,
        spec.current_clean_price,
        spec.accrued_interest,
        spec.current_spot_price,
        spec.conversion_price,
        spec.cb_commission_rate,
        spec.equity_commission_rate,
        spec.equity_stamp_duty_rate,
        spec.overnight_equity_volatility_daily,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || spec.previous_close_clean_price <= 0.0
        || spec.current_clean_price <= 0.0
        || spec.accrued_interest < 0.0
        || spec.current_spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.cb_commission_rate < 0.0
        || spec.equity_commission_rate < 0.0
        || spec.equity_stamp_duty_rate < 0.0
        || spec.overnight_equity_volatility_daily < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "Chinese CB microstructure inputs are outside their finite domain".into(),
        ));
    }
    let round_tick = |value: f64| (value * 1_000.0).round() / 1_000.0;
    let first_upward_suspension_price = round_tick(spec.previous_close_clean_price * 1.20);
    let second_upward_suspension_price = round_tick(spec.previous_close_clean_price * 1.30);
    let first_downward_suspension_price = round_tick(spec.previous_close_clean_price * 0.80);
    let second_downward_suspension_price = round_tick(spec.previous_close_clean_price * 0.70);
    let (daily_upper_limit_price, daily_lower_limit_price) = if spec.is_ipo_first_day {
        (
            round_tick(spec.previous_close_clean_price * 1.573),
            round_tick(spec.previous_close_clean_price * 0.567),
        )
    } else {
        (
            first_upward_suspension_price,
            first_downward_suspension_price,
        )
    };
    let order_cage_lower_price =
        round_tick(spec.current_clean_price * 0.90).max(daily_lower_limit_price);
    let order_cage_upper_price =
        round_tick(spec.current_clean_price * 1.10).min(daily_upper_limit_price);
    let trading_regime_status = if spec.current_clean_price >= daily_upper_limit_price - 1e-6
        || spec.current_clean_price <= daily_lower_limit_price + 1e-6
    {
        CbTradingRegimeStatus::LockedAtDailyLimit
    } else if spec.is_ipo_first_day
        && (spec.current_clean_price >= second_upward_suspension_price - 1e-6
            || spec.current_clean_price <= second_downward_suspension_price + 1e-6)
    {
        CbTradingRegimeStatus::SuspendedUntil1457At30Pct
    } else if spec.is_ipo_first_day
        && (spec.current_clean_price >= first_upward_suspension_price - 1e-6
            || spec.current_clean_price <= first_downward_suspension_price + 1e-6)
    {
        CbTradingRegimeStatus::FirstSuspension30MinAt20Pct
    } else {
        CbTradingRegimeStatus::NormalContinuousTrading
    };
    let t0_round_trip_breakeven_rmb =
        2.0 * spec.current_clean_price * spec.cb_commission_rate + 0.001;
    let parity = (100.0 / spec.conversion_price) * spec.current_spot_price;
    let raw_conversion_discount_bps =
        (parity - spec.current_clean_price) / spec.current_clean_price * 1e4;
    let total_cost_bps =
        (spec.cb_commission_rate + spec.equity_commission_rate + spec.equity_stamp_duty_rate) * 1e4;
    let net_locked_conversion_arb_edge_bps = raw_conversion_discount_bps - total_cost_bps;
    let unhedged_t1_delivery_var95_bps = 1.6448536269514722
        * spec.overnight_equity_volatility_daily
        * (parity / spec.current_clean_price)
        * 1e4;
    let outputs = [
        daily_lower_limit_price,
        daily_upper_limit_price,
        first_upward_suspension_price,
        second_upward_suspension_price,
        first_downward_suspension_price,
        second_downward_suspension_price,
        order_cage_lower_price,
        order_cage_upper_price,
        t0_round_trip_breakeven_rmb,
        raw_conversion_discount_bps,
        net_locked_conversion_arb_edge_bps,
        unhedged_t1_delivery_var95_bps,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(CbMicrostructureReport {
        daily_lower_limit_price,
        daily_upper_limit_price,
        first_upward_suspension_price,
        second_upward_suspension_price,
        first_downward_suspension_price,
        second_downward_suspension_price,
        order_cage_lower_price,
        order_cage_upper_price,
        trading_regime_status,
        t0_round_trip_breakeven_rmb,
        raw_conversion_discount_bps,
        net_locked_conversion_arb_edge_bps,
        unhedged_t1_delivery_var95_bps,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayLeadLagObservation {
    pub lagged_stock_return: f64,
    pub current_stock_return: f64,
    pub current_cb_return: f64,
    pub cb_bid_volume: f64,
    pub cb_ask_volume: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CbIntradayMicrostructureSpec {
    pub observations: Vec<CbIntradayLeadLagObservation>,
    pub theoretical_equity_delta: f64,
    pub latest_stock_intraday_return: f64,
    pub stock_daily_limit_up_pct: f64,
    pub limit_up_bid_queue_to_float_ratio: f64,
    pub round_trip_t0_cost_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayMicrostructureReport {
    pub contemporaneous_pass_through_beta: f64,
    pub lagged_stock_lead_beta: f64,
    pub aggregate_order_book_imbalance: f64,
    pub is_stock_at_limit_up_lock: bool,
    pub limit_up_spillover_premium_expansion_bps: f64,
    pub latest_basis_dislocation_bps: f64,
    pub expected_next_bar_cb_return_bps: f64,
    pub net_t0_stat_arb_edge_bps: f64,
}

pub fn evaluate_cb_intraday_lead_lag_and_t0_stat_arb(
    spec: &CbIntradayMicrostructureSpec,
) -> Result<CbIntradayMicrostructureReport, crate::errors::CcbError> {
    if spec.observations.len() < 4 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "intraday lead-lag requires at least four observations".into(),
        ));
    }
    let spec_inputs = [
        spec.theoretical_equity_delta,
        spec.latest_stock_intraday_return,
        spec.stock_daily_limit_up_pct,
        spec.limit_up_bid_queue_to_float_ratio,
        spec.round_trip_t0_cost_bps,
    ];
    if !all_finite(&spec_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "intraday microstructure inputs must be finite".into(),
        ));
    }
    if !(0.0 < spec.theoretical_equity_delta && spec.theoretical_equity_delta <= 1.0)
        || !(0.05..=0.30).contains(&spec.stock_daily_limit_up_pct)
        || !(0.0..=1.0).contains(&spec.limit_up_bid_queue_to_float_ratio)
        || !(0.0..200.0).contains(&spec.round_trip_t0_cost_bps)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "intraday microstructure inputs are outside their domains".into(),
        ));
    }
    for observation in &spec.observations {
        let inputs = [
            observation.lagged_stock_return,
            observation.current_stock_return,
            observation.current_cb_return,
            observation.cb_bid_volume,
            observation.cb_ask_volume,
        ];
        if !all_finite(&inputs)
            || !(-0.50..0.50).contains(&observation.lagged_stock_return)
            || !(-0.50..0.50).contains(&observation.current_stock_return)
            || !(-0.50..0.50).contains(&observation.current_cb_return)
            || observation.cb_bid_volume < 0.0
            || observation.cb_ask_volume < 0.0
            || observation.cb_bid_volume + observation.cb_ask_volume <= 0.0
        {
            return Err(crate::errors::CcbError::InvalidRequest(
                "intraday observations are outside their domains".into(),
            ));
        }
    }

    let n = spec.observations.len() as f64;
    let mut mean_lagged_stock = 0.0;
    let mut mean_current_stock = 0.0;
    let mut mean_current_cb = 0.0;
    let mut total_bid = 0.0;
    let mut total_ask = 0.0;
    for observation in &spec.observations {
        mean_lagged_stock += observation.lagged_stock_return;
        mean_current_stock += observation.current_stock_return;
        mean_current_cb += observation.current_cb_return;
        total_bid += observation.cb_bid_volume;
        total_ask += observation.cb_ask_volume;
    }
    mean_lagged_stock /= n;
    mean_current_stock /= n;
    mean_current_cb /= n;
    let mut lagged_variance_sum = 0.0;
    let mut current_variance_sum = 0.0;
    let mut lagged_covariance_sum = 0.0;
    let mut contemporaneous_covariance_sum = 0.0;
    for observation in &spec.observations {
        let lagged_centered = observation.lagged_stock_return - mean_lagged_stock;
        let current_centered = observation.current_stock_return - mean_current_stock;
        let cb_centered = observation.current_cb_return - mean_current_cb;
        lagged_variance_sum += lagged_centered * lagged_centered;
        current_variance_sum += current_centered * current_centered;
        lagged_covariance_sum += lagged_centered * cb_centered;
        contemporaneous_covariance_sum += current_centered * cb_centered;
    }
    let sample_denominator = n - 1.0;
    let lagged_sample_variance = lagged_variance_sum / sample_denominator;
    let current_sample_variance = current_variance_sum / sample_denominator;
    let lagged_sample_covariance = lagged_covariance_sum / sample_denominator;
    let contemporaneous_sample_covariance = contemporaneous_covariance_sum / sample_denominator;
    if !lagged_sample_variance.is_finite()
        || !current_sample_variance.is_finite()
        || lagged_sample_variance <= 1e-12
        || current_sample_variance <= 1e-12
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "intraday stock return sample variance must be positive".into(),
        ));
    }
    let contemporaneous_pass_through_beta =
        contemporaneous_sample_covariance / current_sample_variance;
    let lagged_stock_lead_beta = lagged_sample_covariance / lagged_sample_variance;
    let aggregate_order_book_imbalance = (total_bid - total_ask) / (total_bid + total_ask);
    let is_stock_at_limit_up_lock =
        spec.latest_stock_intraday_return >= spec.stock_daily_limit_up_pct - 0.002;
    let limit_up_spillover_premium_expansion_bps = if is_stock_at_limit_up_lock {
        10_000.0
            * 0.035
            * spec.limit_up_bid_queue_to_float_ratio.sqrt()
            * spec.theoretical_equity_delta
    } else {
        0.0
    };
    let last = spec
        .observations
        .last()
        .expect("observation count validated above");
    let latest_basis_dislocation_bps = 10_000.0
        * (last.current_cb_return - spec.theoretical_equity_delta * last.current_stock_return);
    let lead_lag_momentum_bps = 10_000.0 * lagged_stock_lead_beta * last.current_stock_return;
    let obi_pressure_bps = 15.0 * aggregate_order_book_imbalance;
    let mean_reversion_pull_bps = -0.35 * latest_basis_dislocation_bps;
    let expected_next_bar_cb_return_bps = lead_lag_momentum_bps
        + obi_pressure_bps
        + mean_reversion_pull_bps
        + 0.25 * limit_up_spillover_premium_expansion_bps;
    let net_t0_stat_arb_edge_bps =
        (expected_next_bar_cb_return_bps.abs() - spec.round_trip_t0_cost_bps).max(0.0);
    let report = CbIntradayMicrostructureReport {
        contemporaneous_pass_through_beta,
        lagged_stock_lead_beta,
        aggregate_order_book_imbalance,
        is_stock_at_limit_up_lock,
        limit_up_spillover_premium_expansion_bps,
        latest_basis_dislocation_bps,
        expected_next_bar_cb_return_bps,
        net_t0_stat_arb_edge_bps,
    };
    if [
        report.contemporaneous_pass_through_beta,
        report.lagged_stock_lead_beta,
        report.aggregate_order_book_imbalance,
        report.limit_up_spillover_premium_expansion_bps,
        report.latest_basis_dislocation_bps,
        report.expected_next_bar_cb_return_bps,
        report.net_t0_stat_arb_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "intraday microstructure result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMicroCapSpeculativeBubbleCrashSpec {
    pub cb_market_dirty_price_100: f64,
    pub conversion_parity_100: f64,
    pub fundamental_bachelier_or_bs_fair_cb_price_100: f64,
    pub call_redemption_dirty_price_100: f64,
    pub remaining_outstanding_par_million_cny: f64,
    pub daily_turnover_volume_million_cny: f64,
    pub days_to_forced_call_last_trading_day: usize,
    pub expected_stock_impact_drawdown_on_unwind_ratio: f64,
}

impl CbMicroCapSpeculativeBubbleCrashSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        call_redemption_dirty_price_100: f64,
        remaining_outstanding_par_million_cny: f64,
        daily_turnover_volume_million_cny: f64,
        days_to_forced_call_last_trading_day: usize,
        expected_stock_impact_drawdown_on_unwind_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let fundamental_bachelier_or_bs_fair_cb_price_100 = (bridge.engine_bond_floor_per_100
            + bridge.engine_equity_option_value_per_100)
            .max(bridge.parity_per_100);
        let spec = Self {
            cb_market_dirty_price_100: bridge.effective_dirty_price_per_100,
            conversion_parity_100: bridge.parity_per_100,
            fundamental_bachelier_or_bs_fair_cb_price_100,
            call_redemption_dirty_price_100,
            remaining_outstanding_par_million_cny,
            daily_turnover_volume_million_cny,
            days_to_forced_call_last_trading_day,
            expected_stock_impact_drawdown_on_unwind_ratio,
        };
        let _ = evaluate_cb_micro_cap_speculative_bubble_and_forced_call_crash(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMicroCapSpeculativeBubbleCrashReport {
    pub daily_turnover_multiple: f64,
    pub speculative_bubble_over_fair_value_100: f64,
    pub speculative_bubble_share_of_market_price: f64,
    pub post_unwind_conversion_parity_100: f64,
    pub forced_call_terminal_convergence_value_100: f64,
    pub forced_call_cliff_expected_loss_100: f64,
    pub forced_call_cliff_expected_drawdown_ratio: f64,
    pub daily_implied_premium_decay_100: f64,
    pub float_scarcity_squeeze_intensity: f64,
    pub turnover_frenzy_intensity: f64,
    pub tail_crash_hazard_score: f64,
}

pub fn evaluate_cb_micro_cap_speculative_bubble_and_forced_call_crash(
    spec: &CbMicroCapSpeculativeBubbleCrashSpec,
) -> Result<CbMicroCapSpeculativeBubbleCrashReport, crate::errors::CcbError> {
    if !spec.cb_market_dirty_price_100.is_finite() || spec.cb_market_dirty_price_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB market dirty price must be finite and positive".into(),
        ));
    }
    if !spec.conversion_parity_100.is_finite() || spec.conversion_parity_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "conversion parity must be finite and positive".into(),
        ));
    }
    if !spec
        .fundamental_bachelier_or_bs_fair_cb_price_100
        .is_finite()
        || spec.fundamental_bachelier_or_bs_fair_cb_price_100 <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "fundamental fair CB price must be finite and positive".into(),
        ));
    }
    if !spec.call_redemption_dirty_price_100.is_finite()
        || !(100.0..=110.0).contains(&spec.call_redemption_dirty_price_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "call redemption dirty price must be finite and in [100, 110]".into(),
        ));
    }
    if !spec.remaining_outstanding_par_million_cny.is_finite()
        || spec.remaining_outstanding_par_million_cny <= 0.0
        || spec.remaining_outstanding_par_million_cny > 50_000.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "remaining outstanding par must be finite and in (0, 50000]".into(),
        ));
    }
    if !spec.daily_turnover_volume_million_cny.is_finite()
        || spec.daily_turnover_volume_million_cny < 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "daily turnover volume must be finite and non-negative".into(),
        ));
    }
    if !(1..=60).contains(&spec.days_to_forced_call_last_trading_day) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "days to forced call must be in [1, 60]".into(),
        ));
    }
    if !spec
        .expected_stock_impact_drawdown_on_unwind_ratio
        .is_finite()
        || !(0.0..=0.50).contains(&spec.expected_stock_impact_drawdown_on_unwind_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "expected stock drawdown ratio must be finite and in [0, 0.50]".into(),
        ));
    }

    let daily_turnover_multiple =
        spec.daily_turnover_volume_million_cny / spec.remaining_outstanding_par_million_cny;
    let speculative_bubble_over_fair_value_100 = (spec.cb_market_dirty_price_100
        - spec.fundamental_bachelier_or_bs_fair_cb_price_100)
        .max(0.0);
    let speculative_bubble_share_of_market_price =
        speculative_bubble_over_fair_value_100 / spec.cb_market_dirty_price_100;
    let post_unwind_conversion_parity_100 =
        spec.conversion_parity_100 * (1.0 - spec.expected_stock_impact_drawdown_on_unwind_ratio);
    let forced_call_terminal_convergence_value_100 =
        post_unwind_conversion_parity_100.max(spec.call_redemption_dirty_price_100);
    let forced_call_cliff_expected_loss_100 =
        (spec.cb_market_dirty_price_100 - forced_call_terminal_convergence_value_100).max(0.0);
    let forced_call_cliff_expected_drawdown_ratio =
        forced_call_cliff_expected_loss_100 / spec.cb_market_dirty_price_100;
    let daily_implied_premium_decay_100 =
        forced_call_cliff_expected_loss_100 / (spec.days_to_forced_call_last_trading_day as f64);
    let float_scarcity_squeeze_intensity = (1.0
        - (spec.remaining_outstanding_par_million_cny / 300.0).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);
    let turnover_frenzy_intensity = (daily_turnover_multiple / 5.0).clamp(0.0, 1.0);
    let tail_crash_hazard_score = (0.45 * speculative_bubble_share_of_market_price.clamp(0.0, 1.0)
        + 0.30 * float_scarcity_squeeze_intensity
        + 0.25 * turnover_frenzy_intensity)
        .clamp(0.0, 1.0);

    let report = CbMicroCapSpeculativeBubbleCrashReport {
        daily_turnover_multiple,
        speculative_bubble_over_fair_value_100,
        speculative_bubble_share_of_market_price,
        post_unwind_conversion_parity_100,
        forced_call_terminal_convergence_value_100,
        forced_call_cliff_expected_loss_100,
        forced_call_cliff_expected_drawdown_ratio,
        daily_implied_premium_decay_100,
        float_scarcity_squeeze_intensity,
        turnover_frenzy_intensity,
        tail_crash_hazard_score,
    };
    if [
        report.daily_turnover_multiple,
        report.speculative_bubble_over_fair_value_100,
        report.speculative_bubble_share_of_market_price,
        report.post_unwind_conversion_parity_100,
        report.forced_call_terminal_convergence_value_100,
        report.forced_call_cliff_expected_loss_100,
        report.forced_call_cliff_expected_drawdown_ratio,
        report.daily_implied_premium_decay_100,
        report.float_scarcity_squeeze_intensity,
        report.turnover_frenzy_intensity,
        report.tail_crash_hazard_score,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "micro-cap forced-call crash result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpeculativeFloatTurnoverRiskSpec {
    pub remaining_outstanding_par_million_yuan: f64,
    pub locked_or_long_term_held_fraction: f64,
    pub daily_trading_volume_par_million_yuan: f64,
    pub cb_market_price_100: f64,
    pub conversion_parity_100: f64,
    pub pure_bond_floor_100: f64,
    pub theoretical_embedded_call_value_100: f64,
    pub cumulative_3d_price_deviation_ratio: f64,
    pub regulatory_halt_base_probability_at_threshold: f64,
    pub post_halt_bubble_collapse_retention_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpeculativeFloatTurnoverRiskReport {
    pub effective_free_float_par_million_yuan: f64,
    pub effective_free_float_market_value_million_yuan: f64,
    pub nominal_daily_turnover_multiple: f64,
    pub effective_float_daily_turnover_multiple: f64,
    pub fundamental_intrinsic_anchor_100: f64,
    pub fundamental_fair_cb_value_100: f64,
    pub speculative_float_bubble_100: f64,
    pub speculative_bubble_share_of_price_ratio: f64,
    pub triggers_3d_30pct_abnormal_fluctuation_notice: bool,
    pub regulatory_surveillance_intensity_score: f64,
    pub implied_regulatory_halt_or_monitoring_probability: f64,
    pub post_halt_collapsed_cb_price_100: f64,
    pub expected_regulatory_drawdown_loss_100: f64,
    pub expected_post_risk_cb_price_100: f64,
}

pub fn evaluate_cb_speculative_float_turnover_and_regulatory_halt_risk(
    spec: &CbSpeculativeFloatTurnoverRiskSpec,
) -> Result<CbSpeculativeFloatTurnoverRiskReport, crate::errors::CcbError> {
    if !spec.remaining_outstanding_par_million_yuan.is_finite()
        || spec.remaining_outstanding_par_million_yuan <= 10.0
        || spec.remaining_outstanding_par_million_yuan > 5000.0
        || !spec.locked_or_long_term_held_fraction.is_finite()
        || !(0.0..=0.90).contains(&spec.locked_or_long_term_held_fraction)
        || !spec.daily_trading_volume_par_million_yuan.is_finite()
        || spec.daily_trading_volume_par_million_yuan < 0.0
        || !spec.cb_market_price_100.is_finite()
        || !(100.0..=600.0).contains(&spec.cb_market_price_100)
        || !spec.conversion_parity_100.is_finite()
        || !(20.0..=400.0).contains(&spec.conversion_parity_100)
        || !spec.pure_bond_floor_100.is_finite()
        || !(60.0..=130.0).contains(&spec.pure_bond_floor_100)
        || !spec.theoretical_embedded_call_value_100.is_finite()
        || !(0.0..=200.0).contains(&spec.theoretical_embedded_call_value_100)
        || !spec.cumulative_3d_price_deviation_ratio.is_finite()
        || !(-0.60..=2.0).contains(&spec.cumulative_3d_price_deviation_ratio)
        || !spec
            .regulatory_halt_base_probability_at_threshold
            .is_finite()
        || !(0.0..=1.0).contains(&spec.regulatory_halt_base_probability_at_threshold)
        || !spec.post_halt_bubble_collapse_retention_ratio.is_finite()
        || !(0.0..=1.0).contains(&spec.post_halt_bubble_collapse_retention_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "speculative-float turnover inputs violate their finite domains".into(),
        ));
    }

    let effective_free_float_par_million_yuan = spec.remaining_outstanding_par_million_yuan
        * (1.0 - spec.locked_or_long_term_held_fraction);
    let effective_free_float_market_value_million_yuan =
        effective_free_float_par_million_yuan * (spec.cb_market_price_100 / 100.0);
    let nominal_daily_turnover_multiple =
        spec.daily_trading_volume_par_million_yuan / spec.remaining_outstanding_par_million_yuan;
    let effective_float_daily_turnover_multiple =
        spec.daily_trading_volume_par_million_yuan / effective_free_float_par_million_yuan;
    let fundamental_intrinsic_anchor_100 = spec.conversion_parity_100.max(spec.pure_bond_floor_100);
    let fundamental_fair_cb_value_100 = (spec.pure_bond_floor_100
        + spec.theoretical_embedded_call_value_100)
        .max(spec.conversion_parity_100);
    let speculative_float_bubble_100 =
        (spec.cb_market_price_100 - fundamental_fair_cb_value_100).max(0.0);
    let speculative_bubble_share_of_price_ratio =
        speculative_float_bubble_100 / spec.cb_market_price_100;
    let triggers_3d_30pct_abnormal_fluctuation_notice =
        spec.cumulative_3d_price_deviation_ratio.abs() >= 0.30;
    let regulatory_surveillance_intensity_score = (effective_float_daily_turnover_multiple / 5.0)
        .min(3.0)
        + (speculative_bubble_share_of_price_ratio / 0.25).min(3.0)
        + (spec.cumulative_3d_price_deviation_ratio.max(0.0) / 0.30).min(3.0);
    let implied_regulatory_halt_or_monitoring_probability = (spec
        .regulatory_halt_base_probability_at_threshold
        * (regulatory_surveillance_intensity_score / 3.0))
        .clamp(0.0, 1.0);
    let post_halt_collapsed_cb_price_100 = fundamental_fair_cb_value_100
        + speculative_float_bubble_100 * spec.post_halt_bubble_collapse_retention_ratio;
    let expected_regulatory_drawdown_loss_100 = implied_regulatory_halt_or_monitoring_probability
        * (spec.cb_market_price_100 - post_halt_collapsed_cb_price_100);
    let expected_post_risk_cb_price_100 =
        spec.cb_market_price_100 - expected_regulatory_drawdown_loss_100;

    let report = CbSpeculativeFloatTurnoverRiskReport {
        effective_free_float_par_million_yuan,
        effective_free_float_market_value_million_yuan,
        nominal_daily_turnover_multiple,
        effective_float_daily_turnover_multiple,
        fundamental_intrinsic_anchor_100,
        fundamental_fair_cb_value_100,
        speculative_float_bubble_100,
        speculative_bubble_share_of_price_ratio,
        triggers_3d_30pct_abnormal_fluctuation_notice,
        regulatory_surveillance_intensity_score,
        implied_regulatory_halt_or_monitoring_probability,
        post_halt_collapsed_cb_price_100,
        expected_regulatory_drawdown_loss_100,
        expected_post_risk_cb_price_100,
    };
    if [
        report.effective_free_float_par_million_yuan,
        report.effective_free_float_market_value_million_yuan,
        report.nominal_daily_turnover_multiple,
        report.effective_float_daily_turnover_multiple,
        report.fundamental_intrinsic_anchor_100,
        report.fundamental_fair_cb_value_100,
        report.speculative_float_bubble_100,
        report.speculative_bubble_share_of_price_ratio,
        report.regulatory_surveillance_intensity_score,
        report.implied_regulatory_halt_or_monitoring_probability,
        report.post_halt_collapsed_cb_price_100,
        report.expected_regulatory_drawdown_loss_100,
        report.expected_post_risk_cb_price_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "speculative-float turnover result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayT0VsOvernightCarrySpec {
    pub previous_close_cb_price_100: f64,
    pub today_open_cb_price_100: f64,
    pub intraday_peak_cb_price_100: f64,
    pub today_close_cb_price_100: f64,
    pub stock_limit_up_seal_success_probability: f64,
    pub cb_return_if_stock_seals_limit_up: f64,
    pub cb_drawdown_if_stock_limit_up_breaks: f64,
    pub t0_round_trip_commission_and_slippage_ratio: f64,
    pub late_session_1450_liquidation_discount_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayT0VsOvernightCarryReport {
    pub realized_overnight_gap_return: f64,
    pub realized_intraday_open_to_close_return: f64,
    pub realized_close_to_close_total_return: f64,
    pub intraday_peak_surge_from_open_return: f64,
    pub intraday_peak_to_close_fade_ratio: f64,
    pub overnight_minus_intraday_return_scissors: f64,
    pub limit_up_chase_expected_gross_return: f64,
    pub limit_up_chase_expected_net_t0_return: f64,
    pub breakeven_stock_seal_probability: f64,
    pub closing_auction_discount_capture_expected_net_return: f64,
    pub is_limit_up_t0_chase_positive_ev: bool,
}

pub fn evaluate_cb_intraday_t0_vs_overnight_gap_carry_attribution(
    spec: &CbIntradayT0VsOvernightCarrySpec,
) -> Result<CbIntradayT0VsOvernightCarryReport, crate::errors::CcbError> {
    if !spec.previous_close_cb_price_100.is_finite()
        || !(70.0..=400.0).contains(&spec.previous_close_cb_price_100)
        || !spec.today_open_cb_price_100.is_finite()
        || !(70.0..=400.0).contains(&spec.today_open_cb_price_100)
        || !spec.intraday_peak_cb_price_100.is_finite()
        || !(spec.today_open_cb_price_100..=500.0).contains(&spec.intraday_peak_cb_price_100)
        || !spec.today_close_cb_price_100.is_finite()
        || !(70.0..=spec.intraday_peak_cb_price_100).contains(&spec.today_close_cb_price_100)
        || !spec.stock_limit_up_seal_success_probability.is_finite()
        || !(0.0..=1.0).contains(&spec.stock_limit_up_seal_success_probability)
        || !spec.cb_return_if_stock_seals_limit_up.is_finite()
        || !(0.0..=0.30).contains(&spec.cb_return_if_stock_seals_limit_up)
        || !spec.cb_drawdown_if_stock_limit_up_breaks.is_finite()
        || !(0.0..=0.30).contains(&spec.cb_drawdown_if_stock_limit_up_breaks)
        || spec.cb_drawdown_if_stock_limit_up_breaks <= 0.0
        || !spec.t0_round_trip_commission_and_slippage_ratio.is_finite()
        || !(0.0..=0.02).contains(&spec.t0_round_trip_commission_and_slippage_ratio)
        || !spec
            .late_session_1450_liquidation_discount_ratio
            .is_finite()
        || !(0.0..=0.05).contains(&spec.late_session_1450_liquidation_discount_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "intraday T+0 versus overnight carry fields are outside their finite domains".into(),
        ));
    }

    let realized_overnight_gap_return =
        spec.today_open_cb_price_100 / spec.previous_close_cb_price_100 - 1.0;
    let realized_intraday_open_to_close_return =
        spec.today_close_cb_price_100 / spec.today_open_cb_price_100 - 1.0;
    let realized_close_to_close_total_return =
        spec.today_close_cb_price_100 / spec.previous_close_cb_price_100 - 1.0;
    let intraday_peak_surge_from_open_return =
        spec.intraday_peak_cb_price_100 / spec.today_open_cb_price_100 - 1.0;
    let intraday_peak_to_close_fade_ratio = (spec.intraday_peak_cb_price_100
        - spec.today_close_cb_price_100)
        / spec.intraday_peak_cb_price_100;
    let overnight_minus_intraday_return_scissors =
        realized_overnight_gap_return - realized_intraday_open_to_close_return;
    let limit_up_chase_expected_gross_return = spec.stock_limit_up_seal_success_probability
        * spec.cb_return_if_stock_seals_limit_up
        - (1.0 - spec.stock_limit_up_seal_success_probability)
            * spec.cb_drawdown_if_stock_limit_up_breaks;
    let limit_up_chase_expected_net_t0_return =
        limit_up_chase_expected_gross_return - spec.t0_round_trip_commission_and_slippage_ratio;
    let breakeven_stock_seal_probability = ((spec.cb_drawdown_if_stock_limit_up_breaks
        + spec.t0_round_trip_commission_and_slippage_ratio)
        / (spec.cb_return_if_stock_seals_limit_up + spec.cb_drawdown_if_stock_limit_up_breaks))
        .clamp(0.0, 1.0);
    let closing_auction_discount_capture_expected_net_return = spec
        .late_session_1450_liquidation_discount_ratio
        - spec.t0_round_trip_commission_and_slippage_ratio;
    let report = CbIntradayT0VsOvernightCarryReport {
        realized_overnight_gap_return,
        realized_intraday_open_to_close_return,
        realized_close_to_close_total_return,
        intraday_peak_surge_from_open_return,
        intraday_peak_to_close_fade_ratio,
        overnight_minus_intraday_return_scissors,
        limit_up_chase_expected_gross_return,
        limit_up_chase_expected_net_t0_return,
        breakeven_stock_seal_probability,
        closing_auction_discount_capture_expected_net_return,
        is_limit_up_t0_chase_positive_ev: limit_up_chase_expected_net_t0_return > 0.0,
    };
    if [
        report.realized_overnight_gap_return,
        report.realized_intraday_open_to_close_return,
        report.realized_close_to_close_total_return,
        report.intraday_peak_surge_from_open_return,
        report.intraday_peak_to_close_fade_ratio,
        report.overnight_minus_intraday_return_scissors,
        report.limit_up_chase_expected_gross_return,
        report.limit_up_chase_expected_net_t0_return,
        report.breakeven_stock_seal_probability,
        report.closing_auction_discount_capture_expected_net_return,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "intraday T+0 versus overnight carry result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for comparing direct stock borrowing, an OTC total-return swap, and
/// an index-futures beta proxy as delta-neutral hedges for a convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHedgingChannelComparisonSpec {
    pub cb_notional_million_yuan: f64,
    pub cb_delta_hedge_ratio: f64,
    pub expected_gross_gamma_scalping_and_coupon_alpha_rate: f64,
    pub direct_stock_borrow_annual_fee_rate: f64,
    pub annual_expected_recall_events: f64,
    pub per_recall_execution_slippage_ratio: f64,
    pub trs_total_return_swap_annual_spread_rate: f64,
    pub trs_margin_deposit_ratio: f64,
    pub funding_opportunity_cost_rate: f64,
    pub index_futures_annualized_backwardation_drag_rate: f64,
    pub idiosyncratic_basis_tracking_error_annual_vol: f64,
    pub risk_aversion_penalty_lambda: f64,
}

/// Net carry and selected-channel output for the delta-neutral hedge
/// comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHedgingChannelComparisonReport {
    pub direct_borrow_all_in_annual_cost_rate: f64,
    pub direct_borrow_net_annual_alpha_rate: f64,
    pub trs_all_in_annual_cost_rate: f64,
    pub trs_net_annual_alpha_rate: f64,
    pub index_futures_basis_and_risk_penalty_rate: f64,
    pub index_futures_risk_adjusted_net_alpha_rate: f64,
    pub optimal_channel_code: u8,
    pub optimal_channel_net_alpha_rate: f64,
    pub optimal_expected_annual_net_profit_million_yuan: f64,
    pub is_convertible_arbitrage_viable: bool,
}

/// Compare deterministic net alpha across three practical delta-neutral
/// hedging channels for a Chinese convertible-bond arbitrage trade.
pub fn evaluate_cb_delta_hedge_channel_selection_and_net_arb_carry(
    spec: &CbHedgingChannelComparisonSpec,
) -> Result<CbHedgingChannelComparisonReport, crate::errors::CcbError> {
    let valid = spec.cb_notional_million_yuan.is_finite()
        && spec.cb_notional_million_yuan > 1.0
        && spec.cb_notional_million_yuan <= 5_000.0
        && spec.cb_delta_hedge_ratio.is_finite()
        && spec.cb_delta_hedge_ratio > 0.10
        && spec.cb_delta_hedge_ratio <= 1.0
        && spec
            .expected_gross_gamma_scalping_and_coupon_alpha_rate
            .is_finite()
        && spec.expected_gross_gamma_scalping_and_coupon_alpha_rate > 0.0
        && spec.expected_gross_gamma_scalping_and_coupon_alpha_rate <= 0.50
        && spec.direct_stock_borrow_annual_fee_rate.is_finite()
        && (0.01..=0.30).contains(&spec.direct_stock_borrow_annual_fee_rate)
        && spec.annual_expected_recall_events.is_finite()
        && (0.0..=20.0).contains(&spec.annual_expected_recall_events)
        && spec.per_recall_execution_slippage_ratio.is_finite()
        && (0.0..=0.05).contains(&spec.per_recall_execution_slippage_ratio)
        && spec.trs_total_return_swap_annual_spread_rate.is_finite()
        && (0.01..=0.30).contains(&spec.trs_total_return_swap_annual_spread_rate)
        && spec.trs_margin_deposit_ratio.is_finite()
        && (0.10..=1.0).contains(&spec.trs_margin_deposit_ratio)
        && spec.funding_opportunity_cost_rate.is_finite()
        && (0.0..=0.15).contains(&spec.funding_opportunity_cost_rate)
        && spec
            .index_futures_annualized_backwardation_drag_rate
            .is_finite()
        && (-0.10..=0.30).contains(&spec.index_futures_annualized_backwardation_drag_rate)
        && spec
            .idiosyncratic_basis_tracking_error_annual_vol
            .is_finite()
        && spec.idiosyncratic_basis_tracking_error_annual_vol > 0.0
        && spec.idiosyncratic_basis_tracking_error_annual_vol <= 0.60
        && spec.risk_aversion_penalty_lambda.is_finite()
        && (0.0..=10.0).contains(&spec.risk_aversion_penalty_lambda);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond hedging channel fields are outside their finite domains".into(),
        ));
    }

    let h = spec.cb_delta_hedge_ratio;
    let direct_borrow_all_in_annual_cost_rate = h
        * (spec.direct_stock_borrow_annual_fee_rate
            + spec.annual_expected_recall_events * spec.per_recall_execution_slippage_ratio);
    let direct_borrow_net_annual_alpha_rate = spec
        .expected_gross_gamma_scalping_and_coupon_alpha_rate
        - direct_borrow_all_in_annual_cost_rate;
    let trs_all_in_annual_cost_rate = h
        * (spec.trs_total_return_swap_annual_spread_rate
            + spec.trs_margin_deposit_ratio * spec.funding_opportunity_cost_rate);
    let trs_net_annual_alpha_rate =
        spec.expected_gross_gamma_scalping_and_coupon_alpha_rate - trs_all_in_annual_cost_rate;
    let index_futures_basis_and_risk_penalty_rate = h * spec
        .index_futures_annualized_backwardation_drag_rate
        .max(0.0)
        + 0.5
            * spec.risk_aversion_penalty_lambda
            * (h * spec.idiosyncratic_basis_tracking_error_annual_vol).powi(2);
    let index_futures_risk_adjusted_net_alpha_rate = spec
        .expected_gross_gamma_scalping_and_coupon_alpha_rate
        - index_futures_basis_and_risk_penalty_rate;

    let mut optimal_channel_code = 1_u8;
    let mut optimal_channel_net_alpha_rate = direct_borrow_net_annual_alpha_rate;
    if trs_net_annual_alpha_rate > optimal_channel_net_alpha_rate {
        optimal_channel_code = 2_u8;
        optimal_channel_net_alpha_rate = trs_net_annual_alpha_rate;
    }
    if index_futures_risk_adjusted_net_alpha_rate > optimal_channel_net_alpha_rate {
        optimal_channel_code = 3_u8;
        optimal_channel_net_alpha_rate = index_futures_risk_adjusted_net_alpha_rate;
    }
    let report = CbHedgingChannelComparisonReport {
        direct_borrow_all_in_annual_cost_rate,
        direct_borrow_net_annual_alpha_rate,
        trs_all_in_annual_cost_rate,
        trs_net_annual_alpha_rate,
        index_futures_basis_and_risk_penalty_rate,
        index_futures_risk_adjusted_net_alpha_rate,
        optimal_channel_code,
        optimal_channel_net_alpha_rate,
        optimal_expected_annual_net_profit_million_yuan: spec.cb_notional_million_yuan
            * optimal_channel_net_alpha_rate,
        is_convertible_arbitrage_viable: optimal_channel_net_alpha_rate > 0.0,
    };
    if [
        report.direct_borrow_all_in_annual_cost_rate,
        report.direct_borrow_net_annual_alpha_rate,
        report.trs_all_in_annual_cost_rate,
        report.trs_net_annual_alpha_rate,
        report.index_futures_basis_and_risk_penalty_rate,
        report.index_futures_risk_adjusted_net_alpha_rate,
        report.optimal_channel_net_alpha_rate,
        report.optimal_expected_annual_net_profit_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond hedging channel result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginShortMaintenanceStressSpec {
    pub cash_collateral_million_yuan: f64,
    pub long_cb_market_value_million_yuan: f64,
    pub short_stock_proceeds_locked_million_yuan: f64,
    pub short_stock_market_liability_million_yuan: f64,
    pub margin_loan_debt_million_yuan: f64,
    pub cb_effective_delta: f64,
    pub stress_stock_squeeze_rally_return: f64,
    pub stress_cb_valuation_compression_drag_ratio: f64,
    pub maintenance_margin_call_line_ratio: f64,
    pub target_restoration_maintenance_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginShortMaintenanceStressReport {
    pub initial_total_collateral_assets_million_yuan: f64,
    pub initial_total_margin_liabilities_million_yuan: f64,
    pub initial_maintenance_collateral_ratio: f64,
    pub post_stress_cb_market_value_million_yuan: f64,
    pub post_stress_short_stock_liability_million_yuan: f64,
    pub post_stress_maintenance_collateral_ratio: f64,
    pub is_margin_call_triggered: bool,
    pub required_cash_margin_top_up_million_yuan: f64,
    pub max_tolerable_stock_squeeze_return_before_margin_call: f64,
}

pub fn evaluate_cb_margin_short_collateral_maintenance_and_squeeze_stress(
    spec: &CbMarginShortMaintenanceStressSpec,
) -> Result<CbMarginShortMaintenanceStressReport, crate::errors::CcbError> {
    let finite_domain = spec.cash_collateral_million_yuan.is_finite()
        && spec.long_cb_market_value_million_yuan.is_finite()
        && spec.short_stock_proceeds_locked_million_yuan.is_finite()
        && spec.short_stock_market_liability_million_yuan.is_finite()
        && spec.margin_loan_debt_million_yuan.is_finite()
        && spec.cb_effective_delta.is_finite()
        && spec.stress_stock_squeeze_rally_return.is_finite()
        && spec.stress_cb_valuation_compression_drag_ratio.is_finite()
        && spec.maintenance_margin_call_line_ratio.is_finite()
        && spec.target_restoration_maintenance_ratio.is_finite()
        && (0.0..=10_000.0).contains(&spec.cash_collateral_million_yuan)
        && spec.long_cb_market_value_million_yuan > 0.0
        && spec.long_cb_market_value_million_yuan <= 10_000.0
        && spec.short_stock_proceeds_locked_million_yuan > 0.0
        && spec.short_stock_proceeds_locked_million_yuan <= 10_000.0
        && spec.short_stock_market_liability_million_yuan > 0.0
        && spec.short_stock_market_liability_million_yuan <= 10_000.0
        && (0.0..=10_000.0).contains(&spec.margin_loan_debt_million_yuan)
        && (0.0..=1.0).contains(&spec.cb_effective_delta)
        && (0.01..=1.0).contains(&spec.stress_stock_squeeze_rally_return)
        && (0.0..=0.30).contains(&spec.stress_cb_valuation_compression_drag_ratio)
        && (1.10..=1.60).contains(&spec.maintenance_margin_call_line_ratio)
        && (1.20..=2.00).contains(&spec.target_restoration_maintenance_ratio)
        && spec.target_restoration_maintenance_ratio >= spec.maintenance_margin_call_line_ratio;
    if !finite_domain {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB margin-short maintenance stress input is invalid".into(),
        ));
    }

    let initial_total_collateral_assets_million_yuan = spec.cash_collateral_million_yuan
        + spec.long_cb_market_value_million_yuan
        + spec.short_stock_proceeds_locked_million_yuan;
    let initial_total_margin_liabilities_million_yuan =
        spec.short_stock_market_liability_million_yuan + spec.margin_loan_debt_million_yuan;
    let initial_maintenance_collateral_ratio = initial_total_collateral_assets_million_yuan
        / initial_total_margin_liabilities_million_yuan;
    let cb_stress_return = (spec.cb_effective_delta * spec.stress_stock_squeeze_rally_return
        - spec.stress_cb_valuation_compression_drag_ratio)
        .max(-0.50);
    let post_stress_cb_market_value_million_yuan =
        spec.long_cb_market_value_million_yuan * (1.0 + cb_stress_return);
    let post_stress_short_stock_liability_million_yuan = spec
        .short_stock_market_liability_million_yuan
        * (1.0 + spec.stress_stock_squeeze_rally_return);
    let post_stress_assets = spec.cash_collateral_million_yuan
        + post_stress_cb_market_value_million_yuan
        + spec.short_stock_proceeds_locked_million_yuan;
    let post_stress_liabilities =
        post_stress_short_stock_liability_million_yuan + spec.margin_loan_debt_million_yuan;
    let post_stress_maintenance_collateral_ratio = post_stress_assets / post_stress_liabilities;
    let is_margin_call_triggered =
        post_stress_maintenance_collateral_ratio < spec.maintenance_margin_call_line_ratio;
    let required_cash_margin_top_up_million_yuan = if is_margin_call_triggered {
        (spec.target_restoration_maintenance_ratio * post_stress_liabilities - post_stress_assets)
            .max(0.0)
    } else {
        0.0
    };
    let num = (initial_total_collateral_assets_million_yuan
        - spec.maintenance_margin_call_line_ratio * initial_total_margin_liabilities_million_yuan)
        .max(0.0);
    let den = (spec.maintenance_margin_call_line_ratio
        * spec.short_stock_market_liability_million_yuan
        - spec.long_cb_market_value_million_yuan * spec.cb_effective_delta)
        .max(1e-6);
    let max_tolerable_stock_squeeze_return_before_margin_call = num / den;
    let report = CbMarginShortMaintenanceStressReport {
        initial_total_collateral_assets_million_yuan,
        initial_total_margin_liabilities_million_yuan,
        initial_maintenance_collateral_ratio,
        post_stress_cb_market_value_million_yuan,
        post_stress_short_stock_liability_million_yuan,
        post_stress_maintenance_collateral_ratio,
        is_margin_call_triggered,
        required_cash_margin_top_up_million_yuan,
        max_tolerable_stock_squeeze_return_before_margin_call,
    };
    let numeric_fields = [
        report.initial_total_collateral_assets_million_yuan,
        report.initial_total_margin_liabilities_million_yuan,
        report.initial_maintenance_collateral_ratio,
        report.post_stress_cb_market_value_million_yuan,
        report.post_stress_short_stock_liability_million_yuan,
        report.post_stress_maintenance_collateral_ratio,
        report.required_cash_margin_top_up_million_yuan,
        report.max_tolerable_stock_squeeze_return_before_margin_call,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB margin-short maintenance stress result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHolderStructureChipOverhangSpec {
    pub total_outstanding_par_million_yuan: f64,
    pub major_shareholder_unsold_par_fraction: f64,
    pub institutional_bond_fund_par_fraction: f64,
    pub average_daily_turnover_par_million_yuan: f64,
    pub insider_planned_sell_fraction_over_20_days: f64,
    pub stress_bond_fund_redemption_liquidation_fraction: f64,
    pub price_impact_bps_per_ten_pct_adv_sold: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHolderStructureChipOverhangReport {
    pub locked_or_concentrated_par_fraction: f64,
    pub effective_free_float_par_million_yuan: f64,
    pub insider_daily_sell_pressure_par_million_yuan: f64,
    pub insider_sell_to_adv_ratio: f64,
    pub estimated_insider_overhang_price_drag_bps: f64,
    pub stress_institutional_redemption_sell_par_million_yuan: f64,
    pub stress_redemption_to_adv_multiple: f64,
    pub stress_redemption_stampede_drawdown_bps: f64,
    pub chip_fragility_regime_code: u8,
}

pub fn evaluate_cb_holder_concentration_insider_overhang_and_redemption_stampede(
    spec: &CbHolderStructureChipOverhangSpec,
) -> Result<CbHolderStructureChipOverhangReport, crate::errors::CcbError> {
    let finite_domain = spec.total_outstanding_par_million_yuan.is_finite()
        && spec.major_shareholder_unsold_par_fraction.is_finite()
        && spec.institutional_bond_fund_par_fraction.is_finite()
        && spec.average_daily_turnover_par_million_yuan.is_finite()
        && spec.insider_planned_sell_fraction_over_20_days.is_finite()
        && spec
            .stress_bond_fund_redemption_liquidation_fraction
            .is_finite()
        && spec.price_impact_bps_per_ten_pct_adv_sold.is_finite()
        && spec.total_outstanding_par_million_yuan > 10.0
        && spec.total_outstanding_par_million_yuan <= 50_000.0
        && (0.0..=0.85).contains(&spec.major_shareholder_unsold_par_fraction)
        && (0.0..=0.85).contains(&spec.institutional_bond_fund_par_fraction)
        && spec.major_shareholder_unsold_par_fraction + spec.institutional_bond_fund_par_fraction
            <= 0.95
        && spec.average_daily_turnover_par_million_yuan > 0.5
        && spec.average_daily_turnover_par_million_yuan <= 20_000.0
        && (0.0..=1.0).contains(&spec.insider_planned_sell_fraction_over_20_days)
        && (0.0..=0.60).contains(&spec.stress_bond_fund_redemption_liquidation_fraction)
        && (1.0..=200.0).contains(&spec.price_impact_bps_per_ten_pct_adv_sold);
    if !finite_domain {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB holder concentration and redemption-stampede input is invalid".into(),
        ));
    }

    let locked_or_concentrated_par_fraction =
        spec.major_shareholder_unsold_par_fraction + spec.institutional_bond_fund_par_fraction;
    let effective_free_float_par_million_yuan = spec.total_outstanding_par_million_yuan
        * (1.0 - spec.major_shareholder_unsold_par_fraction);
    let insider_daily_sell_pressure_par_million_yuan = (spec.total_outstanding_par_million_yuan
        * spec.major_shareholder_unsold_par_fraction
        * spec.insider_planned_sell_fraction_over_20_days)
        / 20.0;
    let insider_sell_to_adv_ratio =
        insider_daily_sell_pressure_par_million_yuan / spec.average_daily_turnover_par_million_yuan;
    let estimated_insider_overhang_price_drag_bps =
        (insider_sell_to_adv_ratio / 0.10) * spec.price_impact_bps_per_ten_pct_adv_sold;
    let stress_institutional_redemption_sell_par_million_yuan = spec
        .total_outstanding_par_million_yuan
        * spec.institutional_bond_fund_par_fraction
        * spec.stress_bond_fund_redemption_liquidation_fraction;
    let stress_redemption_to_adv_multiple = stress_institutional_redemption_sell_par_million_yuan
        / spec.average_daily_turnover_par_million_yuan;
    let stress_redemption_stampede_drawdown_bps =
        (stress_redemption_to_adv_multiple / 0.10) * spec.price_impact_bps_per_ten_pct_adv_sold;
    let chip_fragility_regime_code =
        if stress_redemption_to_adv_multiple >= 1.5 || insider_sell_to_adv_ratio >= 0.30 {
            3
        } else if stress_redemption_to_adv_multiple >= 0.5 || insider_sell_to_adv_ratio >= 0.10 {
            2
        } else {
            1
        };

    let report = CbHolderStructureChipOverhangReport {
        locked_or_concentrated_par_fraction,
        effective_free_float_par_million_yuan,
        insider_daily_sell_pressure_par_million_yuan,
        insider_sell_to_adv_ratio,
        estimated_insider_overhang_price_drag_bps,
        stress_institutional_redemption_sell_par_million_yuan,
        stress_redemption_to_adv_multiple,
        stress_redemption_stampede_drawdown_bps,
        chip_fragility_regime_code,
    };
    let numeric_fields = [
        report.locked_or_concentrated_par_fraction,
        report.effective_free_float_par_million_yuan,
        report.insider_daily_sell_pressure_par_million_yuan,
        report.insider_sell_to_adv_ratio,
        report.estimated_insider_overhang_price_drag_bps,
        report.stress_institutional_redemption_sell_par_million_yuan,
        report.stress_redemption_to_adv_multiple,
        report.stress_redemption_stampede_drawdown_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB holder concentration and redemption-stampede result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradaySuspensionCircuitBreakerSpec {
    pub prev_close_cb_price_yuan: f64,
    pub intraday_cb_price_yuan: f64,
    pub is_listing_first_day: bool,
    pub cb_effective_delta: f64,
    pub cb_effective_gamma: f64,
    pub underlying_stock_price_yuan: f64,
    pub underlying_annualized_volatility: f64,
    pub reopening_auction_bid_ask_widening_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradaySuspensionCircuitBreakerReport {
    pub intraday_return_from_prev_close: f64,
    pub first_tier_20pct_trigger_price_up_yuan: f64,
    pub first_tier_20pct_trigger_price_down_yuan: f64,
    pub second_tier_30pct_trigger_price_up_yuan: f64,
    pub suspension_duration_minutes: f64,
    pub unhedged_stock_1sigma_move_during_suspension_yuan: f64,
    pub unhedged_gamma_slippage_per_bond_yuan: f64,
    pub reopening_total_execution_slippage_bps: f64,
    pub suspension_tier_code: u8,
}

pub fn evaluate_cb_intraday_suspension_circuit_breaker_and_hedging_gap(
    spec: &CbIntradaySuspensionCircuitBreakerSpec,
) -> Result<CbIntradaySuspensionCircuitBreakerReport, crate::errors::CcbError> {
    let valid = spec.prev_close_cb_price_yuan.is_finite()
        && spec.intraday_cb_price_yuan.is_finite()
        && spec.cb_effective_delta.is_finite()
        && spec.cb_effective_gamma.is_finite()
        && spec.underlying_stock_price_yuan.is_finite()
        && spec.underlying_annualized_volatility.is_finite()
        && spec.reopening_auction_bid_ask_widening_bps.is_finite()
        && (50.0..=500.0).contains(&spec.prev_close_cb_price_yuan)
        && (50.0..=700.0).contains(&spec.intraday_cb_price_yuan)
        && (0.05..=1.0).contains(&spec.cb_effective_delta)
        && (0.0..=0.10).contains(&spec.cb_effective_gamma)
        && spec.underlying_stock_price_yuan > 1.0
        && spec.underlying_stock_price_yuan <= 1_000.0
        && (0.05..=1.50).contains(&spec.underlying_annualized_volatility)
        && (0.0..=500.0).contains(&spec.reopening_auction_bid_ask_widening_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB intraday suspension circuit-breaker input is invalid".into(),
        ));
    }

    let intraday_return_from_prev_close = (spec.intraday_cb_price_yuan
        - spec.prev_close_cb_price_yuan)
        / spec.prev_close_cb_price_yuan;
    let first_tier_20pct_trigger_price_up_yuan = 1.20 * spec.prev_close_cb_price_yuan;
    let first_tier_20pct_trigger_price_down_yuan = 0.80 * spec.prev_close_cb_price_yuan;
    let second_tier_30pct_trigger_price_up_yuan = 1.30 * spec.prev_close_cb_price_yuan;
    let abs_ret = intraday_return_from_prev_close.abs();
    let (suspension_tier_code, suspension_duration_minutes) =
        if spec.is_listing_first_day && abs_ret >= 0.30 - 1e-12 {
            (2, 120.0)
        } else if abs_ret >= 0.20 - 1e-12 {
            (1, 30.0)
        } else {
            (0, 0.0)
        };
    let tau_suspension: f64 = suspension_duration_minutes / (242.0 * 240.0);
    let unhedged_stock_1sigma_move_during_suspension_yuan = spec.underlying_stock_price_yuan
        * spec.underlying_annualized_volatility
        * tau_suspension.sqrt();
    let unhedged_gamma_slippage_per_bond_yuan = 0.5
        * spec.cb_effective_gamma
        * unhedged_stock_1sigma_move_during_suspension_yuan.powi(2)
        * (100.0 / spec.underlying_stock_price_yuan);
    let gamma_slippage_bps =
        10_000.0 * unhedged_gamma_slippage_per_bond_yuan / spec.intraday_cb_price_yuan;
    let reopening_total_execution_slippage_bps = if suspension_tier_code > 0 {
        spec.reopening_auction_bid_ask_widening_bps + gamma_slippage_bps
    } else {
        0.0
    };

    let report = CbIntradaySuspensionCircuitBreakerReport {
        intraday_return_from_prev_close,
        first_tier_20pct_trigger_price_up_yuan,
        first_tier_20pct_trigger_price_down_yuan,
        second_tier_30pct_trigger_price_up_yuan,
        suspension_duration_minutes,
        unhedged_stock_1sigma_move_during_suspension_yuan,
        unhedged_gamma_slippage_per_bond_yuan,
        reopening_total_execution_slippage_bps,
        suspension_tier_code,
    };
    let numeric_fields = [
        report.intraday_return_from_prev_close,
        report.first_tier_20pct_trigger_price_up_yuan,
        report.first_tier_20pct_trigger_price_down_yuan,
        report.second_tier_30pct_trigger_price_up_yuan,
        report.suspension_duration_minutes,
        report.unhedged_stock_1sigma_move_during_suspension_yuan,
        report.unhedged_gamma_slippage_per_bond_yuan,
        report.reopening_total_execution_slippage_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB intraday suspension circuit-breaker result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBlockTradeDiscountBridgeArbSpec {
    pub secondary_market_close_price_yuan: f64,
    pub block_trade_negotiated_discount_rate: f64,
    pub block_notional_par_million_yuan: f64,
    pub average_daily_secondary_turnover_million_yuan: f64,
    pub liquidation_horizon_days: usize,
    pub overnight_funding_rate_annualized: f64,
    pub round_trip_fee_and_tax_bps: f64,
    pub market_impact_bps_per_ten_pct_adv: f64,
    pub overnight_unhedged_gap_std_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBlockTradeDiscountBridgeArbReport {
    pub block_purchase_price_yuan: f64,
    pub gross_discount_spread_bps: f64,
    pub daily_liquidation_adv_participation_rate: f64,
    pub estimated_market_impact_cost_bps: f64,
    pub funding_and_fee_cost_bps: f64,
    pub net_expected_bridge_arb_spread_bps: f64,
    pub net_expected_profit_million_yuan: f64,
    pub breakeven_discount_rate: f64,
    pub bridge_arb_sharpe_like_ratio: f64,
}

pub fn evaluate_cb_block_trade_discount_bridge_arbitrage(
    spec: &CbBlockTradeDiscountBridgeArbSpec,
) -> Result<CbBlockTradeDiscountBridgeArbReport, crate::errors::CcbError> {
    let valid = spec.secondary_market_close_price_yuan.is_finite()
        && spec.block_trade_negotiated_discount_rate.is_finite()
        && spec.block_notional_par_million_yuan.is_finite()
        && spec
            .average_daily_secondary_turnover_million_yuan
            .is_finite()
        && spec.overnight_funding_rate_annualized.is_finite()
        && spec.round_trip_fee_and_tax_bps.is_finite()
        && spec.market_impact_bps_per_ten_pct_adv.is_finite()
        && spec.overnight_unhedged_gap_std_bps.is_finite()
        && (70.0..=400.0).contains(&spec.secondary_market_close_price_yuan)
        && (0.002..=0.15).contains(&spec.block_trade_negotiated_discount_rate)
        && spec.block_notional_par_million_yuan >= 1.0
        && spec.block_notional_par_million_yuan <= 5_000.0
        && spec.average_daily_secondary_turnover_million_yuan >= 5.0
        && spec.average_daily_secondary_turnover_million_yuan <= 20_000.0
        && (1..=20).contains(&spec.liquidation_horizon_days)
        && (0.0..=0.20).contains(&spec.overnight_funding_rate_annualized)
        && (0.0..=100.0).contains(&spec.round_trip_fee_and_tax_bps)
        && (1.0..=200.0).contains(&spec.market_impact_bps_per_ten_pct_adv)
        && (5.0..=500.0).contains(&spec.overnight_unhedged_gap_std_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB block-trade discount bridge-arbitrage input is invalid".into(),
        ));
    }

    let block_purchase_price_yuan =
        spec.secondary_market_close_price_yuan * (1.0 - spec.block_trade_negotiated_discount_rate);
    let gross_discount_spread_bps = 10_000.0 * spec.block_trade_negotiated_discount_rate;
    let total_market_value_million =
        spec.block_notional_par_million_yuan * (spec.secondary_market_close_price_yuan / 100.0);
    let daily_liquidation_mv_million =
        total_market_value_million / spec.liquidation_horizon_days as f64;
    let daily_liquidation_adv_participation_rate =
        daily_liquidation_mv_million / spec.average_daily_secondary_turnover_million_yuan;
    let estimated_market_impact_cost_bps =
        (daily_liquidation_adv_participation_rate / 0.10) * spec.market_impact_bps_per_ten_pct_adv;
    let funding_cost_bps = 10_000.0
        * spec.overnight_funding_rate_annualized
        * (spec.liquidation_horizon_days as f64 / 365.0);
    let funding_and_fee_cost_bps = funding_cost_bps + spec.round_trip_fee_and_tax_bps;
    let total_cost_bps = estimated_market_impact_cost_bps + funding_and_fee_cost_bps;
    let net_expected_bridge_arb_spread_bps = gross_discount_spread_bps - total_cost_bps;
    let net_expected_profit_million_yuan =
        total_market_value_million * (net_expected_bridge_arb_spread_bps / 10_000.0);
    let breakeven_discount_rate = total_cost_bps / 10_000.0;
    let horizon_risk_bps =
        spec.overnight_unhedged_gap_std_bps * (spec.liquidation_horizon_days as f64).sqrt();
    let bridge_arb_sharpe_like_ratio = net_expected_bridge_arb_spread_bps / horizon_risk_bps;

    let report = CbBlockTradeDiscountBridgeArbReport {
        block_purchase_price_yuan,
        gross_discount_spread_bps,
        daily_liquidation_adv_participation_rate,
        estimated_market_impact_cost_bps,
        funding_and_fee_cost_bps,
        net_expected_bridge_arb_spread_bps,
        net_expected_profit_million_yuan,
        breakeven_discount_rate,
        bridge_arb_sharpe_like_ratio,
    };
    let numeric_fields = [
        report.block_purchase_price_yuan,
        report.gross_discount_spread_bps,
        report.daily_liquidation_adv_participation_rate,
        report.estimated_market_impact_cost_bps,
        report.funding_and_fee_cost_bps,
        report.net_expected_bridge_arb_spread_bps,
        report.net_expected_profit_million_yuan,
        report.breakeven_discount_rate,
        report.bridge_arb_sharpe_like_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB block-trade discount bridge-arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSmallCapSpeculativeBubbleRiskSpec {
    pub market_cb_price_yuan: f64,
    pub conversion_parity_100: f64,
    pub pure_bond_floor_yuan: f64,
    pub model_fair_option_time_value_yuan: f64,
    pub remaining_outstanding_par_million_yuan: f64,
    pub daily_trading_turnover_million_yuan: f64,
    pub days_to_potential_soft_call_trigger: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSmallCapSpeculativeBubbleRiskReport {
    pub observed_conversion_premium_rate: f64,
    pub double_high_index_score: f64,
    pub fundamental_fair_cb_price_yuan: f64,
    pub speculative_bubble_overpricing_yuan: f64,
    pub speculative_bubble_fraction_of_price: f64,
    pub daily_float_turnover_velocity_multiple: f64,
    pub call_or_regulatory_clampdown_crash_drawdown_pct: f64,
    pub speculative_daemon_risk_tier_code: u8,
}

pub fn evaluate_cb_small_cap_speculative_bubble_and_clampdown_crash_risk(
    spec: &CbSmallCapSpeculativeBubbleRiskSpec,
) -> Result<CbSmallCapSpeculativeBubbleRiskReport, crate::errors::CcbError> {
    let valid = [
        spec.market_cb_price_yuan,
        spec.conversion_parity_100,
        spec.pure_bond_floor_yuan,
        spec.model_fair_option_time_value_yuan,
        spec.remaining_outstanding_par_million_yuan,
        spec.daily_trading_turnover_million_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (100.0..=600.0).contains(&spec.market_cb_price_yuan)
        && (40.0..=300.0).contains(&spec.conversion_parity_100)
        && (60.0..=120.0).contains(&spec.pure_bond_floor_yuan)
        && (1.0..=60.0).contains(&spec.model_fair_option_time_value_yuan)
        && (10.0..=5_000.0).contains(&spec.remaining_outstanding_par_million_yuan)
        && (5.0..=50_000.0).contains(&spec.daily_trading_turnover_million_yuan)
        && spec.days_to_potential_soft_call_trigger <= 120;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB small-cap speculative bubble risk input is invalid".into(),
        ));
    }

    let observed_conversion_premium_rate =
        (spec.market_cb_price_yuan - spec.conversion_parity_100) / spec.conversion_parity_100;
    let double_high_index_score =
        spec.market_cb_price_yuan + 100.0 * observed_conversion_premium_rate;
    let fundamental_fair_cb_price_yuan = spec.conversion_parity_100.max(spec.pure_bond_floor_yuan)
        + spec.model_fair_option_time_value_yuan;
    let speculative_bubble_overpricing_yuan =
        (spec.market_cb_price_yuan - fundamental_fair_cb_price_yuan).max(0.0);
    let speculative_bubble_fraction_of_price =
        speculative_bubble_overpricing_yuan / spec.market_cb_price_yuan;
    let remaining_market_value_million =
        spec.remaining_outstanding_par_million_yuan * (spec.market_cb_price_yuan / 100.0);
    let daily_float_turnover_velocity_multiple =
        spec.daily_trading_turnover_million_yuan / remaining_market_value_million;
    let post_clampdown_anchor_yuan = spec.conversion_parity_100.max(spec.pure_bond_floor_yuan);
    let call_or_regulatory_clampdown_crash_drawdown_pct =
        ((spec.market_cb_price_yuan - post_clampdown_anchor_yuan) / spec.market_cb_price_yuan)
            .max(0.0);
    let speculative_daemon_risk_tier_code = if speculative_bubble_fraction_of_price >= 0.25
        && (spec.remaining_outstanding_par_million_yuan <= 300.0
            || daily_float_turnover_velocity_multiple >= 3.0)
    {
        3
    } else if double_high_index_score >= 175.0 || speculative_bubble_fraction_of_price >= 0.12 {
        2
    } else {
        1
    };
    let report = CbSmallCapSpeculativeBubbleRiskReport {
        observed_conversion_premium_rate,
        double_high_index_score,
        fundamental_fair_cb_price_yuan,
        speculative_bubble_overpricing_yuan,
        speculative_bubble_fraction_of_price,
        daily_float_turnover_velocity_multiple,
        call_or_regulatory_clampdown_crash_drawdown_pct,
        speculative_daemon_risk_tier_code,
    };
    let numeric_fields = [
        report.observed_conversion_premium_rate,
        report.double_high_index_score,
        report.fundamental_fair_cb_price_yuan,
        report.speculative_bubble_overpricing_yuan,
        report.speculative_bubble_fraction_of_price,
        report.daily_float_turnover_velocity_multiple,
        report.call_or_regulatory_clampdown_crash_drawdown_pct,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB small-cap speculative bubble risk result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFractionalShareConversionRoundingArbSpec {
    pub stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub single_lot_par_yuan: f64,
    pub max_lot_search_multiple: usize,
}

impl CbFractionalShareConversionRoundingArbSpec {
    /// Resolve prices first; lot size and search bounds remain evaluator-owned.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        single_lot_par_yuan: f64,
        max_lot_search_multiple: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let stock_price_yuan = ctx
            .market
            .spot
            .max(conversion_price_yuan + 0.01)
            .clamp(2.0, 1_000.0);
        Ok(Self {
            stock_price_yuan,
            conversion_price_yuan,
            single_lot_par_yuan,
            max_lot_search_multiple,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFractionalShareConversionRoundingArbReport {
    pub single_lot_exact_shares: f64,
    pub single_lot_integer_shares_credited: f64,
    pub single_lot_fractional_share_remainder: f64,
    pub single_lot_cash_refund_yuan: f64,
    pub single_lot_effective_conversion_value_yuan: f64,
    pub single_lot_fractional_leakage_yuan: f64,
    pub optimal_lot_multiple_minimizing_per_lot_leakage: usize,
    pub min_per_lot_fractional_leakage_yuan: f64,
}

pub fn evaluate_cb_fractional_share_conversion_rounding_arbitrage(
    spec: &CbFractionalShareConversionRoundingArbSpec,
) -> Result<CbFractionalShareConversionRoundingArbReport, crate::errors::CcbError> {
    let valid = [
        spec.stock_price_yuan,
        spec.conversion_price_yuan,
        spec.single_lot_par_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (2.0..=1_000.0).contains(&spec.stock_price_yuan)
        && (1.0..=500.0).contains(&spec.conversion_price_yuan)
        && spec.stock_price_yuan > spec.conversion_price_yuan
        && (100.0..=10_000.0).contains(&spec.single_lot_par_yuan)
        && (1..=100).contains(&spec.max_lot_search_multiple);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fractional share conversion rounding input is invalid".into(),
        ));
    }

    let single_lot_exact_shares = spec.single_lot_par_yuan / spec.conversion_price_yuan;
    let single_lot_integer_shares_credited = (single_lot_exact_shares + 1e-12).floor();
    let single_lot_fractional_share_remainder =
        (single_lot_exact_shares - single_lot_integer_shares_credited).max(0.0);
    let single_lot_cash_refund_yuan =
        single_lot_fractional_share_remainder * spec.conversion_price_yuan;
    let single_lot_effective_conversion_value_yuan =
        single_lot_integer_shares_credited * spec.stock_price_yuan + single_lot_cash_refund_yuan;
    let single_lot_fractional_leakage_yuan = single_lot_fractional_share_remainder
        * (spec.stock_price_yuan - spec.conversion_price_yuan);

    let mut min_per_lot_fractional_leakage_yuan = f64::INFINITY;
    for k in 1..=spec.max_lot_search_multiple {
        let exact_k = (k as f64) * single_lot_exact_shares;
        let integer_shares_k = (exact_k + 1e-12).floor();
        let fractional_residual_shares_k = (exact_k - integer_shares_k).max(0.0);
        let per_lot_leakage_k = (fractional_residual_shares_k
            * (spec.stock_price_yuan - spec.conversion_price_yuan))
            / (k as f64);
        if per_lot_leakage_k < min_per_lot_fractional_leakage_yuan {
            min_per_lot_fractional_leakage_yuan = per_lot_leakage_k;
        }
    }
    let optimal_lot_multiple_minimizing_per_lot_leakage = (1..=spec.max_lot_search_multiple)
        .find(|k| {
            let exact_k = (*k as f64) * single_lot_exact_shares;
            let integer_shares_k = (exact_k + 1e-12).floor();
            let fractional_residual_shares_k = (exact_k - integer_shares_k).max(0.0);
            let per_lot_leakage_k = (fractional_residual_shares_k
                * (spec.stock_price_yuan - spec.conversion_price_yuan))
                / (*k as f64);
            per_lot_leakage_k <= min_per_lot_fractional_leakage_yuan + 1e-12
        })
        .unwrap_or(1);
    let report = CbFractionalShareConversionRoundingArbReport {
        single_lot_exact_shares,
        single_lot_integer_shares_credited,
        single_lot_fractional_share_remainder,
        single_lot_cash_refund_yuan,
        single_lot_effective_conversion_value_yuan,
        single_lot_fractional_leakage_yuan,
        optimal_lot_multiple_minimizing_per_lot_leakage,
        min_per_lot_fractional_leakage_yuan,
    };
    let numeric_fields = [
        report.single_lot_exact_shares,
        report.single_lot_integer_shares_credited,
        report.single_lot_fractional_share_remainder,
        report.single_lot_cash_refund_yuan,
        report.single_lot_effective_conversion_value_yuan,
        report.single_lot_fractional_leakage_yuan,
        report.min_per_lot_fractional_leakage_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fractional share conversion rounding result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShortSaleLendingRegimeSwitchSpec {
    pub gross_cb_delta_arb_expected_return_bps: f64,
    pub broker_securities_lending_fee_bps: f64,
    pub short_margin_requirement_ratio: f64,
    pub funding_opportunity_cost_bps: f64,
    pub synthetic_option_put_call_parity_implied_borrow_bps: f64,
    pub option_bid_ask_roll_cost_bps: f64,
    pub index_futures_backwardation_drag_bps: f64,
    pub idiosyncratic_basis_risk_penalty_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShortSaleLendingRegimeSwitchReport {
    pub margin_capital_lockup_drag_bps: f64,
    pub all_in_direct_broker_short_cost_bps: f64,
    pub all_in_synthetic_option_short_cost_bps: f64,
    pub all_in_index_futures_beta_hedge_cost_bps: f64,
    pub minimum_all_in_hedge_cost_bps: f64,
    pub post_reform_net_cb_arb_spread_bps: f64,
    pub optimal_hedge_channel_code: u8,
}

pub fn evaluate_cb_short_sale_lending_regime_switch_and_synthetic_short_cost(
    spec: &CbShortSaleLendingRegimeSwitchSpec,
) -> Result<CbShortSaleLendingRegimeSwitchReport, crate::errors::CcbError> {
    let valid = [
        spec.gross_cb_delta_arb_expected_return_bps,
        spec.broker_securities_lending_fee_bps,
        spec.short_margin_requirement_ratio,
        spec.funding_opportunity_cost_bps,
        spec.synthetic_option_put_call_parity_implied_borrow_bps,
        spec.option_bid_ask_roll_cost_bps,
        spec.index_futures_backwardation_drag_bps,
        spec.idiosyncratic_basis_risk_penalty_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.0..=5_000.0).contains(&spec.gross_cb_delta_arb_expected_return_bps)
        && (50.0..=3_000.0).contains(&spec.broker_securities_lending_fee_bps)
        && (0.50..=1.50).contains(&spec.short_margin_requirement_ratio)
        && (50.0..=1_000.0).contains(&spec.funding_opportunity_cost_bps)
        && (0.0..=3_000.0).contains(&spec.synthetic_option_put_call_parity_implied_borrow_bps)
        && (5.0..=1_000.0).contains(&spec.option_bid_ask_roll_cost_bps)
        && (-500.0..=3_000.0).contains(&spec.index_futures_backwardation_drag_bps)
        && (10.0..=2_000.0).contains(&spec.idiosyncratic_basis_risk_penalty_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB short-sale lending regime switch input is invalid".into(),
        ));
    }

    let margin_capital_lockup_drag_bps =
        spec.short_margin_requirement_ratio * spec.funding_opportunity_cost_bps;
    let all_in_direct_broker_short_cost_bps =
        spec.broker_securities_lending_fee_bps + margin_capital_lockup_drag_bps;
    let all_in_synthetic_option_short_cost_bps = spec
        .synthetic_option_put_call_parity_implied_borrow_bps
        + spec.option_bid_ask_roll_cost_bps;
    let all_in_index_futures_beta_hedge_cost_bps =
        spec.index_futures_backwardation_drag_bps.max(0.0)
            + spec.idiosyncratic_basis_risk_penalty_bps;
    let minimum_all_in_hedge_cost_bps = all_in_direct_broker_short_cost_bps
        .min(all_in_synthetic_option_short_cost_bps)
        .min(all_in_index_futures_beta_hedge_cost_bps);
    let post_reform_net_cb_arb_spread_bps =
        spec.gross_cb_delta_arb_expected_return_bps - minimum_all_in_hedge_cost_bps;
    let optimal_hedge_channel_code = if all_in_direct_broker_short_cost_bps
        <= all_in_synthetic_option_short_cost_bps
        && all_in_direct_broker_short_cost_bps <= all_in_index_futures_beta_hedge_cost_bps
    {
        1
    } else if all_in_synthetic_option_short_cost_bps <= all_in_index_futures_beta_hedge_cost_bps {
        2
    } else {
        3
    };
    let report = CbShortSaleLendingRegimeSwitchReport {
        margin_capital_lockup_drag_bps,
        all_in_direct_broker_short_cost_bps,
        all_in_synthetic_option_short_cost_bps,
        all_in_index_futures_beta_hedge_cost_bps,
        minimum_all_in_hedge_cost_bps,
        post_reform_net_cb_arb_spread_bps,
        optimal_hedge_channel_code,
    };
    let numeric_fields = [
        report.margin_capital_lockup_drag_bps,
        report.all_in_direct_broker_short_cost_bps,
        report.all_in_synthetic_option_short_cost_bps,
        report.all_in_index_futures_beta_hedge_cost_bps,
        report.minimum_all_in_hedge_cost_bps,
        report.post_reform_net_cb_arb_spread_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB short-sale lending regime switch result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingResolutionGameSpec {
    pub market_cb_price_yuan: f64,
    pub accrued_interest_yuan: f64,
    pub attending_par_fraction_of_outstanding: f64,
    pub dissenting_par_fraction_of_outstanding: f64,
    pub required_affirmative_share_of_attending: f64,
    pub negotiated_reset_cb_valuation_yuan: f64,
    pub probability_issuer_concedes_via_reset: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingResolutionGameReport {
    pub dissenting_share_of_attending_par: f64,
    pub affirmative_share_of_attending_par: f64,
    pub is_exemption_resolution_vetoed: bool,
    pub statutory_creditor_claim_repayment_yuan: f64,
    pub par_repayment_arbitrage_spread_yuan: f64,
    pub reset_concession_upside_spread_yuan: f64,
    pub expected_event_driven_payoff_yuan: f64,
}

pub fn evaluate_cb_bondholder_meeting_resolution_and_capital_reduction_claim(
    spec: &CbBondholderMeetingResolutionGameSpec,
) -> Result<CbBondholderMeetingResolutionGameReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.market_cb_price_yuan,
        spec.accrued_interest_yuan,
        spec.attending_par_fraction_of_outstanding,
        spec.dissenting_par_fraction_of_outstanding,
        spec.required_affirmative_share_of_attending,
        spec.negotiated_reset_cb_valuation_yuan,
        spec.probability_issuer_concedes_via_reset,
    ];
    let valid = all_finite(&finite_fields)
        && (60.0..=115.0).contains(&spec.market_cb_price_yuan)
        && (0.0..=5.0).contains(&spec.accrued_interest_yuan)
        && (0.10..=1.0).contains(&spec.attending_par_fraction_of_outstanding)
        && (0.0..=spec.attending_par_fraction_of_outstanding)
            .contains(&spec.dissenting_par_fraction_of_outstanding)
        && (0.50..=0.75).contains(&spec.required_affirmative_share_of_attending)
        && (spec.market_cb_price_yuan..=135.0).contains(&spec.negotiated_reset_cb_valuation_yuan)
        && (0.0..=1.0).contains(&spec.probability_issuer_concedes_via_reset);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bondholder meeting resolution game input is invalid".into(),
        ));
    }

    let dissenting_share_of_attending_par =
        spec.dissenting_par_fraction_of_outstanding / spec.attending_par_fraction_of_outstanding;
    let affirmative_share_of_attending_par = 1.0 - dissenting_share_of_attending_par;
    let is_exemption_resolution_vetoed =
        affirmative_share_of_attending_par < spec.required_affirmative_share_of_attending;
    let statutory_creditor_claim_repayment_yuan = 100.0 + spec.accrued_interest_yuan;
    let par_repayment_arbitrage_spread_yuan =
        (statutory_creditor_claim_repayment_yuan - spec.market_cb_price_yuan).max(0.0);
    let reset_concession_upside_spread_yuan =
        (spec.negotiated_reset_cb_valuation_yuan - spec.market_cb_price_yuan).max(0.0);
    let expected_event_driven_payoff_yuan = if is_exemption_resolution_vetoed {
        spec.probability_issuer_concedes_via_reset * reset_concession_upside_spread_yuan
            + (1.0 - spec.probability_issuer_concedes_via_reset)
                * par_repayment_arbitrage_spread_yuan
    } else {
        0.0
    };
    let report = CbBondholderMeetingResolutionGameReport {
        dissenting_share_of_attending_par,
        affirmative_share_of_attending_par,
        is_exemption_resolution_vetoed,
        statutory_creditor_claim_repayment_yuan,
        par_repayment_arbitrage_spread_yuan,
        reset_concession_upside_spread_yuan,
        expected_event_driven_payoff_yuan,
    };
    let numeric_fields = [
        report.dissenting_share_of_attending_par,
        report.affirmative_share_of_attending_par,
        report.statutory_creditor_claim_repayment_yuan,
        report.par_repayment_arbitrage_spread_yuan,
        report.reset_concession_upside_spread_yuan,
        report.expected_event_driven_payoff_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bondholder meeting resolution game result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStockLimitUpSpilloverSpec {
    pub prev_close_stock_price_yuan: f64,
    pub stock_daily_limit_up_rate: f64,
    pub conversion_price_yuan: f64,
    pub prev_close_cb_price_yuan: f64,
    pub cb_daily_limit_up_rate: f64,
    pub baseline_conversion_premium_rate: f64,
    pub limit_up_seal_order_to_float_ratio: f64,
    pub cb_to_stock_float_size_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStockLimitUpSpilloverReport {
    pub limit_up_locked_stock_price_yuan: f64,
    pub limit_up_locked_parity_yuan: f64,
    pub spillover_demand_pressure_index: f64,
    pub pulse_conversion_premium_expansion_rate: f64,
    pub uncapped_theoretical_cb_price_yuan: f64,
    pub exchange_capped_cb_price_yuan: f64,
    pub intraday_cb_return_rate: f64,
    pub next_day_unsealing_pullback_risk_yuan: f64,
}

pub fn evaluate_cb_stock_limit_up_spillover_and_t0_elasticity(
    spec: &CbStockLimitUpSpilloverSpec,
) -> Result<CbStockLimitUpSpilloverReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.prev_close_stock_price_yuan,
        spec.stock_daily_limit_up_rate,
        spec.conversion_price_yuan,
        spec.prev_close_cb_price_yuan,
        spec.cb_daily_limit_up_rate,
        spec.baseline_conversion_premium_rate,
        spec.limit_up_seal_order_to_float_ratio,
        spec.cb_to_stock_float_size_ratio,
    ];
    let valid = all_finite(&finite_fields)
        && (1.0..=500.0).contains(&spec.prev_close_stock_price_yuan)
        && (0.05..=0.30).contains(&spec.stock_daily_limit_up_rate)
        && (1.0..=500.0).contains(&spec.conversion_price_yuan)
        && (70.0..=400.0).contains(&spec.prev_close_cb_price_yuan)
        && (0.10..=0.30).contains(&spec.cb_daily_limit_up_rate)
        && (-0.05..=1.00).contains(&spec.baseline_conversion_premium_rate)
        && (0.001..=0.50).contains(&spec.limit_up_seal_order_to_float_ratio)
        && (0.02..=1.00).contains(&spec.cb_to_stock_float_size_ratio);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB stock limit-up spillover and T+0 elasticity input is invalid".into(),
        ));
    }

    let limit_up_locked_stock_price_yuan =
        spec.prev_close_stock_price_yuan * (1.0 + spec.stock_daily_limit_up_rate);
    let limit_up_locked_parity_yuan =
        (100.0 / spec.conversion_price_yuan) * limit_up_locked_stock_price_yuan;
    let spillover_demand_pressure_index = (spec.limit_up_seal_order_to_float_ratio
        / spec.cb_to_stock_float_size_ratio)
        .clamp(0.0, 5.0);
    let pulse_conversion_premium_expansion_rate = 0.04 * spillover_demand_pressure_index.ln_1p();
    let uncapped_theoretical_cb_price_yuan = limit_up_locked_parity_yuan
        * (1.0 + spec.baseline_conversion_premium_rate + pulse_conversion_premium_expansion_rate);
    let cb_exchange_upper_limit_yuan =
        spec.prev_close_cb_price_yuan * (1.0 + spec.cb_daily_limit_up_rate);
    let exchange_capped_cb_price_yuan =
        uncapped_theoretical_cb_price_yuan.min(cb_exchange_upper_limit_yuan);
    let intraday_cb_return_rate = (exchange_capped_cb_price_yuan - spec.prev_close_cb_price_yuan)
        / spec.prev_close_cb_price_yuan;
    let baseline_parity_fair_cb_price_yuan =
        limit_up_locked_parity_yuan * (1.0 + spec.baseline_conversion_premium_rate);
    let next_day_unsealing_pullback_risk_yuan =
        (exchange_capped_cb_price_yuan - baseline_parity_fair_cb_price_yuan).max(0.0);
    let report = CbStockLimitUpSpilloverReport {
        limit_up_locked_stock_price_yuan,
        limit_up_locked_parity_yuan,
        spillover_demand_pressure_index,
        pulse_conversion_premium_expansion_rate,
        uncapped_theoretical_cb_price_yuan,
        exchange_capped_cb_price_yuan,
        intraday_cb_return_rate,
        next_day_unsealing_pullback_risk_yuan,
    };
    let numeric_fields = [
        report.limit_up_locked_stock_price_yuan,
        report.limit_up_locked_parity_yuan,
        report.spillover_demand_pressure_index,
        report.pulse_conversion_premium_expansion_rate,
        report.uncapped_theoretical_cb_price_yuan,
        report.exchange_capped_cb_price_yuan,
        report.intraday_cb_return_rate,
        report.next_day_unsealing_pullback_risk_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB stock limit-up spillover and T+0 elasticity result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCallRedemptionTradingHaltWindowSpec {
    pub current_stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub current_cb_price_yuan: f64,
    pub call_redemption_clean_price_yuan: f64,
    pub accrued_interest_per_note_yuan: f64,
    pub trading_days_until_r3_halt: usize,
    pub conversion_only_freeze_trading_days: usize,
    pub daily_stock_volatility: f64,
    pub unconverted_retail_dormant_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCallRedemptionTradingHaltWindowReport {
    pub conversion_parity_yuan: f64,
    pub call_redemption_dirty_payout_yuan: f64,
    pub forced_redemption_loss_per_note_yuan: f64,
    pub forced_redemption_loss_pct: f64,
    pub freeze_window_volatility_haircut_yuan: f64,
    pub rational_r3_last_trade_ceiling_price_yuan: f64,
    pub required_premium_compression_to_r3_yuan: f64,
    pub expected_dormant_holder_wealth_transfer_per_100m_par_million_yuan: f64,
}

pub fn evaluate_cb_call_redemption_r3_trading_halt_and_conversion_freeze(
    spec: &CbCallRedemptionTradingHaltWindowSpec,
) -> Result<CbCallRedemptionTradingHaltWindowReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.current_stock_price_yuan,
        spec.conversion_price_yuan,
        spec.current_cb_price_yuan,
        spec.call_redemption_clean_price_yuan,
        spec.accrued_interest_per_note_yuan,
        spec.daily_stock_volatility,
        spec.unconverted_retail_dormant_ratio,
    ];
    let valid = all_finite(&finite_fields)
        && (2.0..=500.0).contains(&spec.current_stock_price_yuan)
        && (1.0..=500.0).contains(&spec.conversion_price_yuan)
        && (100.0..=400.0).contains(&spec.current_cb_price_yuan)
        && (100.0..=103.0).contains(&spec.call_redemption_clean_price_yuan)
        && (0.0..=3.0).contains(&spec.accrued_interest_per_note_yuan)
        && spec.trading_days_until_r3_halt <= 15
        && (1..=5).contains(&spec.conversion_only_freeze_trading_days)
        && (0.005..=0.08).contains(&spec.daily_stock_volatility)
        && (0.001..=0.25).contains(&spec.unconverted_retail_dormant_ratio);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB call-redemption R-3 halt and conversion-freeze input is invalid".into(),
        ));
    }

    let conversion_parity_yuan =
        (100.0 / spec.conversion_price_yuan) * spec.current_stock_price_yuan;
    let call_redemption_dirty_payout_yuan =
        spec.call_redemption_clean_price_yuan + spec.accrued_interest_per_note_yuan;
    let forced_redemption_loss_per_note_yuan =
        (spec.current_cb_price_yuan - call_redemption_dirty_payout_yuan).max(0.0);
    let forced_redemption_loss_pct =
        forced_redemption_loss_per_note_yuan / spec.current_cb_price_yuan;
    let freeze_window_volatility_haircut_yuan = conversion_parity_yuan
        * spec.daily_stock_volatility
        * (spec.conversion_only_freeze_trading_days as f64).sqrt();
    let rational_r3_last_trade_ceiling_price_yuan = (conversion_parity_yuan
        - 0.5 * freeze_window_volatility_haircut_yuan)
        .max(call_redemption_dirty_payout_yuan);
    let required_premium_compression_to_r3_yuan =
        (spec.current_cb_price_yuan - rational_r3_last_trade_ceiling_price_yuan).max(0.0);
    let expected_dormant_holder_wealth_transfer_per_100m_par_million_yuan = 100.0
        * spec.unconverted_retail_dormant_ratio
        * ((conversion_parity_yuan - call_redemption_dirty_payout_yuan).max(0.0) / 100.0);
    let report = CbCallRedemptionTradingHaltWindowReport {
        conversion_parity_yuan,
        call_redemption_dirty_payout_yuan,
        forced_redemption_loss_per_note_yuan,
        forced_redemption_loss_pct,
        freeze_window_volatility_haircut_yuan,
        rational_r3_last_trade_ceiling_price_yuan,
        required_premium_compression_to_r3_yuan,
        expected_dormant_holder_wealth_transfer_per_100m_par_million_yuan,
    };
    let numeric_fields = [
        report.conversion_parity_yuan,
        report.call_redemption_dirty_payout_yuan,
        report.forced_redemption_loss_per_note_yuan,
        report.forced_redemption_loss_pct,
        report.freeze_window_volatility_haircut_yuan,
        report.rational_r3_last_trade_ceiling_price_yuan,
        report.required_premium_compression_to_r3_yuan,
        report.expected_dormant_holder_wealth_transfer_per_100m_par_million_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB call-redemption R-3 halt and conversion-freeze result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsiderShortSwingLockupAndBlockTradeSpec {
    pub total_issuance_par_million_yuan: f64,
    pub insider_placement_subscription_ratio: f64,
    pub listing_months_elapsed: f64,
    pub secondary_market_cb_price_yuan: f64,
    pub block_trade_negotiated_discount_rate: f64,
    pub insider_pledge_financing_annual_rate: f64,
    pub planned_exit_fraction_at_unlock: f64,
    pub average_daily_secondary_turnover_million_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsiderShortSwingLockupAndBlockTradeReport {
    pub insider_subscribed_par_million_yuan: f64,
    pub remaining_short_swing_lockup_months: f64,
    pub is_short_swing_disgorgement_active: bool,
    pub insider_lockup_carrying_cost_per_note_yuan: f64,
    pub insider_net_placement_profit_per_note_yuan: f64,
    pub unlock_overhang_market_value_million_yuan: f64,
    pub block_trade_clearing_price_yuan: f64,
    pub overhang_to_daily_turnover_multiple: f64,
}

pub fn evaluate_cb_insider_short_swing_lockup_and_block_trade_clearing(
    spec: &CbInsiderShortSwingLockupAndBlockTradeSpec,
) -> Result<CbInsiderShortSwingLockupAndBlockTradeReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.total_issuance_par_million_yuan,
        spec.insider_placement_subscription_ratio,
        spec.listing_months_elapsed,
        spec.secondary_market_cb_price_yuan,
        spec.block_trade_negotiated_discount_rate,
        spec.insider_pledge_financing_annual_rate,
        spec.planned_exit_fraction_at_unlock,
        spec.average_daily_secondary_turnover_million_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (50.0..=50_000.0).contains(&spec.total_issuance_par_million_yuan)
        && (0.05..=0.90).contains(&spec.insider_placement_subscription_ratio)
        && (0.0..=24.0).contains(&spec.listing_months_elapsed)
        && (80.0..=300.0).contains(&spec.secondary_market_cb_price_yuan)
        && (0.0..=0.10).contains(&spec.block_trade_negotiated_discount_rate)
        && (0.01..=0.12).contains(&spec.insider_pledge_financing_annual_rate)
        && (0.05..=1.0).contains(&spec.planned_exit_fraction_at_unlock)
        && (5.0..=10_000.0).contains(&spec.average_daily_secondary_turnover_million_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB insider short-swing lockup input is invalid".into(),
        ));
    }

    let insider_subscribed_par_million_yuan =
        spec.total_issuance_par_million_yuan * spec.insider_placement_subscription_ratio;
    let remaining_short_swing_lockup_months = (6.0 - spec.listing_months_elapsed).max(0.0);
    let is_short_swing_disgorgement_active = spec.listing_months_elapsed < 6.0;
    let effective_holding_years = spec.listing_months_elapsed.max(6.0) / 12.0;
    let insider_lockup_carrying_cost_per_note_yuan =
        100.0 * spec.insider_pledge_financing_annual_rate * effective_holding_years;
    let block_trade_clearing_price_yuan =
        spec.secondary_market_cb_price_yuan * (1.0 - spec.block_trade_negotiated_discount_rate);
    let insider_net_placement_profit_per_note_yuan =
        block_trade_clearing_price_yuan - 100.0 - insider_lockup_carrying_cost_per_note_yuan;
    let unlock_overhang_market_value_million_yuan = insider_subscribed_par_million_yuan
        * spec.planned_exit_fraction_at_unlock
        * (spec.secondary_market_cb_price_yuan / 100.0);
    let overhang_to_daily_turnover_multiple = unlock_overhang_market_value_million_yuan
        / spec.average_daily_secondary_turnover_million_yuan;
    let report = CbInsiderShortSwingLockupAndBlockTradeReport {
        insider_subscribed_par_million_yuan,
        remaining_short_swing_lockup_months,
        is_short_swing_disgorgement_active,
        insider_lockup_carrying_cost_per_note_yuan,
        insider_net_placement_profit_per_note_yuan,
        unlock_overhang_market_value_million_yuan,
        block_trade_clearing_price_yuan,
        overhang_to_daily_turnover_multiple,
    };
    let numeric_fields = [
        report.insider_subscribed_par_million_yuan,
        report.remaining_short_swing_lockup_months,
        report.insider_lockup_carrying_cost_per_note_yuan,
        report.insider_net_placement_profit_per_note_yuan,
        report.unlock_overhang_market_value_million_yuan,
        report.block_trade_clearing_price_yuan,
        report.overhang_to_daily_turnover_multiple,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB insider short-swing lockup result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for comparing direct stock borrowing against an index-futures
/// cross-hedge when gamma scalping a Chinese convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGammaScalpingHedgeBasisSpec {
    pub cb_dirty_price_per_100: f64,
    pub parity_per_100: f64,
    pub parity_delta: f64,
    pub parity_dollar_gamma_per_100: f64,
    pub cb_implied_volatility: f64,
    pub expected_realized_stock_volatility: f64,
    pub single_stock_borrow_fee_rate: f64,
    pub short_margin_opportunity_cost_rate: f64,
    pub index_futures_annualized_discount_rate: f64,
    pub stock_to_index_beta: f64,
    pub stock_index_r_squared: f64,
}

impl CbGammaScalpingHedgeBasisSpec {
    /// Resolve dirty price, parity, and implied volatility from the core context.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        parity_delta: f64,
        parity_dollar_gamma_per_100: f64,
        expected_realized_stock_volatility: f64,
        single_stock_borrow_fee_rate: f64,
        short_margin_opportunity_cost_rate: f64,
        index_futures_annualized_discount_rate: f64,
        stock_to_index_beta: f64,
        stock_index_r_squared: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            parity_per_100: bridge.parity_per_100,
            parity_delta,
            parity_dollar_gamma_per_100,
            cb_implied_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .ok_or_else(|| {
                    crate::errors::CcbError::InvalidMarketData(
                        "CB gamma-scalping context requires equity volatility".into(),
                    )
                })?
                .flat_volatility,
            expected_realized_stock_volatility,
            single_stock_borrow_fee_rate,
            short_margin_opportunity_cost_rate,
            index_futures_annualized_discount_rate,
            stock_to_index_beta,
            stock_index_r_squared,
        };
        validate_cb_gamma_scalping_hedge_basis_spec(&candidate)?;
        Ok(candidate)
    }
}

/// Carry, breakeven volatility, and idiosyncratic-risk diagnostics for the
/// two hedge channels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGammaScalpingHedgeBasisReport {
    pub annual_direct_short_hedge_cost_per_100: f64,
    pub annual_futures_cross_hedge_cost_per_100: f64,
    pub breakeven_realized_vol_direct_short: f64,
    pub breakeven_realized_vol_futures_cross_hedge: f64,
    pub expected_annual_net_gamma_pnl_direct_short_per_100: f64,
    pub expected_annual_net_gamma_pnl_futures_per_100: f64,
    pub unhedged_idiosyncratic_annual_vol_per_100: f64,
    pub information_ratio_futures_vs_idiosyncratic_risk: f64,
    pub optimal_hedge_channel_is_direct_short: bool,
}

fn validate_cb_gamma_scalping_hedge_basis_spec(
    spec: &CbGammaScalpingHedgeBasisSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite_fields = [
        spec.cb_dirty_price_per_100,
        spec.parity_per_100,
        spec.parity_delta,
        spec.parity_dollar_gamma_per_100,
        spec.cb_implied_volatility,
        spec.expected_realized_stock_volatility,
        spec.single_stock_borrow_fee_rate,
        spec.short_margin_opportunity_cost_rate,
        spec.index_futures_annualized_discount_rate,
        spec.stock_to_index_beta,
        spec.stock_index_r_squared,
    ];
    let valid = all_finite(&finite_fields)
        && spec.cb_dirty_price_per_100 > 0.0
        && spec.cb_dirty_price_per_100 <= 500.0
        && spec.parity_per_100 > 0.0
        && spec.parity_per_100 <= 500.0
        && spec.parity_delta > 0.0
        && spec.parity_delta <= 1.0
        && spec.parity_dollar_gamma_per_100 > 0.0
        && spec.parity_dollar_gamma_per_100 <= 200.0
        && spec.cb_implied_volatility > 0.0
        && spec.cb_implied_volatility <= 2.0
        && spec.expected_realized_stock_volatility > 0.0
        && spec.expected_realized_stock_volatility <= 2.0
        && spec.single_stock_borrow_fee_rate >= 0.0
        && spec.single_stock_borrow_fee_rate <= 0.50
        && spec.short_margin_opportunity_cost_rate >= 0.0
        && spec.short_margin_opportunity_cost_rate <= 0.20
        && spec.index_futures_annualized_discount_rate >= -0.20
        && spec.index_futures_annualized_discount_rate <= 0.40
        && spec.stock_to_index_beta > 0.0
        && spec.stock_to_index_beta <= 3.0
        && spec.stock_index_r_squared >= 0.0
        && spec.stock_index_r_squared <= 1.0;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB gamma-scalping hedge-basis input".into(),
        ));
    }
    Ok(())
}

/// Compare direct securities lending with an IC/IM futures beta hedge and
/// compute the gamma-scalping volatility breakevens.
pub fn evaluate_cb_gamma_scalping_hedge_basis(
    spec: &CbGammaScalpingHedgeBasisSpec,
) -> Result<CbGammaScalpingHedgeBasisReport, crate::errors::CcbError> {
    validate_cb_gamma_scalping_hedge_basis_spec(spec)?;
    let equity_hedge_notional_per_100 = spec.parity_delta * spec.parity_per_100;
    let annual_direct_short_hedge_cost_per_100 = equity_hedge_notional_per_100
        * (spec.single_stock_borrow_fee_rate + spec.short_margin_opportunity_cost_rate);
    let annual_futures_cross_hedge_cost_per_100 = spec.stock_to_index_beta
        * equity_hedge_notional_per_100
        * spec.index_futures_annualized_discount_rate.max(0.0);
    let gamma = spec.parity_dollar_gamma_per_100;
    let cb_implied_variance = spec.cb_implied_volatility * spec.cb_implied_volatility;
    let realized_variance =
        spec.expected_realized_stock_volatility * spec.expected_realized_stock_volatility;
    let breakeven_realized_vol_direct_short =
        (cb_implied_variance + 2.0 * annual_direct_short_hedge_cost_per_100 / gamma).sqrt();
    let breakeven_realized_vol_futures_cross_hedge =
        (cb_implied_variance + 2.0 * annual_futures_cross_hedge_cost_per_100 / gamma).sqrt();
    let gross_gamma_pnl = 0.5 * gamma * (realized_variance - cb_implied_variance);
    let expected_annual_net_gamma_pnl_direct_short_per_100 =
        gross_gamma_pnl - annual_direct_short_hedge_cost_per_100;
    let expected_annual_net_gamma_pnl_futures_per_100 =
        gross_gamma_pnl - annual_futures_cross_hedge_cost_per_100;
    let unhedged_idiosyncratic_annual_vol_per_100 = equity_hedge_notional_per_100
        * spec.expected_realized_stock_volatility
        * (1.0 - spec.stock_index_r_squared).max(0.0).sqrt();
    let information_ratio_futures_vs_idiosyncratic_risk =
        if unhedged_idiosyncratic_annual_vol_per_100 > 1e-12 {
            expected_annual_net_gamma_pnl_futures_per_100
                / unhedged_idiosyncratic_annual_vol_per_100
        } else {
            0.0
        };
    let report = CbGammaScalpingHedgeBasisReport {
        annual_direct_short_hedge_cost_per_100,
        annual_futures_cross_hedge_cost_per_100,
        breakeven_realized_vol_direct_short,
        breakeven_realized_vol_futures_cross_hedge,
        expected_annual_net_gamma_pnl_direct_short_per_100,
        expected_annual_net_gamma_pnl_futures_per_100,
        unhedged_idiosyncratic_annual_vol_per_100,
        information_ratio_futures_vs_idiosyncratic_risk,
        optimal_hedge_channel_is_direct_short: expected_annual_net_gamma_pnl_direct_short_per_100
            >= expected_annual_net_gamma_pnl_futures_per_100,
    };
    let outputs = [
        report.annual_direct_short_hedge_cost_per_100,
        report.annual_futures_cross_hedge_cost_per_100,
        report.breakeven_realized_vol_direct_short,
        report.breakeven_realized_vol_futures_cross_hedge,
        report.expected_annual_net_gamma_pnl_direct_short_per_100,
        report.expected_annual_net_gamma_pnl_futures_per_100,
        report.unhedged_idiosyncratic_annual_vol_per_100,
        report.information_ratio_futures_vs_idiosyncratic_risk,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB gamma-scalping hedge-basis result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Configuration for Chinese convertible-bond price-cage and suitability analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPriceCageAndSuitabilitySpec {
    pub reference_price: f64,
    pub previous_close_price: f64,
    pub tick_size: f64,
    pub cage_pct: f64,
    pub cage_min_ticks: usize,
    pub is_listing_day: bool,
    pub target_order_price: f64,
    pub board_asset_threshold_wan: f64,
    pub baseline_unrestricted_turnover_rate: f64,
    pub threshold_decay_sensitivity: f64,
}

impl CbPriceCageAndSuitabilitySpec {
    /// Use the effective clean quote per 100 for both reference prices; cage
    /// and participation assumptions remain explicit scenario inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        tick_size: f64,
        cage_pct: f64,
        cage_min_ticks: usize,
        is_listing_day: bool,
        target_order_price: f64,
        board_asset_threshold_wan: f64,
        baseline_unrestricted_turnover_rate: f64,
        threshold_decay_sensitivity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            reference_price: bridge.effective_clean_price_per_100.max(1.0),
            previous_close_price: bridge.effective_clean_price_per_100.max(1.0),
            tick_size,
            cage_pct,
            cage_min_ticks,
            is_listing_day,
            target_order_price,
            board_asset_threshold_wan,
            baseline_unrestricted_turnover_rate,
            threshold_decay_sensitivity,
        };
        let _ = evaluate_cb_price_cage_and_suitability_microstructure(&candidate)?;
        Ok(candidate)
    }
}

/// Output of Chinese convertible-bond price-cage and suitability analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPriceCageAndSuitabilityReport {
    pub cage_half_width: f64,
    pub cage_lower_price: f64,
    pub cage_upper_price: f64,
    pub daily_lower_limit_price: f64,
    pub daily_upper_limit_price: f64,
    pub is_order_within_price_cage: bool,
    pub cumulative_return_from_prev_close: f64,
    pub triggers_twenty_pct_suspension: bool,
    pub triggers_thirty_pct_suspension: bool,
    pub suitability_participation_factor: f64,
    pub adjusted_expected_turnover_rate: f64,
    pub required_cage_slices_to_reach_target: usize,
}

/// Evaluate the continuous-auction price cage, daily limits and suitability attenuation.
pub fn evaluate_cb_price_cage_and_suitability_microstructure(
    spec: &CbPriceCageAndSuitabilitySpec,
) -> Result<CbPriceCageAndSuitabilityReport, crate::errors::CcbError> {
    let finite = [
        spec.reference_price,
        spec.previous_close_price,
        spec.tick_size,
        spec.cage_pct,
        spec.target_order_price,
        spec.board_asset_threshold_wan,
        spec.baseline_unrestricted_turnover_rate,
        spec.threshold_decay_sensitivity,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || spec.reference_price <= 0.0
        || spec.previous_close_price <= 0.0
        || spec.tick_size <= 0.0
        || spec.cage_pct <= 0.0
        || spec.cage_pct > 0.20
        || spec.cage_min_ticks == 0
        || spec.target_order_price <= 0.0
        || spec.board_asset_threshold_wan < 0.0
        || spec.baseline_unrestricted_turnover_rate <= 0.0
        || spec.baseline_unrestricted_turnover_rate > 20.0
        || spec.threshold_decay_sensitivity < 0.0
    {
        return Err(crate::errors::CcbError::InvalidInput(
            "invalid Chinese convertible-bond price-cage and suitability input".into(),
        ));
    }
    let cage_half_width =
        (spec.reference_price * spec.cage_pct).max(spec.cage_min_ticks as f64 * spec.tick_size);
    let daily_lower_limit_price = if spec.is_listing_day {
        spec.previous_close_price * 0.57
    } else {
        spec.previous_close_price * 0.80
    };
    let daily_upper_limit_price = if spec.is_listing_day {
        spec.previous_close_price * 1.573
    } else {
        spec.previous_close_price * 1.20
    };
    let effective_ref = spec
        .reference_price
        .clamp(daily_lower_limit_price, daily_upper_limit_price);
    let cage_lower_price = (effective_ref - cage_half_width).max(daily_lower_limit_price);
    let cage_upper_price = (effective_ref + cage_half_width).min(daily_upper_limit_price);
    let is_order_within_price_cage = spec.target_order_price >= cage_lower_price - 1e-12
        && spec.target_order_price <= cage_upper_price + 1e-12;
    let cumulative_return_from_prev_close =
        (spec.reference_price - spec.previous_close_price) / spec.previous_close_price;
    let triggers_twenty_pct_suspension =
        spec.is_listing_day && cumulative_return_from_prev_close.abs() >= 0.20 - 1e-12;
    let triggers_thirty_pct_suspension =
        spec.is_listing_day && cumulative_return_from_prev_close.abs() >= 0.30 - 1e-12;
    let clamped_target = spec
        .target_order_price
        .clamp(daily_lower_limit_price, daily_upper_limit_price);
    let price_distance = (clamped_target - spec.reference_price).abs();
    let required_cage_slices_to_reach_target = if price_distance <= 1e-12 {
        1
    } else {
        (price_distance / cage_half_width).ceil().max(1.0) as usize
    };
    let suitability_participation_factor = (-spec.threshold_decay_sensitivity
        * (spec.board_asset_threshold_wan / 10.0))
        .exp()
        .clamp(0.05, 1.0);
    let adjusted_expected_turnover_rate =
        spec.baseline_unrestricted_turnover_rate * suitability_participation_factor;
    let report = CbPriceCageAndSuitabilityReport {
        cage_half_width,
        cage_lower_price,
        cage_upper_price,
        daily_lower_limit_price,
        daily_upper_limit_price,
        is_order_within_price_cage,
        cumulative_return_from_prev_close,
        triggers_twenty_pct_suspension,
        triggers_thirty_pct_suspension,
        suitability_participation_factor,
        adjusted_expected_turnover_rate,
        required_cage_slices_to_reach_target,
    };
    if [
        report.cage_half_width,
        report.cage_lower_price,
        report.cage_upper_price,
        report.daily_lower_limit_price,
        report.daily_upper_limit_price,
        report.cumulative_return_from_prev_close,
        report.suitability_participation_factor,
        report.adjusted_expected_turnover_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidInput(
            "Chinese convertible-bond price-cage and suitability result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for intraday T+0 convertible-bond order-book and lead-lag alpha.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayT0MicrostructureAlphaSpec {
    pub current_cb_price_yuan: f64,
    pub intraday_cb_vwap_yuan: f64,
    pub top5_bid_depth_lots: f64,
    pub top5_ask_depth_lots: f64,
    pub underlying_stock_intraday_return: f64,
    pub cb_intraday_return: f64,
    pub theoretical_cb_delta: f64,
    pub round_trip_execution_cost_bps: f64,
}

impl CbIntradayT0MicrostructureAlphaSpec {
    /// Use the resolved dirty quote and the engine delta, or a neutral fallback.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        intraday_cb_vwap_yuan: f64,
        top5_bid_depth_lots: f64,
        top5_ask_depth_lots: f64,
        underlying_stock_intraday_return: f64,
        cb_intraday_return: f64,
        round_trip_execution_cost_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            current_cb_price_yuan: bridge.effective_dirty_price_per_100,
            intraday_cb_vwap_yuan,
            top5_bid_depth_lots,
            top5_ask_depth_lots,
            underlying_stock_intraday_return,
            cb_intraday_return,
            theoretical_cb_delta: ctx
                .valuation_report
                .map_or(0.50, |r| r.greeks.delta.clamp(0.0, 1.0)),
            round_trip_execution_cost_bps,
        };
        evaluate_cb_intraday_t0_order_book_and_lead_lag_alpha(&spec)?;
        Ok(spec)
    }
}

/// Decomposed intraday imbalance, basis, VWAP, and executable signal outputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayT0MicrostructureAlphaReport {
    pub order_book_imbalance_ratio: f64,
    pub stock_lead_cb_lag_basis_bps: f64,
    pub vwap_reversion_deviation_bps: f64,
    pub composite_unfiltered_alpha_bps: f64,
    pub net_executable_edge_bps: f64,
    pub recommended_t0_signal_direction: i8,
}

/// Evaluate intraday top-five order-book, stock lead-lag, and VWAP-reversion
/// signals after round-trip friction.
pub fn evaluate_cb_intraday_t0_order_book_and_lead_lag_alpha(
    spec: &CbIntradayT0MicrostructureAlphaSpec,
) -> Result<CbIntradayT0MicrostructureAlphaReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.current_cb_price_yuan,
        spec.intraday_cb_vwap_yuan,
        spec.top5_bid_depth_lots,
        spec.top5_ask_depth_lots,
        spec.underlying_stock_intraday_return,
        spec.cb_intraday_return,
        spec.theoretical_cb_delta,
        spec.round_trip_execution_cost_bps,
    ];
    let valid = all_finite(&finite_fields)
        && spec.current_cb_price_yuan > 0.0
        && spec.intraday_cb_vwap_yuan > 0.0
        && spec.top5_bid_depth_lots > 0.0
        && spec.top5_ask_depth_lots > 0.0
        && (-0.305..=0.305).contains(&spec.underlying_stock_intraday_return)
        && (-0.20..=0.30).contains(&spec.cb_intraday_return)
        && (0.0..=1.0).contains(&spec.theoretical_cb_delta)
        && (0.0..=100.0).contains(&spec.round_trip_execution_cost_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB intraday T+0 microstructure input is invalid".into(),
        ));
    }

    let order_book_imbalance_ratio = (spec.top5_bid_depth_lots - spec.top5_ask_depth_lots)
        / (spec.top5_bid_depth_lots + spec.top5_ask_depth_lots);
    let stock_lead_cb_lag_basis_bps = (spec.theoretical_cb_delta
        * spec.underlying_stock_intraday_return
        - spec.cb_intraday_return)
        * 10_000.0;
    let vwap_reversion_deviation_bps = ((spec.intraday_cb_vwap_yuan - spec.current_cb_price_yuan)
        / spec.intraday_cb_vwap_yuan)
        * 10_000.0;
    let composite_unfiltered_alpha_bps = 15.0 * order_book_imbalance_ratio
        + 0.55 * stock_lead_cb_lag_basis_bps
        + 0.35 * vwap_reversion_deviation_bps;
    let net_executable_edge_bps =
        (composite_unfiltered_alpha_bps.abs() - spec.round_trip_execution_cost_bps).max(0.0);
    let recommended_t0_signal_direction = if net_executable_edge_bps <= 0.0 {
        0
    } else if composite_unfiltered_alpha_bps > 0.0 {
        1
    } else {
        -1
    };
    let report = CbIntradayT0MicrostructureAlphaReport {
        order_book_imbalance_ratio,
        stock_lead_cb_lag_basis_bps,
        vwap_reversion_deviation_bps,
        composite_unfiltered_alpha_bps,
        net_executable_edge_bps,
        recommended_t0_signal_direction,
    };
    let outputs = [
        report.order_book_imbalance_ratio,
        report.stock_lead_cb_lag_basis_bps,
        report.vwap_reversion_deviation_bps,
        report.composite_unfiltered_alpha_bps,
        report.net_executable_edge_bps,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB intraday T+0 microstructure result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for retail suitability attenuation and small-float speculative
/// velocity in Chinese convertible bonds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRetailSuitabilitySegmentationSpec {
    pub required_asset_threshold_ten_thousand_yuan: f64,
    pub required_experience_months: usize,
    pub remaining_free_float_par_million_yuan: f64,
    pub baseline_institutional_fair_price_per_100: f64,
    pub market_retail_leverage_sentiment_index: f64,
    pub pareto_wealth_tail_exponent: f64,
}

impl CbRetailSuitabilitySegmentationSpec {
    /// Resolve the institutional baseline through the validated per-100 bridge.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        required_asset_threshold_ten_thousand_yuan: f64,
        required_experience_months: usize,
        remaining_free_float_par_million_yuan: f64,
        market_retail_leverage_sentiment_index: f64,
        pareto_wealth_tail_exponent: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            required_asset_threshold_ten_thousand_yuan,
            required_experience_months,
            remaining_free_float_par_million_yuan,
            baseline_institutional_fair_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(1.0, 500.0),
            market_retail_leverage_sentiment_index,
            pareto_wealth_tail_exponent,
        };
        if !cb_retail_suitability_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB retail suitability segmentation input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Retail participation, turnover velocity, and small-float valuation
/// diagnostics after a suitability barrier is applied.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRetailSuitabilitySegmentationReport {
    pub qualifying_retail_account_fraction: f64,
    pub small_float_scarcity_multiplier: f64,
    pub expected_daily_turnover_velocity: f64,
    pub speculative_microstructure_premium_per_100: f64,
    pub suitability_adjusted_equilibrium_price_per_100: f64,
    pub star_board_vs_main_board_valuation_discount_per_100: f64,
    pub is_high_velocity_speculative_daemon_regime: bool,
}

fn cb_retail_suitability_inputs_valid(spec: &CbRetailSuitabilitySegmentationSpec) -> bool {
    let finite_fields = [
        spec.required_asset_threshold_ten_thousand_yuan,
        spec.remaining_free_float_par_million_yuan,
        spec.baseline_institutional_fair_price_per_100,
        spec.market_retail_leverage_sentiment_index,
        spec.pareto_wealth_tail_exponent,
    ];
    all_finite(&finite_fields)
        && (10.0..=500.0).contains(&spec.required_asset_threshold_ten_thousand_yuan)
        && (0..=120).contains(&spec.required_experience_months)
        && spec.remaining_free_float_par_million_yuan > 0.0
        && spec.remaining_free_float_par_million_yuan <= 50_000.0
        && spec.baseline_institutional_fair_price_per_100 > 0.0
        && spec.baseline_institutional_fair_price_per_100 <= 500.0
        && spec.market_retail_leverage_sentiment_index > 0.0
        && spec.market_retail_leverage_sentiment_index <= 10.0
        && (0.5..=3.0).contains(&spec.pareto_wealth_tail_exponent)
}

/// Evaluate the 100k versus 500k suitability barrier and its interaction with
/// Pareto wealth participation, float scarcity, and retail velocity.
pub fn evaluate_cb_retail_suitability_segmentation(
    spec: &CbRetailSuitabilitySegmentationSpec,
) -> Result<CbRetailSuitabilitySegmentationReport, crate::errors::CcbError> {
    if !cb_retail_suitability_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB retail suitability segmentation input is invalid".into(),
        ));
    }
    let experience_attenuation =
        (-0.015 * spec.required_experience_months.saturating_sub(12) as f64).exp();
    let qualifying_retail_account_fraction = (10.0
        / spec.required_asset_threshold_ten_thousand_yuan.max(10.0))
    .powf(spec.pareto_wealth_tail_exponent)
        * experience_attenuation;
    let small_float_scarcity_multiplier =
        (500.0 / spec.remaining_free_float_par_million_yuan.max(50.0)).powf(0.65);
    let expected_daily_turnover_velocity = 0.25
        * qualifying_retail_account_fraction
        * small_float_scarcity_multiplier
        * spec.market_retail_leverage_sentiment_index;
    let speculative_microstructure_premium_per_100 =
        12.0 * expected_daily_turnover_velocity.ln_1p();
    let suitability_adjusted_equilibrium_price_per_100 =
        spec.baseline_institutional_fair_price_per_100 + speculative_microstructure_premium_per_100;
    let main_board_account_fraction = experience_attenuation;
    let main_board_velocity = 0.25
        * main_board_account_fraction
        * small_float_scarcity_multiplier
        * spec.market_retail_leverage_sentiment_index;
    let main_board_premium = 12.0 * main_board_velocity.ln_1p();
    let star_board_vs_main_board_valuation_discount_per_100 =
        (main_board_premium - speculative_microstructure_premium_per_100).max(0.0);
    let report = CbRetailSuitabilitySegmentationReport {
        qualifying_retail_account_fraction,
        small_float_scarcity_multiplier,
        expected_daily_turnover_velocity,
        speculative_microstructure_premium_per_100,
        suitability_adjusted_equilibrium_price_per_100,
        star_board_vs_main_board_valuation_discount_per_100,
        is_high_velocity_speculative_daemon_regime: expected_daily_turnover_velocity >= 1.50
            && spec.remaining_free_float_par_million_yuan <= 250.0,
    };
    let numeric_fields = [
        report.qualifying_retail_account_fraction,
        report.small_float_scarcity_multiplier,
        report.expected_daily_turnover_velocity,
        report.speculative_microstructure_premium_per_100,
        report.suitability_adjusted_equilibrium_price_per_100,
        report.star_board_vs_main_board_valuation_discount_per_100,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB retail suitability segmentation result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Credit-account collateral and short-stock recall scenario, in million yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginFinancingAndSecLendingRecallSpec {
    pub held_cb_par_million_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub broker_cb_collateral_discount_factor: f64,
    pub cash_margin_posted_million_yuan: f64,
    pub margin_loan_balance_million_yuan: f64,
    pub shorted_stock_shares_million: f64,
    pub initial_short_sale_stock_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub recall_buy_in_slippage_bps: f64,
}

impl CbMarginFinancingAndSecLendingRecallSpec {
    /// Use the effective dirty quote and market spot without scenario clamping.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        held_cb_par_million_yuan: f64,
        broker_cb_collateral_discount_factor: f64,
        cash_margin_posted_million_yuan: f64,
        margin_loan_balance_million_yuan: f64,
        shorted_stock_shares_million: f64,
        initial_short_sale_stock_price_yuan: f64,
        recall_buy_in_slippage_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            held_cb_par_million_yuan,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            broker_cb_collateral_discount_factor,
            cash_margin_posted_million_yuan,
            margin_loan_balance_million_yuan,
            shorted_stock_shares_million,
            initial_short_sale_stock_price_yuan,
            current_stock_price_yuan: ctx.market.spot,
            recall_buy_in_slippage_bps,
        };
        let _ = evaluate_cb_margin_financing_collateral_and_sec_lending_recall(&spec)?;
        Ok(spec)
    }
}

/// Collateral, maintenance-line, cash-restoration, and recall-cost diagnostics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginFinancingAndSecLendingRecallReport {
    pub effective_cb_margin_collateral_million_yuan: f64,
    pub total_credit_account_assets_million_yuan: f64,
    pub total_credit_account_liabilities_million_yuan: f64,
    pub current_maintenance_guarantee_ratio: f64,
    pub breaches_130pct_liquidation_line: bool,
    pub required_top_up_cash_to_140pct_million_yuan: f64,
    pub forced_recall_buy_in_friction_cost_million_yuan: f64,
    pub short_squeeze_mark_to_market_loss_million_yuan: f64,
}

/// Apply the specified 130%/140% maintenance scenario. Account assets include
/// undiscounted CB market value; discounted collateral is reported separately.
/// Recall friction is a buy-in scenario cost, not conditional on a line breach.
pub fn evaluate_cb_margin_financing_collateral_and_sec_lending_recall(
    spec: &CbMarginFinancingAndSecLendingRecallSpec,
) -> Result<CbMarginFinancingAndSecLendingRecallReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.held_cb_par_million_yuan,
        spec.current_cb_dirty_price_per_100,
        spec.broker_cb_collateral_discount_factor,
        spec.cash_margin_posted_million_yuan,
        spec.margin_loan_balance_million_yuan,
        spec.shorted_stock_shares_million,
        spec.initial_short_sale_stock_price_yuan,
        spec.current_stock_price_yuan,
        spec.recall_buy_in_slippage_bps,
    ];
    let valid = all_finite(&finite_fields)
        && (1.0..=10_000.0).contains(&spec.held_cb_par_million_yuan)
        && (50.0..=300.0).contains(&spec.current_cb_dirty_price_per_100)
        && (0.10..=0.80).contains(&spec.broker_cb_collateral_discount_factor)
        && (0.0..=10_000.0).contains(&spec.cash_margin_posted_million_yuan)
        && (0.0..=10_000.0).contains(&spec.margin_loan_balance_million_yuan)
        && (0.01..=10_000.0).contains(&spec.shorted_stock_shares_million)
        && (0.5..=500.0).contains(&spec.initial_short_sale_stock_price_yuan)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (0.0..=500.0).contains(&spec.recall_buy_in_slippage_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb margin financing and sec lending recall spec".to_string(),
        ));
    }

    let cb_market_value =
        spec.held_cb_par_million_yuan * (spec.current_cb_dirty_price_per_100 / 100.0);
    let effective_cb_margin_collateral_million_yuan =
        cb_market_value * spec.broker_cb_collateral_discount_factor;
    let initial_short_proceeds =
        spec.shorted_stock_shares_million * spec.initial_short_sale_stock_price_yuan;
    let total_credit_account_assets_million_yuan =
        spec.cash_margin_posted_million_yuan + cb_market_value + initial_short_proceeds;
    let current_short_liability = spec.shorted_stock_shares_million * spec.current_stock_price_yuan;
    let total_credit_account_liabilities_million_yuan =
        spec.margin_loan_balance_million_yuan + current_short_liability;
    let current_maintenance_guarantee_ratio =
        total_credit_account_assets_million_yuan / total_credit_account_liabilities_million_yuan;
    let breaches_130pct_liquidation_line = current_maintenance_guarantee_ratio < 1.30;
    let required_top_up_cash_to_140pct_million_yuan = (1.40
        * total_credit_account_liabilities_million_yuan
        - total_credit_account_assets_million_yuan)
        .max(0.0);
    let forced_recall_buy_in_friction_cost_million_yuan =
        current_short_liability * (spec.recall_buy_in_slippage_bps * 1e-4);
    let short_squeeze_mark_to_market_loss_million_yuan = (spec.shorted_stock_shares_million
        * (spec.current_stock_price_yuan - spec.initial_short_sale_stock_price_yuan))
        .max(0.0);
    if [
        effective_cb_margin_collateral_million_yuan,
        total_credit_account_assets_million_yuan,
        total_credit_account_liabilities_million_yuan,
        current_maintenance_guarantee_ratio,
        required_top_up_cash_to_140pct_million_yuan,
        forced_recall_buy_in_friction_cost_million_yuan,
        short_squeeze_mark_to_market_loss_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb margin financing and sec lending recall spec".to_string(),
        ));
    }
    Ok(CbMarginFinancingAndSecLendingRecallReport {
        effective_cb_margin_collateral_million_yuan,
        total_credit_account_assets_million_yuan,
        total_credit_account_liabilities_million_yuan,
        current_maintenance_guarantee_ratio,
        breaches_130pct_liquidation_line,
        required_top_up_cash_to_140pct_million_yuan,
        forced_recall_buy_in_friction_cost_million_yuan,
        short_squeeze_mark_to_market_loss_million_yuan,
    })
}

/// Inputs for a fixed 180-calendar-day, cross-instrument matching scenario.
/// The caller supplies the matched volume and eligible purchase observations;
/// this is not a transaction-ledger matcher or a legal-compliance determination.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbArticle44CrossInstrumentDisgorgementSpec {
    pub cb_purchase_dirty_price_per_100: f64,
    pub conversion_price_yuan: f64,
    pub recent_stock_purchase_price_yuan: f64,
    pub planned_stock_or_converted_sale_price_yuan: f64,
    pub matched_transaction_shares: f64,
    pub cb_days_since_last_purchase: usize,
    pub stock_days_since_last_purchase: usize,
    pub interim_dividend_and_coupon_per_share_yuan: f64,
    pub insider_holding_carry_rate_annual: f64,
}

impl CbArticle44CrossInstrumentDisgorgementSpec {
    /// Use the effective dirty quote as the purchase-price scenario and the
    /// current conversion price and stock spot as the sale scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        recent_stock_purchase_price_yuan: f64,
        matched_transaction_shares: f64,
        cb_days_since_last_purchase: usize,
        stock_days_since_last_purchase: usize,
        interim_dividend_and_coupon_per_share_yuan: f64,
        insider_holding_carry_rate_annual: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            cb_purchase_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            conversion_price_yuan,
            recent_stock_purchase_price_yuan,
            planned_stock_or_converted_sale_price_yuan: ctx.market.spot,
            matched_transaction_shares,
            cb_days_since_last_purchase,
            stock_days_since_last_purchase,
            interim_dividend_and_coupon_per_share_yuan,
            insider_holding_carry_rate_annual,
        };
        let _ = evaluate_cb_article44_cross_instrument_short_swing_disgorgement(&spec)?;
        Ok(spec)
    }
}

/// Matched gains and the carry trade-off under the supplied exemption scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbArticle44CrossInstrumentDisgorgementReport {
    pub cb_implied_acquisition_cost_per_share_yuan: f64,
    pub statutory_lowest_matched_buy_price_yuan: f64,
    pub remaining_lockup_wait_calendar_days: usize,
    pub is_conversion_sale_exempt_from_art44: bool,
    pub disgorgement_spread_per_share_yuan: f64,
    pub statutory_disgorgement_penalty_yuan: f64,
    pub gross_pre_disgorgement_gain_yuan: f64,
    pub net_retained_profit_if_sold_today_yuan: f64,
    pub carry_cost_to_wait_until_exempt_yuan: f64,
    pub should_defer_sale_until_lockup_expiry: bool,
}

fn cb_article44_disgorgement_inputs_valid(
    spec: &CbArticle44CrossInstrumentDisgorgementSpec,
) -> bool {
    let finite_fields = [
        spec.cb_purchase_dirty_price_per_100,
        spec.conversion_price_yuan,
        spec.recent_stock_purchase_price_yuan,
        spec.planned_stock_or_converted_sale_price_yuan,
        spec.matched_transaction_shares,
        spec.interim_dividend_and_coupon_per_share_yuan,
        spec.insider_holding_carry_rate_annual,
    ];
    all_finite(&finite_fields)
        && spec.cb_purchase_dirty_price_per_100 > 0.0
        && spec.cb_purchase_dirty_price_per_100 <= 500.0
        && spec.conversion_price_yuan > 0.0
        && spec.conversion_price_yuan <= 2_000.0
        && spec.recent_stock_purchase_price_yuan > 0.0
        && spec.recent_stock_purchase_price_yuan <= 2_000.0
        && spec.planned_stock_or_converted_sale_price_yuan > 0.0
        && spec.planned_stock_or_converted_sale_price_yuan <= 2_000.0
        && spec.matched_transaction_shares > 0.0
        && spec.matched_transaction_shares <= 1_000_000_000.0
        && spec.cb_days_since_last_purchase <= 3_650
        && spec.stock_days_since_last_purchase <= 3_650
        && (0.0..=100.0).contains(&spec.interim_dividend_and_coupon_per_share_yuan)
        && (0.0..=0.25).contains(&spec.insider_holding_carry_rate_annual)
}

/// Evaluate lowest eligible purchase pairing without restarting the holding
/// clock on conversion. Exemption here means only the specified 180-day model;
/// calendar-month rules, investor status, and other sale restrictions are external.
pub fn evaluate_cb_article44_cross_instrument_disgorgement(
    spec: &CbArticle44CrossInstrumentDisgorgementSpec,
) -> Result<CbArticle44CrossInstrumentDisgorgementReport, crate::errors::CcbError> {
    if !cb_article44_disgorgement_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB Article 44 cross-instrument disgorgement input is invalid".into(),
        ));
    }
    let cb_implied_acquisition_cost_per_share_yuan =
        spec.cb_purchase_dirty_price_per_100 * (spec.conversion_price_yuan / 100.0);
    let statutory_lowest_matched_buy_price_yuan = match (
        spec.cb_days_since_last_purchase < 180,
        spec.stock_days_since_last_purchase < 180,
    ) {
        (true, true) | (false, false) => {
            cb_implied_acquisition_cost_per_share_yuan.min(spec.recent_stock_purchase_price_yuan)
        }
        (true, false) => cb_implied_acquisition_cost_per_share_yuan,
        (false, true) => spec.recent_stock_purchase_price_yuan,
    };
    let remaining_lockup_wait_calendar_days = 180usize
        .saturating_sub(spec.cb_days_since_last_purchase)
        .max(180usize.saturating_sub(spec.stock_days_since_last_purchase));
    let is_conversion_sale_exempt_from_art44 = remaining_lockup_wait_calendar_days == 0;
    let disgorgement_spread_per_share_yuan = if is_conversion_sale_exempt_from_art44 {
        0.0
    } else {
        (spec.planned_stock_or_converted_sale_price_yuan - statutory_lowest_matched_buy_price_yuan
            + spec.interim_dividend_and_coupon_per_share_yuan)
            .max(0.0)
    };
    let statutory_disgorgement_penalty_yuan =
        spec.matched_transaction_shares * disgorgement_spread_per_share_yuan;
    let gross_pre_disgorgement_gain_yuan = spec.matched_transaction_shares
        * (spec.planned_stock_or_converted_sale_price_yuan
            - cb_implied_acquisition_cost_per_share_yuan
            + spec.interim_dividend_and_coupon_per_share_yuan)
            .max(0.0);
    let net_retained_profit_if_sold_today_yuan =
        (gross_pre_disgorgement_gain_yuan - statutory_disgorgement_penalty_yuan).max(0.0);
    let carry_cost_to_wait_until_exempt_yuan = spec.matched_transaction_shares
        * cb_implied_acquisition_cost_per_share_yuan
        * spec.insider_holding_carry_rate_annual
        * (remaining_lockup_wait_calendar_days as f64 / 365.0);
    let should_defer_sale_until_lockup_expiry = !is_conversion_sale_exempt_from_art44
        && statutory_disgorgement_penalty_yuan > carry_cost_to_wait_until_exempt_yuan;
    let report = CbArticle44CrossInstrumentDisgorgementReport {
        cb_implied_acquisition_cost_per_share_yuan,
        statutory_lowest_matched_buy_price_yuan,
        remaining_lockup_wait_calendar_days,
        is_conversion_sale_exempt_from_art44,
        disgorgement_spread_per_share_yuan,
        statutory_disgorgement_penalty_yuan,
        gross_pre_disgorgement_gain_yuan,
        net_retained_profit_if_sold_today_yuan,
        carry_cost_to_wait_until_exempt_yuan,
        should_defer_sale_until_lockup_expiry,
    };
    if [
        report.cb_implied_acquisition_cost_per_share_yuan,
        report.statutory_lowest_matched_buy_price_yuan,
        report.disgorgement_spread_per_share_yuan,
        report.statutory_disgorgement_penalty_yuan,
        report.gross_pre_disgorgement_gain_yuan,
        report.net_retained_profit_if_sold_today_yuan,
        report.carry_cost_to_wait_until_exempt_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB Article 44 cross-instrument disgorgement result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Descriptive alias retaining the original cross-instrument evaluator API.
pub use self::evaluate_cb_article44_cross_instrument_disgorgement as evaluate_cb_article44_cross_instrument_short_swing_disgorgement;

/// Block-trade discount and overnight liquidation scenario; one lot is 1,000 par.
/// The supplied size/price screens are model conventions, not venue certification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSzseSseBlockTradeAndOvernightVwapArbSpec {
    pub block_trade_lots: usize,
    pub previous_close_dirty_price_per_100: f64,
    pub closing_continuous_dirty_price_per_100: f64,
    pub negotiated_block_discount_rate: f64,
    pub pre_held_t0_inventory_hedge_fraction: f64,
    pub cb_overnight_gap_volatility: f64,
    pub risk_aversion_var_z_multiplier: f64,
    pub cb_average_daily_turnover_million_yuan: f64,
    pub next_day_twap_impact_coeff_bps: f64,
    pub round_trip_exchange_and_broker_fee_bps: f64,
}

impl CbSzseSseBlockTradeAndOvernightVwapArbSpec {
    /// Bridge the dirty quote and annual equity volatility into the overnight proxy.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        block_trade_lots: usize,
        previous_close_dirty_price_per_100: f64,
        negotiated_block_discount_rate: f64,
        pre_held_t0_inventory_hedge_fraction: f64,
        risk_aversion_var_z_multiplier: f64,
        cb_average_daily_turnover_million_yuan: f64,
        next_day_twap_impact_coeff_bps: f64,
        round_trip_exchange_and_broker_fee_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let annual_vol = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.30, |surface| surface.flat_volatility);
        if !annual_vol.is_finite() || annual_vol <= 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB SSE/SZSE block trade and overnight VWAP arb input is invalid".into(),
            ));
        }
        let spec = Self {
            block_trade_lots,
            previous_close_dirty_price_per_100,
            closing_continuous_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(50.0, 500.0),
            negotiated_block_discount_rate,
            pre_held_t0_inventory_hedge_fraction,
            cb_overnight_gap_volatility: (annual_vol / 242.0_f64.sqrt()).clamp(0.001, 0.20),
            risk_aversion_var_z_multiplier,
            cb_average_daily_turnover_million_yuan,
            next_day_twap_impact_coeff_bps,
            round_trip_exchange_and_broker_fee_bps,
        };
        if !cb_szse_sse_block_trade_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB SSE/SZSE block trade and overnight VWAP arb input is invalid".into(),
            ));
        }
        let _ = evaluate_cb_szse_sse_block_trade_and_overnight_vwap_arb(&spec)?;
        Ok(spec)
    }
}

/// Eligibility screens and discount capture net of overnight risk and friction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSzseSseBlockTradeAndOvernightVwapArbReport {
    pub block_par_notional_yuan: f64,
    pub negotiated_block_execution_price_per_100: f64,
    pub block_transaction_notional_yuan: f64,
    pub meets_exchange_minimum_block_size: bool,
    pub is_within_daily_twenty_pct_price_bounds: bool,
    pub gross_discount_capture_yuan: f64,
    pub unhedged_overnight_gap_risk_charge_yuan: f64,
    pub next_day_twap_market_impact_cost_yuan: f64,
    pub total_fee_and_execution_friction_yuan: f64,
    pub risk_adjusted_net_block_arb_pnl_yuan: f64,
    pub is_executable_profitable_block_arb: bool,
}

fn cb_szse_sse_block_trade_inputs_valid(spec: &CbSzseSseBlockTradeAndOvernightVwapArbSpec) -> bool {
    [
        spec.previous_close_dirty_price_per_100,
        spec.closing_continuous_dirty_price_per_100,
        spec.negotiated_block_discount_rate,
        spec.pre_held_t0_inventory_hedge_fraction,
        spec.cb_overnight_gap_volatility,
        spec.risk_aversion_var_z_multiplier,
        spec.cb_average_daily_turnover_million_yuan,
        spec.next_day_twap_impact_coeff_bps,
        spec.round_trip_exchange_and_broker_fee_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (100..=5_000_000).contains(&spec.block_trade_lots)
        && (50.0..=500.0).contains(&spec.previous_close_dirty_price_per_100)
        && (50.0..=500.0).contains(&spec.closing_continuous_dirty_price_per_100)
        && (0.0..=0.25).contains(&spec.negotiated_block_discount_rate)
        && (0.0..=1.0).contains(&spec.pre_held_t0_inventory_hedge_fraction)
        && (0.001..=0.20).contains(&spec.cb_overnight_gap_volatility)
        && (0.0..=4.0).contains(&spec.risk_aversion_var_z_multiplier)
        && (1.0..=50_000.0).contains(&spec.cb_average_daily_turnover_million_yuan)
        && (0.0..=500.0).contains(&spec.next_day_twap_impact_coeff_bps)
        && (0.0..=100.0).contains(&spec.round_trip_exchange_and_broker_fee_bps)
}

/// Model T+1 liquidation risk after selling pre-held T+0 inventory at the close.
/// The API name retains VWAP terminology; impact uses the specified TWAP proxy.
pub fn evaluate_cb_szse_sse_block_trade_and_overnight_vwap_arb(
    spec: &CbSzseSseBlockTradeAndOvernightVwapArbSpec,
) -> Result<CbSzseSseBlockTradeAndOvernightVwapArbReport, crate::errors::CcbError> {
    if !cb_szse_sse_block_trade_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB SSE/SZSE block trade and overnight VWAP arb input is invalid".into(),
        ));
    }
    let block_par_notional_yuan = 1_000.0 * (spec.block_trade_lots as f64);
    let negotiated_block_execution_price_per_100 =
        spec.closing_continuous_dirty_price_per_100 * (1.0 - spec.negotiated_block_discount_rate);
    let block_transaction_notional_yuan =
        block_par_notional_yuan * (negotiated_block_execution_price_per_100 / 100.0);
    let meets_exchange_minimum_block_size =
        spec.block_trade_lots >= 1_000 || block_transaction_notional_yuan >= 1_000_000.0;
    let is_within_daily_twenty_pct_price_bounds = negotiated_block_execution_price_per_100
        >= 0.80 * spec.previous_close_dirty_price_per_100 - 1e-9
        && negotiated_block_execution_price_per_100
            <= 1.20 * spec.previous_close_dirty_price_per_100 + 1e-9;
    let gross_discount_capture_yuan = block_par_notional_yuan
        * ((spec.closing_continuous_dirty_price_per_100
            - negotiated_block_execution_price_per_100)
            / 100.0);
    let unhedged_fraction = 1.0 - spec.pre_held_t0_inventory_hedge_fraction;
    let unhedged_overnight_gap_risk_charge_yuan = block_transaction_notional_yuan
        * unhedged_fraction
        * spec.risk_aversion_var_z_multiplier
        * spec.cb_overnight_gap_volatility;
    let adv_participation = (block_transaction_notional_yuan / 1_000_000.0)
        / spec.cb_average_daily_turnover_million_yuan;
    let next_day_twap_market_impact_cost_yuan = block_transaction_notional_yuan
        * unhedged_fraction
        * spec.next_day_twap_impact_coeff_bps
        * 1e-4
        * adv_participation.sqrt();
    let total_fee_and_execution_friction_yuan =
        block_transaction_notional_yuan * spec.round_trip_exchange_and_broker_fee_bps * 1e-4
            + next_day_twap_market_impact_cost_yuan;
    let risk_adjusted_net_block_arb_pnl_yuan = gross_discount_capture_yuan
        - unhedged_overnight_gap_risk_charge_yuan
        - total_fee_and_execution_friction_yuan;
    let is_executable_profitable_block_arb = meets_exchange_minimum_block_size
        && is_within_daily_twenty_pct_price_bounds
        && risk_adjusted_net_block_arb_pnl_yuan > 0.0;
    let report = CbSzseSseBlockTradeAndOvernightVwapArbReport {
        block_par_notional_yuan,
        negotiated_block_execution_price_per_100,
        block_transaction_notional_yuan,
        meets_exchange_minimum_block_size,
        is_within_daily_twenty_pct_price_bounds,
        gross_discount_capture_yuan,
        unhedged_overnight_gap_risk_charge_yuan,
        next_day_twap_market_impact_cost_yuan,
        total_fee_and_execution_friction_yuan,
        risk_adjusted_net_block_arb_pnl_yuan,
        is_executable_profitable_block_arb,
    };
    if [
        report.block_par_notional_yuan,
        report.negotiated_block_execution_price_per_100,
        report.block_transaction_notional_yuan,
        report.gross_discount_capture_yuan,
        report.unhedged_overnight_gap_risk_charge_yuan,
        report.next_day_twap_market_impact_cost_yuan,
        report.total_fee_and_execution_friction_yuan,
        report.risk_adjusted_net_block_arb_pnl_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB SSE/SZSE block trade and overnight VWAP arb result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Non-affiliated attendance and a conditional issuer reset-concession scenario.
/// Holding ratios are fractions of total outstanding par, not eligible par.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingVotingGameSpec {
    pub total_outstanding_par_million_yuan: f64,
    pub affiliated_insider_holding_ratio: f64,
    pub institutional_non_affiliated_holding_ratio: f64,
    pub institutional_attendance_rate: f64,
    pub retail_attendance_rate: f64,
    pub institutional_base_affirmative_vote_share: f64,
    pub retail_affirmative_vote_share: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub additional_put_price_per_100: f64,
    pub issuer_sweetener_post_reset_cb_value_per_100: f64,
}

impl CbBondholderMeetingVotingGameSpec {
    /// Bridge `current_cb_dirty_price_per_100` from `CbAnalyticsContext`.
    /// Preserve raw quotes for existing callers; the evaluator enforces their
    /// price domain. All explicit voting-scenario inputs are validated here.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        total_outstanding_par_million_yuan: f64,
        affiliated_insider_holding_ratio: f64,
        institutional_non_affiliated_holding_ratio: f64,
        institutional_attendance_rate: f64,
        retail_attendance_rate: f64,
        institutional_base_affirmative_vote_share: f64,
        retail_affirmative_vote_share: f64,
        additional_put_price_per_100: f64,
        issuer_sweetener_post_reset_cb_value_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            total_outstanding_par_million_yuan,
            affiliated_insider_holding_ratio,
            institutional_non_affiliated_holding_ratio,
            institutional_attendance_rate,
            retail_attendance_rate,
            institutional_base_affirmative_vote_share,
            retail_affirmative_vote_share,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            additional_put_price_per_100,
            issuer_sweetener_post_reset_cb_value_per_100,
        };
        let validation_spec = Self {
            current_cb_dirty_price_per_100: spec.current_cb_dirty_price_per_100.clamp(50.0, 300.0),
            ..spec
        };
        let _ = evaluate_cb_bondholder_meeting_voting_game(&validation_spec)?;
        Ok(spec)
    }
}

/// Eligible par excludes insiders; passage uses only attending eligible par.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingVotingGameReport {
    pub eligible_non_affiliated_par_million_yuan: f64,
    pub attending_institutional_par_million_yuan: f64,
    pub attending_retail_par_million_yuan: f64,
    pub total_attending_voting_par_million_yuan: f64,
    pub institutional_voting_power_share_of_attending: f64,
    pub base_affirmative_vote_share_of_attending: f64,
    pub passes_over_50pct_without_sweetener: bool,
    pub additional_put_spread_over_market_per_100: f64,
    pub sweetener_reset_gain_over_put_per_100: f64,
    pub passes_with_issuer_reset_sweetener: bool,
}

/// Apply a strict attending-par majority and an all-institutional sweetener pivot.
/// This scenario does not determine legal quorum, put entitlement, or reset approval.
pub fn evaluate_cb_bondholder_meeting_voting_game(
    spec: &CbBondholderMeetingVotingGameSpec,
) -> Result<CbBondholderMeetingVotingGameReport, crate::errors::CcbError> {
    let valid = [
        spec.total_outstanding_par_million_yuan,
        spec.affiliated_insider_holding_ratio,
        spec.institutional_non_affiliated_holding_ratio,
        spec.institutional_attendance_rate,
        spec.retail_attendance_rate,
        spec.institutional_base_affirmative_vote_share,
        spec.retail_affirmative_vote_share,
        spec.current_cb_dirty_price_per_100,
        spec.additional_put_price_per_100,
        spec.issuer_sweetener_post_reset_cb_value_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (10.0..=50_000.0).contains(&spec.total_outstanding_par_million_yuan)
        && (0.0..=0.80).contains(&spec.affiliated_insider_holding_ratio)
        && (0.05..=0.90).contains(&spec.institutional_non_affiliated_holding_ratio)
        && spec.affiliated_insider_holding_ratio + spec.institutional_non_affiliated_holding_ratio
            <= 0.99
        && (0.10..=1.0).contains(&spec.institutional_attendance_rate)
        && (0.0..=0.80).contains(&spec.retail_attendance_rate)
        && (0.0..=1.0).contains(&spec.institutional_base_affirmative_vote_share)
        && (0.0..=1.0).contains(&spec.retail_affirmative_vote_share)
        && (50.0..=300.0).contains(&spec.current_cb_dirty_price_per_100)
        && (98.0..=110.0).contains(&spec.additional_put_price_per_100)
        && (70.0..=300.0).contains(&spec.issuer_sweetener_post_reset_cb_value_per_100);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb bondholder meeting voting game spec".to_string(),
        ));
    }

    let retail_non_affiliated_holding_ratio = 1.0
        - spec.affiliated_insider_holding_ratio
        - spec.institutional_non_affiliated_holding_ratio;
    let eligible_non_affiliated_par_million_yuan =
        spec.total_outstanding_par_million_yuan * (1.0 - spec.affiliated_insider_holding_ratio);
    let attending_institutional_par_million_yuan = spec.total_outstanding_par_million_yuan
        * spec.institutional_non_affiliated_holding_ratio
        * spec.institutional_attendance_rate;
    let attending_retail_par_million_yuan = spec.total_outstanding_par_million_yuan
        * retail_non_affiliated_holding_ratio
        * spec.retail_attendance_rate;
    let total_attending_voting_par_million_yuan =
        attending_institutional_par_million_yuan + attending_retail_par_million_yuan;
    let institutional_voting_power_share_of_attending =
        attending_institutional_par_million_yuan / total_attending_voting_par_million_yuan;
    let affirmative_par_base = attending_institutional_par_million_yuan
        * spec.institutional_base_affirmative_vote_share
        + attending_retail_par_million_yuan * spec.retail_affirmative_vote_share;
    let base_affirmative_vote_share_of_attending =
        affirmative_par_base / total_attending_voting_par_million_yuan;
    let passes_over_50pct_without_sweetener = base_affirmative_vote_share_of_attending > 0.50;
    let additional_put_spread_over_market_per_100 =
        (spec.additional_put_price_per_100 - spec.current_cb_dirty_price_per_100).max(0.0);
    let sweetener_reset_gain_over_put_per_100 = spec.issuer_sweetener_post_reset_cb_value_per_100
        - spec
            .additional_put_price_per_100
            .max(spec.current_cb_dirty_price_per_100);
    let passes_with_issuer_reset_sweetener = passes_over_50pct_without_sweetener
        || (sweetener_reset_gain_over_put_per_100 > 0.0
            && (institutional_voting_power_share_of_attending
                + (1.0 - institutional_voting_power_share_of_attending)
                    * spec.retail_affirmative_vote_share)
                > 0.50);
    if [
        eligible_non_affiliated_par_million_yuan,
        attending_institutional_par_million_yuan,
        attending_retail_par_million_yuan,
        total_attending_voting_par_million_yuan,
        institutional_voting_power_share_of_attending,
        base_affirmative_vote_share_of_attending,
        additional_put_spread_over_market_per_100,
        sweetener_reset_gain_over_put_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb bondholder meeting voting game spec".to_string(),
        ));
    }
    Ok(CbBondholderMeetingVotingGameReport {
        eligible_non_affiliated_par_million_yuan,
        attending_institutional_par_million_yuan,
        attending_retail_par_million_yuan,
        total_attending_voting_par_million_yuan,
        institutional_voting_power_share_of_attending,
        base_affirmative_vote_share_of_attending,
        passes_over_50pct_without_sweetener,
        additional_put_spread_over_market_per_100,
        sweetener_reset_gain_over_put_per_100,
        passes_with_issuer_reset_sweetener,
    })
}

/// Conditional physical-borrow versus synthetic-option-short cost assumptions.
/// No borrow availability, option eligibility, or legal exemption is inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRefinancingSecLendingAndSyntheticShortSpec {
    pub hedge_notional_million_yuan: f64,
    pub holding_horizon_trading_days: usize,
    pub csf_wholesale_lending_rate_annual: f64,
    pub broker_retail_lending_spread_annual: f64,
    pub uptick_short_execution_drag_bps: f64,
    pub expected_gross_gamma_scalping_yield_annual: f64,
    pub t_plus_one_hedge_efficiency_haircut_ratio: f64,
    pub synthetic_option_combo_implied_borrow_rate_annual: f64,
    pub option_combo_roll_and_bid_ask_cost_annual: f64,
}

impl CbRefinancingSecLendingAndSyntheticShortSpec {
    /// Bridge the existing principal/dirty-price notional proxy and validate the
    /// supplied borrow scenario. This does not establish borrow availability.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        holding_horizon_trading_days: usize,
        csf_wholesale_lending_rate_annual: f64,
        broker_retail_lending_spread_annual: f64,
        uptick_short_execution_drag_bps: f64,
        expected_gross_gamma_scalping_yield_annual: f64,
        t_plus_one_hedge_efficiency_haircut_ratio: f64,
        synthetic_option_combo_implied_borrow_rate_annual: f64,
        option_combo_roll_and_bid_ask_cost_annual: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            hedge_notional_million_yuan: (ctx.contract.state.outstanding_principal
                * (bridge.effective_dirty_price_per_100 / 100.0))
                .clamp(1.0, 10_000.0),
            holding_horizon_trading_days,
            csf_wholesale_lending_rate_annual,
            broker_retail_lending_spread_annual,
            uptick_short_execution_drag_bps,
            expected_gross_gamma_scalping_yield_annual,
            t_plus_one_hedge_efficiency_haircut_ratio,
            synthetic_option_combo_implied_borrow_rate_annual,
            option_combo_roll_and_bid_ask_cost_annual,
        };
        let _ = evaluate_cb_refinancing_sec_lending_and_synthetic_short(&spec)?;
        Ok(spec)
    }
}

/// Annualized costs and horizon PnL under the supplied gamma-efficiency assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRefinancingSecLendingAndSyntheticShortReport {
    pub holding_horizon_years: f64,
    pub all_in_physical_sec_lending_rate_annual: f64,
    pub physical_sec_lending_total_cost_million_yuan: f64,
    pub all_in_synthetic_option_short_rate_annual: f64,
    pub synthetic_option_short_total_cost_million_yuan: f64,
    pub effective_post_t1_gamma_yield_annual: f64,
    pub net_arbitrage_pnl_with_physical_short_million_yuan: f64,
    pub net_arbitrage_pnl_with_synthetic_short_million_yuan: f64,
    pub recommends_synthetic_option_short_substitution: bool,
}

/// Compare a one-off uptick drag plus physical carry with an unhaircut synthetic
/// gamma leg on a 242-trading-day year. The recommendation is strictly relative PnL.
pub fn evaluate_cb_refinancing_sec_lending_and_synthetic_short(
    spec: &CbRefinancingSecLendingAndSyntheticShortSpec,
) -> Result<CbRefinancingSecLendingAndSyntheticShortReport, crate::errors::CcbError> {
    let valid = [
        spec.hedge_notional_million_yuan,
        spec.csf_wholesale_lending_rate_annual,
        spec.broker_retail_lending_spread_annual,
        spec.uptick_short_execution_drag_bps,
        spec.expected_gross_gamma_scalping_yield_annual,
        spec.t_plus_one_hedge_efficiency_haircut_ratio,
        spec.synthetic_option_combo_implied_borrow_rate_annual,
        spec.option_combo_roll_and_bid_ask_cost_annual,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=10_000.0).contains(&spec.hedge_notional_million_yuan)
        && (1..=242).contains(&spec.holding_horizon_trading_days)
        && (0.005..=0.25).contains(&spec.csf_wholesale_lending_rate_annual)
        && (0.0..=0.15).contains(&spec.broker_retail_lending_spread_annual)
        && (0.0..=200.0).contains(&spec.uptick_short_execution_drag_bps)
        && (0.0..=0.60).contains(&spec.expected_gross_gamma_scalping_yield_annual)
        && (0.0..=0.80).contains(&spec.t_plus_one_hedge_efficiency_haircut_ratio)
        && (0.0..=0.35).contains(&spec.synthetic_option_combo_implied_borrow_rate_annual)
        && (0.0..=0.15).contains(&spec.option_combo_roll_and_bid_ask_cost_annual);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb refinancing sec lending and synthetic short spec".to_string(),
        ));
    }

    let holding_horizon_years = spec.holding_horizon_trading_days as f64 / 242.0;
    let annualized_uptick_drag =
        (spec.uptick_short_execution_drag_bps / 10_000.0) / holding_horizon_years;
    let all_in_physical_sec_lending_rate_annual = spec.csf_wholesale_lending_rate_annual
        + spec.broker_retail_lending_spread_annual
        + annualized_uptick_drag;
    let physical_sec_lending_total_cost_million_yuan = spec.hedge_notional_million_yuan
        * all_in_physical_sec_lending_rate_annual
        * holding_horizon_years;
    let all_in_synthetic_option_short_rate_annual = spec
        .synthetic_option_combo_implied_borrow_rate_annual
        + spec.option_combo_roll_and_bid_ask_cost_annual;
    let synthetic_option_short_total_cost_million_yuan = spec.hedge_notional_million_yuan
        * all_in_synthetic_option_short_rate_annual
        * holding_horizon_years;
    let effective_post_t1_gamma_yield_annual = spec.expected_gross_gamma_scalping_yield_annual
        * (1.0 - spec.t_plus_one_hedge_efficiency_haircut_ratio);
    let gross_gamma_pnl_physical = spec.hedge_notional_million_yuan
        * effective_post_t1_gamma_yield_annual
        * holding_horizon_years;
    let gross_gamma_pnl_synthetic = spec.hedge_notional_million_yuan
        * spec.expected_gross_gamma_scalping_yield_annual
        * holding_horizon_years;
    let net_arbitrage_pnl_with_physical_short_million_yuan =
        gross_gamma_pnl_physical - physical_sec_lending_total_cost_million_yuan;
    let net_arbitrage_pnl_with_synthetic_short_million_yuan =
        gross_gamma_pnl_synthetic - synthetic_option_short_total_cost_million_yuan;
    let recommends_synthetic_option_short_substitution =
        net_arbitrage_pnl_with_synthetic_short_million_yuan
            > net_arbitrage_pnl_with_physical_short_million_yuan;
    if [
        holding_horizon_years,
        all_in_physical_sec_lending_rate_annual,
        physical_sec_lending_total_cost_million_yuan,
        all_in_synthetic_option_short_rate_annual,
        synthetic_option_short_total_cost_million_yuan,
        effective_post_t1_gamma_yield_annual,
        net_arbitrage_pnl_with_physical_short_million_yuan,
        net_arbitrage_pnl_with_synthetic_short_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb refinancing sec lending and synthetic short spec".to_string(),
        ));
    }
    Ok(CbRefinancingSecLendingAndSyntheticShortReport {
        holding_horizon_years,
        all_in_physical_sec_lending_rate_annual,
        physical_sec_lending_total_cost_million_yuan,
        all_in_synthetic_option_short_rate_annual,
        synthetic_option_short_total_cost_million_yuan,
        effective_post_t1_gamma_yield_annual,
        net_arbitrage_pnl_with_physical_short_million_yuan,
        net_arbitrage_pnl_with_synthetic_short_million_yuan,
        recommends_synthetic_option_short_substitution,
    })
}

/// Supplied fundamental/sentiment shocks and session-cap scenarios. The caps are
/// not a venue-rule lookup, and the sentiment fraction is not an estimated forecast.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEveningAnnouncementHeadlineSentimentShockSpec {
    pub pre_announcement_close_dirty_price_per_100: f64,
    pub fundamental_clause_repricing_return: f64,
    pub overnight_retail_sentiment_impulse_return: f64,
    pub opening_call_auction_return_cap: f64,
    pub daily_price_limit_return_cap: f64,
    pub intraday_sentiment_mean_reversion_fraction: f64,
    pub auction_order_imbalance_to_depth_ratio: f64,
    pub execution_slippage_per_imbalance_unit_bps: f64,
    pub round_trip_t0_commission_and_spread_bps: f64,
}

impl CbEveningAnnouncementHeadlineSentimentShockSpec {
    /// Use the effective dirty quote as the pre-announcement close. Shocks,
    /// session caps, and execution assumptions are not inferred from contract terms.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        fundamental_clause_repricing_return: f64,
        overnight_retail_sentiment_impulse_return: f64,
        opening_call_auction_return_cap: f64,
        daily_price_limit_return_cap: f64,
        intraday_sentiment_mean_reversion_fraction: f64,
        auction_order_imbalance_to_depth_ratio: f64,
        execution_slippage_per_imbalance_unit_bps: f64,
        round_trip_t0_commission_and_spread_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            pre_announcement_close_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            fundamental_clause_repricing_return,
            overnight_retail_sentiment_impulse_return,
            opening_call_auction_return_cap,
            daily_price_limit_return_cap,
            intraday_sentiment_mean_reversion_fraction,
            auction_order_imbalance_to_depth_ratio,
            execution_slippage_per_imbalance_unit_bps,
            round_trip_t0_commission_and_spread_bps,
        };
        evaluate_cb_evening_announcement_headline_sentiment_shock(&candidate)?;
        Ok(candidate)
    }
}

/// Opening truncation and conditional intraday drift, with direction +1 for a
/// positive return, -1 for a negative return, and zero when costs exhaust the edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEveningAnnouncementHeadlineSentimentShockReport {
    pub unconstrained_desired_open_return: f64,
    pub realized_call_auction_open_return: f64,
    pub realized_call_auction_open_price_per_100: f64,
    pub is_call_auction_capped_by_exchange_cage: bool,
    pub unexecuted_auction_truncation_backlog_return: f64,
    pub expected_intraday_sentiment_fade_return: f64,
    pub expected_open_to_close_intraday_return: f64,
    pub expected_closing_dirty_price_per_100: f64,
    pub total_execution_and_imbalance_slippage_bps: f64,
    pub net_intraday_t0_post_open_strategy_edge_bps: f64,
    pub recommended_post_open_t0_direction: i8,
}

/// Clear a bounded opening shock, then release daily-bounded backlog and fade
/// retail sentiment. Intraday return is rebased to the open, not the prior close;
/// a negative direction presumes a feasible sale or short and does not provide one.
pub fn evaluate_cb_evening_announcement_headline_sentiment_shock(
    spec: &CbEveningAnnouncementHeadlineSentimentShockSpec,
) -> Result<CbEveningAnnouncementHeadlineSentimentShockReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.pre_announcement_close_dirty_price_per_100,
        spec.fundamental_clause_repricing_return,
        spec.overnight_retail_sentiment_impulse_return,
        spec.opening_call_auction_return_cap,
        spec.daily_price_limit_return_cap,
        spec.intraday_sentiment_mean_reversion_fraction,
        spec.auction_order_imbalance_to_depth_ratio,
        spec.execution_slippage_per_imbalance_unit_bps,
        spec.round_trip_t0_commission_and_spread_bps,
    ];
    if !all_finite(&finite_fields)
        || !(spec.pre_announcement_close_dirty_price_per_100 > 40.0
            && spec.pre_announcement_close_dirty_price_per_100 <= 500.0
            && (-0.35..=0.35).contains(&spec.fundamental_clause_repricing_return)
            && (-0.25..=0.25).contains(&spec.overnight_retail_sentiment_impulse_return)
            && spec.opening_call_auction_return_cap > 0.01
            && spec.opening_call_auction_return_cap <= 0.30
            && (0.10..=0.30).contains(&spec.daily_price_limit_return_cap)
            && spec.opening_call_auction_return_cap <= spec.daily_price_limit_return_cap
            && (0.0..=1.0).contains(&spec.intraday_sentiment_mean_reversion_fraction)
            && (0.0..=10.0).contains(&spec.auction_order_imbalance_to_depth_ratio)
            && (0.0..=50.0).contains(&spec.execution_slippage_per_imbalance_unit_bps)
            && (0.0..=150.0).contains(&spec.round_trip_t0_commission_and_spread_bps))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB evening announcement headline sentiment shock input is invalid".into(),
        ));
    }
    let unconstrained_desired_open_return =
        spec.fundamental_clause_repricing_return + spec.overnight_retail_sentiment_impulse_return;
    let realized_call_auction_open_return = unconstrained_desired_open_return.clamp(
        -spec.opening_call_auction_return_cap,
        spec.opening_call_auction_return_cap,
    );
    let realized_call_auction_open_price_per_100 =
        spec.pre_announcement_close_dirty_price_per_100 * (1.0 + realized_call_auction_open_return);
    let is_call_auction_capped_by_exchange_cage =
        unconstrained_desired_open_return.abs() > spec.opening_call_auction_return_cap;
    let daily_bounded_return = unconstrained_desired_open_return.clamp(
        -spec.daily_price_limit_return_cap,
        spec.daily_price_limit_return_cap,
    );
    let unexecuted_auction_truncation_backlog_return =
        daily_bounded_return - realized_call_auction_open_return;
    let expected_intraday_sentiment_fade_return = -spec.intraday_sentiment_mean_reversion_fraction
        * spec.overnight_retail_sentiment_impulse_return;
    let close_return_from_prev = (realized_call_auction_open_return
        + unexecuted_auction_truncation_backlog_return
        + expected_intraday_sentiment_fade_return)
        .clamp(
            -spec.daily_price_limit_return_cap,
            spec.daily_price_limit_return_cap,
        );
    let expected_closing_dirty_price_per_100 =
        spec.pre_announcement_close_dirty_price_per_100 * (1.0 + close_return_from_prev);
    let expected_open_to_close_intraday_return =
        expected_closing_dirty_price_per_100 / realized_call_auction_open_price_per_100 - 1.0;
    let total_execution_and_imbalance_slippage_bps = spec.round_trip_t0_commission_and_spread_bps
        + spec.auction_order_imbalance_to_depth_ratio
            * spec.execution_slippage_per_imbalance_unit_bps;
    let net_intraday_t0_post_open_strategy_edge_bps = 10_000.0
        * expected_open_to_close_intraday_return.abs()
        - total_execution_and_imbalance_slippage_bps;
    let recommended_post_open_t0_direction = if net_intraday_t0_post_open_strategy_edge_bps > 0.0 {
        if expected_open_to_close_intraday_return > 0.0 {
            1
        } else if expected_open_to_close_intraday_return < 0.0 {
            -1
        } else {
            0
        }
    } else {
        0
    };
    let report = CbEveningAnnouncementHeadlineSentimentShockReport {
        unconstrained_desired_open_return,
        realized_call_auction_open_return,
        realized_call_auction_open_price_per_100,
        is_call_auction_capped_by_exchange_cage,
        unexecuted_auction_truncation_backlog_return,
        expected_intraday_sentiment_fade_return,
        expected_open_to_close_intraday_return,
        expected_closing_dirty_price_per_100,
        total_execution_and_imbalance_slippage_bps,
        net_intraday_t0_post_open_strategy_edge_bps,
        recommended_post_open_t0_direction,
    };
    if [
        report.unconstrained_desired_open_return,
        report.realized_call_auction_open_return,
        report.realized_call_auction_open_price_per_100,
        report.unexecuted_auction_truncation_backlog_return,
        report.expected_intraday_sentiment_fade_return,
        report.expected_open_to_close_intraday_return,
        report.expected_closing_dirty_price_per_100,
        report.total_execution_and_imbalance_slippage_bps,
        report.net_intraday_t0_post_open_strategy_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB evening announcement headline sentiment shock result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Small-float speculative turnover and coordinated-exit stress assumptions.
/// Annual volatility is validated context, not an input to the supplied hazard.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec {
    pub total_outstanding_par_million_yuan: f64,
    pub locked_insider_and_pledged_par_fraction: f64,
    pub current_speculative_cb_price_per_100: f64,
    pub fundamental_fair_cb_value_per_100: f64,
    pub top5_dragon_tiger_seat_net_buy_share_of_float: f64,
    pub daily_t0_turnover_multiple_of_free_float: f64,
    pub intraday_round_trip_volatility_annual: f64,
    pub is_placed_on_exchange_key_monitoring_list: bool,
    pub seat_coordinated_exit_dump_fraction: f64,
    pub retail_bid_depth_absorption_fraction_of_float: f64,
}

impl CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec {
    /// Bridge the dirty quote and surface volatility (30% when absent), without
    /// clamping. Fair value and trading assumptions remain caller supplied.
    /// Resolved per-unit principal is the existing million-yuan float proxy;
    /// replace it with observed issue-level par when available.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        locked_insider_and_pledged_par_fraction: f64,
        fundamental_fair_cb_value_per_100: f64,
        top5_dragon_tiger_seat_net_buy_share_of_float: f64,
        daily_t0_turnover_multiple_of_free_float: f64,
        is_placed_on_exchange_key_monitoring_list: bool,
        seat_coordinated_exit_dump_fraction: f64,
        retail_bid_depth_absorption_fraction_of_float: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            total_outstanding_par_million_yuan: ctx.contract.state.outstanding_principal,
            locked_insider_and_pledged_par_fraction,
            current_speculative_cb_price_per_100: bridge.effective_dirty_price_per_100,
            fundamental_fair_cb_value_per_100,
            top5_dragon_tiger_seat_net_buy_share_of_float,
            daily_t0_turnover_multiple_of_free_float,
            intraday_round_trip_volatility_annual: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
            is_placed_on_exchange_key_monitoring_list,
            seat_coordinated_exit_dump_fraction,
            retail_bid_depth_absorption_fraction_of_float,
        };
        evaluate_cb_high_price_speculative_float_control_and_turnaround_velocity(&candidate)?;
        Ok(candidate)
    }
}

/// Model cornering, intervention, and bubble-collapse diagnostics.
/// Premium and drawdown fields are fractions; notionals are in million yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHighPriceSpeculativeFloatControlAndTurnaroundVelocityReport {
    pub effective_free_float_par_million_yuan: f64,
    pub effective_free_float_market_value_million_yuan: f64,
    pub speculative_bubble_overvaluation_per_100: f64,
    pub speculative_bubble_premium_over_fair_pct: f64,
    pub daily_turnover_notional_million_yuan: f64,
    pub hot_money_float_cornering_index: f64,
    pub exchange_regulatory_intervention_hazard_prob: f64,
    pub seat_dump_to_bid_depth_imbalance_multiple: f64,
    pub post_monitoring_crash_price_per_100: f64,
    pub expected_speculative_bubble_drawdown_pct: f64,
    pub is_extreme_speculative_monster_cb_regime: bool,
}

fn cb_high_price_speculative_float_control_inputs_valid(
    spec: &CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec,
) -> bool {
    [
        spec.total_outstanding_par_million_yuan,
        spec.locked_insider_and_pledged_par_fraction,
        spec.current_speculative_cb_price_per_100,
        spec.fundamental_fair_cb_value_per_100,
        spec.top5_dragon_tiger_seat_net_buy_share_of_float,
        spec.daily_t0_turnover_multiple_of_free_float,
        spec.intraday_round_trip_volatility_annual,
        spec.seat_coordinated_exit_dump_fraction,
        spec.retail_bid_depth_absorption_fraction_of_float,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (10.0..=5_000.0).contains(&spec.total_outstanding_par_million_yuan)
        && (0.0..=0.90).contains(&spec.locked_insider_and_pledged_par_fraction)
        && (100.0..=600.0).contains(&spec.current_speculative_cb_price_per_100)
        && (70.0..=400.0).contains(&spec.fundamental_fair_cb_value_per_100)
        && spec.fundamental_fair_cb_value_per_100 <= spec.current_speculative_cb_price_per_100
        && (0.01..=0.85).contains(&spec.top5_dragon_tiger_seat_net_buy_share_of_float)
        && (0.1..=35.0).contains(&spec.daily_t0_turnover_multiple_of_free_float)
        && (0.10..=3.00).contains(&spec.intraday_round_trip_volatility_annual)
        && (0.05..=1.00).contains(&spec.seat_coordinated_exit_dump_fraction)
        && (0.01..=0.50).contains(&spec.retail_bid_depth_absorption_fraction_of_float)
}

/// Stress the bubble above fair value with seat-dump/bid-depth imbalance.
/// Key monitoring forces the scenario hazard to one, not a measured crash
/// probability; this function neither identifies seats nor predicts enforcement.
pub fn evaluate_cb_high_price_speculative_float_control_and_turnaround_velocity(
    spec: &CbHighPriceSpeculativeFloatControlAndTurnaroundVelocitySpec,
) -> Result<CbHighPriceSpeculativeFloatControlAndTurnaroundVelocityReport, crate::errors::CcbError>
{
    if !cb_high_price_speculative_float_control_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB high-price speculative float control input is invalid".into(),
        ));
    }
    let effective_free_float_par_million_yuan = spec.total_outstanding_par_million_yuan
        * (1.0 - spec.locked_insider_and_pledged_par_fraction);
    let effective_free_float_market_value_million_yuan =
        effective_free_float_par_million_yuan * (spec.current_speculative_cb_price_per_100 / 100.0);
    let speculative_bubble_overvaluation_per_100 = (spec.current_speculative_cb_price_per_100
        - spec.fundamental_fair_cb_value_per_100)
        .max(0.0);
    let speculative_bubble_premium_over_fair_pct =
        speculative_bubble_overvaluation_per_100 / spec.fundamental_fair_cb_value_per_100;
    let daily_turnover_notional_million_yuan = effective_free_float_market_value_million_yuan
        * spec.daily_t0_turnover_multiple_of_free_float;
    let float_scarcity_multiplier = (200.0 / effective_free_float_par_million_yuan.max(20.0))
        .sqrt()
        .clamp(0.5, 3.0);
    let hot_money_float_cornering_index = (spec.top5_dragon_tiger_seat_net_buy_share_of_float
        * float_scarcity_multiplier
        * (1.0 + 0.05 * spec.daily_t0_turnover_multiple_of_free_float))
        .clamp(0.0, 5.0);
    let base_hazard = 0.25 * (speculative_bubble_premium_over_fair_pct / 0.50).min(1.5)
        + 0.25 * (spec.daily_t0_turnover_multiple_of_free_float / 10.0).min(1.5)
        + 0.20 * (hot_money_float_cornering_index / 1.5).min(1.5);
    let exchange_regulatory_intervention_hazard_prob =
        if spec.is_placed_on_exchange_key_monitoring_list {
            1.0
        } else {
            base_hazard.clamp(0.02, 0.95)
        };
    let seat_dump_par_fraction_of_float = spec.top5_dragon_tiger_seat_net_buy_share_of_float
        * spec.seat_coordinated_exit_dump_fraction;
    let seat_dump_to_bid_depth_imbalance_multiple =
        seat_dump_par_fraction_of_float / spec.retail_bid_depth_absorption_fraction_of_float;
    let bubble_collapse_fraction = (exchange_regulatory_intervention_hazard_prob
        * (1.0 - (-0.65 * seat_dump_to_bid_depth_imbalance_multiple).exp()))
    .clamp(0.0, 0.98);
    let post_monitoring_crash_price_per_100 = (spec.current_speculative_cb_price_per_100
        - bubble_collapse_fraction * speculative_bubble_overvaluation_per_100)
        .max(spec.fundamental_fair_cb_value_per_100);
    let expected_speculative_bubble_drawdown_pct = (spec.current_speculative_cb_price_per_100
        - post_monitoring_crash_price_per_100)
        / spec.current_speculative_cb_price_per_100;
    let is_extreme_speculative_monster_cb_regime = effective_free_float_par_million_yuan <= 250.0
        && speculative_bubble_premium_over_fair_pct >= 0.35
        && spec.daily_t0_turnover_multiple_of_free_float >= 5.0;
    let report = CbHighPriceSpeculativeFloatControlAndTurnaroundVelocityReport {
        effective_free_float_par_million_yuan,
        effective_free_float_market_value_million_yuan,
        speculative_bubble_overvaluation_per_100,
        speculative_bubble_premium_over_fair_pct,
        daily_turnover_notional_million_yuan,
        hot_money_float_cornering_index,
        exchange_regulatory_intervention_hazard_prob,
        seat_dump_to_bid_depth_imbalance_multiple,
        post_monitoring_crash_price_per_100,
        expected_speculative_bubble_drawdown_pct,
        is_extreme_speculative_monster_cb_regime,
    };
    if [
        report.effective_free_float_par_million_yuan,
        report.effective_free_float_market_value_million_yuan,
        report.speculative_bubble_overvaluation_per_100,
        report.speculative_bubble_premium_over_fair_pct,
        report.daily_turnover_notional_million_yuan,
        report.hot_money_float_cornering_index,
        report.exchange_regulatory_intervention_hazard_prob,
        report.seat_dump_to_bid_depth_imbalance_multiple,
        report.post_monitoring_crash_price_per_100,
        report.expected_speculative_bubble_drawdown_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB high-price speculative float control result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Intraday interruption scenario in trading minutes from the open. The
/// supplied stock move and order cancellations are not a live order-book model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayVolatilityInterruptionAndOrderBookRefillSpec {
    pub previous_close_dirty_price_per_100: f64,
    pub minutes_from_open_at_first_halt: usize,
    pub initial_halt_sealed_buy_par_million_yuan: f64,
    pub halt_window_buy_order_cancellation_rate: f64,
    pub queued_resumption_sell_par_million_yuan: f64,
    pub stock_return_during_30min_halt: f64,
    pub cb_to_stock_halt_pass_through_beta: f64,
    pub resumption_imbalance_price_impact_slope: f64,
    pub round_trip_t0_friction_bps: f64,
}

impl CbIntradayVolatilityInterruptionAndOrderBookRefillSpec {
    /// Use the bridge dirty quote as a previous-close scenario proxy, not an
    /// observed historical close. Halt timing and order-book inputs are explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        minutes_from_open_at_first_halt: usize,
        initial_halt_sealed_buy_par_million_yuan: f64,
        halt_window_buy_order_cancellation_rate: f64,
        queued_resumption_sell_par_million_yuan: f64,
        stock_return_during_30min_halt: f64,
        cb_to_stock_halt_pass_through_beta: f64,
        resumption_imbalance_price_impact_slope: f64,
        round_trip_t0_friction_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            previous_close_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            minutes_from_open_at_first_halt,
            initial_halt_sealed_buy_par_million_yuan,
            halt_window_buy_order_cancellation_rate,
            queued_resumption_sell_par_million_yuan,
            stock_return_during_30min_halt,
            cb_to_stock_halt_pass_through_beta,
            resumption_imbalance_price_impact_slope,
            round_trip_t0_friction_bps,
        };
        let _ = evaluate_cb_intraday_volatility_interruption_and_order_book_refill(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayVolatilityInterruptionAndOrderBookRefillReport {
    pub first_halt_20pct_price_per_100: f64,
    pub second_halt_30pct_price_per_100: f64,
    pub first_halt_lost_trading_minutes: usize,
    pub post_resumption_continuous_minutes_before_1457: usize,
    pub surviving_resumption_buy_par_million_yuan: f64,
    pub resumption_net_order_imbalance_ratio: f64,
    pub expected_resumption_auction_price_per_100: f64,
    pub resumption_return_from_first_halt: f64,
    pub triggers_immediate_30pct_second_halt_to_1457: bool,
    pub suffers_resumption_order_vacuum_gap_down: bool,
    pub net_post_halt_t0_continuation_edge_bps: f64,
}

/// Truncate the first halt at minute 237 and bound the resumption auction
/// between 80% and 130% of the previous close, before deducting T+0 friction.
pub fn evaluate_cb_intraday_volatility_interruption_and_order_book_refill(
    spec: &CbIntradayVolatilityInterruptionAndOrderBookRefillSpec,
) -> Result<CbIntradayVolatilityInterruptionAndOrderBookRefillReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB intraday volatility interruption and order book refill input is invalid".into(),
        )
    };
    let valid = [
        spec.previous_close_dirty_price_per_100,
        spec.initial_halt_sealed_buy_par_million_yuan,
        spec.halt_window_buy_order_cancellation_rate,
        spec.queued_resumption_sell_par_million_yuan,
        spec.stock_return_during_30min_halt,
        spec.cb_to_stock_halt_pass_through_beta,
        spec.resumption_imbalance_price_impact_slope,
        spec.round_trip_t0_friction_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=400.0).contains(&spec.previous_close_dirty_price_per_100)
        && (1..=230).contains(&spec.minutes_from_open_at_first_halt)
        && (1.0..=5_000.0).contains(&spec.initial_halt_sealed_buy_par_million_yuan)
        && (0.0..=0.99).contains(&spec.halt_window_buy_order_cancellation_rate)
        && (0.5..=5_000.0).contains(&spec.queued_resumption_sell_par_million_yuan)
        && (-0.20..=0.20).contains(&spec.stock_return_during_30min_halt)
        && (0.0..=2.0).contains(&spec.cb_to_stock_halt_pass_through_beta)
        && (0.01..=0.25).contains(&spec.resumption_imbalance_price_impact_slope)
        && (1.0..=200.0).contains(&spec.round_trip_t0_friction_bps);
    if !valid {
        return Err(invalid());
    }
    let first_halt_20pct_price_per_100 = 1.20 * spec.previous_close_dirty_price_per_100;
    let second_halt_30pct_price_per_100 = 1.30 * spec.previous_close_dirty_price_per_100;
    let resume_min = (spec.minutes_from_open_at_first_halt + 30).min(237);
    let first_halt_lost_trading_minutes = resume_min - spec.minutes_from_open_at_first_halt;
    let post_resumption_continuous_minutes_before_1457 = 237usize.saturating_sub(resume_min);
    let surviving_resumption_buy_par_million_yuan = spec.initial_halt_sealed_buy_par_million_yuan
        * (1.0 - spec.halt_window_buy_order_cancellation_rate);
    let resumption_net_order_imbalance_ratio = (surviving_resumption_buy_par_million_yuan
        - spec.queued_resumption_sell_par_million_yuan)
        / (surviving_resumption_buy_par_million_yuan
            + spec.queued_resumption_sell_par_million_yuan);
    let jump_return = spec.cb_to_stock_halt_pass_through_beta * spec.stock_return_during_30min_halt
        + spec.resumption_imbalance_price_impact_slope * resumption_net_order_imbalance_ratio;
    let expected_resumption_auction_price_per_100 =
        (first_halt_20pct_price_per_100 * (1.0 + jump_return)).clamp(
            0.80 * spec.previous_close_dirty_price_per_100,
            second_halt_30pct_price_per_100,
        );
    let resumption_return_from_first_halt =
        expected_resumption_auction_price_per_100 / first_halt_20pct_price_per_100 - 1.0;
    let triggers_immediate_30pct_second_halt_to_1457 =
        expected_resumption_auction_price_per_100 >= second_halt_30pct_price_per_100 - 1e-9;
    let suffers_resumption_order_vacuum_gap_down = resumption_return_from_first_halt <= -0.03;
    let net_post_halt_t0_continuation_edge_bps =
        10_000.0 * resumption_return_from_first_halt - spec.round_trip_t0_friction_bps;
    let report = CbIntradayVolatilityInterruptionAndOrderBookRefillReport {
        first_halt_20pct_price_per_100,
        second_halt_30pct_price_per_100,
        first_halt_lost_trading_minutes,
        post_resumption_continuous_minutes_before_1457,
        surviving_resumption_buy_par_million_yuan,
        resumption_net_order_imbalance_ratio,
        expected_resumption_auction_price_per_100,
        resumption_return_from_first_halt,
        triggers_immediate_30pct_second_halt_to_1457,
        suffers_resumption_order_vacuum_gap_down,
        net_post_halt_t0_continuation_edge_bps,
    };
    if [
        report.first_halt_20pct_price_per_100,
        report.second_halt_30pct_price_per_100,
        report.surviving_resumption_buy_par_million_yuan,
        report.resumption_net_order_imbalance_ratio,
        report.expected_resumption_auction_price_per_100,
        report.resumption_return_from_first_halt,
        report.net_post_halt_t0_continuation_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Controller exit scenario with ten-percent disclosure steps and two trading
/// days of freeze per step. Tax rates and equity-sale eligibility are inputs,
/// not determinations of regulatory or tax treatment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderSwingTradeTaxAndLockupCostSpec {
    pub total_issue_par_million_yuan: f64,
    pub controller_subscribed_share_of_issue: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub planned_daily_auction_sell_par_million_yuan: f64,
    pub step_announcement_and_freeze_price_decay_rate: f64,
    pub cb_block_trade_exit_discount_rate: f64,
    pub cb_transfer_gain_effective_tax_rate: f64,
    pub controller_subscription_funding_rate_annual: f64,
    pub is_equity_reduction_blocked_by_2024_csrc_rules: bool,
}

impl CbControllingShareholderSwingTradeTaxAndLockupCostSpec {
    /// Clamp resolved million-yuan principal and bridge dirty price/parity to
    /// the scenario domain, then validate all caller-supplied assumptions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        controller_subscribed_share_of_issue: f64,
        planned_daily_auction_sell_par_million_yuan: f64,
        step_announcement_and_freeze_price_decay_rate: f64,
        cb_block_trade_exit_discount_rate: f64,
        cb_transfer_gain_effective_tax_rate: f64,
        controller_subscription_funding_rate_annual: f64,
        is_equity_reduction_blocked_by_2024_csrc_rules: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            total_issue_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(50.0, 50_000.0),
            controller_subscribed_share_of_issue,
            current_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(100.0, 350.0),
            current_conversion_parity_per_100: bridge.parity_per_100.clamp(50.0, 350.0),
            planned_daily_auction_sell_par_million_yuan,
            step_announcement_and_freeze_price_decay_rate,
            cb_block_trade_exit_discount_rate,
            cb_transfer_gain_effective_tax_rate,
            controller_subscription_funding_rate_annual,
            is_equity_reduction_blocked_by_2024_csrc_rules,
        };
        let _ = evaluate_cb_controlling_shareholder_swing_trade_tax_and_lockup_cost(&candidate)?;
        Ok(candidate)
    }
}

/// After-tax scenario profits. Channels are auction (1), block trade (2), and
/// conversion/equity sale (3); blocked conversion is never a selectable channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderSwingTradeTaxAndLockupCostReport {
    pub controller_subscribed_par_million_yuan: f64,
    pub ten_pct_disclosure_steps_triggered: usize,
    pub mandatory_step_freeze_trading_days: usize,
    pub total_auction_exit_calendar_trading_days: f64,
    pub auction_realized_average_price_per_100: f64,
    pub net_after_tax_auction_exit_profit_million_yuan: f64,
    pub net_after_tax_block_trade_exit_profit_million_yuan: f64,
    pub realizable_conversion_equity_exit_profit_million_yuan: f64,
    pub optimal_controller_exit_channel: u8,
}

/// Apply the terminal-step tolerance, simple half-year funding plus auction
/// carry, par execution floors, and strict profit comparisons for channel ties.
pub fn evaluate_cb_controlling_shareholder_swing_trade_tax_and_lockup_cost(
    spec: &CbControllingShareholderSwingTradeTaxAndLockupCostSpec,
) -> Result<CbControllingShareholderSwingTradeTaxAndLockupCostReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB controlling shareholder swing trade tax and lockup input is invalid".into(),
        )
    };
    let valid = [
        spec.total_issue_par_million_yuan,
        spec.controller_subscribed_share_of_issue,
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.planned_daily_auction_sell_par_million_yuan,
        spec.step_announcement_and_freeze_price_decay_rate,
        spec.cb_block_trade_exit_discount_rate,
        spec.cb_transfer_gain_effective_tax_rate,
        spec.controller_subscription_funding_rate_annual,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=50_000.0).contains(&spec.total_issue_par_million_yuan)
        && (0.10..=0.85).contains(&spec.controller_subscribed_share_of_issue)
        && (100.0..=350.0).contains(&spec.current_cb_dirty_price_per_100)
        && (50.0..=350.0).contains(&spec.current_conversion_parity_per_100)
        && (1.0..=5_000.0).contains(&spec.planned_daily_auction_sell_par_million_yuan)
        && (0.0..=0.05).contains(&spec.step_announcement_and_freeze_price_decay_rate)
        && (0.005..=0.15).contains(&spec.cb_block_trade_exit_discount_rate)
        && (0.0..=0.35).contains(&spec.cb_transfer_gain_effective_tax_rate)
        && (0.0..=0.20).contains(&spec.controller_subscription_funding_rate_annual);
    if !valid {
        return Err(invalid());
    }
    let controller_subscribed_par_million_yuan =
        spec.total_issue_par_million_yuan * spec.controller_subscribed_share_of_issue;
    let ten_pct_disclosure_steps_triggered =
        (((spec.controller_subscribed_share_of_issue - 1e-9).max(0.0)) / 0.10).floor() as usize;
    let mandatory_step_freeze_trading_days = 2 * ten_pct_disclosure_steps_triggered;
    let active_selling_days =
        controller_subscribed_par_million_yuan / spec.planned_daily_auction_sell_par_million_yuan;
    let total_auction_exit_calendar_trading_days =
        active_selling_days + (mandatory_step_freeze_trading_days as f64);
    let carry_auction_per_100 = 100.0
        * spec.controller_subscription_funding_rate_annual
        * (0.50 + total_auction_exit_calendar_trading_days / 242.0);
    let carry_block_per_100 = 100.0 * spec.controller_subscription_funding_rate_annual * 0.50;
    let decay_mult = (1.0
        - 0.5
            * (ten_pct_disclosure_steps_triggered as f64)
            * spec.step_announcement_and_freeze_price_decay_rate)
        .max(0.70);
    let auction_realized_average_price_per_100 =
        (spec.current_cb_dirty_price_per_100 * decay_mult).max(100.0);
    let net_after_tax_auction_exit_profit_million_yuan = (controller_subscribed_par_million_yuan
        / 100.0)
        * ((auction_realized_average_price_per_100 - 100.0)
            * (1.0 - spec.cb_transfer_gain_effective_tax_rate)
            - carry_auction_per_100);
    let block_price_per_100 = (spec.current_cb_dirty_price_per_100
        * (1.0 - spec.cb_block_trade_exit_discount_rate))
        .max(100.0);
    let net_after_tax_block_trade_exit_profit_million_yuan = (controller_subscribed_par_million_yuan
        / 100.0)
        * ((block_price_per_100 - 100.0) * (1.0 - spec.cb_transfer_gain_effective_tax_rate)
            - carry_block_per_100);
    let realizable_conversion_equity_exit_profit_million_yuan =
        if spec.is_equity_reduction_blocked_by_2024_csrc_rules {
            0.0
        } else {
            (controller_subscribed_par_million_yuan / 100.0)
                * ((spec.current_conversion_parity_per_100 - 100.0).max(0.0)
                    * (1.0 - spec.cb_transfer_gain_effective_tax_rate)
                    - carry_block_per_100)
        };
    let optimal_controller_exit_channel = if !spec.is_equity_reduction_blocked_by_2024_csrc_rules
        && realizable_conversion_equity_exit_profit_million_yuan
            > net_after_tax_auction_exit_profit_million_yuan
                .max(net_after_tax_block_trade_exit_profit_million_yuan)
    {
        3
    } else if net_after_tax_block_trade_exit_profit_million_yuan
        > net_after_tax_auction_exit_profit_million_yuan
    {
        2
    } else {
        1
    };
    let report = CbControllingShareholderSwingTradeTaxAndLockupCostReport {
        controller_subscribed_par_million_yuan,
        ten_pct_disclosure_steps_triggered,
        mandatory_step_freeze_trading_days,
        total_auction_exit_calendar_trading_days,
        auction_realized_average_price_per_100,
        net_after_tax_auction_exit_profit_million_yuan,
        net_after_tax_block_trade_exit_profit_million_yuan,
        realizable_conversion_equity_exit_profit_million_yuan,
        optimal_controller_exit_channel,
    };
    if [
        report.controller_subscribed_par_million_yuan,
        report.total_auction_exit_calendar_trading_days,
        report.auction_realized_average_price_per_100,
        report.net_after_tax_auction_exit_profit_million_yuan,
        report.net_after_tax_block_trade_exit_profit_million_yuan,
        report.realizable_conversion_equity_exit_profit_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Broker OTC income-swap margin and same-day hedge-unwind scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec {
    pub entry_cb_dirty_price: f64,
    pub current_cb_dirty_price: f64,
    pub swap_notional_cny: f64,
    pub initial_margin_ratio: f64,
    pub warning_margin_ratio: f64,
    pub liquidation_margin_ratio: f64,
    pub broker_funding_rate_annual: f64,
    pub holding_days_elapsed: usize,
    pub available_cash_buffer_cny: f64,
    pub cb_daily_order_book_depth_cny: f64,
}

impl CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec {
    /// Mark the swap at the bridge's effective dirty quote per 100 face.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        entry_cb_dirty_price: f64,
        swap_notional_cny: f64,
        initial_margin_ratio: f64,
        warning_margin_ratio: f64,
        liquidation_margin_ratio: f64,
        broker_funding_rate_annual: f64,
        holding_days_elapsed: usize,
        available_cash_buffer_cny: f64,
        cb_daily_order_book_depth_cny: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            entry_cb_dirty_price,
            current_cb_dirty_price: bridge.effective_dirty_price_per_100,
            swap_notional_cny,
            initial_margin_ratio,
            warning_margin_ratio,
            liquidation_margin_ratio,
            broker_funding_rate_annual,
            holding_days_elapsed,
            available_cash_buffer_cny,
            cb_daily_order_book_depth_cny,
        };
        let _ = evaluate_cb_broker_otc_income_swap_and_trs_leverage_margin_call(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallReport {
    pub effective_gross_leverage_multiple: f64,
    pub accrued_broker_financing_cost_cny: f64,
    pub mark_to_market_pnl_cny: f64,
    pub current_margin_equity_cny: f64,
    pub current_maintenance_margin_ratio: f64,
    pub cb_price_at_liquidation_line: f64,
    pub variation_margin_call_required_cny: f64,
    pub unfunded_margin_shortfall_cny: f64,
    pub forced_t0_hedge_book_unwind_cny: f64,
    pub liquidation_slippage_bps: f64,
    pub trs_forced_liquidation_triggered: bool,
}

/// Evaluate the supplied financing, warning and liquidation thresholds without
/// modelling a broker's actual contractual margin or execution policy.
pub fn evaluate_cb_broker_otc_income_swap_and_trs_leverage_margin_call(
    spec: &CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallSpec,
) -> Result<CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB broker OTC income swap and TRS leverage margin call input is invalid".into(),
        )
    };
    let valid = [
        spec.entry_cb_dirty_price,
        spec.current_cb_dirty_price,
        spec.swap_notional_cny,
        spec.initial_margin_ratio,
        spec.warning_margin_ratio,
        spec.liquidation_margin_ratio,
        spec.broker_funding_rate_annual,
        spec.available_cash_buffer_cny,
        spec.cb_daily_order_book_depth_cny,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.entry_cb_dirty_price > 0.0
        && spec.current_cb_dirty_price > 0.0
        && spec.swap_notional_cny > 0.0
        && (0.15..=1.0).contains(&spec.initial_margin_ratio)
        && spec.warning_margin_ratio > 0.05
        && spec.warning_margin_ratio < spec.initial_margin_ratio
        && spec.liquidation_margin_ratio > 0.01
        && spec.liquidation_margin_ratio < spec.warning_margin_ratio
        && (0.0..=0.20).contains(&spec.broker_funding_rate_annual)
        && spec.holding_days_elapsed <= 1825
        && spec.available_cash_buffer_cny >= 0.0
        && spec.cb_daily_order_book_depth_cny > 0.0;
    if !valid {
        return Err(invalid());
    }
    let effective_gross_leverage_multiple = 1.0 / spec.initial_margin_ratio;
    let initial_margin_cny = spec.swap_notional_cny * spec.initial_margin_ratio;
    let financed_principal_cny = spec.swap_notional_cny * (1.0 - spec.initial_margin_ratio);
    let accrued_broker_financing_cost_cny = financed_principal_cny
        * spec.broker_funding_rate_annual
        * (spec.holding_days_elapsed as f64 / 365.0);
    let mark_to_market_pnl_cny = spec.swap_notional_cny
        * ((spec.current_cb_dirty_price - spec.entry_cb_dirty_price) / spec.entry_cb_dirty_price);
    let current_margin_equity_cny =
        initial_margin_cny + mark_to_market_pnl_cny - accrued_broker_financing_cost_cny;
    let current_maintenance_margin_ratio = current_margin_equity_cny / spec.swap_notional_cny;
    let financing_drag_ratio = accrued_broker_financing_cost_cny / spec.swap_notional_cny;
    let cb_price_at_liquidation_line = spec.entry_cb_dirty_price
        * (1.0
            - (spec.initial_margin_ratio - spec.liquidation_margin_ratio - financing_drag_ratio))
            .max(0.01);
    let variation_margin_call_required_cny =
        if current_maintenance_margin_ratio < spec.warning_margin_ratio {
            (initial_margin_cny - current_margin_equity_cny).max(0.0)
        } else {
            0.0
        };
    let unfunded_margin_shortfall_cny =
        (variation_margin_call_required_cny - spec.available_cash_buffer_cny).max(0.0);
    let trs_forced_liquidation_triggered = current_maintenance_margin_ratio
        <= spec.liquidation_margin_ratio
        && unfunded_margin_shortfall_cny > 0.0;
    let forced_t0_hedge_book_unwind_cny = if trs_forced_liquidation_triggered {
        (unfunded_margin_shortfall_cny / spec.initial_margin_ratio).min(spec.swap_notional_cny)
    } else {
        0.0
    };
    let liquidation_slippage_bps =
        (forced_t0_hedge_book_unwind_cny / spec.cb_daily_order_book_depth_cny) * 65.0;
    let report = CbBrokerOtcIncomeSwapAndTrsLeverageMarginCallReport {
        effective_gross_leverage_multiple,
        accrued_broker_financing_cost_cny,
        mark_to_market_pnl_cny,
        current_margin_equity_cny,
        current_maintenance_margin_ratio,
        cb_price_at_liquidation_line,
        variation_margin_call_required_cny,
        unfunded_margin_shortfall_cny,
        forced_t0_hedge_book_unwind_cny,
        liquidation_slippage_bps,
        trs_forced_liquidation_triggered,
    };
    if ![
        report.effective_gross_leverage_multiple,
        report.accrued_broker_financing_cost_cny,
        report.mark_to_market_pnl_cny,
        report.current_margin_equity_cny,
        report.current_maintenance_margin_ratio,
        report.cb_price_at_liquidation_line,
        report.variation_margin_call_required_cny,
        report.unfunded_margin_shortfall_cny,
        report.forced_t0_hedge_book_unwind_cny,
        report.liquidation_slippage_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied closing-auction impact and clause-defense scenario. This does not
/// model auction matching, order cancellation eligibility or execution certainty.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbClosingCallAuctionTailSnipingAndVwapAnchorGameSpec {
    pub pre_auction_1457_stock_price_yuan: f64,
    pub pre_auction_intraday_vwap_yuan: f64,
    pub pre_auction_cumulative_volume_million_shares: f64,
    pub current_conversion_price_yuan: f64,
    pub clause_trigger_ratio_of_conversion_price: f64,
    pub closing_auction_unpaired_book_depth_million_shares: f64,
    pub auction_clearing_price_impact_elasticity: f64,
    pub stakeholder_protected_clause_economic_value_million_yuan: f64,
    pub tail_sniping_t1_reversal_haircut_pct: f64,
}

impl CbClosingCallAuctionTailSnipingAndVwapAnchorGameSpec {
    /// Derive spot and the current resolved conversion price; auction depth,
    /// intraday VWAP, volumes and economic assumptions remain explicit inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_auction_intraday_vwap_yuan: f64,
        pre_auction_cumulative_volume_million_shares: f64,
        clause_trigger_ratio_of_conversion_price: f64,
        closing_auction_unpaired_book_depth_million_shares: f64,
        auction_clearing_price_impact_elasticity: f64,
        stakeholder_protected_clause_economic_value_million_yuan: f64,
        tail_sniping_t1_reversal_haircut_pct: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            pre_auction_1457_stock_price_yuan: ctx.market.spot,
            pre_auction_intraday_vwap_yuan,
            pre_auction_cumulative_volume_million_shares,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            clause_trigger_ratio_of_conversion_price,
            closing_auction_unpaired_book_depth_million_shares,
            auction_clearing_price_impact_elasticity,
            stakeholder_protected_clause_economic_value_million_yuan,
            tail_sniping_t1_reversal_haircut_pct,
        };
        let _ = evaluate_cb_closing_call_auction_tail_sniping_and_vwap_anchor_game(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbClosingCallAuctionTailSnipingAndVwapAnchorGameReport {
    pub clause_target_closing_stock_price_yuan: f64,
    pub pre_auction_price_gap_to_target_pct: f64,
    pub required_closing_auction_order_million_shares: f64,
    pub required_tail_sniping_capital_million_yuan: f64,
    pub post_sniping_full_day_vwap_yuan: f64,
    pub close_to_full_day_vwap_divergence_pct: f64,
    pub vwap_reset_floor_distortion_yuan: f64,
    pub expected_t1_reversal_execution_cost_million_yuan: f64,
    pub net_clause_defense_benefit_to_cost_ratio: f64,
    pub is_tail_sniping_incentive_rational: bool,
}

/// Evaluate the prescribed upward-only price-gap proxy and full-day VWAP mix.
pub fn evaluate_cb_closing_call_auction_tail_sniping_and_vwap_anchor_game(
    spec: &CbClosingCallAuctionTailSnipingAndVwapAnchorGameSpec,
) -> Result<CbClosingCallAuctionTailSnipingAndVwapAnchorGameReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB closing call auction tail sniping and VWAP anchor game input is invalid".into(),
        )
    };
    let valid = [
        spec.pre_auction_1457_stock_price_yuan,
        spec.pre_auction_intraday_vwap_yuan,
        spec.pre_auction_cumulative_volume_million_shares,
        spec.current_conversion_price_yuan,
        spec.clause_trigger_ratio_of_conversion_price,
        spec.closing_auction_unpaired_book_depth_million_shares,
        spec.auction_clearing_price_impact_elasticity,
        spec.stakeholder_protected_clause_economic_value_million_yuan,
        spec.tail_sniping_t1_reversal_haircut_pct,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.5..=500.0).contains(&spec.pre_auction_1457_stock_price_yuan)
        && (0.5..=500.0).contains(&spec.pre_auction_intraday_vwap_yuan)
        && (0.5..=10_000.0).contains(&spec.pre_auction_cumulative_volume_million_shares)
        && (0.5..=500.0).contains(&spec.current_conversion_price_yuan)
        && (0.50..=1.50).contains(&spec.clause_trigger_ratio_of_conversion_price)
        && (0.05..=1_000.0).contains(&spec.closing_auction_unpaired_book_depth_million_shares)
        && (0.05..=2.0).contains(&spec.auction_clearing_price_impact_elasticity)
        && (0.1..=5_000.0).contains(&spec.stakeholder_protected_clause_economic_value_million_yuan)
        && (0.01..=0.50).contains(&spec.tail_sniping_t1_reversal_haircut_pct);
    if !valid {
        return Err(invalid());
    }
    let clause_target_closing_stock_price_yuan =
        spec.current_conversion_price_yuan * spec.clause_trigger_ratio_of_conversion_price;
    let pre_auction_price_gap_to_target_pct = ((clause_target_closing_stock_price_yuan
        - spec.pre_auction_1457_stock_price_yuan)
        / spec.pre_auction_1457_stock_price_yuan)
        .max(0.0);
    let required_closing_auction_order_million_shares = spec
        .closing_auction_unpaired_book_depth_million_shares
        * (pre_auction_price_gap_to_target_pct / spec.auction_clearing_price_impact_elasticity)
            .powi(2);
    let achieved_closing_price_yuan = spec
        .pre_auction_1457_stock_price_yuan
        .max(clause_target_closing_stock_price_yuan);
    let required_tail_sniping_capital_million_yuan =
        required_closing_auction_order_million_shares * achieved_closing_price_yuan;
    let total_day_volume = spec.pre_auction_cumulative_volume_million_shares
        + required_closing_auction_order_million_shares;
    let post_sniping_full_day_vwap_yuan = (spec.pre_auction_cumulative_volume_million_shares
        * spec.pre_auction_intraday_vwap_yuan
        + required_tail_sniping_capital_million_yuan)
        / total_day_volume;
    let close_to_full_day_vwap_divergence_pct = (achieved_closing_price_yuan
        - post_sniping_full_day_vwap_yuan)
        / post_sniping_full_day_vwap_yuan;
    let vwap_reset_floor_distortion_yuan =
        (post_sniping_full_day_vwap_yuan - spec.pre_auction_intraday_vwap_yuan).max(0.0);
    let expected_t1_reversal_execution_cost_million_yuan =
        required_tail_sniping_capital_million_yuan * spec.tail_sniping_t1_reversal_haircut_pct;
    let net_clause_defense_benefit_to_cost_ratio = spec
        .stakeholder_protected_clause_economic_value_million_yuan
        / expected_t1_reversal_execution_cost_million_yuan.max(1e-4);
    let is_tail_sniping_incentive_rational = pre_auction_price_gap_to_target_pct <= 0.05
        && net_clause_defense_benefit_to_cost_ratio > 1.50;
    let report = CbClosingCallAuctionTailSnipingAndVwapAnchorGameReport {
        clause_target_closing_stock_price_yuan,
        pre_auction_price_gap_to_target_pct,
        required_closing_auction_order_million_shares,
        required_tail_sniping_capital_million_yuan,
        post_sniping_full_day_vwap_yuan,
        close_to_full_day_vwap_divergence_pct,
        vwap_reset_floor_distortion_yuan,
        expected_t1_reversal_execution_cost_million_yuan,
        net_clause_defense_benefit_to_cost_ratio,
        is_tail_sniping_incentive_rational,
    };
    if ![
        report.clause_target_closing_stock_price_yuan,
        report.pre_auction_price_gap_to_target_pct,
        report.required_closing_auction_order_million_shares,
        report.required_tail_sniping_capital_million_yuan,
        report.post_sniping_full_day_vwap_yuan,
        report.close_to_full_day_vwap_divergence_pct,
        report.vwap_reset_floor_distortion_yuan,
        report.expected_t1_reversal_execution_cost_million_yuan,
        report.net_clause_defense_benefit_to_cost_ratio,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Pre-record-date lending recall and forced convertible-arbitrage unwind scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub cb_hedge_delta: f64,
    pub total_arb_hedged_cb_par_million_yuan: f64,
    pub pre_agm_lender_recall_fraction: f64,
    pub recall_notice_buy_in_window_days: usize,
    pub stock_average_daily_turnover_million_yuan: f64,
    pub cb_average_daily_turnover_million_yuan: f64,
    pub stock_buy_in_impact_coeff_bps: f64,
    pub cb_unwind_sell_impact_coeff_bps: f64,
    pub replacement_borrow_unavailable_fraction: f64,
}

impl CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_hedge_delta: f64,
        total_arb_hedged_cb_par_million_yuan: f64,
        pre_agm_lender_recall_fraction: f64,
        recall_notice_buy_in_window_days: usize,
        stock_average_daily_turnover_million_yuan: f64,
        cb_average_daily_turnover_million_yuan: f64,
        stock_buy_in_impact_coeff_bps: f64,
        cb_unwind_sell_impact_coeff_bps: f64,
        replacement_borrow_unavailable_fraction: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_conversion_parity_per_100: bridge.parity_per_100,
            cb_hedge_delta,
            total_arb_hedged_cb_par_million_yuan,
            pre_agm_lender_recall_fraction,
            recall_notice_buy_in_window_days,
            stock_average_daily_turnover_million_yuan,
            cb_average_daily_turnover_million_yuan,
            stock_buy_in_impact_coeff_bps,
            cb_unwind_sell_impact_coeff_bps,
            replacement_borrow_unavailable_fraction,
        };
        let _ =
            evaluate_cb_pre_agm_record_date_sec_lending_recall_and_arb_unwind_squeeze(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeReport {
    pub forced_stock_buy_in_notional_million_yuan: f64,
    pub forced_cb_unwind_notional_million_yuan: f64,
    pub daily_stock_buy_in_adv_participation: f64,
    pub daily_cb_unwind_adv_participation: f64,
    pub stock_short_squeeze_upward_impact_bps: f64,
    pub cb_forced_selling_downward_impact_bps: f64,
    pub pre_squeeze_conversion_premium_rate: f64,
    pub post_squeeze_conversion_premium_rate: f64,
    pub arb_book_double_squeeze_loss_per_100_yuan: f64,
    pub triggers_severe_pre_agm_basis_inversion: bool,
}

/// Apply square-root execution impacts to the two legs of the recalled book.
pub fn evaluate_cb_pre_agm_record_date_sec_lending_recall_and_arb_unwind_squeeze(
    spec: &CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeSpec,
) -> Result<CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB pre-AGM record-date securities lending recall and arb unwind squeeze input is invalid".into(),
        )
    };
    let valid = [
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.cb_hedge_delta,
        spec.total_arb_hedged_cb_par_million_yuan,
        spec.pre_agm_lender_recall_fraction,
        spec.stock_average_daily_turnover_million_yuan,
        spec.cb_average_daily_turnover_million_yuan,
        spec.stock_buy_in_impact_coeff_bps,
        spec.cb_unwind_sell_impact_coeff_bps,
        spec.replacement_borrow_unavailable_fraction,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (60.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (30.0..=400.0).contains(&spec.current_conversion_parity_per_100)
        && (0.10..=1.00).contains(&spec.cb_hedge_delta)
        && (5.0..=10_000.0).contains(&spec.total_arb_hedged_cb_par_million_yuan)
        && (0.0..=1.0).contains(&spec.pre_agm_lender_recall_fraction)
        && (1..=10).contains(&spec.recall_notice_buy_in_window_days)
        && (5.0..=50_000.0).contains(&spec.stock_average_daily_turnover_million_yuan)
        && (2.0..=50_000.0).contains(&spec.cb_average_daily_turnover_million_yuan)
        && (5.0..=500.0).contains(&spec.stock_buy_in_impact_coeff_bps)
        && (5.0..=500.0).contains(&spec.cb_unwind_sell_impact_coeff_bps)
        && (0.0..=1.0).contains(&spec.replacement_borrow_unavailable_fraction);
    if !valid {
        return Err(invalid());
    }
    let effective_unwind_fraction =
        spec.pre_agm_lender_recall_fraction * spec.replacement_borrow_unavailable_fraction;
    let forced_cb_unwind_notional_million_yuan = spec.total_arb_hedged_cb_par_million_yuan
        * (spec.current_cb_dirty_price_per_100 / 100.0)
        * effective_unwind_fraction;
    let forced_stock_buy_in_notional_million_yuan = spec.total_arb_hedged_cb_par_million_yuan
        * (spec.current_conversion_parity_per_100 / 100.0)
        * spec.cb_hedge_delta
        * effective_unwind_fraction;
    let window = spec.recall_notice_buy_in_window_days as f64;
    let daily_stock_buy_in_adv_participation = (forced_stock_buy_in_notional_million_yuan / window)
        / spec.stock_average_daily_turnover_million_yuan;
    let daily_cb_unwind_adv_participation = (forced_cb_unwind_notional_million_yuan / window)
        / spec.cb_average_daily_turnover_million_yuan;
    let stock_short_squeeze_upward_impact_bps =
        spec.stock_buy_in_impact_coeff_bps * daily_stock_buy_in_adv_participation.sqrt();
    let cb_forced_selling_downward_impact_bps =
        spec.cb_unwind_sell_impact_coeff_bps * daily_cb_unwind_adv_participation.sqrt();
    let pre_squeeze_conversion_premium_rate = (spec.current_cb_dirty_price_per_100
        - spec.current_conversion_parity_per_100)
        / spec.current_conversion_parity_per_100;
    let post_squeeze_cb_price = (spec.current_cb_dirty_price_per_100
        * (1.0 - cb_forced_selling_downward_impact_bps * 1e-4))
        .max(1.0);
    let post_squeeze_parity = spec.current_conversion_parity_per_100
        * (1.0 + stock_short_squeeze_upward_impact_bps * 1e-4);
    let post_squeeze_conversion_premium_rate =
        (post_squeeze_cb_price - post_squeeze_parity) / post_squeeze_parity;
    let cb_leg_slippage_loss_per_100 = spec.current_cb_dirty_price_per_100 - post_squeeze_cb_price;
    let short_stock_leg_squeeze_loss_per_100 =
        spec.cb_hedge_delta * (post_squeeze_parity - spec.current_conversion_parity_per_100);
    let arb_book_double_squeeze_loss_per_100_yuan = (cb_leg_slippage_loss_per_100
        + short_stock_leg_squeeze_loss_per_100)
        * effective_unwind_fraction;
    let triggers_severe_pre_agm_basis_inversion =
        (pre_squeeze_conversion_premium_rate - post_squeeze_conversion_premium_rate) >= 0.015
            || post_squeeze_conversion_premium_rate < 0.0;
    let report = CbPreAgmRecordDateSecLendingRecallAndArbUnwindSqueezeReport {
        forced_stock_buy_in_notional_million_yuan,
        forced_cb_unwind_notional_million_yuan,
        daily_stock_buy_in_adv_participation,
        daily_cb_unwind_adv_participation,
        stock_short_squeeze_upward_impact_bps,
        cb_forced_selling_downward_impact_bps,
        pre_squeeze_conversion_premium_rate,
        post_squeeze_conversion_premium_rate,
        arb_book_double_squeeze_loss_per_100_yuan,
        triggers_severe_pre_agm_basis_inversion,
    };
    if ![
        report.forced_stock_buy_in_notional_million_yuan,
        report.forced_cb_unwind_notional_million_yuan,
        report.daily_stock_buy_in_adv_participation,
        report.daily_cb_unwind_adv_participation,
        report.stock_short_squeeze_upward_impact_bps,
        report.cb_forced_selling_downward_impact_bps,
        report.pre_squeeze_conversion_premium_rate,
        report.post_squeeze_conversion_premium_rate,
        report.arb_book_double_squeeze_loss_per_100_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied aggregate cross-instrument matching scenario, not a legal determination.
/// The stake and 180-day gates are model assumptions, not a complete insider test.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementSpec {
    pub insider_or_major_shareholder_equity_stake_fraction: f64,
    pub cb_lots_purchased_within_6m: f64,
    pub lowest_cb_purchase_price_per_100_yuan: f64,
    pub effective_conversion_price_yuan: f64,
    pub stock_shares_purchased_within_6m: f64,
    pub lowest_stock_purchase_price_yuan: f64,
    pub proposed_cb_lots_sold_now: f64,
    pub proposed_cb_sale_price_per_100_yuan: f64,
    pub proposed_stock_shares_sold_now: f64,
    pub proposed_stock_sale_price_yuan: f64,
    pub days_elapsed_since_last_qualifying_purchase: usize,
    pub holding_cost_annualized_rate: f64,
    pub expected_stock_volatility_annualized: f64,
}

impl CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        insider_or_major_shareholder_equity_stake_fraction: f64,
        cb_lots_purchased_within_6m: f64,
        lowest_cb_purchase_price_per_100_yuan: f64,
        stock_shares_purchased_within_6m: f64,
        lowest_stock_purchase_price_yuan: f64,
        proposed_cb_lots_sold_now: f64,
        proposed_stock_shares_sold_now: f64,
        days_elapsed_since_last_qualifying_purchase: usize,
        holding_cost_annualized_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let effective_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let vol = ctx
            .market
            .equity_surface
            .as_ref()
            .map(|s| s.flat_volatility)
            .unwrap_or(0.30)
            .clamp(0.05, 1.50);
        let spec = Self {
            insider_or_major_shareholder_equity_stake_fraction,
            cb_lots_purchased_within_6m,
            lowest_cb_purchase_price_per_100_yuan,
            effective_conversion_price_yuan,
            stock_shares_purchased_within_6m,
            lowest_stock_purchase_price_yuan,
            proposed_cb_lots_sold_now,
            proposed_cb_sale_price_per_100_yuan: bridge
                .effective_dirty_price_per_100
                .clamp(70.0, 500.0),
            proposed_stock_shares_sold_now,
            proposed_stock_sale_price_yuan: ctx.market.spot.clamp(1.0, 500.0),
            days_elapsed_since_last_qualifying_purchase,
            holding_cost_annualized_rate,
            expected_stock_volatility_annualized: vol,
        };
        let _ =
            evaluate_cb_securities_law_art44_short_swing_two_way_lockup_and_disgorgement(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementReport {
    pub subject_to_article_44_short_swing_rule: bool,
    pub remaining_lockup_calendar_days: usize,
    pub cb_purchase_equivalent_shares: f64,
    pub cb_purchase_implied_cost_per_share_yuan: f64,
    pub cb_sale_equivalent_shares: f64,
    pub cb_sale_implied_price_per_share_yuan: f64,
    pub matched_short_swing_equivalent_shares: f64,
    pub statutory_lowest_buy_price_per_share_yuan: f64,
    pub statutory_highest_sell_price_per_share_yuan: f64,
    pub gross_disgorgement_clawback_yuan: f64,
    pub conversion_only_exempt_from_short_swing: bool,
    pub lockup_carry_and_unhedged_vol_cost_yuan: f64,
    pub optimal_to_defer_sale_until_lockup_expiry: bool,
}

pub fn evaluate_cb_securities_law_art44_short_swing_two_way_lockup_and_disgorgement(
    spec: &CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementSpec,
) -> Result<CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementReport, crate::errors::CcbError>
{
    let valid = [
        spec.insider_or_major_shareholder_equity_stake_fraction,
        spec.cb_lots_purchased_within_6m,
        spec.lowest_cb_purchase_price_per_100_yuan,
        spec.effective_conversion_price_yuan,
        spec.stock_shares_purchased_within_6m,
        spec.lowest_stock_purchase_price_yuan,
        spec.proposed_cb_lots_sold_now,
        spec.proposed_cb_sale_price_per_100_yuan,
        spec.proposed_stock_shares_sold_now,
        spec.proposed_stock_sale_price_yuan,
        spec.holding_cost_annualized_rate,
        spec.expected_stock_volatility_annualized,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.0..=0.90).contains(&spec.insider_or_major_shareholder_equity_stake_fraction)
        && (0.0..=50_000_000.0).contains(&spec.cb_lots_purchased_within_6m)
        && (70.0..=400.0).contains(&spec.lowest_cb_purchase_price_per_100_yuan)
        && (1.0..=500.0).contains(&spec.effective_conversion_price_yuan)
        && (0.0..=500_000_000.0).contains(&spec.stock_shares_purchased_within_6m)
        && (1.0..=500.0).contains(&spec.lowest_stock_purchase_price_yuan)
        && (0.0..=50_000_000.0).contains(&spec.proposed_cb_lots_sold_now)
        && (70.0..=500.0).contains(&spec.proposed_cb_sale_price_per_100_yuan)
        && (0.0..=500_000_000.0).contains(&spec.proposed_stock_shares_sold_now)
        && (1.0..=500.0).contains(&spec.proposed_stock_sale_price_yuan)
        && spec.cb_lots_purchased_within_6m + spec.stock_shares_purchased_within_6m > 0.0
        && spec.proposed_cb_lots_sold_now + spec.proposed_stock_shares_sold_now > 0.0
        && spec.days_elapsed_since_last_qualifying_purchase <= 365
        && (0.0..=0.25).contains(&spec.holding_cost_annualized_rate)
        && (0.05..=1.50).contains(&spec.expected_stock_volatility_annualized);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb securities law art44 short swing two way lockup and disgorgement inputs"
                .into(),
        ));
    }
    let subject_to_article_44_short_swing_rule =
        spec.insider_or_major_shareholder_equity_stake_fraction >= 0.05
            && spec.days_elapsed_since_last_qualifying_purchase < 180;
    let remaining_lockup_calendar_days =
        180usize.saturating_sub(spec.days_elapsed_since_last_qualifying_purchase);
    let r_lot = 100.0 / spec.effective_conversion_price_yuan;
    let cb_purchase_equivalent_shares = spec.cb_lots_purchased_within_6m * r_lot;
    let cb_purchase_implied_cost_per_share_yuan =
        spec.lowest_cb_purchase_price_per_100_yuan / r_lot;
    let cb_sale_equivalent_shares = spec.proposed_cb_lots_sold_now * r_lot;
    let cb_sale_implied_price_per_share_yuan = spec.proposed_cb_sale_price_per_100_yuan / r_lot;
    let q_buy = cb_purchase_equivalent_shares + spec.stock_shares_purchased_within_6m;
    let q_sell = cb_sale_equivalent_shares + spec.proposed_stock_shares_sold_now;
    let matched_short_swing_equivalent_shares = if subject_to_article_44_short_swing_rule {
        q_buy.min(q_sell)
    } else {
        0.0
    };
    let statutory_lowest_buy_price_per_share_yuan =
        if spec.cb_lots_purchased_within_6m > 0.0 && spec.stock_shares_purchased_within_6m > 0.0 {
            cb_purchase_implied_cost_per_share_yuan.min(spec.lowest_stock_purchase_price_yuan)
        } else if spec.cb_lots_purchased_within_6m > 0.0 {
            cb_purchase_implied_cost_per_share_yuan
        } else {
            spec.lowest_stock_purchase_price_yuan
        };
    let statutory_highest_sell_price_per_share_yuan =
        if spec.proposed_cb_lots_sold_now > 0.0 && spec.proposed_stock_shares_sold_now > 0.0 {
            cb_sale_implied_price_per_share_yuan.max(spec.proposed_stock_sale_price_yuan)
        } else if spec.proposed_cb_lots_sold_now > 0.0 {
            cb_sale_implied_price_per_share_yuan
        } else {
            spec.proposed_stock_sale_price_yuan
        };
    let gross_disgorgement_clawback_yuan = matched_short_swing_equivalent_shares
        * (statutory_highest_sell_price_per_share_yuan - statutory_lowest_buy_price_per_share_yuan)
            .max(0.0);
    let conversion_only_exempt_from_short_swing = true;
    let v_sale = spec.proposed_cb_lots_sold_now * spec.proposed_cb_sale_price_per_100_yuan
        + spec.proposed_stock_shares_sold_now * spec.proposed_stock_sale_price_yuan;
    let tau_rem = remaining_lockup_calendar_days as f64 / 365.0;
    let lockup_carry_and_unhedged_vol_cost_yuan = v_sale
        * (spec.holding_cost_annualized_rate * tau_rem
            + 0.25 * spec.expected_stock_volatility_annualized * tau_rem.sqrt());
    let optimal_to_defer_sale_until_lockup_expiry = subject_to_article_44_short_swing_rule
        && gross_disgorgement_clawback_yuan > lockup_carry_and_unhedged_vol_cost_yuan;
    let report = CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementReport {
        subject_to_article_44_short_swing_rule,
        remaining_lockup_calendar_days,
        cb_purchase_equivalent_shares,
        cb_purchase_implied_cost_per_share_yuan,
        cb_sale_equivalent_shares,
        cb_sale_implied_price_per_share_yuan,
        matched_short_swing_equivalent_shares,
        statutory_lowest_buy_price_per_share_yuan,
        statutory_highest_sell_price_per_share_yuan,
        gross_disgorgement_clawback_yuan,
        conversion_only_exempt_from_short_swing,
        lockup_carry_and_unhedged_vol_cost_yuan,
        optimal_to_defer_sale_until_lockup_expiry,
    };
    if ![
        report.cb_purchase_equivalent_shares,
        report.cb_purchase_implied_cost_per_share_yuan,
        report.cb_sale_equivalent_shares,
        report.cb_sale_implied_price_per_share_yuan,
        report.matched_short_swing_equivalent_shares,
        report.statutory_lowest_buy_price_per_share_yuan,
        report.statutory_highest_sell_price_per_share_yuan,
        report.gross_disgorgement_clawback_yuan,
        report.lockup_carry_and_unhedged_vol_cost_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb securities law art44 short swing two way lockup and disgorgement report"
                .into(),
        ));
    }
    Ok(report)
}

/// Collateral-release compensation and a supplied present-vote supermajority rule.
/// Voting thresholds and holder eligibility are scenario inputs, not legal determinations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingCollateralReleaseAndConsentFeeSpec {
    pub total_outstanding_cb_principal_million_yuan: f64,
    pub affiliated_non_voting_principal_fraction: f64,
    pub expected_non_affiliated_turnout_fraction: f64,
    pub required_affirmative_vote_of_present_fraction: f64,
    pub secured_bond_floor_per_100_yuan: f64,
    pub post_release_unsecured_bond_floor_per_100_yuan: f64,
    pub cb_bond_floor_sensitivity_weight: f64,
    pub offered_cash_consent_fee_per_100_yuan: f64,
    pub offered_concessional_reset_option_gain_per_100_yuan: f64,
    pub institutional_coalition_holding_million_yuan: f64,
}

impl CbBondholderMeetingCollateralReleaseAndConsentFeeSpec {
    /// Derive bounded collateral floors and principal from the immutable bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        affiliated_non_voting_principal_fraction: f64,
        expected_non_affiliated_turnout_fraction: f64,
        required_affirmative_vote_of_present_fraction: f64,
        post_release_unsecured_bond_floor_haircut_fraction: f64,
        cb_bond_floor_sensitivity_weight: f64,
        offered_cash_consent_fee_per_100_yuan: f64,
        offered_concessional_reset_option_gain_per_100_yuan: f64,
        institutional_coalition_holding_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        if !post_release_unsecured_bond_floor_haircut_fraction.is_finite()
            || !(0.01..=0.60).contains(&post_release_unsecured_bond_floor_haircut_fraction)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "invalid cb bondholder meeting collateral release and consent fee inputs".into(),
            ));
        }
        let secured_floor = (bridge.effective_dirty_price_per_100 * 0.85).clamp(50.0, 120.0);
        let unsecured_floor =
            (secured_floor * (1.0 - post_release_unsecured_bond_floor_haircut_fraction)).max(20.0);
        let spec = Self {
            total_outstanding_cb_principal_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(20.0, 50_000.0),
            affiliated_non_voting_principal_fraction,
            expected_non_affiliated_turnout_fraction,
            required_affirmative_vote_of_present_fraction,
            secured_bond_floor_per_100_yuan: secured_floor,
            post_release_unsecured_bond_floor_per_100_yuan: unsecured_floor,
            cb_bond_floor_sensitivity_weight,
            offered_cash_consent_fee_per_100_yuan,
            offered_concessional_reset_option_gain_per_100_yuan,
            institutional_coalition_holding_million_yuan,
        };
        let _ = evaluate_cb_bondholder_meeting_collateral_release_and_consent_fee(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingCollateralReleaseAndConsentFeeReport {
    pub eligible_non_affiliated_principal_million_yuan: f64,
    pub expected_present_voting_principal_million_yuan: f64,
    pub minimum_blocking_veto_principal_million_yuan: f64,
    pub coalition_holds_blocking_veto_power: bool,
    pub credit_floor_haircut_per_100_yuan: f64,
    pub expected_cb_price_drop_from_collateral_release_yuan: f64,
    pub total_offered_compensation_per_100_yuan: f64,
    pub break_even_consent_fee_per_100_yuan: f64,
    pub net_holder_value_change_per_100_yuan: f64,
    pub rational_to_vote_in_favor: bool,
}

/// Evaluate the specified blocking coalition and cash/reset compensation trade-off.
pub fn evaluate_cb_bondholder_meeting_collateral_release_and_consent_fee(
    spec: &CbBondholderMeetingCollateralReleaseAndConsentFeeSpec,
) -> Result<CbBondholderMeetingCollateralReleaseAndConsentFeeReport, crate::errors::CcbError> {
    let valid = [
        spec.total_outstanding_cb_principal_million_yuan,
        spec.affiliated_non_voting_principal_fraction,
        spec.expected_non_affiliated_turnout_fraction,
        spec.required_affirmative_vote_of_present_fraction,
        spec.secured_bond_floor_per_100_yuan,
        spec.post_release_unsecured_bond_floor_per_100_yuan,
        spec.cb_bond_floor_sensitivity_weight,
        spec.offered_cash_consent_fee_per_100_yuan,
        spec.offered_concessional_reset_option_gain_per_100_yuan,
        spec.institutional_coalition_holding_million_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (20.0..=50_000.0).contains(&spec.total_outstanding_cb_principal_million_yuan)
        && (0.0..=0.80).contains(&spec.affiliated_non_voting_principal_fraction)
        && (0.10..=1.0).contains(&spec.expected_non_affiliated_turnout_fraction)
        && (0.50..=0.90).contains(&spec.required_affirmative_vote_of_present_fraction)
        && (40.0..=130.0).contains(&spec.secured_bond_floor_per_100_yuan)
        && (15.0..=spec.secured_bond_floor_per_100_yuan)
            .contains(&spec.post_release_unsecured_bond_floor_per_100_yuan)
        && (0.10..=1.0).contains(&spec.cb_bond_floor_sensitivity_weight)
        && (0.0..=30.0).contains(&spec.offered_cash_consent_fee_per_100_yuan)
        && (0.0..=40.0).contains(&spec.offered_concessional_reset_option_gain_per_100_yuan)
        && (0.0..=spec.total_outstanding_cb_principal_million_yuan)
            .contains(&spec.institutional_coalition_holding_million_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb bondholder meeting collateral release and consent fee inputs".into(),
        ));
    }
    let eligible_non_affiliated_principal_million_yuan = spec
        .total_outstanding_cb_principal_million_yuan
        * (1.0 - spec.affiliated_non_voting_principal_fraction);
    let expected_present_voting_principal_million_yuan =
        eligible_non_affiliated_principal_million_yuan
            * spec.expected_non_affiliated_turnout_fraction;
    let minimum_blocking_veto_principal_million_yuan =
        expected_present_voting_principal_million_yuan
            * (1.0 - spec.required_affirmative_vote_of_present_fraction)
            + 1e-6;
    let coalition_holds_blocking_veto_power = spec.institutional_coalition_holding_million_yuan
        >= minimum_blocking_veto_principal_million_yuan;
    let credit_floor_haircut_per_100_yuan =
        spec.secured_bond_floor_per_100_yuan - spec.post_release_unsecured_bond_floor_per_100_yuan;
    let expected_cb_price_drop_from_collateral_release_yuan =
        credit_floor_haircut_per_100_yuan * spec.cb_bond_floor_sensitivity_weight;
    let total_offered_compensation_per_100_yuan = spec.offered_cash_consent_fee_per_100_yuan
        + spec.offered_concessional_reset_option_gain_per_100_yuan;
    let break_even_consent_fee_per_100_yuan = (expected_cb_price_drop_from_collateral_release_yuan
        - spec.offered_concessional_reset_option_gain_per_100_yuan)
        .max(0.0);
    let net_holder_value_change_per_100_yuan = total_offered_compensation_per_100_yuan
        - expected_cb_price_drop_from_collateral_release_yuan;
    let rational_to_vote_in_favor = net_holder_value_change_per_100_yuan >= 0.0;
    let report = CbBondholderMeetingCollateralReleaseAndConsentFeeReport {
        eligible_non_affiliated_principal_million_yuan,
        expected_present_voting_principal_million_yuan,
        minimum_blocking_veto_principal_million_yuan,
        coalition_holds_blocking_veto_power,
        credit_floor_haircut_per_100_yuan,
        expected_cb_price_drop_from_collateral_release_yuan,
        total_offered_compensation_per_100_yuan,
        break_even_consent_fee_per_100_yuan,
        net_holder_value_change_per_100_yuan,
        rational_to_vote_in_favor,
    };
    if [
        report.eligible_non_affiliated_principal_million_yuan,
        report.expected_present_voting_principal_million_yuan,
        report.minimum_blocking_veto_principal_million_yuan,
        report.credit_floor_haircut_per_100_yuan,
        report.expected_cb_price_drop_from_collateral_release_yuan,
        report.total_offered_compensation_per_100_yuan,
        report.break_even_consent_fee_per_100_yuan,
        report.net_holder_value_change_per_100_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb bondholder meeting collateral release and consent fee report".into(),
        ));
    }
    Ok(report)
}

/// Short-term allotment funding and listing-exit assumptions in million yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreListingShareholderEquityBridgeLoanAndBlockExitSpec {
    pub priority_allotment_par_million_yuan: f64,
    pub bridge_loan_funded_fraction: f64,
    pub bridge_loan_daily_interest_bps: f64,
    pub bridge_upfront_arrangement_fee_bps: f64,
    pub calendar_days_from_subscription_to_listing: usize,
    pub theoretical_unconstrained_listing_price_yuan: f64,
    pub secondary_market_depth_million_yuan_per_100bps: f64,
    pub negotiated_block_trade_discount_bps: f64,
    pub fraction_exited_via_block_trade: f64,
}

impl CbPreListingShareholderEquityBridgeLoanAndBlockExitSpec {
    /// Bind allotment size and listing-price precedence while retaining the
    /// existing funded-fraction, daily-bps and market-depth scenario schema.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        bridge_loan_funded_fraction: f64,
        bridge_loan_daily_interest_bps: f64,
        bridge_upfront_arrangement_fee_bps: f64,
        calendar_days_from_subscription_to_listing: usize,
        secondary_market_depth_million_yuan_per_100bps: f64,
        negotiated_block_trade_discount_bps: f64,
        fraction_exited_via_block_trade: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let priority_allotment_par_million_yuan =
            (ctx.contract.state.outstanding_principal * 0.30).clamp(5.0, 10_000.0);
        let theoretical_unconstrained_listing_price_yuan =
            bridge.effective_dirty_price_per_100.clamp(95.0, 200.0);
        let spec = Self {
            priority_allotment_par_million_yuan,
            bridge_loan_funded_fraction,
            bridge_loan_daily_interest_bps,
            bridge_upfront_arrangement_fee_bps,
            calendar_days_from_subscription_to_listing,
            theoretical_unconstrained_listing_price_yuan,
            secondary_market_depth_million_yuan_per_100bps,
            negotiated_block_trade_discount_bps,
            fraction_exited_via_block_trade,
        };
        evaluate_cb_pre_listing_shareholder_equity_bridge_loan_and_block_exit(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreListingShareholderEquityBridgeLoanAndBlockExitReport {
    pub bridge_loan_principal_million_yuan: f64,
    pub total_bridge_financing_cost_million_yuan: f64,
    pub break_even_cb_listing_price_yuan: f64,
    pub secondary_auction_sold_par_million_yuan: f64,
    pub secondary_auction_market_impact_bps: f64,
    pub realized_secondary_exit_price_yuan: f64,
    pub realized_block_trade_exit_price_yuan: f64,
    pub blended_realized_exit_price_yuan: f64,
    pub net_allotment_profit_after_bridge_cost_million_yuan: f64,
    pub return_on_own_equity_capital_bps: f64,
    pub optimal_block_exit_share_fraction: f64,
}

/// Evaluate simple-interest carry, capped auction impact, and a negotiated block exit.
/// The reported optimum is the supplied linear-impact stationary-share proxy.
pub fn evaluate_cb_pre_listing_shareholder_equity_bridge_loan_and_block_exit(
    spec: &CbPreListingShareholderEquityBridgeLoanAndBlockExitSpec,
) -> Result<CbPreListingShareholderEquityBridgeLoanAndBlockExitReport, crate::errors::CcbError> {
    let valid = [
        spec.priority_allotment_par_million_yuan,
        spec.bridge_loan_funded_fraction,
        spec.bridge_loan_daily_interest_bps,
        spec.bridge_upfront_arrangement_fee_bps,
        spec.theoretical_unconstrained_listing_price_yuan,
        spec.secondary_market_depth_million_yuan_per_100bps,
        spec.negotiated_block_trade_discount_bps,
        spec.fraction_exited_via_block_trade,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (5.0..=10_000.0).contains(&spec.priority_allotment_par_million_yuan)
        && (0.0..=0.95).contains(&spec.bridge_loan_funded_fraction)
        && (0.5..=30.0).contains(&spec.bridge_loan_daily_interest_bps)
        && (0.0..=200.0).contains(&spec.bridge_upfront_arrangement_fee_bps)
        && (7..=60).contains(&spec.calendar_days_from_subscription_to_listing)
        && (95.0..=200.0).contains(&spec.theoretical_unconstrained_listing_price_yuan)
        && (5.0..=5000.0).contains(&spec.secondary_market_depth_million_yuan_per_100bps)
        && (10.0..=500.0).contains(&spec.negotiated_block_trade_discount_bps)
        && (0.0..=1.0).contains(&spec.fraction_exited_via_block_trade);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb pre listing shareholder equity bridge loan and block exit inputs".into(),
        ));
    }
    let bridge_loan_principal_million_yuan =
        spec.priority_allotment_par_million_yuan * spec.bridge_loan_funded_fraction;
    let e_own = spec.priority_allotment_par_million_yuan * (1.0 - spec.bridge_loan_funded_fraction);
    let f_bridge = (spec.bridge_upfront_arrangement_fee_bps
        + spec.bridge_loan_daily_interest_bps
            * (spec.calendar_days_from_subscription_to_listing as f64))
        / 10_000.0;
    let total_bridge_financing_cost_million_yuan = bridge_loan_principal_million_yuan * f_bridge;
    let break_even_cb_listing_price_yuan = 100.0
        * (1.0
            + total_bridge_financing_cost_million_yuan / spec.priority_allotment_par_million_yuan);
    let secondary_auction_sold_par_million_yuan =
        spec.priority_allotment_par_million_yuan * (1.0 - spec.fraction_exited_via_block_trade);
    let secondary_auction_market_impact_bps = ((secondary_auction_sold_par_million_yuan
        / spec.secondary_market_depth_million_yuan_per_100bps)
        * 100.0)
        .min(1000.0);
    let realized_secondary_exit_price_yuan = spec.theoretical_unconstrained_listing_price_yuan
        * (1.0 - secondary_auction_market_impact_bps / 10_000.0);
    let realized_block_trade_exit_price_yuan = spec.theoretical_unconstrained_listing_price_yuan
        * (1.0 - spec.negotiated_block_trade_discount_bps / 10_000.0);
    let blended_realized_exit_price_yuan = (1.0 - spec.fraction_exited_via_block_trade)
        * realized_secondary_exit_price_yuan
        + spec.fraction_exited_via_block_trade * realized_block_trade_exit_price_yuan;
    let v_gross =
        spec.priority_allotment_par_million_yuan * (blended_realized_exit_price_yuan / 100.0);
    let net_allotment_profit_after_bridge_cost_million_yuan = v_gross
        - spec.priority_allotment_par_million_yuan
        - total_bridge_financing_cost_million_yuan;
    let return_on_own_equity_capital_bps =
        (net_allotment_profit_after_bridge_cost_million_yuan / e_own.max(1e-6)) * 10_000.0;
    let s_star = (spec.negotiated_block_trade_discount_bps
        * spec.secondary_market_depth_million_yuan_per_100bps)
        / 200.0;
    let optimal_block_exit_share_fraction =
        (1.0 - s_star / spec.priority_allotment_par_million_yuan).clamp(0.0, 1.0);
    let report = CbPreListingShareholderEquityBridgeLoanAndBlockExitReport {
        bridge_loan_principal_million_yuan,
        total_bridge_financing_cost_million_yuan,
        break_even_cb_listing_price_yuan,
        secondary_auction_sold_par_million_yuan,
        secondary_auction_market_impact_bps,
        realized_secondary_exit_price_yuan,
        realized_block_trade_exit_price_yuan,
        blended_realized_exit_price_yuan,
        net_allotment_profit_after_bridge_cost_million_yuan,
        return_on_own_equity_capital_bps,
        optimal_block_exit_share_fraction,
    };
    if [
        report.bridge_loan_principal_million_yuan,
        report.total_bridge_financing_cost_million_yuan,
        report.break_even_cb_listing_price_yuan,
        report.secondary_auction_sold_par_million_yuan,
        report.secondary_auction_market_impact_bps,
        report.realized_secondary_exit_price_yuan,
        report.realized_block_trade_exit_price_yuan,
        report.blended_realized_exit_price_yuan,
        report.net_allotment_profit_after_bridge_cost_million_yuan,
        report.return_on_own_equity_capital_bps,
        report.optimal_block_exit_share_fraction,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb pre listing shareholder equity bridge loan and block exit report".into(),
        ));
    }
    Ok(report)
}

/// One-day inventory-skew and two-sided quoting scenario with supplied exchange thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationSpec {
    pub cb_mid_price_per_100: f64,
    pub net_inventory_par_million_yuan: f64,
    pub max_inventory_limit_par_million_yuan: f64,
    pub unhedged_daily_return_volatility: f64,
    pub inventory_risk_aversion_gamma: f64,
    pub order_arrival_intensity_kappa: f64,
    pub exchange_max_allowed_bid_ask_spread_bps: f64,
    pub daily_effective_quote_time_participation_ratio: f64,
    pub exchange_min_required_quote_participation_ratio: f64,
    pub expected_daily_market_making_turnover_million_yuan: f64,
    pub adverse_selection_informed_flow_cost_bps: f64,
    pub exchange_handling_fee_rebate_bps: f64,
}

impl CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationSpec {
    /// Derive the per-100 midpoint from the unified contract bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        net_inventory_par_million_yuan: f64,
        max_inventory_limit_par_million_yuan: f64,
        unhedged_daily_return_volatility: f64,
        inventory_risk_aversion_gamma: f64,
        order_arrival_intensity_kappa: f64,
        exchange_max_allowed_bid_ask_spread_bps: f64,
        daily_effective_quote_time_participation_ratio: f64,
        exchange_min_required_quote_participation_ratio: f64,
        expected_daily_market_making_turnover_million_yuan: f64,
        adverse_selection_informed_flow_cost_bps: f64,
        exchange_handling_fee_rebate_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_mid_price_per_100 = bridge.effective_dirty_price_per_100.clamp(70.0, 300.0);
        Ok(Self {
            cb_mid_price_per_100,
            net_inventory_par_million_yuan,
            max_inventory_limit_par_million_yuan,
            unhedged_daily_return_volatility,
            inventory_risk_aversion_gamma,
            order_arrival_intensity_kappa,
            exchange_max_allowed_bid_ask_spread_bps,
            daily_effective_quote_time_participation_ratio,
            exchange_min_required_quote_participation_ratio,
            expected_daily_market_making_turnover_million_yuan,
            adverse_selection_informed_flow_cost_bps,
            exchange_handling_fee_rebate_bps,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationReport {
    pub inventory_utilization_ratio: f64,
    pub reservation_mid_price_skew_bps: f64,
    pub reservation_mid_price_per_100: f64,
    pub unconstrained_optimal_spread_bps: f64,
    pub effective_quoted_spread_bps: f64,
    pub quoted_bid_price_per_100: f64,
    pub quoted_ask_price_per_100: f64,
    pub daily_gross_spread_and_rebate_revenue_yuan: f64,
    pub daily_inventory_and_adverse_selection_cost_yuan: f64,
    pub expected_daily_net_market_making_pnl_yuan: f64,
    pub qualifies_for_exchange_fee_rebate_tier: bool,
    pub triggers_spread_cap_binding_or_exemption_request: bool,
}

/// Evaluate the supplied Avellaneda-Stoikov inventory and fee-rebate approximation.
/// Participation alone determines the modeled rebate; the exemption flag is a risk
/// signal, not an exchange approval or a simulation of quote size and limit locks.
pub fn evaluate_cb_securities_firm_market_maker_inventory_spread_and_quote_obligation(
    spec: &CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationSpec,
) -> Result<
    CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationReport,
    crate::errors::CcbError,
> {
    let domains = [
        (spec.cb_mid_price_per_100, 50.0, 500.0),
        (spec.max_inventory_limit_par_million_yuan, 5.0, 5_000.0),
        (
            spec.net_inventory_par_million_yuan,
            -spec.max_inventory_limit_par_million_yuan,
            spec.max_inventory_limit_par_million_yuan,
        ),
        (spec.unhedged_daily_return_volatility, 0.001, 0.10),
        (spec.inventory_risk_aversion_gamma, 0.1, 50.0),
        (spec.order_arrival_intensity_kappa, 1.0, 500.0),
        (spec.exchange_max_allowed_bid_ask_spread_bps, 5.0, 200.0),
        (
            spec.daily_effective_quote_time_participation_ratio,
            0.0,
            1.0,
        ),
        (
            spec.exchange_min_required_quote_participation_ratio,
            0.50,
            0.95,
        ),
        (
            spec.expected_daily_market_making_turnover_million_yuan,
            1.0,
            10_000.0,
        ),
        (spec.adverse_selection_informed_flow_cost_bps, 0.0, 100.0),
        (spec.exchange_handling_fee_rebate_bps, 0.0, 20.0),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB market-maker inventory and quote obligation specification".into(),
        ));
    }
    let inventory_utilization_ratio =
        spec.net_inventory_par_million_yuan / spec.max_inventory_limit_par_million_yuan;
    let daily_var = spec.unhedged_daily_return_volatility * spec.unhedged_daily_return_volatility;
    let reservation_mid_price_skew_bps =
        -10_000.0 * inventory_utilization_ratio * spec.inventory_risk_aversion_gamma * daily_var;
    let reservation_mid_price_per_100 =
        (spec.cb_mid_price_per_100 * (1.0 + reservation_mid_price_skew_bps * 1e-4)).max(1.0);
    let liquidity_component_bps = 10_000.0
        * (2.0 / spec.inventory_risk_aversion_gamma)
        * (1.0 + spec.inventory_risk_aversion_gamma / spec.order_arrival_intensity_kappa).ln();
    let unconstrained_optimal_spread_bps =
        10_000.0 * spec.inventory_risk_aversion_gamma * daily_var
            + liquidity_component_bps
            + spec.adverse_selection_informed_flow_cost_bps;
    let effective_quoted_spread_bps =
        unconstrained_optimal_spread_bps.min(spec.exchange_max_allowed_bid_ask_spread_bps);
    let half_spread_price = spec.cb_mid_price_per_100 * 0.5 * (effective_quoted_spread_bps * 1e-4);
    let quoted_bid_price_per_100 = (reservation_mid_price_per_100 - half_spread_price).max(0.01);
    let quoted_ask_price_per_100 = reservation_mid_price_per_100 + half_spread_price;
    let qualifies_for_exchange_fee_rebate_tier = spec
        .daily_effective_quote_time_participation_ratio
        >= spec.exchange_min_required_quote_participation_ratio;
    let effective_rebate_bps = if qualifies_for_exchange_fee_rebate_tier {
        spec.exchange_handling_fee_rebate_bps
    } else {
        0.0
    };
    let daily_gross_spread_and_rebate_revenue_yuan = spec
        .expected_daily_market_making_turnover_million_yuan
        * 1_000_000.0
        * ((0.5 * effective_quoted_spread_bps + effective_rebate_bps) * 1e-4);
    let inventory_market_value_yuan = spec.net_inventory_par_million_yuan.abs()
        * (spec.cb_mid_price_per_100 / 100.0)
        * 1_000_000.0;
    let daily_inventory_risk_charge_yuan =
        0.5 * spec.inventory_risk_aversion_gamma * daily_var * inventory_market_value_yuan;
    let daily_adverse_selection_yuan = spec.expected_daily_market_making_turnover_million_yuan
        * 1_000_000.0
        * (spec.adverse_selection_informed_flow_cost_bps * 1e-4);
    let daily_inventory_and_adverse_selection_cost_yuan =
        daily_inventory_risk_charge_yuan + daily_adverse_selection_yuan;
    let expected_daily_net_market_making_pnl_yuan = daily_gross_spread_and_rebate_revenue_yuan
        - daily_inventory_and_adverse_selection_cost_yuan;
    let triggers_spread_cap_binding_or_exemption_request = unconstrained_optimal_spread_bps
        > spec.exchange_max_allowed_bid_ask_spread_bps
        || inventory_utilization_ratio.abs() >= 0.90;
    let report = CbSecuritiesFirmMarketMakerInventorySpreadAndQuoteObligationReport {
        inventory_utilization_ratio,
        reservation_mid_price_skew_bps,
        reservation_mid_price_per_100,
        unconstrained_optimal_spread_bps,
        effective_quoted_spread_bps,
        quoted_bid_price_per_100,
        quoted_ask_price_per_100,
        daily_gross_spread_and_rebate_revenue_yuan,
        daily_inventory_and_adverse_selection_cost_yuan,
        expected_daily_net_market_making_pnl_yuan,
        qualifies_for_exchange_fee_rebate_tier,
        triggers_spread_cap_binding_or_exemption_request,
    };
    if [
        report.inventory_utilization_ratio,
        report.reservation_mid_price_skew_bps,
        report.reservation_mid_price_per_100,
        report.unconstrained_optimal_spread_bps,
        report.effective_quoted_spread_bps,
        report.quoted_bid_price_per_100,
        report.quoted_ask_price_per_100,
        report.daily_gross_spread_and_rebate_revenue_yuan,
        report.daily_inventory_and_adverse_selection_cost_yuan,
        report.expected_daily_net_market_making_pnl_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB market-maker inventory and quote obligation result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// End-of-day inventory, speculative premium decay and overnight tail budget.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossDayTPlus0CarryOvernightGapRiskAndPositionSizingSpec {
    pub eod_cb_dirty_price_per_100: f64,
    pub eod_parity_per_100: f64,
    pub cb_effective_delta: f64,
    pub expected_overnight_stock_drift_bps: f64,
    pub overnight_stock_gap_volatility_daily: f64,
    pub intraday_speculative_premium_overhang_per_100: f64,
    pub overnight_premium_collapse_decay_fraction: f64,
    pub round_trip_t_plus_0_execution_slippage_bps: f64,
    pub risk_aversion_tail_loss_limit_per_100_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossDayTPlus0CarryOvernightGapRiskAndPositionSizingReport {
    pub eod_conversion_premium_per_100_yuan: f64,
    pub expected_overnight_premium_collapse_loss_yuan: f64,
    pub expected_overnight_net_carry_pnl_per_100_yuan: f64,
    pub overnight_99pct_tail_gap_loss_per_100_yuan: f64,
    pub eod_flattening_execution_cost_per_100_yuan: f64,
    pub net_economic_edge_of_overnight_carry_yuan: f64,
    pub optimal_overnight_retention_fraction: f64,
    pub recommended_eod_position_trim_fraction: f64,
}

impl CbCrossDayTPlus0CarryOvernightGapRiskAndPositionSizingSpec {
    /// Build a validated carry scenario using the market's annualized equity volatility.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let eod_cb_dirty_price_per_100 = bridge.effective_dirty_price_per_100.clamp(70.0, 350.0);
        let eod_parity_per_100 = bridge.parity_per_100.clamp(30.0, 320.0);
        let excess_prem = (eod_cb_dirty_price_per_100 - eod_parity_per_100).max(0.0);
        let volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .ok_or_else(|| {
                crate::errors::CcbError::InvalidMarketData(
                    "equity volatility is required for the overnight carry scenario".into(),
                )
            })?
            .flat_volatility;
        if !volatility.is_finite() || volatility < 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "overnight carry equity volatility must be finite and non-negative".into(),
            ));
        }
        let overnight_stock_gap_volatility_daily =
            (volatility / (242.0_f64).sqrt() * 0.65).clamp(0.005, 0.08);
        let spec = Self {
            eod_cb_dirty_price_per_100,
            eod_parity_per_100,
            cb_effective_delta: 0.62,
            expected_overnight_stock_drift_bps: 8.0,
            overnight_stock_gap_volatility_daily,
            intraday_speculative_premium_overhang_per_100: (excess_prem * 0.25).clamp(0.0, 80.0),
            overnight_premium_collapse_decay_fraction: 0.35,
            round_trip_t_plus_0_execution_slippage_bps: 15.0,
            risk_aversion_tail_loss_limit_per_100_yuan: 4.50,
        };
        let _ = evaluate_cb_cross_day_t_plus_0_carry_overnight_gap_risk_and_position_sizing(&spec)?;
        Ok(spec)
    }
}

/// Compare carry with flattening, then cap positive-edge retention by the tail budget.
/// The tail proxy is a Gaussian gap quantile plus deterministic premium decay.
pub fn evaluate_cb_cross_day_t_plus_0_carry_overnight_gap_risk_and_position_sizing(
    spec: &CbCrossDayTPlus0CarryOvernightGapRiskAndPositionSizingSpec,
) -> Result<CbCrossDayTPlus0CarryOvernightGapRiskAndPositionSizingReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.eod_cb_dirty_price_per_100,
        spec.eod_parity_per_100,
        spec.cb_effective_delta,
        spec.expected_overnight_stock_drift_bps,
        spec.overnight_stock_gap_volatility_daily,
        spec.intraday_speculative_premium_overhang_per_100,
        spec.overnight_premium_collapse_decay_fraction,
        spec.round_trip_t_plus_0_execution_slippage_bps,
        spec.risk_aversion_tail_loss_limit_per_100_yuan,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-day T+0 carry overnight gap risk spec contains non-finite values".into(),
        ));
    }
    if !(50.0..=500.0).contains(&spec.eod_cb_dirty_price_per_100)
        || !(20.0..=500.0).contains(&spec.eod_parity_per_100)
        || !(0.01..=1.20).contains(&spec.cb_effective_delta)
        || !(-500.0..=500.0).contains(&spec.expected_overnight_stock_drift_bps)
        || !(0.002..=0.12).contains(&spec.overnight_stock_gap_volatility_daily)
        || !(0.0..=200.0).contains(&spec.intraday_speculative_premium_overhang_per_100)
        || !(0.0..=1.0).contains(&spec.overnight_premium_collapse_decay_fraction)
        || !(1.0..=150.0).contains(&spec.round_trip_t_plus_0_execution_slippage_bps)
        || !(0.5..=50.0).contains(&spec.risk_aversion_tail_loss_limit_per_100_yuan)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-day T+0 carry overnight gap risk spec failed domain validation".into(),
        ));
    }

    let eod_conversion_premium_per_100_yuan =
        spec.eod_cb_dirty_price_per_100 - spec.eod_parity_per_100;
    let expected_overnight_premium_collapse_loss_yuan = spec
        .intraday_speculative_premium_overhang_per_100
        * spec.overnight_premium_collapse_decay_fraction;
    let expected_parity_drift_yuan = spec.eod_parity_per_100
        * spec.cb_effective_delta
        * (spec.expected_overnight_stock_drift_bps / 10_000.0);
    let expected_overnight_net_carry_pnl_per_100_yuan =
        expected_parity_drift_yuan - expected_overnight_premium_collapse_loss_yuan;
    let z_99 = 2.326_347_874_040_840_8;
    let parity_99pct_gap_loss_yuan = spec.eod_parity_per_100
        * spec.cb_effective_delta
        * z_99
        * spec.overnight_stock_gap_volatility_daily;
    let overnight_99pct_tail_gap_loss_per_100_yuan =
        parity_99pct_gap_loss_yuan + expected_overnight_premium_collapse_loss_yuan;
    let eod_flattening_execution_cost_per_100_yuan = spec.eod_cb_dirty_price_per_100
        * (spec.round_trip_t_plus_0_execution_slippage_bps / 10_000.0);
    let net_economic_edge_of_overnight_carry_yuan =
        expected_overnight_net_carry_pnl_per_100_yuan + eod_flattening_execution_cost_per_100_yuan;

    let tail_budget_cap_fraction = (spec.risk_aversion_tail_loss_limit_per_100_yuan
        / overnight_99pct_tail_gap_loss_per_100_yuan.max(0.01))
    .clamp(0.0, 1.0);
    let optimal_overnight_retention_fraction = if net_economic_edge_of_overnight_carry_yuan <= 0.0 {
        0.0
    } else {
        tail_budget_cap_fraction
    };
    let recommended_eod_position_trim_fraction = 1.0 - optimal_overnight_retention_fraction;

    let report = CbCrossDayTPlus0CarryOvernightGapRiskAndPositionSizingReport {
        eod_conversion_premium_per_100_yuan,
        expected_overnight_premium_collapse_loss_yuan,
        expected_overnight_net_carry_pnl_per_100_yuan,
        overnight_99pct_tail_gap_loss_per_100_yuan,
        eod_flattening_execution_cost_per_100_yuan,
        net_economic_edge_of_overnight_carry_yuan,
        optimal_overnight_retention_fraction,
        recommended_eod_position_trim_fraction,
    };
    let report_fields = [
        report.eod_conversion_premium_per_100_yuan,
        report.expected_overnight_premium_collapse_loss_yuan,
        report.expected_overnight_net_carry_pnl_per_100_yuan,
        report.overnight_99pct_tail_gap_loss_per_100_yuan,
        report.eod_flattening_execution_cost_per_100_yuan,
        report.net_economic_edge_of_overnight_carry_yuan,
        report.optimal_overnight_retention_fraction,
        report.recommended_eod_position_trim_fraction,
    ];
    if !all_finite(&report_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-day T+0 carry overnight gap risk report contains non-finite outputs".into(),
        ));
    }
    Ok(report)
}

/// Buy-side ten-level book/iceberg execution scenario. Cancellation thresholds
/// and differential fee coefficients are modeling conventions, not a statement
/// of current exchange fee rules. The mid-price is validated context only.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayLevel2OrderBookImbalanceAndHiddenIcebergSweepExecutionSpec {
    pub cb_mid_price_per_100: f64,
    pub bid_ask_spread_bps: f64,
    pub top10_visible_bid_depth_lots: f64,
    pub top10_visible_ask_depth_lots: f64,
    pub estimated_hidden_iceberg_replenishment_ratio: f64,
    pub target_parent_order_lots: f64,
    pub planned_child_order_slices: usize,
    pub account_intraday_order_cancellation_rate: f64,
    pub exchange_cancellation_fee_surcharge_threshold: f64,
    pub intraday_short_term_alpha_decay_bps_per_slice: f64,
}

impl CbIntradayLevel2OrderBookImbalanceAndHiddenIcebergSweepExecutionSpec {
    /// Use the bounded effective dirty quote as a mid-price proxy. Depth, spread,
    /// iceberg, order, cancellation and alpha inputs are illustrative defaults,
    /// not a live order book or verified exchange fee schedule.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            cb_mid_price_per_100: bridge.effective_dirty_price_per_100.clamp(60.0, 500.0),
            bid_ask_spread_bps: 5.0,
            top10_visible_bid_depth_lots: 3_000.0,
            top10_visible_ask_depth_lots: 1_000.0,
            estimated_hidden_iceberg_replenishment_ratio: 0.50,
            target_parent_order_lots: 4_000.0,
            planned_child_order_slices: 8,
            account_intraday_order_cancellation_rate: 0.20,
            exchange_cancellation_fee_surcharge_threshold: 0.50,
            intraday_short_term_alpha_decay_bps_per_slice: 0.50,
        };
        let _ =
            evaluate_cb_intraday_level2_order_book_imbalance_and_hidden_iceberg_sweep_execution(
                &spec,
            )?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIntradayLevel2OrderBookImbalanceAndHiddenIcebergSweepExecutionReport {
    pub top10_order_book_imbalance_ratio: f64,
    pub effective_liquidity_depth_with_iceberg_lots: f64,
    pub immediate_sweep_book_walk_slippage_bps: f64,
    pub sliced_execution_temporary_impact_bps: f64,
    pub sliced_execution_alpha_decay_cost_bps: f64,
    pub breaches_exchange_programmatic_cancellation_redline: bool,
    pub programmatic_differential_fee_surcharge_bps: f64,
    pub total_sliced_execution_implementation_shortfall_bps: f64,
    pub recommends_sliced_twap_over_immediate_sweep: bool,
}

/// Compare the caller's slice count against an immediate sweep, charging both
/// alternatives the same account-level surcharge. This does not optimize slices.
pub fn evaluate_cb_intraday_level2_order_book_imbalance_and_hidden_iceberg_sweep_execution(
    spec: &CbIntradayLevel2OrderBookImbalanceAndHiddenIcebergSweepExecutionSpec,
) -> Result<
    CbIntradayLevel2OrderBookImbalanceAndHiddenIcebergSweepExecutionReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB intraday Level-2 order book imbalance and iceberg sweep input is invalid".into(),
        )
    };
    let valid = [
        spec.cb_mid_price_per_100,
        spec.bid_ask_spread_bps,
        spec.top10_visible_bid_depth_lots,
        spec.top10_visible_ask_depth_lots,
        spec.estimated_hidden_iceberg_replenishment_ratio,
        spec.target_parent_order_lots,
        spec.account_intraday_order_cancellation_rate,
        spec.exchange_cancellation_fee_surcharge_threshold,
        spec.intraday_short_term_alpha_decay_bps_per_slice,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (60.0..=500.0).contains(&spec.cb_mid_price_per_100)
        && (0.5..=150.0).contains(&spec.bid_ask_spread_bps)
        && (10.0..=500_000.0).contains(&spec.top10_visible_bid_depth_lots)
        && (10.0..=500_000.0).contains(&spec.top10_visible_ask_depth_lots)
        && (0.0..=2.0).contains(&spec.estimated_hidden_iceberg_replenishment_ratio)
        && (10.0..=200_000.0).contains(&spec.target_parent_order_lots)
        && (1..=100).contains(&spec.planned_child_order_slices)
        && (0.0..=0.99).contains(&spec.account_intraday_order_cancellation_rate)
        && (0.30..=0.80).contains(&spec.exchange_cancellation_fee_surcharge_threshold)
        && (0.0..=30.0).contains(&spec.intraday_short_term_alpha_decay_bps_per_slice);
    if !valid {
        return Err(invalid());
    }

    let total_visible_depth = spec.top10_visible_bid_depth_lots + spec.top10_visible_ask_depth_lots;
    let top10_order_book_imbalance_ratio = (spec.top10_visible_bid_depth_lots
        - spec.top10_visible_ask_depth_lots)
        / total_visible_depth;
    let effective_liquidity_depth_with_iceberg_lots = spec.top10_visible_ask_depth_lots
        * (1.0 + spec.estimated_hidden_iceberg_replenishment_ratio);
    let sweep_depth_multiple =
        spec.target_parent_order_lots / effective_liquidity_depth_with_iceberg_lots;
    let immediate_sweep_book_walk_slippage_bps =
        0.5 * spec.bid_ask_spread_bps + 42.0 * sweep_depth_multiple.powf(1.25);
    let slice_count_f64 = spec.planned_child_order_slices as f64;
    let per_slice_depth_multiple = sweep_depth_multiple / slice_count_f64;
    let sliced_execution_temporary_impact_bps =
        0.5 * spec.bid_ask_spread_bps + 24.0 * per_slice_depth_multiple.sqrt();
    let sliced_execution_alpha_decay_cost_bps = (slice_count_f64 - 1.0)
        * spec.intraday_short_term_alpha_decay_bps_per_slice
        * (1.0 + 0.5 * top10_order_book_imbalance_ratio.max(0.0));
    let breaches_exchange_programmatic_cancellation_redline = spec
        .account_intraday_order_cancellation_rate
        >= spec.exchange_cancellation_fee_surcharge_threshold;
    let programmatic_differential_fee_surcharge_bps =
        if breaches_exchange_programmatic_cancellation_redline {
            3.5 + 15.0
                * (spec.account_intraday_order_cancellation_rate
                    - spec.exchange_cancellation_fee_surcharge_threshold)
        } else {
            0.0
        };
    let total_sliced_execution_implementation_shortfall_bps = sliced_execution_temporary_impact_bps
        + sliced_execution_alpha_decay_cost_bps
        + programmatic_differential_fee_surcharge_bps;
    let recommends_sliced_twap_over_immediate_sweep =
        total_sliced_execution_implementation_shortfall_bps
            < immediate_sweep_book_walk_slippage_bps + programmatic_differential_fee_surcharge_bps;
    let report = CbIntradayLevel2OrderBookImbalanceAndHiddenIcebergSweepExecutionReport {
        top10_order_book_imbalance_ratio,
        effective_liquidity_depth_with_iceberg_lots,
        immediate_sweep_book_walk_slippage_bps,
        sliced_execution_temporary_impact_bps,
        sliced_execution_alpha_decay_cost_bps,
        breaches_exchange_programmatic_cancellation_redline,
        programmatic_differential_fee_surcharge_bps,
        total_sliced_execution_implementation_shortfall_bps,
        recommends_sliced_twap_over_immediate_sweep,
    };
    if ![
        report.top10_order_book_imbalance_ratio,
        report.effective_liquidity_depth_with_iceberg_lots,
        report.immediate_sweep_book_walk_slippage_bps,
        report.sliced_execution_temporary_impact_bps,
        report.sliced_execution_alpha_decay_cost_bps,
        report.programmatic_differential_fee_surcharge_bps,
        report.total_sliced_execution_implementation_shortfall_bps,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Meeting and waiver scenario with affiliated holders excluded from voting.
/// Quorum, consent economics and fallback payout are supplied assumptions, not
/// a legal determination that a particular meeting or resolution is effective.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub affiliated_holder_par_fraction: f64,
    pub institutional_non_affiliated_par_fraction: f64,
    pub institutional_attendance_rate: f64,
    pub baseline_retail_attendance_rate: f64,
    pub proxy_solicitation_retail_turnout_boost: f64,
    pub consent_fee_per_100_yuan: f64,
    pub baseline_institutional_yes_rate: f64,
    pub consent_fee_yes_sensitivity_per_yuan: f64,
    pub retail_yes_rate: f64,
    pub statutory_quorum_voting_par_ratio: f64,
    pub post_waiver_continuation_value_per_100: f64,
    pub put_fallback_payout_per_100: f64,
}

impl CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverSpec {
    /// Use bounded principal and dirty value as scenario proxies. The principal
    /// mapping is not a conversion of per-unit face into aggregate million yuan.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        affiliated_holder_par_fraction: f64,
        institutional_non_affiliated_par_fraction: f64,
        institutional_attendance_rate: f64,
        baseline_retail_attendance_rate: f64,
        proxy_solicitation_retail_turnout_boost: f64,
        consent_fee_per_100_yuan: f64,
        baseline_institutional_yes_rate: f64,
        consent_fee_yes_sensitivity_per_yuan: f64,
        retail_yes_rate: f64,
        statutory_quorum_voting_par_ratio: f64,
        put_fallback_payout_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 100_000.0),
            affiliated_holder_par_fraction,
            institutional_non_affiliated_par_fraction,
            institutional_attendance_rate,
            baseline_retail_attendance_rate,
            proxy_solicitation_retail_turnout_boost,
            consent_fee_per_100_yuan,
            baseline_institutional_yes_rate,
            consent_fee_yes_sensitivity_per_yuan,
            retail_yes_rate,
            statutory_quorum_voting_par_ratio,
            post_waiver_continuation_value_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(50.0, 250.0),
            put_fallback_payout_per_100,
        };
        evaluate_cb_bondholder_meeting_quorum_proxy_solicitation_and_covenant_waiver(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverReport {
    pub eligible_non_affiliated_voting_par_million_yuan: f64,
    pub attending_voting_par_million_yuan: f64,
    pub attending_quorum_ratio: f64,
    pub satisfies_meeting_quorum: bool,
    pub affirmative_voting_par_million_yuan: f64,
    pub affirmative_share_of_attending_par: f64,
    pub resolution_passes_two_thirds_supermajority: bool,
    pub issuer_total_consent_fee_cost_million_yuan: f64,
    pub resolved_bondholder_value_per_100: f64,
}

/// Apply the eligible-par quorum and two-thirds attending-par resolution tests.
/// Successful consent fees are charged only on affirmative par; the resolved
/// value is the prescribed continuation-plus-fee scenario, not a holder average.
pub fn evaluate_cb_bondholder_meeting_quorum_proxy_solicitation_and_covenant_waiver(
    spec: &CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverSpec,
) -> Result<
    CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB bondholder meeting quorum, proxy solicitation, and covenant waiver input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.outstanding_cb_par_million_yuan,
        spec.affiliated_holder_par_fraction,
        spec.institutional_non_affiliated_par_fraction,
        spec.institutional_attendance_rate,
        spec.baseline_retail_attendance_rate,
        spec.proxy_solicitation_retail_turnout_boost,
        spec.consent_fee_per_100_yuan,
        spec.baseline_institutional_yes_rate,
        spec.consent_fee_yes_sensitivity_per_yuan,
        spec.retail_yes_rate,
        spec.statutory_quorum_voting_par_ratio,
        spec.post_waiver_continuation_value_per_100,
        spec.put_fallback_payout_per_100,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (10.0..=100_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (0.0..=0.80).contains(&spec.affiliated_holder_par_fraction)
        && (0.0..=1.0).contains(&spec.institutional_non_affiliated_par_fraction)
        && spec.affiliated_holder_par_fraction + spec.institutional_non_affiliated_par_fraction
            <= 1.0 + 1e-12
        && spec.institutional_attendance_rate > 0.0
        && spec.institutional_attendance_rate <= 1.0
        && (0.0..=1.0).contains(&spec.baseline_retail_attendance_rate)
        && (0.0..=0.60).contains(&spec.proxy_solicitation_retail_turnout_boost)
        && (0.0..=5.0).contains(&spec.consent_fee_per_100_yuan)
        && (0.0..=1.0).contains(&spec.baseline_institutional_yes_rate)
        && (0.0..=0.30).contains(&spec.consent_fee_yes_sensitivity_per_yuan)
        && (0.0..=1.0).contains(&spec.retail_yes_rate)
        && (0.30..=0.80).contains(&spec.statutory_quorum_voting_par_ratio)
        && (50.0..=250.0).contains(&spec.post_waiver_continuation_value_per_100)
        && (95.0..=115.0).contains(&spec.put_fallback_payout_per_100);
    if !valid {
        return Err(invalid());
    }

    let retail_non_affiliated_par_fraction = (1.0
        - spec.affiliated_holder_par_fraction
        - spec.institutional_non_affiliated_par_fraction)
        .max(0.0);
    let eligible_non_affiliated_voting_par_million_yuan =
        spec.outstanding_cb_par_million_yuan * (1.0 - spec.affiliated_holder_par_fraction);
    let effective_retail_attendance_rate = (spec.baseline_retail_attendance_rate
        + spec.proxy_solicitation_retail_turnout_boost)
        .clamp(0.0, 1.0);
    let inst_attending_par = spec.outstanding_cb_par_million_yuan
        * spec.institutional_non_affiliated_par_fraction
        * spec.institutional_attendance_rate;
    let retail_attending_par = spec.outstanding_cb_par_million_yuan
        * retail_non_affiliated_par_fraction
        * effective_retail_attendance_rate;
    let attending_voting_par_million_yuan = inst_attending_par + retail_attending_par;
    let attending_quorum_ratio = (attending_voting_par_million_yuan
        / eligible_non_affiliated_voting_par_million_yuan)
        .clamp(0.0, 1.0);
    let satisfies_meeting_quorum =
        attending_quorum_ratio >= spec.statutory_quorum_voting_par_ratio - 1e-12;

    let effective_inst_yes_rate = (spec.baseline_institutional_yes_rate
        + spec.consent_fee_per_100_yuan * spec.consent_fee_yes_sensitivity_per_yuan)
        .clamp(0.0, 1.0);
    let affirmative_voting_par_million_yuan =
        inst_attending_par * effective_inst_yes_rate + retail_attending_par * spec.retail_yes_rate;
    let affirmative_share_of_attending_par = if attending_voting_par_million_yuan > 1e-12 {
        (affirmative_voting_par_million_yuan / attending_voting_par_million_yuan).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let resolution_passes_two_thirds_supermajority =
        satisfies_meeting_quorum && affirmative_share_of_attending_par >= (2.0 / 3.0) - 1e-12;
    let issuer_total_consent_fee_cost_million_yuan = if resolution_passes_two_thirds_supermajority {
        affirmative_voting_par_million_yuan * (spec.consent_fee_per_100_yuan / 100.0)
    } else {
        0.0
    };
    let resolved_bondholder_value_per_100 = if resolution_passes_two_thirds_supermajority {
        spec.post_waiver_continuation_value_per_100 + spec.consent_fee_per_100_yuan
    } else {
        spec.put_fallback_payout_per_100
    };

    let report = CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverReport {
        eligible_non_affiliated_voting_par_million_yuan,
        attending_voting_par_million_yuan,
        attending_quorum_ratio,
        satisfies_meeting_quorum,
        affirmative_voting_par_million_yuan,
        affirmative_share_of_attending_par,
        resolution_passes_two_thirds_supermajority,
        issuer_total_consent_fee_cost_million_yuan,
        resolved_bondholder_value_per_100,
    };
    if ![
        report.eligible_non_affiliated_voting_par_million_yuan,
        report.attending_voting_par_million_yuan,
        report.attending_quorum_ratio,
        report.affirmative_voting_par_million_yuan,
        report.affirmative_share_of_attending_par,
        report.issuer_total_consent_fee_cost_million_yuan,
        report.resolved_bondholder_value_per_100,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Margin-account stress scenario for a collateral-rate cut or directory exit.
/// The supplied maintenance threshold and effective collateral adjustment are
/// modeling assumptions, not a determination of current exchange/broker rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub margin_accounts_cb_holding_mv_million_yuan: f64,
    pub margin_accounts_other_collateral_mv_million_yuan: f64,
    pub margin_accounts_total_debit_liability_million_yuan: f64,
    pub pre_cut_cb_collateral_conversion_rate: f64,
    pub post_cut_cb_collateral_conversion_rate: f64,
    pub statutory_maintenance_guarantee_ratio: f64,
    pub shortfall_forced_cb_liquidation_fraction: f64,
    pub cb_average_daily_turnover_million_yuan: f64,
    pub deleveraging_price_impact_coeff_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindReport {
    pub lost_margin_collateral_capacity_million_yuan: f64,
    pub gross_maintenance_guarantee_ratio: f64,
    pub post_cut_effective_maintenance_ratio: f64,
    pub triggers_margin_call_cure_requirement: bool,
    pub required_margin_cure_notional_million_yuan: f64,
    pub forced_cb_deleveraging_sell_flow_million_yuan: f64,
    pub forced_sell_flow_to_adv_ratio: f64,
    pub expected_deleveraging_price_drop_bps: f64,
    pub post_deleveraging_cb_dirty_price_per_100: f64,
}

/// Evaluate lost capacity and a capped square-root-impact unwind. Capacity loss
/// can drive sales even without a margin call; the post-sale mark is floored at
/// 50 per 100 par and is not a recursive account liquidation simulation.
pub fn evaluate_cb_margin_trading_collateral_directory_exclusion_and_leveraged_unwind(
    spec: &CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindSpec,
) -> Result<
    CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB margin trading collateral directory exclusion and leveraged unwind input is invalid"
                .into(),
        )
    };
    if [
        spec.current_cb_dirty_price_per_100,
        spec.margin_accounts_cb_holding_mv_million_yuan,
        spec.margin_accounts_other_collateral_mv_million_yuan,
        spec.margin_accounts_total_debit_liability_million_yuan,
        spec.pre_cut_cb_collateral_conversion_rate,
        spec.post_cut_cb_collateral_conversion_rate,
        spec.statutory_maintenance_guarantee_ratio,
        spec.shortfall_forced_cb_liquidation_fraction,
        spec.cb_average_daily_turnover_million_yuan,
        spec.deleveraging_price_impact_coeff_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(80.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        || !(spec.margin_accounts_cb_holding_mv_million_yuan > 0.0
            && spec.margin_accounts_cb_holding_mv_million_yuan <= 20_000.0)
        || !(0.0..=100_000.0).contains(&spec.margin_accounts_other_collateral_mv_million_yuan)
        || !(spec.margin_accounts_total_debit_liability_million_yuan > 0.0
            && spec.margin_accounts_total_debit_liability_million_yuan <= 100_000.0)
        || !(spec.pre_cut_cb_collateral_conversion_rate > 0.0
            && spec.pre_cut_cb_collateral_conversion_rate <= 0.80)
        || !(0.0..=spec.pre_cut_cb_collateral_conversion_rate)
            .contains(&spec.post_cut_cb_collateral_conversion_rate)
        || !(1.10..=1.60).contains(&spec.statutory_maintenance_guarantee_ratio)
        || !(0.0..=1.0).contains(&spec.shortfall_forced_cb_liquidation_fraction)
        || !(spec.cb_average_daily_turnover_million_yuan > 0.0
            && spec.cb_average_daily_turnover_million_yuan <= 50_000.0)
        || !(5.0..=500.0).contains(&spec.deleveraging_price_impact_coeff_bps)
    {
        return Err(invalid());
    }

    let rate_cut =
        spec.pre_cut_cb_collateral_conversion_rate - spec.post_cut_cb_collateral_conversion_rate;
    let lost_margin_collateral_capacity_million_yuan =
        spec.margin_accounts_cb_holding_mv_million_yuan * rate_cut;
    let gross_maintenance_guarantee_ratio = (spec.margin_accounts_cb_holding_mv_million_yuan
        + spec.margin_accounts_other_collateral_mv_million_yuan)
        / spec.margin_accounts_total_debit_liability_million_yuan;
    let effective_collateral_after_cut = spec.margin_accounts_other_collateral_mv_million_yuan
        + spec.margin_accounts_cb_holding_mv_million_yuan * (1.0 - rate_cut);
    let post_cut_effective_maintenance_ratio =
        effective_collateral_after_cut / spec.margin_accounts_total_debit_liability_million_yuan;
    let triggers_margin_call_cure_requirement =
        post_cut_effective_maintenance_ratio < spec.statutory_maintenance_guarantee_ratio - 1e-12;
    let target_effective_collateral = spec.margin_accounts_total_debit_liability_million_yuan
        * spec.statutory_maintenance_guarantee_ratio;
    let required_margin_cure_notional_million_yuan =
        (target_effective_collateral - effective_collateral_after_cut).max(0.0);
    let forced_cb_deleveraging_sell_flow_million_yuan = (required_margin_cure_notional_million_yuan
        .max(lost_margin_collateral_capacity_million_yuan)
        * spec.shortfall_forced_cb_liquidation_fraction)
        .min(spec.margin_accounts_cb_holding_mv_million_yuan);
    let forced_sell_flow_to_adv_ratio =
        forced_cb_deleveraging_sell_flow_million_yuan / spec.cb_average_daily_turnover_million_yuan;
    let expected_deleveraging_price_drop_bps =
        spec.deleveraging_price_impact_coeff_bps * forced_sell_flow_to_adv_ratio.sqrt();
    let post_deleveraging_cb_dirty_price_per_100 = (spec.current_cb_dirty_price_per_100
        * (1.0 - expected_deleveraging_price_drop_bps * 1e-4))
        .max(50.0);
    let report = CbMarginTradingCollateralDirectoryExclusionAndLeveragedUnwindReport {
        lost_margin_collateral_capacity_million_yuan,
        gross_maintenance_guarantee_ratio,
        post_cut_effective_maintenance_ratio,
        triggers_margin_call_cure_requirement,
        required_margin_cure_notional_million_yuan,
        forced_cb_deleveraging_sell_flow_million_yuan,
        forced_sell_flow_to_adv_ratio,
        expected_deleveraging_price_drop_bps,
        post_deleveraging_cb_dirty_price_per_100,
    };
    if [
        report.lost_margin_collateral_capacity_million_yuan,
        report.gross_maintenance_guarantee_ratio,
        report.post_cut_effective_maintenance_ratio,
        report.required_margin_cure_notional_million_yuan,
        report.forced_cb_deleveraging_sell_flow_million_yuan,
        report.forced_sell_flow_to_adv_ratio,
        report.expected_deleveraging_price_drop_bps,
        report.post_deleveraging_cb_dirty_price_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Bilateral quoting scenario with caller-supplied spread and presence duties.
/// These assumptions are not a determination of current exchange requirements.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationSpec {
    pub cb_mid_price_100: f64,
    pub cb_effective_delta: f64,
    pub underlying_stock_daily_volatility: f64,
    pub current_inventory_lots: f64,
    pub max_inventory_limit_lots: f64,
    pub inventory_risk_aversion_gamma: f64,
    pub unconstrained_optimal_spread_100: f64,
    pub exchange_max_allowed_spread_cap_100: f64,
    pub required_min_presence_time_ratio: f64,
    pub actual_presence_time_ratio: f64,
    pub daily_matched_turnover_million_cny: f64,
    pub toxic_informed_flow_share: f64,
    pub adverse_selection_loss_per_toxic_100: f64,
    pub exchange_fee_rebate_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationReport {
    pub daily_cb_price_variance_100: f64,
    pub normalized_inventory_utilization_ratio: f64,
    pub inventory_reservation_price_skew_100: f64,
    pub reservation_mid_price_100: f64,
    pub effective_quoted_spread_100: f64,
    pub spread_cap_binding_compression_100: f64,
    pub quoted_bid_price_100: f64,
    pub quoted_ask_price_100: f64,
    pub meets_exchange_presence_obligation: bool,
    pub gross_spread_capture_thousand_cny: f64,
    pub toxic_flow_adverse_selection_cost_thousand_cny: f64,
    pub earned_exchange_fee_rebate_thousand_cny: f64,
    pub net_daily_market_making_pnl_thousand_cny: f64,
}

/// Evaluate inventory-skewed quotes and spread/adverse-selection/rebate PnL.
/// Reservation prices are not clipped; extreme risk assumptions can imply a
/// negative bid and remain visible as a scenario diagnostic.
pub fn evaluate_cb_securities_firm_market_maker_bilateral_quote_inventory_and_spread_obligation(
    spec: &CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationSpec,
) -> Result<
    CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "CB securities-firm bilateral quoting inventory and spread obligation is invalid"
                .into(),
        )
    };
    if [
        spec.cb_mid_price_100,
        spec.cb_effective_delta,
        spec.underlying_stock_daily_volatility,
        spec.current_inventory_lots,
        spec.max_inventory_limit_lots,
        spec.inventory_risk_aversion_gamma,
        spec.unconstrained_optimal_spread_100,
        spec.exchange_max_allowed_spread_cap_100,
        spec.required_min_presence_time_ratio,
        spec.actual_presence_time_ratio,
        spec.daily_matched_turnover_million_cny,
        spec.toxic_informed_flow_share,
        spec.adverse_selection_loss_per_toxic_100,
        spec.exchange_fee_rebate_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.cb_mid_price_100 <= 0.0
        || !(0.0..=1.0).contains(&spec.cb_effective_delta)
        || spec.underlying_stock_daily_volatility <= 0.0
        || spec.max_inventory_limit_lots <= 0.0
        || spec.current_inventory_lots.abs() > spec.max_inventory_limit_lots
        || spec.inventory_risk_aversion_gamma <= 0.0
        || spec.unconstrained_optimal_spread_100 <= 0.0
        || spec.exchange_max_allowed_spread_cap_100 <= 0.0
        || !(0.0..=1.0).contains(&spec.required_min_presence_time_ratio)
        || spec.required_min_presence_time_ratio <= 0.0
        || !(0.0..=1.0).contains(&spec.actual_presence_time_ratio)
        || spec.daily_matched_turnover_million_cny < 0.0
        || !(0.0..=1.0).contains(&spec.toxic_informed_flow_share)
        || spec.adverse_selection_loss_per_toxic_100 < 0.0
        || spec.exchange_fee_rebate_bps < 0.0
    {
        return Err(invalid());
    }

    let daily_cb_price_variance_100 =
        (spec.cb_mid_price_100 * spec.cb_effective_delta * spec.underlying_stock_daily_volatility)
            .powi(2);
    let normalized_inventory_utilization_ratio =
        spec.current_inventory_lots / spec.max_inventory_limit_lots;
    let inventory_reservation_price_skew_100 = -normalized_inventory_utilization_ratio
        * spec.inventory_risk_aversion_gamma
        * daily_cb_price_variance_100;
    let reservation_mid_price_100 = spec.cb_mid_price_100 + inventory_reservation_price_skew_100;
    let effective_quoted_spread_100 = spec
        .unconstrained_optimal_spread_100
        .min(spec.exchange_max_allowed_spread_cap_100);
    let spread_cap_binding_compression_100 =
        (spec.unconstrained_optimal_spread_100 - spec.exchange_max_allowed_spread_cap_100).max(0.0);
    let quoted_bid_price_100 = reservation_mid_price_100 - 0.5 * effective_quoted_spread_100;
    let quoted_ask_price_100 = reservation_mid_price_100 + 0.5 * effective_quoted_spread_100;
    let meets_exchange_presence_obligation =
        spec.actual_presence_time_ratio >= spec.required_min_presence_time_ratio;
    let gross_spread_capture_thousand_cny = spec.daily_matched_turnover_million_cny
        * 1000.0
        * (0.5 * effective_quoted_spread_100 / spec.cb_mid_price_100)
        * (1.0 - spec.toxic_informed_flow_share);
    let toxic_flow_adverse_selection_cost_thousand_cny = spec.daily_matched_turnover_million_cny
        * 1000.0
        * spec.toxic_informed_flow_share
        * ((spec.adverse_selection_loss_per_toxic_100 - 0.5 * effective_quoted_spread_100)
            .max(0.0)
            / spec.cb_mid_price_100);
    let earned_exchange_fee_rebate_thousand_cny = if meets_exchange_presence_obligation {
        spec.daily_matched_turnover_million_cny * 1000.0 * (spec.exchange_fee_rebate_bps * 1e-4)
    } else {
        0.0
    };
    let net_daily_market_making_pnl_thousand_cny = gross_spread_capture_thousand_cny
        - toxic_flow_adverse_selection_cost_thousand_cny
        + earned_exchange_fee_rebate_thousand_cny;
    let report = CbSecuritiesFirmMarketMakerBilateralQuoteInventoryAndSpreadObligationReport {
        daily_cb_price_variance_100,
        normalized_inventory_utilization_ratio,
        inventory_reservation_price_skew_100,
        reservation_mid_price_100,
        effective_quoted_spread_100,
        spread_cap_binding_compression_100,
        quoted_bid_price_100,
        quoted_ask_price_100,
        meets_exchange_presence_obligation,
        gross_spread_capture_thousand_cny,
        toxic_flow_adverse_selection_cost_thousand_cny,
        earned_exchange_fee_rebate_thousand_cny,
        net_daily_market_making_pnl_thousand_cny,
    };
    if [
        report.daily_cb_price_variance_100,
        report.normalized_inventory_utilization_ratio,
        report.inventory_reservation_price_skew_100,
        report.reservation_mid_price_100,
        report.effective_quoted_spread_100,
        report.spread_cap_binding_compression_100,
        report.quoted_bid_price_100,
        report.quoted_ask_price_100,
        report.gross_spread_capture_thousand_cny,
        report.toxic_flow_adverse_selection_cost_thousand_cny,
        report.earned_exchange_fee_rebate_thousand_cny,
        report.net_daily_market_making_pnl_thousand_cny,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied DMA latency, FIFO queue decay and price-cage execution assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateSpec {
    pub cb_reference_price_100: f64,
    pub target_breakout_move_100: f64,
    pub breakout_price_velocity_100_per_sec: f64,
    pub dma_tick_to_trade_latency_ms: f64,
    pub order_submission_price_offset_100: f64,
    pub queue_decay_half_life_ms: f64,
    pub price_dispersion_noise_std_100: f64,
    pub round_trip_commission_and_slippage_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateReport {
    pub exchange_price_cage_max_offset_100: f64,
    pub exchange_price_cage_upper_limit_100: f64,
    pub latency_price_drift_100: f64,
    pub effective_arrival_price_100: f64,
    pub price_cage_headroom_at_arrival_100: f64,
    pub price_cage_order_rejection_probability: f64,
    pub fifo_queue_fill_probability: f64,
    pub effective_execution_probability: f64,
    pub uncaptured_move_due_to_latency_100: f64,
    pub expected_net_t0_alpha_per_100: f64,
}

pub fn evaluate_cb_brokerage_quantitative_dma_co_location_latency_and_price_cage_reject_rate(
    spec: &CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateSpec,
) -> Result<
    CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "DMA latency and price-cage execution inputs or results are invalid".into(),
        )
    };
    if [
        spec.cb_reference_price_100,
        spec.target_breakout_move_100,
        spec.breakout_price_velocity_100_per_sec,
        spec.dma_tick_to_trade_latency_ms,
        spec.order_submission_price_offset_100,
        spec.queue_decay_half_life_ms,
        spec.price_dispersion_noise_std_100,
        spec.round_trip_commission_and_slippage_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.cb_reference_price_100 <= 0.0
        || spec.target_breakout_move_100 <= 0.0
        || spec.breakout_price_velocity_100_per_sec <= 0.0
        || !(0.0..=5_000.0).contains(&spec.dma_tick_to_trade_latency_ms)
        || spec.dma_tick_to_trade_latency_ms <= 0.0
        || spec.order_submission_price_offset_100 < 0.0
        || spec.queue_decay_half_life_ms <= 0.0
        || spec.price_dispersion_noise_std_100 <= 0.0
        || spec.round_trip_commission_and_slippage_100 < 0.0
    {
        return Err(invalid());
    }

    let exchange_price_cage_max_offset_100 = (0.02 * spec.cb_reference_price_100).max(0.10);
    let exchange_price_cage_upper_limit_100 =
        spec.cb_reference_price_100 + exchange_price_cage_max_offset_100;
    let latency_price_drift_100 =
        spec.breakout_price_velocity_100_per_sec * (spec.dma_tick_to_trade_latency_ms / 1000.0);
    let effective_arrival_price_100 = spec.cb_reference_price_100 + latency_price_drift_100;
    let price_cage_headroom_at_arrival_100 = exchange_price_cage_max_offset_100
        - (spec.order_submission_price_offset_100 - latency_price_drift_100);
    let price_cage_order_rejection_probability = 1.0
        / (1.0 + (price_cage_headroom_at_arrival_100 / spec.price_dispersion_noise_std_100).exp());
    let fifo_queue_fill_probability = (-core::f64::consts::LN_2
        * (spec.dma_tick_to_trade_latency_ms / spec.queue_decay_half_life_ms))
        .exp();
    let effective_execution_probability =
        (1.0 - price_cage_order_rejection_probability) * fifo_queue_fill_probability;
    let uncaptured_move_due_to_latency_100 =
        spec.target_breakout_move_100.min(latency_price_drift_100);
    let remaining_move = (spec.target_breakout_move_100 - latency_price_drift_100).max(0.0);
    let expected_net_t0_alpha_per_100 = effective_execution_probability
        * (remaining_move - spec.round_trip_commission_and_slippage_100);
    let report = CbBrokerageQuantitativeDmaCoLocationLatencyAndPriceCageRejectRateReport {
        exchange_price_cage_max_offset_100,
        exchange_price_cage_upper_limit_100,
        latency_price_drift_100,
        effective_arrival_price_100,
        price_cage_headroom_at_arrival_100,
        price_cage_order_rejection_probability,
        fifo_queue_fill_probability,
        effective_execution_probability,
        uncaptured_move_due_to_latency_100,
        expected_net_t0_alpha_per_100,
    };
    if [
        report.exchange_price_cage_max_offset_100,
        report.exchange_price_cage_upper_limit_100,
        report.latency_price_drift_100,
        report.effective_arrival_price_100,
        report.price_cage_headroom_at_arrival_100,
        report.price_cage_order_rejection_probability,
        report.fifo_queue_fill_probability,
        report.effective_execution_probability,
        report.uncaptured_move_due_to_latency_100,
        report.expected_net_t0_alpha_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied cash-in-lieu, equity execution cost, and conversion-batch assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec {
    pub cb_lots_to_convert: usize,
    pub stock_spot_price_yuan: f64,
    pub effective_conversion_price_yuan: f64,
    pub cb_dirty_price_per_100: f64,
    pub odd_lot_liquidation_slippage_bps: f64,
    pub standard_equity_sell_fee_bps: f64,
    pub min_commission_floor_yuan: f64,
    pub max_batch_search_lots: usize,
}

impl CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_lots_to_convert: usize,
        odd_lot_liquidation_slippage_bps: f64,
        standard_equity_sell_fee_bps: f64,
        min_commission_floor_yuan: f64,
        max_batch_search_lots: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let effective_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let spec = Self {
            cb_lots_to_convert,
            stock_spot_price_yuan: ctx.market.spot.clamp(1.0, 500.0),
            effective_conversion_price_yuan,
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(70.0, 500.0),
            odd_lot_liquidation_slippage_bps,
            standard_equity_sell_fee_bps,
            min_commission_floor_yuan,
            max_batch_search_lots,
        };
        let _ =
            evaluate_cb_fractional_share_cash_in_lieu_and_odd_lot_conversion_optimization(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFractionalShareCashInLieuAndOddLotConversionOptimizationReport {
    pub exact_unrounded_converted_shares: f64,
    pub whole_converted_shares: usize,
    pub fractional_share_remainder: f64,
    pub csdc_cash_in_lieu_refund_yuan: f64,
    pub fractional_share_forfeited_gain_yuan: f64,
    pub board_lot_100_share_count: usize,
    pub odd_lot_remainder_shares: usize,
    pub odd_lot_execution_slippage_and_fee_drag_yuan: f64,
    pub net_realized_conversion_proceeds_per_100: f64,
    pub optimal_batch_conversion_lots: usize,
    pub friction_saved_by_optimal_batch_bps: f64,
}

/// Search the bounded batch range, retaining the smallest batch on equal costs.
pub fn evaluate_cb_fractional_share_cash_in_lieu_and_odd_lot_conversion_optimization(
    spec: &CbFractionalShareCashInLieuAndOddLotConversionOptimizationSpec,
) -> Result<CbFractionalShareCashInLieuAndOddLotConversionOptimizationReport, crate::errors::CcbError>
{
    if [
        spec.stock_spot_price_yuan,
        spec.effective_conversion_price_yuan,
        spec.cb_dirty_price_per_100,
        spec.odd_lot_liquidation_slippage_bps,
        spec.standard_equity_sell_fee_bps,
        spec.min_commission_floor_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(1..=100_000).contains(&spec.cb_lots_to_convert)
        || !(1.0..=500.0).contains(&spec.stock_spot_price_yuan)
        || !(1.0..=500.0).contains(&spec.effective_conversion_price_yuan)
        || !(70.0..=500.0).contains(&spec.cb_dirty_price_per_100)
        || !(0.0..=300.0).contains(&spec.odd_lot_liquidation_slippage_bps)
        || !(1.0..=50.0).contains(&spec.standard_equity_sell_fee_bps)
        || !(0.0..=20.0).contains(&spec.min_commission_floor_yuan)
        || !(1..=50).contains(&spec.max_batch_search_lots)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid fractional-share cash-in-lieu and odd-lot conversion inputs".into(),
        ));
    }
    struct Batch {
        raw_shares: f64,
        whole_shares: usize,
        fractional_remainder: f64,
        cash_in_lieu: f64,
        forfeited_gain: f64,
        gross_equity: f64,
        drag: f64,
        friction_per_100: f64,
    }
    let batch = |lots: usize| {
        let raw_shares = (1000.0 * lots as f64) / spec.effective_conversion_price_yuan;
        let whole_shares = raw_shares.floor() as usize;
        let fractional_remainder = raw_shares - whole_shares as f64;
        let cash_in_lieu = fractional_remainder * spec.effective_conversion_price_yuan;
        let forfeited_gain = fractional_remainder
            * (spec.stock_spot_price_yuan - spec.effective_conversion_price_yuan);
        let gross_equity = whole_shares as f64 * spec.stock_spot_price_yuan;
        let drag = (whole_shares % 100) as f64
            * spec.stock_spot_price_yuan
            * (spec.odd_lot_liquidation_slippage_bps * 1e-4)
            + spec
                .min_commission_floor_yuan
                .max(gross_equity * (spec.standard_equity_sell_fee_bps * 1e-4));
        let friction_per_100 = (forfeited_gain.max(0.0) + drag) / (10.0 * lots as f64);
        Batch {
            raw_shares,
            whole_shares,
            fractional_remainder,
            cash_in_lieu,
            forfeited_gain,
            gross_equity,
            drag,
            friction_per_100,
        }
    };
    let current = batch(spec.cb_lots_to_convert);
    let mut optimal_batch_conversion_lots = 1;
    let mut optimal_friction = batch(1).friction_per_100;
    for lots in 2..=spec.max_batch_search_lots {
        let friction = batch(lots).friction_per_100;
        if friction < optimal_friction {
            optimal_friction = friction;
            optimal_batch_conversion_lots = lots;
        }
    }
    Ok(
        CbFractionalShareCashInLieuAndOddLotConversionOptimizationReport {
            exact_unrounded_converted_shares: current.raw_shares,
            whole_converted_shares: current.whole_shares,
            fractional_share_remainder: current.fractional_remainder,
            csdc_cash_in_lieu_refund_yuan: current.cash_in_lieu,
            fractional_share_forfeited_gain_yuan: current.forfeited_gain,
            board_lot_100_share_count: current.whole_shares / 100,
            odd_lot_remainder_shares: current.whole_shares % 100,
            odd_lot_execution_slippage_and_fee_drag_yuan: current.drag,
            net_realized_conversion_proceeds_per_100: (current.gross_equity + current.cash_in_lieu
                - current.drag)
                / (10.0 * spec.cb_lots_to_convert as f64),
            optimal_batch_conversion_lots,
            friction_saved_by_optimal_batch_bps: ((current.friction_per_100 - optimal_friction)
                .max(0.0)
                / spec.cb_dirty_price_per_100)
                * 10_000.0,
        },
    )
}

/// Additive dirty-price attribution using supplied bond, option and clause inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHybridCampisiOptionGreeksAndClauseAttributionSpec {
    pub start_cb_dirty_price_per_100: f64,
    pub end_cb_dirty_price_per_100: f64,
    pub period_coupon_cash_received_per_100: f64,
    pub start_bond_floor_per_100: f64,
    pub bond_floor_pull_to_par_yield_annual: f64,
    pub bond_floor_modified_duration_years: f64,
    pub holding_period_years: f64,
    pub benchmark_treasury_yield_change_bps: f64,
    pub credit_spread_change_bps: f64,
    pub start_conversion_parity_per_100: f64,
    pub underlying_stock_period_return: f64,
    pub option_parity_delta: f64,
    pub option_parity_gamma_per_100: f64,
    pub option_vega_per_vol_point_100: f64,
    pub implied_volatility_change_vol_points: f64,
    pub option_theta_annual_per_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHybridCampisiOptionGreeksAndClauseAttributionReport {
    pub realized_total_dirty_return_per_100: f64,
    pub campisi_income_and_pull_to_par_per_100: f64,
    pub campisi_treasury_curve_shift_per_100: f64,
    pub campisi_credit_spread_shift_per_100: f64,
    pub total_pure_bond_campisi_contribution_per_100: f64,
    pub equity_delta_linear_contribution_per_100: f64,
    pub equity_gamma_convexity_contribution_per_100: f64,
    pub vega_and_theta_valuation_contribution_per_100: f64,
    pub unexplained_clause_event_alpha_per_100: f64,
    pub realized_total_return_pct: f64,
}

pub fn evaluate_cb_hybrid_campisi_option_greeks_and_clause_attribution(
    spec: &CbHybridCampisiOptionGreeksAndClauseAttributionSpec,
) -> Result<CbHybridCampisiOptionGreeksAndClauseAttributionReport, crate::errors::CcbError> {
    if [
        spec.start_cb_dirty_price_per_100,
        spec.end_cb_dirty_price_per_100,
        spec.period_coupon_cash_received_per_100,
        spec.start_bond_floor_per_100,
        spec.bond_floor_pull_to_par_yield_annual,
        spec.bond_floor_modified_duration_years,
        spec.holding_period_years,
        spec.benchmark_treasury_yield_change_bps,
        spec.credit_spread_change_bps,
        spec.start_conversion_parity_per_100,
        spec.underlying_stock_period_return,
        spec.option_parity_delta,
        spec.option_parity_gamma_per_100,
        spec.option_vega_per_vol_point_100,
        spec.implied_volatility_change_vol_points,
        spec.option_theta_annual_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(60.0..=400.0).contains(&spec.start_cb_dirty_price_per_100)
        || !(60.0..=400.0).contains(&spec.end_cb_dirty_price_per_100)
        || !(0.0..=10.0).contains(&spec.period_coupon_cash_received_per_100)
        || !(50.0..=140.0).contains(&spec.start_bond_floor_per_100)
        || !(0.0..=0.15).contains(&spec.bond_floor_pull_to_par_yield_annual)
        || !(0.25..=6.0).contains(&spec.bond_floor_modified_duration_years)
        || !(0.002..=2.0).contains(&spec.holding_period_years)
        || !(-300.0..=300.0).contains(&spec.benchmark_treasury_yield_change_bps)
        || !(-500.0..=500.0).contains(&spec.credit_spread_change_bps)
        || !(30.0..=400.0).contains(&spec.start_conversion_parity_per_100)
        || !(-0.60..=1.50).contains(&spec.underlying_stock_period_return)
        || !(0.0..=1.0).contains(&spec.option_parity_delta)
        || !(0.0..=0.10).contains(&spec.option_parity_gamma_per_100)
        || !(0.0..=5.0).contains(&spec.option_vega_per_vol_point_100)
        || !(-50.0..=50.0).contains(&spec.implied_volatility_change_vol_points)
        || !(-30.0..=0.0).contains(&spec.option_theta_annual_per_100)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid hybrid Campisi, option-Greeks and clause-attribution inputs".into(),
        ));
    }
    let realized_total_dirty_return_per_100 = (spec.end_cb_dirty_price_per_100
        - spec.start_cb_dirty_price_per_100)
        + spec.period_coupon_cash_received_per_100;
    let campisi_income_and_pull_to_par_per_100 = spec.period_coupon_cash_received_per_100
        + spec.start_bond_floor_per_100
            * spec.bond_floor_pull_to_par_yield_annual
            * spec.holding_period_years;
    let campisi_treasury_curve_shift_per_100 = -spec.start_bond_floor_per_100
        * spec.bond_floor_modified_duration_years
        * (spec.benchmark_treasury_yield_change_bps * 1e-4);
    let campisi_credit_spread_shift_per_100 = -spec.start_bond_floor_per_100
        * spec.bond_floor_modified_duration_years
        * (spec.credit_spread_change_bps * 1e-4);
    let total_pure_bond_campisi_contribution_per_100 = campisi_income_and_pull_to_par_per_100
        + campisi_treasury_curve_shift_per_100
        + campisi_credit_spread_shift_per_100;
    let delta_parity_100 =
        spec.start_conversion_parity_per_100 * spec.underlying_stock_period_return;
    let equity_delta_linear_contribution_per_100 = spec.option_parity_delta * delta_parity_100;
    let equity_gamma_convexity_contribution_per_100 =
        0.5 * spec.option_parity_gamma_per_100 * delta_parity_100 * delta_parity_100;
    let vega_and_theta_valuation_contribution_per_100 = spec.option_vega_per_vol_point_100
        * spec.implied_volatility_change_vol_points
        + spec.option_theta_annual_per_100 * spec.holding_period_years;
    let unexplained_clause_event_alpha_per_100 = realized_total_dirty_return_per_100
        - (total_pure_bond_campisi_contribution_per_100
            + equity_delta_linear_contribution_per_100
            + equity_gamma_convexity_contribution_per_100
            + vega_and_theta_valuation_contribution_per_100);
    let realized_total_return_pct =
        realized_total_dirty_return_per_100 / spec.start_cb_dirty_price_per_100;
    Ok(CbHybridCampisiOptionGreeksAndClauseAttributionReport {
        realized_total_dirty_return_per_100,
        campisi_income_and_pull_to_par_per_100,
        campisi_treasury_curve_shift_per_100,
        campisi_credit_spread_shift_per_100,
        total_pure_bond_campisi_contribution_per_100,
        equity_delta_linear_contribution_per_100,
        equity_gamma_convexity_contribution_per_100,
        vega_and_theta_valuation_contribution_per_100,
        unexplained_clause_event_alpha_per_100,
        realized_total_return_pct,
    })
}

/// Suspension-window risk charges for a supplied apparent conversion discount.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMandatoryConversionSuspensionWindowAndArbitrageLockSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub suspension_remaining_trading_days: usize,
    pub underlying_stock_annual_volatility: f64,
    pub daily_stock_borrow_and_funding_rate: f64,
    pub short_hedge_coverage_ratio: f64,
    pub expected_resumption_day_conversion_rush_pct: f64,
    pub resumption_day_stock_impact_coeff: f64,
    pub round_trip_execution_cost_bps: f64,
}

impl CbMandatoryConversionSuspensionWindowAndArbitrageLockSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        suspension_remaining_trading_days: usize,
        daily_stock_borrow_and_funding_rate: f64,
        short_hedge_coverage_ratio: f64,
        expected_resumption_day_conversion_rush_pct: f64,
        resumption_day_stock_impact_coeff: f64,
        round_trip_execution_cost_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let underlying_stock_annual_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.35, |s| s.flat_volatility)
            .clamp(0.05, 1.50);
        let spec = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(80.0, 400.0),
            current_conversion_parity_per_100: bridge.parity_per_100.clamp(80.0, 450.0),
            suspension_remaining_trading_days,
            underlying_stock_annual_volatility,
            daily_stock_borrow_and_funding_rate,
            short_hedge_coverage_ratio,
            expected_resumption_day_conversion_rush_pct,
            resumption_day_stock_impact_coeff,
            round_trip_execution_cost_bps,
        };
        let _ = evaluate_cb_mandatory_conversion_suspension_window_and_arbitrage_lock(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMandatoryConversionSuspensionWindowAndArbitrageLockReport {
    pub apparent_negative_premium_spread_per_100: f64,
    pub apparent_negative_premium_rate_bps: f64,
    pub total_locked_trading_days_including_t1: usize,
    pub unhedged_suspension_volatility_risk_charge_per_100: f64,
    pub suspension_window_borrow_and_funding_cost_per_100: f64,
    pub resumption_day_supply_impact_parity_loss_per_100: f64,
    pub round_trip_execution_cost_per_100: f64,
    pub risk_adjusted_net_suspension_arbitrage_edge_per_100: f64,
    pub is_apparent_negative_premium_a_value_trap: bool,
}

pub fn evaluate_cb_mandatory_conversion_suspension_window_and_arbitrage_lock(
    spec: &CbMandatoryConversionSuspensionWindowAndArbitrageLockSpec,
) -> Result<CbMandatoryConversionSuspensionWindowAndArbitrageLockReport, crate::errors::CcbError> {
    if [
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.underlying_stock_annual_volatility,
        spec.daily_stock_borrow_and_funding_rate,
        spec.short_hedge_coverage_ratio,
        spec.expected_resumption_day_conversion_rush_pct,
        spec.resumption_day_stock_impact_coeff,
        spec.round_trip_execution_cost_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(80.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        || !(80.0..=450.0).contains(&spec.current_conversion_parity_per_100)
        || !(1..=15).contains(&spec.suspension_remaining_trading_days)
        || !(0.05..=1.50).contains(&spec.underlying_stock_annual_volatility)
        || !(0.0..=0.002).contains(&spec.daily_stock_borrow_and_funding_rate)
        || !(0.0..=1.0).contains(&spec.short_hedge_coverage_ratio)
        || !(0.0..=0.30).contains(&spec.expected_resumption_day_conversion_rush_pct)
        || !(0.0..=1.50).contains(&spec.resumption_day_stock_impact_coeff)
        || !(0.0..=150.0).contains(&spec.round_trip_execution_cost_bps)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid mandatory conversion suspension and arbitrage lock inputs".into(),
        ));
    }
    let apparent_negative_premium_spread_per_100 =
        spec.current_conversion_parity_per_100 - spec.current_cb_dirty_price_per_100;
    let apparent_negative_premium_rate_bps =
        (apparent_negative_premium_spread_per_100 / spec.current_cb_dirty_price_per_100) * 10_000.0;
    let total_locked_trading_days_including_t1 = spec.suspension_remaining_trading_days + 1;
    let unhedged_suspension_volatility_risk_charge_per_100 = (1.0
        - spec.short_hedge_coverage_ratio)
        * spec.current_conversion_parity_per_100
        * spec.underlying_stock_annual_volatility
        * ((total_locked_trading_days_including_t1 as f64) / 252.0).sqrt();
    let suspension_window_borrow_and_funding_cost_per_100 = spec.current_cb_dirty_price_per_100
        * spec.daily_stock_borrow_and_funding_rate
        * (total_locked_trading_days_including_t1 as f64);
    let resumption_day_supply_impact_parity_loss_per_100 = (1.0 - spec.short_hedge_coverage_ratio)
        * spec.current_conversion_parity_per_100
        * spec.resumption_day_stock_impact_coeff
        * spec.expected_resumption_day_conversion_rush_pct;
    let round_trip_execution_cost_per_100 =
        spec.current_cb_dirty_price_per_100 * (spec.round_trip_execution_cost_bps * 1e-4);
    let risk_adjusted_net_suspension_arbitrage_edge_per_100 =
        apparent_negative_premium_spread_per_100
            - unhedged_suspension_volatility_risk_charge_per_100
            - suspension_window_borrow_and_funding_cost_per_100
            - resumption_day_supply_impact_parity_loss_per_100
            - round_trip_execution_cost_per_100;
    let is_apparent_negative_premium_a_value_trap = apparent_negative_premium_spread_per_100 > 0.0
        && risk_adjusted_net_suspension_arbitrage_edge_per_100 <= 0.0;
    Ok(
        CbMandatoryConversionSuspensionWindowAndArbitrageLockReport {
            apparent_negative_premium_spread_per_100,
            apparent_negative_premium_rate_bps,
            total_locked_trading_days_including_t1,
            unhedged_suspension_volatility_risk_charge_per_100,
            suspension_window_borrow_and_funding_cost_per_100,
            resumption_day_supply_impact_parity_loss_per_100,
            round_trip_execution_cost_per_100,
            risk_adjusted_net_suspension_arbitrage_edge_per_100,
            is_apparent_negative_premium_a_value_trap,
        },
    )
}

/// Supplied governance and inquiry probabilities, not inferred exchange rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalSpec {
    pub pre_proposal_cb_price_per_100: f64,
    pub post_proposal_euphoria_cb_price_per_100: f64,
    pub controller_recent_unlock_or_pledge_flag: bool,
    pub proposed_reset_depth_fraction_of_max: f64,
    pub pre_inquiry_cb_turnover_multiple: f64,
    pub base_inquiry_letter_issuance_prob: f64,
    pub conditional_withdrawal_or_veto_prob_given_inquiry: f64,
    pub baseline_agm_veto_prob_without_inquiry: f64,
    pub withdrawal_governance_discount_per_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalReport {
    pub governance_controversy_intensity_score: f64,
    pub effective_inquiry_letter_probability: f64,
    pub unconditional_proposal_failure_probability: f64,
    pub unconditional_proposal_passage_probability: f64,
    pub price_if_proposal_withdrawn_or_vetoed_per_100: f64,
    pub inquiry_triggered_drawdown_from_euphoria_per_100: f64,
    pub probability_weighted_expected_cb_price_per_100: f64,
    pub expected_return_from_euphoria_entry_pct: f64,
}

pub fn evaluate_cb_exchange_regulatory_inquiry_letter_and_clause_proposal_withdrawal(
    spec: &CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalSpec,
) -> Result<
    CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalReport,
    crate::errors::CcbError,
> {
    if [
        spec.pre_proposal_cb_price_per_100,
        spec.post_proposal_euphoria_cb_price_per_100,
        spec.proposed_reset_depth_fraction_of_max,
        spec.pre_inquiry_cb_turnover_multiple,
        spec.base_inquiry_letter_issuance_prob,
        spec.conditional_withdrawal_or_veto_prob_given_inquiry,
        spec.baseline_agm_veto_prob_without_inquiry,
        spec.withdrawal_governance_discount_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(70.0..=250.0).contains(&spec.pre_proposal_cb_price_per_100)
        || spec.post_proposal_euphoria_cb_price_per_100 < spec.pre_proposal_cb_price_per_100
        || spec.post_proposal_euphoria_cb_price_per_100 > 350.0
        || !(0.0..=1.0).contains(&spec.proposed_reset_depth_fraction_of_max)
        || !(0.1..=30.0).contains(&spec.pre_inquiry_cb_turnover_multiple)
        || !(0.01..=0.90).contains(&spec.base_inquiry_letter_issuance_prob)
        || !(0.10..=0.98).contains(&spec.conditional_withdrawal_or_veto_prob_given_inquiry)
        || !(0.01..=0.50).contains(&spec.baseline_agm_veto_prob_without_inquiry)
        || !(0.0..=15.0).contains(&spec.withdrawal_governance_discount_per_100)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid regulatory inquiry and clause proposal withdrawal inputs".into(),
        ));
    }
    let unlock_flag = if spec.controller_recent_unlock_or_pledge_flag {
        1.0
    } else {
        0.0
    };
    let governance_controversy_intensity_score = 0.40 * unlock_flag
        + 0.35 * spec.proposed_reset_depth_fraction_of_max
        + 0.25 * (spec.pre_inquiry_cb_turnover_multiple / 5.0).min(1.0);
    let effective_inquiry_letter_probability = (spec.base_inquiry_letter_issuance_prob
        * (1.0 + governance_controversy_intensity_score))
        .clamp(0.01, 0.99);
    let unconditional_proposal_failure_probability = effective_inquiry_letter_probability
        * spec.conditional_withdrawal_or_veto_prob_given_inquiry
        + (1.0 - effective_inquiry_letter_probability)
            * spec.baseline_agm_veto_prob_without_inquiry;
    let unconditional_proposal_passage_probability =
        1.0 - unconditional_proposal_failure_probability;
    let price_if_proposal_withdrawn_or_vetoed_per_100 = (spec.pre_proposal_cb_price_per_100
        - spec.withdrawal_governance_discount_per_100)
        .max(50.0);
    let inquiry_triggered_drawdown_from_euphoria_per_100 = spec
        .post_proposal_euphoria_cb_price_per_100
        - price_if_proposal_withdrawn_or_vetoed_per_100;
    let probability_weighted_expected_cb_price_per_100 = unconditional_proposal_passage_probability
        * spec.post_proposal_euphoria_cb_price_per_100
        + unconditional_proposal_failure_probability
            * price_if_proposal_withdrawn_or_vetoed_per_100;
    let expected_return_from_euphoria_entry_pct = probability_weighted_expected_cb_price_per_100
        / spec.post_proposal_euphoria_cb_price_per_100
        - 1.0;
    Ok(
        CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalReport {
            governance_controversy_intensity_score,
            effective_inquiry_letter_probability,
            unconditional_proposal_failure_probability,
            unconditional_proposal_passage_probability,
            price_if_proposal_withdrawn_or_vetoed_per_100,
            inquiry_triggered_drawdown_from_euphoria_per_100,
            probability_weighted_expected_cb_price_per_100,
            expected_return_from_euphoria_entry_pct,
        },
    )
}
