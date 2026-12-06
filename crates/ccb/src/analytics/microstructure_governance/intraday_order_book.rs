use crate::analytics::common::all_finite;
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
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
