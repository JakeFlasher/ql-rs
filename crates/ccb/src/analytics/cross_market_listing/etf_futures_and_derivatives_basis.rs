//! CB ETF IOPV/PCF creation-redemption arbitrage, index-futures beta-hedged basis, pair cointegration stat-arb, and snowball gamma resonance analytics.

use super::super::CbAnalyticsContext;
use super::super::common::all_finite;
use super::listing_bridge;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfBasketCreationArbitrageSpec {
    pub etf_secondary_market_price: f64,
    pub basket_realtime_iopv_per_share: f64,
    pub creation_redemption_unit_shares: f64,
    pub basket_constituent_bid_ask_half_spread_bps: f64,
    pub cash_substitution_slippage_bps: f64,
    pub creation_redemption_fee_bps: f64,
    pub market_maker_inventory_units: f64,
    pub inventory_risk_aversion_gamma: f64,
    pub intraday_remaining_horizon_days: f64,
    pub iopv_daily_price_volatility: f64,
    pub order_book_liquidity_kappa: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfBasketCreationArbitrageReport {
    pub etf_premium_discount_ratio: f64,
    pub etf_premium_discount_bps: f64,
    pub total_arbitrage_friction_bps: f64,
    pub net_creation_sell_etf_arbitrage_bps: f64,
    pub net_buy_etf_redemption_arbitrage_bps: f64,
    pub unit_creation_or_redemption_net_profit_cny: f64,
    pub avellaneda_stoikov_inventory_skew_price_offset: f64,
    pub avellaneda_stoikov_reservation_price: f64,
    pub avellaneda_stoikov_optimal_full_spread: f64,
    pub market_maker_optimal_bid_price: f64,
    pub market_maker_optimal_ask_price: f64,
}

/// The inventory spread is unconstrained. Only the bid is floored at 1e-6.
/// A quote requires a representable ask strictly above the displayed bid.
pub fn evaluate_cb_etf_iopv_creation_redemption_and_market_maker_quote(
    spec: &CbEtfBasketCreationArbitrageSpec,
) -> Result<CbEtfBasketCreationArbitrageReport, crate::errors::CcbError> {
    if !spec.etf_secondary_market_price.is_finite() || spec.etf_secondary_market_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "ETF secondary-market price must be finite and positive".into(),
        ));
    }
    if !spec.basket_realtime_iopv_per_share.is_finite()
        || spec.basket_realtime_iopv_per_share <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "basket realtime IOPV must be finite and positive".into(),
        ));
    }
    if !spec.creation_redemption_unit_shares.is_finite()
        || !(10_000.0..=10_000_000.0).contains(&spec.creation_redemption_unit_shares)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "creation/redemption unit shares must be finite and in [10000, 10000000]".into(),
        ));
    }
    if !spec.basket_constituent_bid_ask_half_spread_bps.is_finite()
        || !(0.0..=200.0).contains(&spec.basket_constituent_bid_ask_half_spread_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "basket constituent half-spread must be finite and in [0, 200] bps".into(),
        ));
    }
    if !spec.cash_substitution_slippage_bps.is_finite()
        || !(0.0..=300.0).contains(&spec.cash_substitution_slippage_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cash substitution slippage must be finite and in [0, 300] bps".into(),
        ));
    }
    if !spec.creation_redemption_fee_bps.is_finite()
        || !(0.0..=100.0).contains(&spec.creation_redemption_fee_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "creation/redemption fee must be finite and in [0, 100] bps".into(),
        ));
    }
    if !spec.market_maker_inventory_units.is_finite()
        || !(-1000.0..=1000.0).contains(&spec.market_maker_inventory_units)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "market-maker inventory must be finite and in [-1000, 1000] units".into(),
        ));
    }
    if !spec.inventory_risk_aversion_gamma.is_finite()
        || spec.inventory_risk_aversion_gamma <= 0.0
        || spec.inventory_risk_aversion_gamma > 10.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "inventory risk aversion must be finite and in (0, 10]".into(),
        ));
    }
    if !spec.intraday_remaining_horizon_days.is_finite()
        || spec.intraday_remaining_horizon_days <= 0.0
        || spec.intraday_remaining_horizon_days > 5.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "intraday horizon must be finite and in (0, 5] days".into(),
        ));
    }
    if !spec.iopv_daily_price_volatility.is_finite()
        || spec.iopv_daily_price_volatility <= 0.0
        || spec.iopv_daily_price_volatility > 10.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "IOPV volatility must be finite and in (0, 10]".into(),
        ));
    }
    if !spec.order_book_liquidity_kappa.is_finite()
        || spec.order_book_liquidity_kappa <= 0.0
        || spec.order_book_liquidity_kappa > 1000.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "order-book liquidity kappa must be finite and in (0, 1000]".into(),
        ));
    }

    let etf_premium_discount_ratio = (spec.etf_secondary_market_price
        - spec.basket_realtime_iopv_per_share)
        / spec.basket_realtime_iopv_per_share;
    let etf_premium_discount_bps = 10_000.0 * etf_premium_discount_ratio;
    let total_arbitrage_friction_bps = spec.basket_constituent_bid_ask_half_spread_bps
        + spec.cash_substitution_slippage_bps
        + spec.creation_redemption_fee_bps;
    let net_creation_sell_etf_arbitrage_bps =
        (etf_premium_discount_bps - total_arbitrage_friction_bps).max(0.0);
    let net_buy_etf_redemption_arbitrage_bps =
        (-etf_premium_discount_bps - total_arbitrage_friction_bps).max(0.0);
    let unit_creation_or_redemption_net_profit_cny = spec.creation_redemption_unit_shares
        * spec.basket_realtime_iopv_per_share
        * (net_creation_sell_etf_arbitrage_bps.max(net_buy_etf_redemption_arbitrage_bps) * 1e-4);
    let variance_over_horizon = spec.iopv_daily_price_volatility
        * spec.iopv_daily_price_volatility
        * spec.intraday_remaining_horizon_days;
    let avellaneda_stoikov_inventory_skew_price_offset = -spec.market_maker_inventory_units
        * spec.inventory_risk_aversion_gamma
        * variance_over_horizon;
    let avellaneda_stoikov_reservation_price =
        spec.basket_realtime_iopv_per_share + avellaneda_stoikov_inventory_skew_price_offset;
    let gamma = spec.inventory_risk_aversion_gamma;
    let kappa = spec.order_book_liquidity_kappa;
    // log(1 + gamma/kappa)/gamma tends to 1/kappa at zero risk aversion.
    let liquidity = if gamma <= kappa {
        ql_math::ou_moments::log_ratio(gamma / kappa) / kappa
    } else {
        ql_math::scaled_math::log_ratio(gamma + kappa, kappa) / gamma
    };
    let avellaneda_stoikov_optimal_full_spread = gamma * variance_over_horizon + 2. * liquidity;
    let market_maker_optimal_bid_price = (avellaneda_stoikov_reservation_price
        - 0.5 * avellaneda_stoikov_optimal_full_spread)
        .max(1e-6);
    let market_maker_optimal_ask_price =
        avellaneda_stoikov_reservation_price + 0.5 * avellaneda_stoikov_optimal_full_spread;
    if market_maker_optimal_ask_price <= market_maker_optimal_bid_price {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "ETF market-making ask must exceed the bid after the bid floor".into(),
        ));
    }

    let report = CbEtfBasketCreationArbitrageReport {
        etf_premium_discount_ratio,
        etf_premium_discount_bps,
        total_arbitrage_friction_bps,
        net_creation_sell_etf_arbitrage_bps,
        net_buy_etf_redemption_arbitrage_bps,
        unit_creation_or_redemption_net_profit_cny,
        avellaneda_stoikov_inventory_skew_price_offset,
        avellaneda_stoikov_reservation_price,
        avellaneda_stoikov_optimal_full_spread,
        market_maker_optimal_bid_price,
        market_maker_optimal_ask_price,
    };
    if [
        report.etf_premium_discount_ratio,
        report.etf_premium_discount_bps,
        report.total_arbitrage_friction_bps,
        report.net_creation_sell_etf_arbitrage_bps,
        report.net_buy_etf_redemption_arbitrage_bps,
        report.unit_creation_or_redemption_net_profit_cny,
        report.avellaneda_stoikov_inventory_skew_price_offset,
        report.avellaneda_stoikov_reservation_price,
        report.avellaneda_stoikov_optimal_full_spread,
        report.market_maker_optimal_bid_price,
        report.market_maker_optimal_ask_price,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "ETF arbitrage and quote result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfIndexTrackingArbitrageSpec {
    pub etf_secondary_market_price: f64,
    pub intraday_iopv_per_unit: f64,
    pub creation_redemption_unit_notional_yuan: f64,
    pub annual_forced_redemption_index_weight_turnover_ratio: f64,
    pub average_premium_compression_on_redemption_exit_ratio: f64,
    pub basket_execution_one_way_slippage_bps: f64,
    pub cash_substitution_haircut_cost_bps: f64,
    pub etf_broker_and_creation_fee_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfIndexTrackingArbitrageReport {
    pub secondary_to_iopv_premium_or_discount_bps: f64,
    pub annual_forced_redemption_turnover_drag_bps: f64,
    pub total_one_way_arbitrage_friction_bps: f64,
    pub net_arbitrage_edge_bps: f64,
    pub net_profit_per_creation_redemption_unit_yuan: f64,
    pub arbitrage_direction_code: u8,
}

pub fn evaluate_cb_etf_index_tracking_drag_and_pcf_arbitrage(
    spec: &CbEtfIndexTrackingArbitrageSpec,
) -> Result<CbEtfIndexTrackingArbitrageReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.etf_secondary_market_price,
        spec.intraday_iopv_per_unit,
        spec.creation_redemption_unit_notional_yuan,
        spec.annual_forced_redemption_index_weight_turnover_ratio,
        spec.average_premium_compression_on_redemption_exit_ratio,
        spec.basket_execution_one_way_slippage_bps,
        spec.cash_substitution_haircut_cost_bps,
        spec.etf_broker_and_creation_fee_bps,
    ];
    if !all_finite(&finite_inputs)
        || spec.etf_secondary_market_price <= 1.0
        || spec.etf_secondary_market_price > 200.0
        || spec.intraday_iopv_per_unit <= 1.0
        || spec.intraday_iopv_per_unit > 200.0
        || !(100_000.0..=100_000_000.0).contains(&spec.creation_redemption_unit_notional_yuan)
        || !(0.0..=1.0).contains(&spec.annual_forced_redemption_index_weight_turnover_ratio)
        || !(0.0..=0.30).contains(&spec.average_premium_compression_on_redemption_exit_ratio)
        || !(0.0..=100.0).contains(&spec.basket_execution_one_way_slippage_bps)
        || !(0.0..=100.0).contains(&spec.cash_substitution_haircut_cost_bps)
        || !(0.0..=50.0).contains(&spec.etf_broker_and_creation_fee_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB ETF tracking and PCF arbitrage inputs are outside the finite domain".into(),
        ));
    }

    let secondary_to_iopv_premium_or_discount_bps = ((spec.etf_secondary_market_price
        - spec.intraday_iopv_per_unit)
        / spec.intraday_iopv_per_unit)
        * 10_000.0;
    let annual_forced_redemption_turnover_drag_bps = spec
        .annual_forced_redemption_index_weight_turnover_ratio
        * spec.average_premium_compression_on_redemption_exit_ratio
        * 10_000.0;
    let total_one_way_arbitrage_friction_bps = spec.basket_execution_one_way_slippage_bps
        + spec.cash_substitution_haircut_cost_bps
        + spec.etf_broker_and_creation_fee_bps;
    let net_arbitrage_edge_bps = (secondary_to_iopv_premium_or_discount_bps.abs()
        - total_one_way_arbitrage_friction_bps)
        .max(0.0);
    let net_profit_per_creation_redemption_unit_yuan =
        spec.creation_redemption_unit_notional_yuan * (net_arbitrage_edge_bps * 1e-4);
    let arbitrage_direction_code = if net_arbitrage_edge_bps <= 0.0 {
        0
    } else if secondary_to_iopv_premium_or_discount_bps > 0.0 {
        1
    } else {
        2
    };

    let report = CbEtfIndexTrackingArbitrageReport {
        secondary_to_iopv_premium_or_discount_bps,
        annual_forced_redemption_turnover_drag_bps,
        total_one_way_arbitrage_friction_bps,
        net_arbitrage_edge_bps,
        net_profit_per_creation_redemption_unit_yuan,
        arbitrage_direction_code,
    };
    let report_values = [
        report.secondary_to_iopv_premium_or_discount_bps,
        report.annual_forced_redemption_turnover_drag_bps,
        report.total_one_way_arbitrage_friction_bps,
        report.net_arbitrage_edge_bps,
        report.net_profit_per_creation_redemption_unit_yuan,
    ];
    if !all_finite(&report_values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB ETF tracking and PCF arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Configuration for ETF creation/redemption PCF cash-substitution arbitrage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfPcfArbitrageSpec {
    pub etf_secondary_price: f64,
    pub etf_iopv_per_share: f64,
    pub creation_unit_shares: f64,
    pub physical_basket_weight: f64,
    pub allowable_cash_sub_weight: f64,
    pub mandatory_cash_sub_weight: f64,
    pub allowable_cash_sub_premium_rate: f64,
    pub allowable_sub_settlement_slippage: f64,
    pub physical_basket_one_way_cost_bps: f64,
    pub etf_secondary_one_way_cost_bps: f64,
    pub creation_redemption_fixed_fee_cny: f64,
}

/// Output of ETF PCF cash-substitution arbitrage analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfPcfArbitrageReport {
    pub unit_secondary_notional_cny: f64,
    pub unit_iopv_notional_cny: f64,
    pub gross_premium_discount_rate: f64,
    pub unit_gross_spread_cny: f64,
    pub unit_cash_sub_deposit_lockup_cny: f64,
    pub unit_total_friction_cost_cny: f64,
    pub unit_net_arbitrage_pnl_cny: f64,
    pub net_arbitrage_yield_bps: f64,
    pub is_creation_arbitrage_profitable: bool,
    pub is_redemption_arbitrage_profitable: bool,
}

/// Evaluate ETF creation/redemption spread after PCF substitution and execution costs.
pub fn evaluate_cb_etf_pcf_cash_substitution_arbitrage(
    spec: &CbEtfPcfArbitrageSpec,
) -> Result<CbEtfPcfArbitrageReport, crate::errors::CcbError> {
    let finite = [
        spec.etf_secondary_price,
        spec.etf_iopv_per_share,
        spec.creation_unit_shares,
        spec.physical_basket_weight,
        spec.allowable_cash_sub_weight,
        spec.mandatory_cash_sub_weight,
        spec.allowable_cash_sub_premium_rate,
        spec.allowable_sub_settlement_slippage,
        spec.physical_basket_one_way_cost_bps,
        spec.etf_secondary_one_way_cost_bps,
        spec.creation_redemption_fixed_fee_cny,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || spec.etf_secondary_price <= 0.0
        || spec.etf_iopv_per_share <= 0.0
        || spec.creation_unit_shares <= 0.0
        || spec.physical_basket_weight < 0.0
        || spec.physical_basket_weight > 1.0
        || spec.allowable_cash_sub_weight < 0.0
        || spec.allowable_cash_sub_weight > 1.0
        || spec.mandatory_cash_sub_weight < 0.0
        || spec.mandatory_cash_sub_weight > 1.0
        || (spec.physical_basket_weight
            + spec.allowable_cash_sub_weight
            + spec.mandatory_cash_sub_weight
            - 1.0)
            .abs()
            > 1e-6
        || spec.allowable_cash_sub_premium_rate < 0.0
        || spec.allowable_cash_sub_premium_rate > 0.30
        || spec.allowable_sub_settlement_slippage < 0.0
        || spec.allowable_sub_settlement_slippage > 0.20
        || spec.physical_basket_one_way_cost_bps < 0.0
        || spec.physical_basket_one_way_cost_bps > 500.0
        || spec.etf_secondary_one_way_cost_bps < 0.0
        || spec.etf_secondary_one_way_cost_bps > 500.0
        || spec.creation_redemption_fixed_fee_cny < 0.0
    {
        return Err(crate::errors::CcbError::InvalidInput(
            "invalid convertible-bond ETF PCF arbitrage input".into(),
        ));
    }
    let unit_secondary_notional_cny = spec.etf_secondary_price * spec.creation_unit_shares;
    let unit_iopv_notional_cny = spec.etf_iopv_per_share * spec.creation_unit_shares;
    let gross_premium_discount_rate =
        (spec.etf_secondary_price - spec.etf_iopv_per_share) / spec.etf_iopv_per_share;
    let unit_gross_spread_cny =
        (spec.etf_secondary_price - spec.etf_iopv_per_share).abs() * spec.creation_unit_shares;
    let unit_cash_sub_deposit_lockup_cny = unit_iopv_notional_cny
        * (spec.mandatory_cash_sub_weight
            + spec.allowable_cash_sub_weight * (1.0 + spec.allowable_cash_sub_premium_rate));
    let physical_leg_cost_cny = unit_iopv_notional_cny
        * spec.physical_basket_weight
        * (spec.physical_basket_one_way_cost_bps * 1e-4);
    let cash_sub_slippage_cost_cny = unit_iopv_notional_cny
        * spec.allowable_cash_sub_weight
        * spec.allowable_sub_settlement_slippage;
    let etf_leg_cost_cny =
        unit_secondary_notional_cny * (spec.etf_secondary_one_way_cost_bps * 1e-4);
    let unit_total_friction_cost_cny = physical_leg_cost_cny
        + cash_sub_slippage_cost_cny
        + etf_leg_cost_cny
        + spec.creation_redemption_fixed_fee_cny;
    let unit_net_arbitrage_pnl_cny = unit_gross_spread_cny - unit_total_friction_cost_cny;
    let net_arbitrage_yield_bps = (unit_net_arbitrage_pnl_cny / unit_iopv_notional_cny) * 10_000.0;
    let report = CbEtfPcfArbitrageReport {
        unit_secondary_notional_cny,
        unit_iopv_notional_cny,
        gross_premium_discount_rate,
        unit_gross_spread_cny,
        unit_cash_sub_deposit_lockup_cny,
        unit_total_friction_cost_cny,
        unit_net_arbitrage_pnl_cny,
        net_arbitrage_yield_bps,
        is_creation_arbitrage_profitable: gross_premium_discount_rate > 0.0
            && unit_net_arbitrage_pnl_cny > 0.0,
        is_redemption_arbitrage_profitable: gross_premium_discount_rate < 0.0
            && unit_net_arbitrage_pnl_cny > 0.0,
    };
    if ![
        report.unit_secondary_notional_cny,
        report.unit_iopv_notional_cny,
        report.gross_premium_discount_rate,
        report.unit_gross_spread_cny,
        report.unit_cash_sub_deposit_lockup_cny,
        report.unit_total_friction_cost_cny,
        report.unit_net_arbitrage_pnl_cny,
        report.net_arbitrage_yield_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidInput(
            "convertible-bond ETF PCF arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// IC/IM beta-hedge, backwardation, margin funding, and CB convexity inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIndexFuturesBetaHedgedPortfolioSpec {
    pub cb_portfolio_weighted_delta: f64,
    pub cb_portfolio_weighted_gamma: f64,
    pub underlying_basket_beta_to_csi1000: f64,
    pub index_futures_annual_backwardation_rate: f64,
    pub cffex_futures_margin_ratio: f64,
    pub cash_collateral_yield_annual: f64,
    pub cb_portfolio_net_coupon_and_theta_carry: f64,
    pub realized_index_volatility_annual: f64,
    pub basket_vs_index_tracking_error_vol: f64,
}

impl CbIndexFuturesBetaHedgedPortfolioSpec {
    /// Use bounded report Greeks as portfolio proxies, or parity/dirty price
    /// for delta and zero gamma when no valuation report is available.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        underlying_basket_beta_to_csi1000: f64,
        index_futures_annual_backwardation_rate: f64,
        cffex_futures_margin_ratio: f64,
        cash_collateral_yield_annual: f64,
        cb_portfolio_net_coupon_and_theta_carry: f64,
        realized_index_volatility_annual: f64,
        basket_vs_index_tracking_error_vol: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = listing_bridge(ctx)?;
        if ctx.valuation_report.is_some_and(|report| {
            !report.greeks.delta.is_finite() || !report.greeks.gamma.is_finite()
        }) {
            return Err(crate::errors::CcbError::InvalidSpec(
                "invalid cb index futures beta hedged portfolio spec".to_string(),
            ));
        }
        let spec = Self {
            cb_portfolio_weighted_delta: ctx.valuation_report.map_or_else(
                || (bridge.parity_per_100 / bridge.effective_dirty_price_per_100).clamp(0.05, 1.0),
                |report| report.greeks.delta.clamp(0.05, 1.0),
            ),
            cb_portfolio_weighted_gamma: ctx
                .valuation_report
                .map_or(0.0, |report| report.greeks.gamma.clamp(0.0, 5.0)),
            underlying_basket_beta_to_csi1000,
            index_futures_annual_backwardation_rate,
            cffex_futures_margin_ratio,
            cash_collateral_yield_annual,
            cb_portfolio_net_coupon_and_theta_carry,
            realized_index_volatility_annual,
            basket_vs_index_tracking_error_vol,
        };
        evaluate_cb_index_futures_beta_hedged_cb_portfolio_basis(&spec)?;
        Ok(spec)
    }
}

/// Capital-adjusted carry and residual basis risk of a short-index-futures hedge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIndexFuturesBetaHedgedPortfolioReport {
    pub optimal_short_futures_notional_ratio: f64,
    pub required_cffex_futures_margin_weight: f64,
    pub deployable_cb_capital_efficiency_ratio: f64,
    pub annual_futures_backwardation_roll_drag: f64,
    pub expected_annual_gamma_convexity_harvest: f64,
    pub net_market_neutral_expected_return: f64,
    pub residual_basis_volatility_annual: f64,
    pub hedged_portfolio_information_ratio: f64,
}

/// Balance gamma harvest and net carry against futures roll drag, accounting
/// for posted-margin capital and basket/index tracking error.
pub fn evaluate_cb_index_futures_beta_hedged_cb_portfolio_basis(
    spec: &CbIndexFuturesBetaHedgedPortfolioSpec,
) -> Result<CbIndexFuturesBetaHedgedPortfolioReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.cb_portfolio_weighted_delta,
        spec.cb_portfolio_weighted_gamma,
        spec.underlying_basket_beta_to_csi1000,
        spec.index_futures_annual_backwardation_rate,
        spec.cffex_futures_margin_ratio,
        spec.cash_collateral_yield_annual,
        spec.cb_portfolio_net_coupon_and_theta_carry,
        spec.realized_index_volatility_annual,
        spec.basket_vs_index_tracking_error_vol,
    ];
    let valid = all_finite(&finite_fields)
        && (0.05..=1.0).contains(&spec.cb_portfolio_weighted_delta)
        && (0.0..=5.0).contains(&spec.cb_portfolio_weighted_gamma)
        && (0.20..=2.0).contains(&spec.underlying_basket_beta_to_csi1000)
        && (-0.10..=0.30).contains(&spec.index_futures_annual_backwardation_rate)
        && (0.08..=0.40).contains(&spec.cffex_futures_margin_ratio)
        && (0.0..=0.08).contains(&spec.cash_collateral_yield_annual)
        && (-0.15..=0.15).contains(&spec.cb_portfolio_net_coupon_and_theta_carry)
        && (0.05..=1.0).contains(&spec.realized_index_volatility_annual)
        && (0.005..=0.50).contains(&spec.basket_vs_index_tracking_error_vol);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb index futures beta hedged portfolio spec".to_string(),
        ));
    }

    let optimal_short_futures_notional_ratio =
        spec.cb_portfolio_weighted_delta * spec.underlying_basket_beta_to_csi1000;
    let required_cffex_futures_margin_weight =
        optimal_short_futures_notional_ratio * spec.cffex_futures_margin_ratio;
    let deployable_cb_capital_efficiency_ratio = 1.0 / (1.0 + required_cffex_futures_margin_weight);
    let annual_futures_backwardation_roll_drag =
        optimal_short_futures_notional_ratio * spec.index_futures_annual_backwardation_rate;
    let expected_annual_gamma_convexity_harvest = 0.5
        * spec.cb_portfolio_weighted_gamma
        * (spec.underlying_basket_beta_to_csi1000 * spec.realized_index_volatility_annual).powi(2);
    let net_market_neutral_expected_return = deployable_cb_capital_efficiency_ratio
        * (spec.cb_portfolio_net_coupon_and_theta_carry + expected_annual_gamma_convexity_harvest
            - annual_futures_backwardation_roll_drag
            + required_cffex_futures_margin_weight * spec.cash_collateral_yield_annual);
    let residual_basis_volatility_annual = deployable_cb_capital_efficiency_ratio
        * spec.cb_portfolio_weighted_delta
        * spec.basket_vs_index_tracking_error_vol;
    let hedged_portfolio_information_ratio =
        net_market_neutral_expected_return / residual_basis_volatility_annual.max(1e-4);
    let report = CbIndexFuturesBetaHedgedPortfolioReport {
        optimal_short_futures_notional_ratio,
        required_cffex_futures_margin_weight,
        deployable_cb_capital_efficiency_ratio,
        annual_futures_backwardation_roll_drag,
        expected_annual_gamma_convexity_harvest,
        net_market_neutral_expected_return,
        residual_basis_volatility_annual,
        hedged_portfolio_information_ratio,
    };
    if [
        report.optimal_short_futures_notional_ratio,
        report.required_cffex_futures_margin_weight,
        report.deployable_cb_capital_efficiency_ratio,
        report.annual_futures_backwardation_roll_drag,
        report.expected_annual_gamma_convexity_harvest,
        report.net_market_neutral_expected_return,
        report.residual_basis_volatility_annual,
        report.hedged_portfolio_information_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb index futures beta hedged portfolio spec".to_string(),
        ));
    }
    Ok(report)
}

/// Calibrated premium-spread OU parameters and execution-cost assumptions for
/// a dual-CB pair. This diagnostic does not estimate or test cointegration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPairCointegrationStatArbSpec {
    pub leg_a_dirty_price_per_100: f64,
    pub leg_b_dirty_price_per_100: f64,
    pub leg_a_conversion_premium_rate: f64,
    pub leg_b_conversion_premium_rate: f64,
    pub leg_a_equity_delta: f64,
    pub leg_b_equity_delta: f64,
    pub cointegration_intercept_alpha: f64,
    pub cointegration_slope_beta: f64,
    pub ou_mean_reversion_speed_per_day: f64,
    pub ou_diffusion_volatility_per_day: f64,
    pub entry_z_score_threshold: f64,
    pub round_trip_pair_friction_bps: f64,
    pub short_leg_annualized_borrow_rate: f64,
}

impl CbPairCointegrationStatArbSpec {
    /// Resolve leg A from the effective quote and use reported delta when available.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx_leg_a: &CbAnalyticsContext<'_>,
        fallback_leg_a_equity_delta: f64,
        leg_b_dirty_price_per_100: f64,
        leg_b_conversion_premium_rate: f64,
        leg_b_equity_delta: f64,
        cointegration_intercept_alpha: f64,
        cointegration_slope_beta: f64,
        ou_mean_reversion_speed_per_day: f64,
        ou_diffusion_volatility_per_day: f64,
        entry_z_score_threshold: f64,
        round_trip_pair_friction_bps: f64,
        short_leg_annualized_borrow_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge_a = listing_bridge(ctx_leg_a)?;
        let leg_a_equity_delta = ctx_leg_a
            .valuation_report
            .map(|report| report.greeks.delta)
            .unwrap_or(fallback_leg_a_equity_delta);
        let spec = Self {
            leg_a_dirty_price_per_100: bridge_a.effective_dirty_price_per_100,
            leg_b_dirty_price_per_100,
            leg_a_conversion_premium_rate: bridge_a.conversion_premium_rate,
            leg_b_conversion_premium_rate,
            leg_a_equity_delta,
            leg_b_equity_delta,
            cointegration_intercept_alpha,
            cointegration_slope_beta,
            ou_mean_reversion_speed_per_day,
            ou_diffusion_volatility_per_day,
            entry_z_score_threshold,
            round_trip_pair_friction_bps,
            short_leg_annualized_borrow_rate,
        };
        let _ = evaluate_cb_pair_cointegration_stat_arb(&spec)?;
        Ok(spec)
    }
}

/// Half-life convergence diagnostics; direction is +1 for long A / short B,
/// -1 for short A / long B, and zero when either entry gate is not satisfied.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPairCointegrationStatArbReport {
    pub current_cointegration_spread_residual: f64,
    pub stationary_spread_std_dev: f64,
    pub current_spread_z_score: f64,
    pub ou_half_life_trading_days: f64,
    pub delta_neutral_leg_b_hedge_ratio: f64,
    pub expected_half_life_convergence_gross_return_bps: f64,
    pub expected_half_life_borrow_and_friction_drag_bps: f64,
    pub expected_half_life_net_stat_arb_edge_bps: f64,
    pub recommended_pair_trade_direction: i8,
}

fn cb_pair_cointegration_stat_arb_inputs_valid(spec: &CbPairCointegrationStatArbSpec) -> bool {
    let finite_fields = [
        spec.leg_a_dirty_price_per_100,
        spec.leg_b_dirty_price_per_100,
        spec.leg_a_conversion_premium_rate,
        spec.leg_b_conversion_premium_rate,
        spec.leg_a_equity_delta,
        spec.leg_b_equity_delta,
        spec.cointegration_intercept_alpha,
        spec.cointegration_slope_beta,
        spec.ou_mean_reversion_speed_per_day,
        spec.ou_diffusion_volatility_per_day,
        spec.entry_z_score_threshold,
        spec.round_trip_pair_friction_bps,
        spec.short_leg_annualized_borrow_rate,
    ];
    all_finite(&finite_fields)
        && spec.leg_a_dirty_price_per_100 > 0.0
        && spec.leg_a_dirty_price_per_100 <= 500.0
        && spec.leg_b_dirty_price_per_100 > 0.0
        && spec.leg_b_dirty_price_per_100 <= 500.0
        && (-0.20..=2.0).contains(&spec.leg_a_conversion_premium_rate)
        && (-0.20..=2.0).contains(&spec.leg_b_conversion_premium_rate)
        && spec.leg_a_equity_delta > 0.05
        && spec.leg_a_equity_delta <= 1.0
        && spec.leg_b_equity_delta > 0.05
        && spec.leg_b_equity_delta <= 1.0
        && (-0.50..=0.50).contains(&spec.cointegration_intercept_alpha)
        && spec.cointegration_slope_beta > 0.10
        && spec.cointegration_slope_beta <= 3.0
        && spec.ou_mean_reversion_speed_per_day > 0.01
        && spec.ou_mean_reversion_speed_per_day <= 2.0
        && spec.ou_diffusion_volatility_per_day > 0.001
        && spec.ou_diffusion_volatility_per_day <= 0.50
        && (0.50..=5.0).contains(&spec.entry_z_score_threshold)
        && (0.0..=200.0).contains(&spec.round_trip_pair_friction_bps)
        && (0.0..=0.30).contains(&spec.short_leg_annualized_borrow_rate)
}

/// Evaluate a stationary OU spread with a 242-trading-day borrow convention.
/// Borrow drag uses the supplied leg-B hedge weight for either trade direction;
/// borrow availability and issuer/sector basis risk are not modeled.
pub fn evaluate_cb_pair_cointegration_stat_arb(
    spec: &CbPairCointegrationStatArbSpec,
) -> Result<CbPairCointegrationStatArbReport, crate::errors::CcbError> {
    if !cb_pair_cointegration_stat_arb_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB pair cointegration stat-arb input is invalid".into(),
        ));
    }
    let current_cointegration_spread_residual = spec.leg_a_conversion_premium_rate
        - (spec.cointegration_intercept_alpha
            + spec.cointegration_slope_beta * spec.leg_b_conversion_premium_rate);
    let stationary_spread_std_dev =
        spec.ou_diffusion_volatility_per_day / (2.0 * spec.ou_mean_reversion_speed_per_day).sqrt();
    let current_spread_z_score = current_cointegration_spread_residual / stationary_spread_std_dev;
    let ou_half_life_trading_days = 2.0_f64.ln() / spec.ou_mean_reversion_speed_per_day;
    let delta_neutral_leg_b_hedge_ratio = (spec.leg_a_equity_delta
        * spec.leg_a_dirty_price_per_100)
        / (spec.leg_b_equity_delta * spec.leg_b_dirty_price_per_100);
    let expected_half_life_convergence_gross_return_bps =
        0.50 * current_cointegration_spread_residual.abs() * 10_000.0;
    let expected_half_life_borrow_and_friction_drag_bps = delta_neutral_leg_b_hedge_ratio
        * spec.short_leg_annualized_borrow_rate
        * (ou_half_life_trading_days / 242.0)
        * 10_000.0
        + spec.round_trip_pair_friction_bps;
    let expected_half_life_net_stat_arb_edge_bps = expected_half_life_convergence_gross_return_bps
        - expected_half_life_borrow_and_friction_drag_bps;
    let recommended_pair_trade_direction = if current_spread_z_score.abs()
        >= spec.entry_z_score_threshold
        && expected_half_life_net_stat_arb_edge_bps > 0.0
    {
        if current_spread_z_score < 0.0 { 1 } else { -1 }
    } else {
        0
    };
    let report = CbPairCointegrationStatArbReport {
        current_cointegration_spread_residual,
        stationary_spread_std_dev,
        current_spread_z_score,
        ou_half_life_trading_days,
        delta_neutral_leg_b_hedge_ratio,
        expected_half_life_convergence_gross_return_bps,
        expected_half_life_borrow_and_friction_drag_bps,
        expected_half_life_net_stat_arb_edge_bps,
        recommended_pair_trade_direction,
    };
    if [
        report.current_cointegration_spread_residual,
        report.stationary_spread_std_dev,
        report.current_spread_z_score,
        report.ou_half_life_trading_days,
        report.delta_neutral_leg_b_hedge_ratio,
        report.expected_half_life_convergence_gross_return_bps,
        report.expected_half_life_borrow_and_friction_drag_bps,
        report.expected_half_life_net_stat_arb_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB pair cointegration stat-arb result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Stylized snowball knock-in dehedging and small/mid-cap CB resonance inputs.
/// Pool/depth notionals are yuan; CB prices and parity are per 100 face.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSnowballKnockInDeltaHedgeAndCbGammaResonanceSpec {
    pub cb_dirty_price: f64,
    pub pure_bond_value: f64,
    pub parity_value: f64,
    pub cb_effective_delta: f64,
    pub cb_effective_gamma: f64,
    pub underlying_index_beta: f64,
    pub index_distance_to_snowball_ki_pct: f64,
    pub snowball_ki_pool_notional_cny: f64,
    pub pre_ki_snowball_delta: f64,
    pub post_ki_snowball_delta: f64,
    pub futures_market_depth_cny: f64,
    pub baseline_futures_backwardation_annual_bps: f64,
    pub basis_unwind_pass_through_to_cb_bps: f64,
}

impl CbSnowballKnockInDeltaHedgeAndCbGammaResonanceSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_effective_delta: f64,
        cb_effective_gamma: f64,
        underlying_index_beta: f64,
        index_distance_to_snowball_ki_pct: f64,
        snowball_ki_pool_notional_cny: f64,
        pre_ki_snowball_delta: f64,
        post_ki_snowball_delta: f64,
        futures_market_depth_cny: f64,
        baseline_futures_backwardation_annual_bps: f64,
        basis_unwind_pass_through_to_cb_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = listing_bridge(ctx)?;
        let candidate = Self {
            cb_dirty_price: bridge.effective_dirty_price_per_100,
            pure_bond_value: bridge.engine_bond_floor_per_100,
            parity_value: bridge.parity_per_100,
            cb_effective_delta,
            cb_effective_gamma,
            underlying_index_beta,
            index_distance_to_snowball_ki_pct,
            snowball_ki_pool_notional_cny,
            pre_ki_snowball_delta,
            post_ki_snowball_delta,
            futures_market_depth_cny,
            baseline_futures_backwardation_annual_bps,
            basis_unwind_pass_through_to_cb_bps,
        };
        let _ = evaluate_cb_snowball_knock_in_delta_hedge_and_cb_gamma_resonance(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSnowballKnockInDeltaHedgeAndCbGammaResonanceReport {
    pub barrier_proximity_activation_weight: f64,
    pub forced_futures_dehedging_flow_cny: f64,
    pub futures_to_depth_imbalance_ratio: f64,
    pub induced_index_spot_shock_pct: f64,
    pub widened_futures_backwardation_annual_bps: f64,
    pub cb_delta_gamma_fundamental_drop_cny: f64,
    pub cb_basis_arbitrage_unwind_discount_cny: f64,
    pub bond_floor_buffered_post_resonance_cb_price: f64,
    pub net_cb_drawdown_pct: f64,
    pub snowball_ki_resonance_cascading: bool,
}

/// Apply the prescribed logistic activation, capped spot shock and bond-floor
/// buffer. This scenario proxy does not reconstruct actual IC/IM hedge books.
pub fn evaluate_cb_snowball_knock_in_delta_hedge_and_cb_gamma_resonance(
    spec: &CbSnowballKnockInDeltaHedgeAndCbGammaResonanceSpec,
) -> Result<CbSnowballKnockInDeltaHedgeAndCbGammaResonanceReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB snowball knock-in delta hedge and CB gamma resonance input is invalid".into(),
        )
    };
    let valid = [
        spec.cb_dirty_price,
        spec.pure_bond_value,
        spec.parity_value,
        spec.cb_effective_delta,
        spec.cb_effective_gamma,
        spec.underlying_index_beta,
        spec.index_distance_to_snowball_ki_pct,
        spec.snowball_ki_pool_notional_cny,
        spec.pre_ki_snowball_delta,
        spec.post_ki_snowball_delta,
        spec.futures_market_depth_cny,
        spec.baseline_futures_backwardation_annual_bps,
        spec.basis_unwind_pass_through_to_cb_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.cb_dirty_price > 0.0
        && spec.pure_bond_value > 0.0
        && spec.pure_bond_value <= spec.cb_dirty_price * 1.5
        && spec.parity_value > 0.0
        && (0.0..=1.0).contains(&spec.cb_effective_delta)
        && (0.0..=1.0).contains(&spec.cb_effective_gamma)
        && spec.underlying_index_beta > 0.0
        && spec.underlying_index_beta <= 3.0
        && (-0.25..=0.30).contains(&spec.index_distance_to_snowball_ki_pct)
        && spec.snowball_ki_pool_notional_cny >= 0.0
        && (1.0..=2.5).contains(&spec.pre_ki_snowball_delta)
        && (0.8..=1.2).contains(&spec.post_ki_snowball_delta)
        && spec.post_ki_snowball_delta <= spec.pre_ki_snowball_delta
        && spec.futures_market_depth_cny > 0.0
        && (-500.0..=3000.0).contains(&spec.baseline_futures_backwardation_annual_bps)
        && (0.0..=1000.0).contains(&spec.basis_unwind_pass_through_to_cb_bps);
    if !valid {
        return Err(invalid());
    }
    let barrier_proximity_activation_weight = 1.0
        / (1.0
            + (spec.index_distance_to_snowball_ki_pct / 0.015)
                .clamp(-20.0, 20.0)
                .exp());
    let delta_cliff_drop = (spec.pre_ki_snowball_delta - spec.post_ki_snowball_delta).max(0.0);
    let forced_futures_dehedging_flow_cny =
        spec.snowball_ki_pool_notional_cny * delta_cliff_drop * barrier_proximity_activation_weight;
    let futures_to_depth_imbalance_ratio =
        forced_futures_dehedging_flow_cny / spec.futures_market_depth_cny;
    let induced_index_spot_shock_pct =
        -(0.035 * futures_to_depth_imbalance_ratio.powf(0.85)).min(0.15);
    let widened_futures_backwardation_annual_bps =
        spec.baseline_futures_backwardation_annual_bps + 450.0 * futures_to_depth_imbalance_ratio;
    let underlying_stock_shock_pct = induced_index_spot_shock_pct * spec.underlying_index_beta;
    let delta_parity = spec.parity_value * underlying_stock_shock_pct;
    let cb_delta_gamma_fundamental_drop_cny = -(spec.cb_effective_delta * delta_parity
        + 0.5 * spec.cb_effective_gamma * delta_parity.powi(2))
    .min(0.0);
    let backwardation_widening_bps =
        widened_futures_backwardation_annual_bps - spec.baseline_futures_backwardation_annual_bps;
    let cb_basis_arbitrage_unwind_discount_cny = spec.cb_dirty_price
        * (backwardation_widening_bps / 100.0)
        * (spec.basis_unwind_pass_through_to_cb_bps / 10_000.0);
    let unbuffered_price = spec.cb_dirty_price
        - cb_delta_gamma_fundamental_drop_cny
        - cb_basis_arbitrage_unwind_discount_cny;
    let bond_floor_buffered_post_resonance_cb_price =
        unbuffered_price.max(spec.pure_bond_value * 0.96);
    let net_cb_drawdown_pct = ((spec.cb_dirty_price - bond_floor_buffered_post_resonance_cb_price)
        / spec.cb_dirty_price)
        .max(0.0);
    let snowball_ki_resonance_cascading = barrier_proximity_activation_weight >= 0.50
        && futures_to_depth_imbalance_ratio >= 0.35
        && net_cb_drawdown_pct >= 0.03;
    let report = CbSnowballKnockInDeltaHedgeAndCbGammaResonanceReport {
        barrier_proximity_activation_weight,
        forced_futures_dehedging_flow_cny,
        futures_to_depth_imbalance_ratio,
        induced_index_spot_shock_pct,
        widened_futures_backwardation_annual_bps,
        cb_delta_gamma_fundamental_drop_cny,
        cb_basis_arbitrage_unwind_discount_cny,
        bond_floor_buffered_post_resonance_cb_price,
        net_cb_drawdown_pct,
        snowball_ki_resonance_cascading,
    };
    if [
        report.barrier_proximity_activation_weight,
        report.forced_futures_dehedging_flow_cny,
        report.futures_to_depth_imbalance_ratio,
        report.induced_index_spot_shock_pct,
        report.widened_futures_backwardation_annual_bps,
        report.cb_delta_gamma_fundamental_drop_cny,
        report.cb_basis_arbitrage_unwind_discount_cny,
        report.bond_floor_buffered_post_resonance_cb_price,
        report.net_cb_drawdown_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
