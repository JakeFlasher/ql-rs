//! Listing-day pricing, ex-rights and allotment arbitrage, sub-new lifecycle convergence, and pre-conversion unlock analytics.

use super::super::common::all_finite;
use super::super::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};

/// Specification for Chinese convertible bond listing-day valuation, call-auction band, and IPO flipper pressure.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbListingDayPricingSpec {
    /// Total CB issue size (RMB par, `> 0`).
    pub issue_size_rmb: f64,
    /// Share of issue placed with existing shareholders (`原股东配售比例`, in `[0, 1]`).
    pub shareholder_placement_share: f64,
    /// Share of issue held by controlling shareholder subject to 6-month lockup (`控股股东限售比例`, in `[0, shareholder_placement_share]`).
    pub locked_controlling_shareholder_share: f64,
    /// Expected Day-1 sell fraction among unrestricted shareholder-placed units (`in [0, 1]`).
    pub unrestricted_shareholder_day1_flip_rate: f64,
    /// Expected Day-1 sell fraction among online lottery retail winners (`网上中签首日抛售率`, in `[0, 1]`).
    pub online_lottery_day1_flip_rate: f64,
    /// Underlying stock price on listing morning (`> 0`).
    pub listing_morning_spot: f64,
    /// Initial conversion price (`> 0`).
    pub initial_conversion_price: f64,
    /// Pure bond floor per 100 par (`> 0`).
    pub pure_bond_floor_100: f64,
    /// Seasoned peer benchmark conversion premium rate at current parity (`>= -0.2`).
    pub peer_benchmark_conversion_premium_rate: f64,
    /// Seasoned peer benchmark pure-bond premium rate (`>= 0`).
    pub peer_benchmark_bond_floor_premium_rate: f64,
    /// Weight on parity-based valuation vs. bond-floor valuation in `[0, 1]`.
    pub parity_valuation_weight: f64,
    /// Expected Day-1 institutional & market-maker absorption demand (RMB, `> 0`).
    pub day1_institutional_absorption_demand_rmb: f64,
    /// Supply-demand price elasticity coefficient in `(0, 0.5]`.
    pub flipper_supply_discount_elasticity: f64,
}

impl CbListingDayPricingSpec {
    /// Use market spot, the resolved conversion price and the bridge floor per
    /// 100; issue-level placement and listing-day demand remain caller inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        issue_size_rmb: f64,
        shareholder_placement_share: f64,
        locked_controlling_shareholder_share: f64,
        unrestricted_shareholder_day1_flip_rate: f64,
        online_lottery_day1_flip_rate: f64,
        peer_benchmark_conversion_premium_rate: f64,
        peer_benchmark_bond_floor_premium_rate: f64,
        parity_valuation_weight: f64,
        day1_institutional_absorption_demand_rmb: f64,
        flipper_supply_discount_elasticity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            issue_size_rmb,
            shareholder_placement_share,
            locked_controlling_shareholder_share,
            unrestricted_shareholder_day1_flip_rate,
            online_lottery_day1_flip_rate,
            listing_morning_spot: ctx.market.spot,
            initial_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            pure_bond_floor_100: bridge.engine_bond_floor_per_100,
            peer_benchmark_conversion_premium_rate,
            peer_benchmark_bond_floor_premium_rate,
            parity_valuation_weight,
            day1_institutional_absorption_demand_rmb,
            flipper_supply_discount_elasticity,
        };
        evaluate_cb_listing_day_pricing_and_flipper_pressure(&candidate)?;
        Ok(candidate)
    }
}

/// Report for Chinese convertible bond listing-day valuation, call-auction band, and IPO flipper pressure.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbListingDayPricingReport {
    /// Listing-morning conversion parity per 100 par.
    pub listing_parity_100: f64,
    /// Seasoned fundamental fair clean price per 100 par before Day-1 flipper discount.
    pub fundamental_fair_clean_price_100: f64,
    /// Immediately tradable unrestricted par amount on Day 1 (RMB).
    pub day1_tradable_float_par_rmb: f64,
    /// Expected Day-1 IPO flipper sell par amount (RMB).
    pub expected_day1_flipper_sell_par_rmb: f64,
    /// Expected Day-1 flipper turnover rate as a fraction of tradable float (`in [0, 1]`).
    pub expected_day1_float_turnover_rate: f64,
    /// Day-1 IPO flipper supply discount in basis points (`>= 0`).
    pub day1_flipper_supply_discount_bps: f64,
    /// Expected Day-1 equilibrium clean price per 100 par (clamped to `[56.7, 157.3]`).
    pub expected_day1_equilibrium_price_100: f64,
    /// Expected 9:25 opening call-auction print per 100 par (clamped to `[70.0, 130.0]`).
    pub expected_opening_auction_price_100: f64,
    /// Whether the opening print hits `130.0` and triggers an immediate 9:30–10:00 suspension.
    pub triggers_immediate_opening_suspension: bool,
    /// Post-resumption (10:00) expected upside gap per 100 par above the capped 9:25 opening auction price (`>= 0`).
    pub post_resumption_upside_gap_100: f64,
}

/// Evaluate listing-day parity, the exchange call-auction band, and expected IPO flipper supply.
pub fn evaluate_cb_listing_day_pricing_and_flipper_pressure(
    spec: &CbListingDayPricingSpec,
) -> Result<CbListingDayPricingReport, crate::errors::CbPricingError> {
    let finite = [
        spec.issue_size_rmb,
        spec.shareholder_placement_share,
        spec.locked_controlling_shareholder_share,
        spec.unrestricted_shareholder_day1_flip_rate,
        spec.online_lottery_day1_flip_rate,
        spec.listing_morning_spot,
        spec.initial_conversion_price,
        spec.pure_bond_floor_100,
        spec.peer_benchmark_conversion_premium_rate,
        spec.peer_benchmark_bond_floor_premium_rate,
        spec.parity_valuation_weight,
        spec.day1_institutional_absorption_demand_rmb,
        spec.flipper_supply_discount_elasticity,
    ];
    if !all_finite(&finite) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "listing-day pricing inputs must be finite".into(),
        ));
    }
    if spec.issue_size_rmb <= 0.0
        || !(0.0..=1.0).contains(&spec.shareholder_placement_share)
        || !(0.0..=1.0).contains(&spec.locked_controlling_shareholder_share)
        || spec.locked_controlling_shareholder_share > spec.shareholder_placement_share + 1e-12
        || spec.locked_controlling_shareholder_share >= 1.0
        || !(0.0..=1.0).contains(&spec.unrestricted_shareholder_day1_flip_rate)
        || !(0.0..=1.0).contains(&spec.online_lottery_day1_flip_rate)
        || spec.listing_morning_spot <= 0.0
        || spec.initial_conversion_price <= 0.0
        || spec.pure_bond_floor_100 <= 0.0
        || spec.peer_benchmark_conversion_premium_rate < -0.2
        || spec.peer_benchmark_bond_floor_premium_rate < 0.0
        || !(0.0..=1.0).contains(&spec.parity_valuation_weight)
        || spec.day1_institutional_absorption_demand_rmb <= 0.0
        || !(0.0..=0.5).contains(&spec.flipper_supply_discount_elasticity)
        || spec.flipper_supply_discount_elasticity <= 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "listing-day pricing inputs are outside their domain".into(),
        ));
    }

    let listing_parity_100 = (100.0 / spec.initial_conversion_price) * spec.listing_morning_spot;
    let parity_implied_price =
        listing_parity_100 * (1.0 + spec.peer_benchmark_conversion_premium_rate);
    let bond_floor_implied_price =
        spec.pure_bond_floor_100 * (1.0 + spec.peer_benchmark_bond_floor_premium_rate);
    let fundamental_fair_clean_price_100 = (spec.parity_valuation_weight * parity_implied_price
        + (1.0 - spec.parity_valuation_weight) * bond_floor_implied_price)
        .max(spec.pure_bond_floor_100.min(parity_implied_price));

    let unrestricted_shareholder_share =
        (spec.shareholder_placement_share - spec.locked_controlling_shareholder_share).max(0.0);
    let online_lottery_share = (1.0 - spec.shareholder_placement_share).max(0.0);
    let day1_tradable_float_par_rmb =
        spec.issue_size_rmb * (1.0 - spec.locked_controlling_shareholder_share);
    let expected_day1_flipper_sell_par_rmb = spec.issue_size_rmb
        * (unrestricted_shareholder_share * spec.unrestricted_shareholder_day1_flip_rate
            + online_lottery_share * spec.online_lottery_day1_flip_rate);
    let expected_day1_float_turnover_rate =
        (expected_day1_flipper_sell_par_rmb / day1_tradable_float_par_rmb).clamp(0.0, 1.0);
    let expected_flipper_market_value_rmb =
        expected_day1_flipper_sell_par_rmb * (fundamental_fair_clean_price_100 / 100.0);
    let supply_demand_ratio =
        expected_flipper_market_value_rmb / spec.day1_institutional_absorption_demand_rmb;
    let day1_flipper_supply_discount_bps =
        10_000.0 * spec.flipper_supply_discount_elasticity * (supply_demand_ratio - 1.0).max(0.0);
    let raw_equilibrium_price =
        fundamental_fair_clean_price_100 * (-1e-4 * day1_flipper_supply_discount_bps).exp();
    let expected_day1_equilibrium_price_100 = raw_equilibrium_price.clamp(56.7, 157.3);
    let expected_opening_auction_price_100 = expected_day1_equilibrium_price_100.clamp(70.0, 130.0);
    let triggers_immediate_opening_suspension = expected_opening_auction_price_100 >= 130.0 - 1e-9;
    let post_resumption_upside_gap_100 =
        (expected_day1_equilibrium_price_100 - expected_opening_auction_price_100).max(0.0);
    let report = CbListingDayPricingReport {
        listing_parity_100,
        fundamental_fair_clean_price_100,
        day1_tradable_float_par_rmb,
        expected_day1_flipper_sell_par_rmb,
        expected_day1_float_turnover_rate,
        day1_flipper_supply_discount_bps,
        expected_day1_equilibrium_price_100,
        expected_opening_auction_price_100,
        triggers_immediate_opening_suspension,
        post_resumption_upside_gap_100,
    };
    if [
        report.listing_parity_100,
        report.fundamental_fair_clean_price_100,
        report.day1_tradable_float_par_rmb,
        report.expected_day1_flipper_sell_par_rmb,
        report.expected_day1_float_turnover_rate,
        report.day1_flipper_supply_discount_bps,
        report.expected_day1_equilibrium_price_100,
        report.expected_opening_auction_price_100,
        report.post_resumption_upside_gap_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExRightsPlacementArbitrageSpec {
    pub is_shanghai_venue_lot_rounding: bool,
    pub spot_price_t_minus_1: f64,
    pub total_shares_outstanding: f64,
    pub total_cb_issue_par_cny: f64,
    pub shares_purchased_by_investor: usize,
    pub expected_cb_listing_clean_price_100: f64,
    pub stock_round_trip_cost_rate: f64,
    pub cb_exit_commission_rate: f64,
    pub daily_stock_volatility: f64,
    pub ex_rights_sell_pressure_multiplier: f64,
}

impl CbExRightsPlacementArbitrageSpec {
    /// Bridge venue, spot, clean quote and volatility (30% if absent). Aggregate
    /// shares and issue par, investor size, costs and selling pressure are
    /// illustrative assumptions, not observed issuance or executable returns.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            is_shanghai_venue_lot_rounding: ctx.contract.spec.spec.venue
                == crate::contract::Venue::Sse,
            spot_price_t_minus_1: ctx.market.spot,
            total_shares_outstanding: 1_000_000_000.0,
            total_cb_issue_par_cny: 1_000_000_000.0,
            shares_purchased_by_investor: 1_000,
            expected_cb_listing_clean_price_100: bridge.effective_clean_price_per_100,
            stock_round_trip_cost_rate: 0.001,
            cb_exit_commission_rate: 0.0002,
            daily_stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility)
                / 252.0_f64.sqrt(),
            ex_rights_sell_pressure_multiplier: 1.0,
        };
        evaluate_cb_ex_rights_placement_arbitrage(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExRightsPlacementArbitrageReport {
    pub theoretical_cb_par_per_share_cny: f64,
    pub theoretical_cb_par_per_100_stock_cny: f64,
    pub stock_position_market_value_cny: f64,
    pub allocated_cb_par_cny: f64,
    pub effective_cb_par_per_100_stock_cny: f64,
    pub lot_rounding_amplification_ratio: f64,
    pub minimum_shares_for_shanghai_half_lot: usize,
    pub expected_cb_listing_net_profit_cny: f64,
    pub stock_round_trip_friction_cny: f64,
    pub breakeven_stock_drop_safety_cushion_pct: f64,
    pub expected_ex_rights_stock_gap_drop_pct: f64,
    pub unhedged_expected_net_profit_cny: f64,
    pub overnight_stock_va_r_99_cny: f64,
    pub return_on_committed_capital: f64,
}

pub fn evaluate_cb_ex_rights_placement_arbitrage(
    spec: &CbExRightsPlacementArbitrageSpec,
) -> Result<CbExRightsPlacementArbitrageReport, crate::errors::CcbError> {
    let floating_inputs = [
        spec.spot_price_t_minus_1,
        spec.total_shares_outstanding,
        spec.total_cb_issue_par_cny,
        spec.expected_cb_listing_clean_price_100,
        spec.stock_round_trip_cost_rate,
        spec.cb_exit_commission_rate,
        spec.daily_stock_volatility,
        spec.ex_rights_sell_pressure_multiplier,
    ];
    if !all_finite(&floating_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "ex-rights placement inputs must be finite".into(),
        ));
    }
    if spec.spot_price_t_minus_1 <= 0.0
        || spec.total_shares_outstanding <= 0.0
        || spec.total_cb_issue_par_cny <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "spot, shares outstanding, and issue par must be positive".into(),
        ));
    }
    if spec.shares_purchased_by_investor < 100 || spec.shares_purchased_by_investor % 100 != 0 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "shares purchased must be a positive 100-share lot multiple".into(),
        ));
    }
    if spec.expected_cb_listing_clean_price_100 <= 80.0
        || spec.expected_cb_listing_clean_price_100 > 250.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "expected CB listing price must be in (80, 250]".into(),
        ));
    }
    if !(0.0..0.05).contains(&spec.stock_round_trip_cost_rate)
        || !(0.0..0.02).contains(&spec.cb_exit_commission_rate)
        || !(0.0..0.50).contains(&spec.daily_stock_volatility)
        || !(0.0..=5.0).contains(&spec.ex_rights_sell_pressure_multiplier)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "ex-rights cost, volatility, and pressure inputs are outside their domains".into(),
        ));
    }

    let theoretical_cb_par_per_share_cny =
        spec.total_cb_issue_par_cny / spec.total_shares_outstanding;
    let theoretical_cb_par_per_100_stock_cny =
        100.0 * theoretical_cb_par_per_share_cny / spec.spot_price_t_minus_1;
    let stock_position_market_value_cny =
        spec.shares_purchased_by_investor as f64 * spec.spot_price_t_minus_1;
    let raw_entitlement_cny =
        spec.shares_purchased_by_investor as f64 * theoretical_cb_par_per_share_cny;
    let allocated_cb_par_cny = if spec.is_shanghai_venue_lot_rounding {
        ((raw_entitlement_cny / 1_000.0 + 0.5).floor()).max(0.0) * 1_000.0
    } else {
        (raw_entitlement_cny / 100.0).floor().max(0.0) * 100.0
    };
    if allocated_cb_par_cny <= 0.0 || !allocated_cb_par_cny.is_finite() {
        return Err(crate::errors::CcbError::InvalidRequest(
            "allocated CB par must be positive".into(),
        ));
    }
    let effective_cb_par_per_100_stock_cny =
        100.0 * allocated_cb_par_cny / stock_position_market_value_cny;
    let lot_rounding_amplification_ratio =
        effective_cb_par_per_100_stock_cny / theoretical_cb_par_per_100_stock_cny;

    let raw_min_shares_f64 = (500.0 / theoretical_cb_par_per_share_cny).ceil();
    if !raw_min_shares_f64.is_finite() || raw_min_shares_f64 > usize::MAX as f64 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "minimum half-lot share count is outside the supported range".into(),
        ));
    }
    let raw_min_shares = raw_min_shares_f64 as usize;
    let minimum_shares_for_shanghai_half_lot =
        ((raw_min_shares.saturating_add(99) / 100).max(1)) * 100;

    let gross_cb_profit_cny =
        (allocated_cb_par_cny / 100.0) * (spec.expected_cb_listing_clean_price_100 - 100.0);
    let cb_exit_cost_cny = (allocated_cb_par_cny / 100.0)
        * spec.expected_cb_listing_clean_price_100
        * spec.cb_exit_commission_rate;
    let expected_cb_listing_net_profit_cny = gross_cb_profit_cny - cb_exit_cost_cny;
    let stock_round_trip_friction_cny =
        stock_position_market_value_cny * spec.stock_round_trip_cost_rate;
    let breakeven_stock_drop_safety_cushion_pct = ((expected_cb_listing_net_profit_cny
        - stock_round_trip_friction_cny)
        / stock_position_market_value_cny)
        .max(0.0);
    let total_equity_market_cap_cny = spec.total_shares_outstanding * spec.spot_price_t_minus_1;
    let implied_issue_wealth_transfer_ratio = (spec.total_cb_issue_par_cny
        * (spec.expected_cb_listing_clean_price_100 / 100.0 - 1.0).max(0.0))
        / total_equity_market_cap_cny;
    let expected_ex_rights_stock_gap_drop_pct =
        implied_issue_wealth_transfer_ratio * spec.ex_rights_sell_pressure_multiplier;
    let unhedged_expected_net_profit_cny = expected_cb_listing_net_profit_cny
        - stock_round_trip_friction_cny
        - stock_position_market_value_cny * expected_ex_rights_stock_gap_drop_pct;
    let overnight_stock_va_r_99_cny =
        2.326_347_874_040_840_8 * spec.daily_stock_volatility * stock_position_market_value_cny;
    let return_on_committed_capital =
        unhedged_expected_net_profit_cny / (stock_position_market_value_cny + allocated_cb_par_cny);

    let report = CbExRightsPlacementArbitrageReport {
        theoretical_cb_par_per_share_cny,
        theoretical_cb_par_per_100_stock_cny,
        stock_position_market_value_cny,
        allocated_cb_par_cny,
        effective_cb_par_per_100_stock_cny,
        lot_rounding_amplification_ratio,
        minimum_shares_for_shanghai_half_lot,
        expected_cb_listing_net_profit_cny,
        stock_round_trip_friction_cny,
        breakeven_stock_drop_safety_cushion_pct,
        expected_ex_rights_stock_gap_drop_pct,
        unhedged_expected_net_profit_cny,
        overnight_stock_va_r_99_cny,
        return_on_committed_capital,
    };
    if [
        report.theoretical_cb_par_per_share_cny,
        report.theoretical_cb_par_per_100_stock_cny,
        report.stock_position_market_value_cny,
        report.allocated_cb_par_cny,
        report.effective_cb_par_per_100_stock_cny,
        report.lot_rounding_amplification_ratio,
        report.expected_cb_listing_net_profit_cny,
        report.stock_round_trip_friction_cny,
        report.breakeven_stock_drop_safety_cushion_pct,
        report.expected_ex_rights_stock_gap_drop_pct,
        report.unhedged_expected_net_profit_cny,
        report.overnight_stock_va_r_99_cny,
        report.return_on_committed_capital,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "ex-rights placement result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingConsolidationSpec {
    pub spot_price: f64,
    pub conversion_price: f64,
    pub cb_clean_price_100: f64,
    pub trading_days_to_conversion_open: usize,
    pub cumulative_post_ipo_turnover_rate: f64,
    pub retail_initial_allotment_fraction: f64,
    pub stock_borrow_annual_rate: f64,
    pub funding_annual_rate: f64,
    pub expected_dividend_yield_annual: f64,
    pub equity_volatility_annual: f64,
}

impl CbSubNewListingConsolidationSpec {
    /// Seed convergence inputs from observed spot, conversion price and clean
    /// price. Calendar days to conversion are scaled by 252/365, rounded up and
    /// bounded to 1..=130 as a trading-day proxy, not an exchange-day count.
    /// Assume one turn of turnover, 50% retail allotment, 3% stock borrow, 2.5%
    /// funding and no dividends; missing equity volatility defaults to 30%.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let days_to_conversion =
            (ctx.contract.spec.spec.conversion.window_start - ctx.contract.valuation_date) as f64;
        let spec = Self {
            spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            cb_clean_price_100: bridge.effective_clean_price_per_100,
            trading_days_to_conversion_open: (days_to_conversion * 252.0 / 365.0)
                .ceil()
                .clamp(1.0, 130.0) as usize,
            cumulative_post_ipo_turnover_rate: 1.0,
            retail_initial_allotment_fraction: 0.50,
            stock_borrow_annual_rate: 0.03,
            funding_annual_rate: 0.025,
            expected_dividend_yield_annual: 0.0,
            equity_volatility_annual: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
        };
        evaluate_cb_sub_new_listing_and_unlock_convergence(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingConsolidationReport {
    pub conversion_parity_100: f64,
    pub observed_conversion_premium_rate: f64,
    pub observed_parity_discount_100: f64,
    pub remaining_retail_flipper_overhang_fraction: f64,
    pub institutional_chip_consolidation_score: f64,
    pub lockup_horizon_years: f64,
    pub theoretical_lockup_hedge_carry_cost_100: f64,
    pub unhedged_lockup_atm_put_protection_cost_100: f64,
    pub net_locked_in_convergence_arbitrage_100: f64,
    pub annualized_convergence_arbitrage_yield: f64,
}

pub fn evaluate_cb_sub_new_listing_and_unlock_convergence(
    spec: &CbSubNewListingConsolidationSpec,
) -> Result<CbSubNewListingConsolidationReport, crate::errors::CcbError> {
    let numeric_inputs = [
        spec.spot_price,
        spec.conversion_price,
        spec.cb_clean_price_100,
        spec.cumulative_post_ipo_turnover_rate,
        spec.retail_initial_allotment_fraction,
        spec.stock_borrow_annual_rate,
        spec.funding_annual_rate,
        spec.expected_dividend_yield_annual,
        spec.equity_volatility_annual,
    ];
    if !all_finite(&numeric_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "sub-new convertible-bond inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.cb_clean_price_100 <= 0.0
        || !(1..=130).contains(&spec.trading_days_to_conversion_open)
        || !(0.0..=20.0).contains(&spec.cumulative_post_ipo_turnover_rate)
        || !(0.0..=1.0).contains(&spec.retail_initial_allotment_fraction)
        || !(0.0..=0.30).contains(&spec.stock_borrow_annual_rate)
        || !(0.0..=0.15).contains(&spec.funding_annual_rate)
        || !(0.0..=0.15).contains(&spec.expected_dividend_yield_annual)
        || !(0.0 < spec.equity_volatility_annual && spec.equity_volatility_annual <= 2.0)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "sub-new convertible-bond inputs are outside their domains".into(),
        ));
    }

    let conversion_parity_100 = 100.0 * spec.spot_price / spec.conversion_price;
    let observed_conversion_premium_rate =
        (spec.cb_clean_price_100 - conversion_parity_100) / conversion_parity_100;
    let observed_parity_discount_100 = (conversion_parity_100 - spec.cb_clean_price_100).max(0.0);
    let remaining_retail_flipper_overhang_fraction = spec.retail_initial_allotment_fraction
        * (-0.85 * spec.cumulative_post_ipo_turnover_rate).exp();
    let institutional_chip_consolidation_score =
        (1.0 - remaining_retail_flipper_overhang_fraction).clamp(0.0, 1.0);
    let lockup_horizon_years = spec.trading_days_to_conversion_open as f64 / 252.0;
    let theoretical_lockup_hedge_carry_cost_100 = (conversion_parity_100
        * (spec.stock_borrow_annual_rate + spec.expected_dividend_yield_annual)
        + spec.cb_clean_price_100 * spec.funding_annual_rate)
        * lockup_horizon_years;
    let atm_put_per_share = ql_vol::black_scholes_price(
        spec.spot_price,
        spec.spot_price,
        spec.equity_volatility_annual,
        lockup_horizon_years,
        spec.funding_annual_rate,
        spec.expected_dividend_yield_annual,
        false,
    );
    let unhedged_lockup_atm_put_protection_cost_100 =
        (100.0 / spec.conversion_price) * atm_put_per_share;
    let net_locked_in_convergence_arbitrage_100 =
        observed_parity_discount_100 - theoretical_lockup_hedge_carry_cost_100;
    let annualized_convergence_arbitrage_yield =
        (net_locked_in_convergence_arbitrage_100 / spec.cb_clean_price_100) / lockup_horizon_years;
    let report = CbSubNewListingConsolidationReport {
        conversion_parity_100,
        observed_conversion_premium_rate,
        observed_parity_discount_100,
        remaining_retail_flipper_overhang_fraction,
        institutional_chip_consolidation_score,
        lockup_horizon_years,
        theoretical_lockup_hedge_carry_cost_100,
        unhedged_lockup_atm_put_protection_cost_100,
        net_locked_in_convergence_arbitrage_100,
        annualized_convergence_arbitrage_yield,
    };
    if [
        report.conversion_parity_100,
        report.observed_conversion_premium_rate,
        report.observed_parity_discount_100,
        report.remaining_retail_flipper_overhang_fraction,
        report.institutional_chip_consolidation_score,
        report.lockup_horizon_years,
        report.theoretical_lockup_hedge_carry_cost_100,
        report.unhedged_lockup_atm_put_protection_cost_100,
        report.net_locked_in_convergence_arbitrage_100,
        report.annualized_convergence_arbitrage_yield,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "sub-new convertible-bond result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConversionUnlockArbitrageSpec {
    pub cb_dirty_price_100: f64,
    pub stock_spot_price: f64,
    pub conversion_price: f64,
    pub days_until_conversion_window_opens: usize,
    pub annual_stock_borrow_fee_rate: f64,
    pub annual_funding_cost_rate: f64,
    pub stock_annualized_volatility: f64,
    pub expected_first_day_conversion_share_of_float: f64,
    pub unlock_day_stock_price_impact_coefficient: f64,
    pub round_trip_execution_cost_100: f64,
}

impl CbPreConversionUnlockArbitrageSpec {
    /// Resolve the market inputs while retaining the whole-trading-day horizon.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        days_until_conversion_window_opens: f64,
        annual_stock_borrow_fee_rate: f64,
        annual_funding_cost_rate: f64,
        expected_first_day_conversion_share_of_float: f64,
        unlock_day_stock_price_impact_coefficient: f64,
        round_trip_execution_cost_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        if !days_until_conversion_window_opens.is_finite()
            || !(1.0..=252.0).contains(&days_until_conversion_window_opens)
            || days_until_conversion_window_opens.fract() != 0.0
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "conversion-window opening days must be whole trading days in 1..=252".into(),
            ));
        }
        let stock_annualized_volatility = ctx
            .market
            .equity_vol_view(crate::market::CurveExtrapolation::Reject)?
            .implied_volatility(bridge.remaining_maturity_years, ctx.market.spot)?;
        let spec = Self {
            cb_dirty_price_100: bridge.effective_dirty_price_per_100,
            stock_spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            days_until_conversion_window_opens: days_until_conversion_window_opens as usize,
            annual_stock_borrow_fee_rate,
            annual_funding_cost_rate,
            stock_annualized_volatility,
            expected_first_day_conversion_share_of_float,
            unlock_day_stock_price_impact_coefficient,
            round_trip_execution_cost_100,
        };
        evaluate_cb_pre_conversion_unlock_negative_premium_arbitrage(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConversionUnlockArbitrageReport {
    pub holding_horizon_years: f64,
    pub conversion_ratio: f64,
    pub current_conversion_parity_100: f64,
    pub current_conversion_premium_ratio: f64,
    pub raw_negative_premium_discount_100: f64,
    pub short_borrow_and_funding_carry_cost_100: f64,
    pub locked_short_hedge_net_arbitrage_profit_100: f64,
    pub locked_short_hedge_annualized_return: f64,
    pub unlock_day_selling_pressure_slippage_100: f64,
    pub unhedged_holding_95_var_100: f64,
    pub unhedged_breakeven_stock_drawdown_ratio: f64,
}

pub fn evaluate_cb_pre_conversion_unlock_negative_premium_arbitrage(
    spec: &CbPreConversionUnlockArbitrageSpec,
) -> Result<CbPreConversionUnlockArbitrageReport, crate::errors::CcbError> {
    if !spec.cb_dirty_price_100.is_finite() || spec.cb_dirty_price_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond dirty price must be finite and positive".into(),
        ));
    }
    if !spec.stock_spot_price.is_finite() || spec.stock_spot_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "stock spot price must be finite and positive".into(),
        ));
    }
    if !spec.conversion_price.is_finite() || spec.conversion_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "conversion price must be finite and positive".into(),
        ));
    }
    if !(1..=252).contains(&spec.days_until_conversion_window_opens) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "conversion-window opening days must be in 1..=252".into(),
        ));
    }
    if !spec.annual_stock_borrow_fee_rate.is_finite()
        || !(0.0..=0.50).contains(&spec.annual_stock_borrow_fee_rate)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "annual stock borrow fee rate must be finite and in [0, 0.50]".into(),
        ));
    }
    if !spec.annual_funding_cost_rate.is_finite()
        || !(0.0..=0.25).contains(&spec.annual_funding_cost_rate)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "annual funding cost rate must be finite and in [0, 0.25]".into(),
        ));
    }
    if !spec.stock_annualized_volatility.is_finite()
        || spec.stock_annualized_volatility <= 0.0
        || spec.stock_annualized_volatility > 3.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "stock volatility must be finite, positive, and at most 3.0".into(),
        ));
    }
    if !spec
        .expected_first_day_conversion_share_of_float
        .is_finite()
        || !(0.0..=0.50).contains(&spec.expected_first_day_conversion_share_of_float)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "expected first-day conversion share must be finite and in [0, 0.50]".into(),
        ));
    }
    if !spec.unlock_day_stock_price_impact_coefficient.is_finite()
        || !(0.0..=2.0).contains(&spec.unlock_day_stock_price_impact_coefficient)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "unlock-day stock-price impact coefficient must be finite and in [0, 2.0]".into(),
        ));
    }
    if !spec.round_trip_execution_cost_100.is_finite()
        || !(0.0..=10.0).contains(&spec.round_trip_execution_cost_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "round-trip execution cost must be finite and in [0, 10]".into(),
        ));
    }

    let holding_horizon_years = spec.days_until_conversion_window_opens as f64 / 252.0;
    let conversion_ratio = 100.0 / spec.conversion_price;
    let current_conversion_parity_100 = conversion_ratio * spec.stock_spot_price;
    let current_conversion_premium_ratio =
        spec.cb_dirty_price_100 / current_conversion_parity_100 - 1.0;
    let raw_negative_premium_discount_100 =
        (current_conversion_parity_100 - spec.cb_dirty_price_100).max(0.0);
    let short_borrow_and_funding_carry_cost_100 =
        current_conversion_parity_100 * spec.annual_stock_borrow_fee_rate * holding_horizon_years
            + spec.cb_dirty_price_100 * spec.annual_funding_cost_rate * holding_horizon_years;
    let locked_short_hedge_net_arbitrage_profit_100 = raw_negative_premium_discount_100
        - short_borrow_and_funding_carry_cost_100
        - spec.round_trip_execution_cost_100;
    let locked_short_hedge_annualized_return = (locked_short_hedge_net_arbitrage_profit_100
        / spec.cb_dirty_price_100)
        / holding_horizon_years;
    let unlock_day_selling_pressure_slippage_100 = current_conversion_parity_100
        * spec.unlock_day_stock_price_impact_coefficient
        * spec.expected_first_day_conversion_share_of_float;
    let unhedged_holding_95_var_100 = 1.6448536269514722
        * current_conversion_parity_100
        * spec.stock_annualized_volatility
        * holding_horizon_years.sqrt();
    let unhedged_breakeven_stock_drawdown_ratio = (raw_negative_premium_discount_100
        - unlock_day_selling_pressure_slippage_100
        - spec.round_trip_execution_cost_100)
        .max(0.0)
        / current_conversion_parity_100;

    let report = CbPreConversionUnlockArbitrageReport {
        holding_horizon_years,
        conversion_ratio,
        current_conversion_parity_100,
        current_conversion_premium_ratio,
        raw_negative_premium_discount_100,
        short_borrow_and_funding_carry_cost_100,
        locked_short_hedge_net_arbitrage_profit_100,
        locked_short_hedge_annualized_return,
        unlock_day_selling_pressure_slippage_100,
        unhedged_holding_95_var_100,
        unhedged_breakeven_stock_drawdown_ratio,
    };
    if [
        report.holding_horizon_years,
        report.conversion_ratio,
        report.current_conversion_parity_100,
        report.current_conversion_premium_ratio,
        report.raw_negative_premium_discount_100,
        report.short_borrow_and_funding_carry_cost_100,
        report.locked_short_hedge_net_arbitrage_profit_100,
        report.locked_short_hedge_annualized_return,
        report.unlock_day_selling_pressure_slippage_100,
        report.unhedged_holding_95_var_100,
        report.unhedged_breakeven_stock_drawdown_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-conversion arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMajorShareholderPlacementFinancingSpec {
    pub total_cb_issue_amount_yuan: f64,
    pub major_shareholder_ownership_ratio: f64,
    pub shareholder_placement_participation_ratio: f64,
    pub debt_financed_subscription_fraction: f64,
    pub annualized_pledge_financing_rate: f64,
    pub upfront_channel_and_advisory_fee_ratio: f64,
    pub lockup_holding_period_years: f64,
    pub expected_coupon_accrual_during_lockup_100: f64,
    pub post_unlock_expected_cb_market_price_100: f64,
    pub block_trade_and_10pct_disclosure_slippage_ratio: f64,
    pub target_annualized_roe_on_own_capital: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMajorShareholderPlacementFinancingReport {
    pub subscribed_cb_par_amount_yuan: f64,
    pub shareholder_share_of_total_issue_ratio: f64,
    pub mandatory_10pct_disclosure_filings_for_full_exit: usize,
    pub borrowed_financing_principal_yuan: f64,
    pub own_equity_capital_committed_yuan: f64,
    pub financing_interest_and_fee_per_100_par: f64,
    pub net_holding_cost_per_100_par: f64,
    pub breakeven_unlock_market_price_100: f64,
    pub target_roe_unlock_market_price_100: f64,
    pub net_realized_exit_price_per_100_par: f64,
    pub net_profit_per_100_par: f64,
    pub total_shareholder_net_profit_yuan: f64,
    pub has_downward_reset_or_bullish_release_incentive: bool,
}

pub fn evaluate_cb_major_shareholder_placement_financing_and_unlock_breakeven(
    spec: &CbMajorShareholderPlacementFinancingSpec,
) -> Result<CbMajorShareholderPlacementFinancingReport, crate::errors::CcbError> {
    if !spec.total_cb_issue_amount_yuan.is_finite()
        || spec.total_cb_issue_amount_yuan <= 0.0
        || !spec.major_shareholder_ownership_ratio.is_finite()
        || !(0.05..=0.90).contains(&spec.major_shareholder_ownership_ratio)
        || spec.major_shareholder_ownership_ratio <= 0.05
        || !spec.shareholder_placement_participation_ratio.is_finite()
        || !(0.0..=1.0).contains(&spec.shareholder_placement_participation_ratio)
        || spec.shareholder_placement_participation_ratio <= 0.0
        || !spec.debt_financed_subscription_fraction.is_finite()
        || !(0.0..=1.0).contains(&spec.debt_financed_subscription_fraction)
        || !spec.annualized_pledge_financing_rate.is_finite()
        || !(0.0..=0.25).contains(&spec.annualized_pledge_financing_rate)
        || !spec.upfront_channel_and_advisory_fee_ratio.is_finite()
        || !(0.0..=0.05).contains(&spec.upfront_channel_and_advisory_fee_ratio)
        || !spec.lockup_holding_period_years.is_finite()
        || !(0.25..=2.0).contains(&spec.lockup_holding_period_years)
        || !spec.expected_coupon_accrual_during_lockup_100.is_finite()
        || !(0.0..=5.0).contains(&spec.expected_coupon_accrual_during_lockup_100)
        || !spec.post_unlock_expected_cb_market_price_100.is_finite()
        || !(70.0..=250.0).contains(&spec.post_unlock_expected_cb_market_price_100)
        || !spec
            .block_trade_and_10pct_disclosure_slippage_ratio
            .is_finite()
        || !(0.0..=0.15).contains(&spec.block_trade_and_10pct_disclosure_slippage_ratio)
        || !spec.target_annualized_roe_on_own_capital.is_finite()
        || !(0.0..=0.50).contains(&spec.target_annualized_roe_on_own_capital)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "major-shareholder placement financing inputs violate their domains".into(),
        ));
    }

    let shareholder_share_of_total_issue_ratio =
        spec.major_shareholder_ownership_ratio * spec.shareholder_placement_participation_ratio;
    let subscribed_cb_par_amount_yuan =
        spec.total_cb_issue_amount_yuan * shareholder_share_of_total_issue_ratio;
    let mandatory_10pct_disclosure_filings_for_full_exit =
        (shareholder_share_of_total_issue_ratio / 0.10).floor() as usize;
    let borrowed_financing_principal_yuan =
        subscribed_cb_par_amount_yuan * spec.debt_financed_subscription_fraction;
    let own_equity_capital_committed_yuan =
        subscribed_cb_par_amount_yuan * (1.0 - spec.debt_financed_subscription_fraction);
    let financing_interest_and_fee_per_100_par = 100.0
        * (spec.debt_financed_subscription_fraction
            * spec.annualized_pledge_financing_rate
            * spec.lockup_holding_period_years
            + spec.upfront_channel_and_advisory_fee_ratio);
    let net_holding_cost_per_100_par = (financing_interest_and_fee_per_100_par
        - spec.expected_coupon_accrual_during_lockup_100)
        .max(0.0);
    let slippage_keep = 1.0 - spec.block_trade_and_10pct_disclosure_slippage_ratio;
    let breakeven_unlock_market_price_100 = (100.0 + financing_interest_and_fee_per_100_par
        - spec.expected_coupon_accrual_during_lockup_100)
        / slippage_keep;
    let target_roe_unlock_market_price_100 = (100.0 + financing_interest_and_fee_per_100_par
        - spec.expected_coupon_accrual_during_lockup_100
        + 100.0
            * (1.0 - spec.debt_financed_subscription_fraction)
            * spec.target_annualized_roe_on_own_capital
            * spec.lockup_holding_period_years)
        / slippage_keep;
    let net_realized_exit_price_per_100_par = spec.post_unlock_expected_cb_market_price_100
        * slippage_keep
        + spec.expected_coupon_accrual_during_lockup_100;
    let net_profit_per_100_par =
        net_realized_exit_price_per_100_par - 100.0 - financing_interest_and_fee_per_100_par;
    let total_shareholder_net_profit_yuan =
        subscribed_cb_par_amount_yuan * (net_profit_per_100_par / 100.0);
    let report = CbMajorShareholderPlacementFinancingReport {
        subscribed_cb_par_amount_yuan,
        shareholder_share_of_total_issue_ratio,
        mandatory_10pct_disclosure_filings_for_full_exit,
        borrowed_financing_principal_yuan,
        own_equity_capital_committed_yuan,
        financing_interest_and_fee_per_100_par,
        net_holding_cost_per_100_par,
        breakeven_unlock_market_price_100,
        target_roe_unlock_market_price_100,
        net_realized_exit_price_per_100_par,
        net_profit_per_100_par,
        total_shareholder_net_profit_yuan,
        has_downward_reset_or_bullish_release_incentive: spec
            .post_unlock_expected_cb_market_price_100
            < target_roe_unlock_market_price_100,
    };
    if [
        report.subscribed_cb_par_amount_yuan,
        report.shareholder_share_of_total_issue_ratio,
        report.borrowed_financing_principal_yuan,
        report.own_equity_capital_committed_yuan,
        report.financing_interest_and_fee_per_100_par,
        report.net_holding_cost_per_100_par,
        report.breakeven_unlock_market_price_100,
        report.target_roe_unlock_market_price_100,
        report.net_realized_exit_price_per_100_par,
        report.net_profit_per_100_par,
        report.total_shareholder_net_profit_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "major-shareholder placement financing result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConversionLockupArbitrageSpec {
    pub cb_dirty_price_per_100: f64,
    pub current_stock_price: f64,
    pub initial_conversion_price: f64,
    pub remaining_days_to_conversion_window: f64,
    pub stock_borrow_annual_fee_rate: f64,
    pub short_margin_deposit_ratio: f64,
    pub funding_opportunity_cost_rate: f64,
    pub expected_cash_dividend_per_share_before_entry: f64,
    pub probability_of_forced_recall: f64,
    pub expected_loss_per_100_if_recalled: f64,
}

impl CbPreConversionLockupArbitrageSpec {
    /// Derive contract prices while retaining the existing dividend, funding,
    /// margin-deposit and recall-loss scenario conventions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        remaining_days_to_conversion_window: f64,
        stock_borrow_annual_fee_rate: f64,
        short_margin_deposit_ratio: f64,
        funding_opportunity_cost_rate: f64,
        expected_cash_dividend_per_share_before_entry: f64,
        probability_of_forced_recall: f64,
        expected_loss_per_100_if_recalled: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_dirty_price_per_100 = bridge.effective_dirty_price_per_100.clamp(80.01, 400.0);
        let current_stock_price = ctx.market.spot;
        let initial_conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        Ok(Self {
            cb_dirty_price_per_100,
            current_stock_price,
            initial_conversion_price,
            remaining_days_to_conversion_window,
            stock_borrow_annual_fee_rate,
            short_margin_deposit_ratio,
            funding_opportunity_cost_rate,
            expected_cash_dividend_per_share_before_entry,
            probability_of_forced_recall,
            expected_loss_per_100_if_recalled,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConversionLockupArbitrageReport {
    pub initial_conversion_parity_100: f64,
    pub initial_negative_conversion_premium_ratio: f64,
    pub gross_locked_discount_spread_per_100: f64,
    pub dividend_adjusted_conversion_price: f64,
    pub dividend_clause_net_extra_share_bonus_per_100: f64,
    pub holding_period_borrow_and_margin_cost_per_100: f64,
    pub expected_recall_tail_cost_per_100: f64,
    pub expected_net_arbitrage_profit_per_100: f64,
    pub annualized_net_arbitrage_return_rate: f64,
    pub breakeven_stock_borrow_annual_fee_rate: f64,
}

pub fn evaluate_cb_pre_conversion_lockup_negative_premium_box_arbitrage(
    spec: &CbPreConversionLockupArbitrageSpec,
) -> Result<CbPreConversionLockupArbitrageReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.cb_dirty_price_per_100,
        spec.current_stock_price,
        spec.initial_conversion_price,
        spec.remaining_days_to_conversion_window,
        spec.stock_borrow_annual_fee_rate,
        spec.short_margin_deposit_ratio,
        spec.funding_opportunity_cost_rate,
        spec.expected_cash_dividend_per_share_before_entry,
        spec.probability_of_forced_recall,
        spec.expected_loss_per_100_if_recalled,
    ];
    if !all_finite(&finite_inputs)
        || !(spec.cb_dirty_price_per_100 > 80.0 && spec.cb_dirty_price_per_100 <= 400.0)
        || spec.current_stock_price <= 0.0
        || spec.initial_conversion_price <= 0.0
        || !(1.0..=185.0).contains(&spec.remaining_days_to_conversion_window)
        || !(0.005..=0.35).contains(&spec.stock_borrow_annual_fee_rate)
        || !(0.20..=1.20).contains(&spec.short_margin_deposit_ratio)
        || !(0.0..=0.15).contains(&spec.funding_opportunity_cost_rate)
        || !(spec.expected_cash_dividend_per_share_before_entry >= 0.0
            && spec.expected_cash_dividend_per_share_before_entry
                < 0.30 * spec.initial_conversion_price)
        || !(0.0..=0.80).contains(&spec.probability_of_forced_recall)
        || !(0.0..=40.0).contains(&spec.expected_loss_per_100_if_recalled)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-conversion lockup arbitrage inputs are outside the finite domain".into(),
        ));
    }

    let initial_conversion_parity_100 =
        100.0 * spec.current_stock_price / spec.initial_conversion_price;
    if !initial_conversion_parity_100.is_finite()
        || spec.cb_dirty_price_per_100 >= initial_conversion_parity_100
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible bond must trade below initial conversion parity".into(),
        ));
    }

    let initial_negative_conversion_premium_ratio = (spec.cb_dirty_price_per_100
        - initial_conversion_parity_100)
        / initial_conversion_parity_100;
    let gross_locked_discount_spread_per_100 =
        initial_conversion_parity_100 - spec.cb_dirty_price_per_100;
    let dividend_adjusted_conversion_price =
        spec.initial_conversion_price - spec.expected_cash_dividend_per_share_before_entry;
    let ex_dividend_stock_price =
        (spec.current_stock_price - spec.expected_cash_dividend_per_share_before_entry).max(0.01);
    let extra_shares_from_reset =
        (100.0 / dividend_adjusted_conversion_price) - (100.0 / spec.initial_conversion_price);
    let short_dividend_reimbursement = (100.0 / spec.initial_conversion_price)
        * spec.expected_cash_dividend_per_share_before_entry;
    let dividend_clause_net_extra_share_bonus_per_100 =
        (extra_shares_from_reset * ex_dividend_stock_price - short_dividend_reimbursement).max(0.0);
    let tau = spec.remaining_days_to_conversion_window / 365.0;
    let holding_period_borrow_and_margin_cost_per_100 = initial_conversion_parity_100
        * tau
        * (spec.stock_borrow_annual_fee_rate
            + spec.short_margin_deposit_ratio * spec.funding_opportunity_cost_rate);
    let expected_recall_tail_cost_per_100 =
        spec.probability_of_forced_recall * spec.expected_loss_per_100_if_recalled;
    let expected_net_arbitrage_profit_per_100 = gross_locked_discount_spread_per_100
        + dividend_clause_net_extra_share_bonus_per_100
        - holding_period_borrow_and_margin_cost_per_100
        - expected_recall_tail_cost_per_100;
    let total_capital_deployed_per_100 = spec.cb_dirty_price_per_100
        + initial_conversion_parity_100 * spec.short_margin_deposit_ratio;
    let annualized_net_arbitrage_return_rate =
        (expected_net_arbitrage_profit_per_100 / total_capital_deployed_per_100) / tau;
    let breakeven_stock_borrow_annual_fee_rate = ((gross_locked_discount_spread_per_100
        + dividend_clause_net_extra_share_bonus_per_100
        - expected_recall_tail_cost_per_100)
        / (initial_conversion_parity_100 * tau))
        - spec.short_margin_deposit_ratio * spec.funding_opportunity_cost_rate;

    let report = CbPreConversionLockupArbitrageReport {
        initial_conversion_parity_100,
        initial_negative_conversion_premium_ratio,
        gross_locked_discount_spread_per_100,
        dividend_adjusted_conversion_price,
        dividend_clause_net_extra_share_bonus_per_100,
        holding_period_borrow_and_margin_cost_per_100,
        expected_recall_tail_cost_per_100,
        expected_net_arbitrage_profit_per_100,
        annualized_net_arbitrage_return_rate,
        breakeven_stock_borrow_annual_fee_rate,
    };
    let report_values = [
        report.initial_conversion_parity_100,
        report.initial_negative_conversion_premium_ratio,
        report.gross_locked_discount_spread_per_100,
        report.dividend_adjusted_conversion_price,
        report.dividend_clause_net_extra_share_bonus_per_100,
        report.holding_period_borrow_and_margin_cost_per_100,
        report.expected_recall_tail_cost_per_100,
        report.expected_net_arbitrage_profit_per_100,
        report.annualized_net_arbitrage_return_rate,
        report.breakeven_stock_borrow_annual_fee_rate,
    ];
    if !all_finite(&report_values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-conversion lockup arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingGoldenPitSpec {
    pub sub_new_cb_market_price_yuan: f64,
    pub conversion_parity_100: f64,
    pub pure_bond_floor_yuan: f64,
    pub seasoned_peer_fair_conversion_premium_rate: f64,
    pub cumulative_free_float_turnover_since_listing: f64,
    pub target_chip_settlement_turnover_threshold: f64,
    pub expected_reversion_horizon_days: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingGoldenPitReport {
    pub sub_new_observed_conversion_premium_rate: f64,
    pub seasoned_peer_fair_cb_price_yuan: f64,
    pub sub_new_valuation_discount_yuan: f64,
    pub sub_new_valuation_discount_bps: f64,
    pub downside_cushion_to_bond_floor_pct: f64,
    pub chip_settlement_completion_ratio: f64,
    pub expected_annualized_reversion_alpha: f64,
    pub is_golden_pit_entry_signal: bool,
}

pub fn evaluate_cb_sub_new_listing_golden_pit_and_chip_settlement(
    spec: &CbSubNewListingGoldenPitSpec,
) -> Result<CbSubNewListingGoldenPitReport, crate::errors::CcbError> {
    let valid = spec.sub_new_cb_market_price_yuan.is_finite()
        && spec.conversion_parity_100.is_finite()
        && spec.pure_bond_floor_yuan.is_finite()
        && spec.seasoned_peer_fair_conversion_premium_rate.is_finite()
        && spec
            .cumulative_free_float_turnover_since_listing
            .is_finite()
        && spec.target_chip_settlement_turnover_threshold.is_finite()
        && (70.0..=200.0).contains(&spec.sub_new_cb_market_price_yuan)
        && (50.0..=160.0).contains(&spec.conversion_parity_100)
        && (60.0..=120.0).contains(&spec.pure_bond_floor_yuan)
        && spec.pure_bond_floor_yuan <= spec.sub_new_cb_market_price_yuan
        && (0.02..=0.80).contains(&spec.seasoned_peer_fair_conversion_premium_rate)
        && (0.10..=10.0).contains(&spec.cumulative_free_float_turnover_since_listing)
        && (0.80..=5.0).contains(&spec.target_chip_settlement_turnover_threshold)
        && (3..=60).contains(&spec.expected_reversion_horizon_days);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-new listing golden-pit input is invalid".into(),
        ));
    }

    let sub_new_observed_conversion_premium_rate = (spec.sub_new_cb_market_price_yuan
        - spec.conversion_parity_100)
        / spec.conversion_parity_100;
    let seasoned_peer_fair_cb_price_yuan = (spec.conversion_parity_100
        * (1.0 + spec.seasoned_peer_fair_conversion_premium_rate))
        .max(spec.pure_bond_floor_yuan);
    let sub_new_valuation_discount_yuan =
        seasoned_peer_fair_cb_price_yuan - spec.sub_new_cb_market_price_yuan;
    let sub_new_valuation_discount_bps =
        10_000.0 * sub_new_valuation_discount_yuan / spec.sub_new_cb_market_price_yuan;
    let downside_cushion_to_bond_floor_pct = (spec.sub_new_cb_market_price_yuan
        - spec.pure_bond_floor_yuan)
        / spec.sub_new_cb_market_price_yuan;
    let chip_settlement_completion_ratio = (spec.cumulative_free_float_turnover_since_listing
        / spec.target_chip_settlement_turnover_threshold)
        .clamp(0.0, 1.0);
    let expected_period_return =
        (sub_new_valuation_discount_yuan / spec.sub_new_cb_market_price_yuan).max(0.0)
            * chip_settlement_completion_ratio;
    let expected_annualized_reversion_alpha =
        expected_period_return * (242.0 / spec.expected_reversion_horizon_days as f64);
    let is_golden_pit_entry_signal = sub_new_valuation_discount_bps >= 150.0
        && chip_settlement_completion_ratio >= 0.70
        && downside_cushion_to_bond_floor_pct <= 0.15;
    let report = CbSubNewListingGoldenPitReport {
        sub_new_observed_conversion_premium_rate,
        seasoned_peer_fair_cb_price_yuan,
        sub_new_valuation_discount_yuan,
        sub_new_valuation_discount_bps,
        downside_cushion_to_bond_floor_pct,
        chip_settlement_completion_ratio,
        expected_annualized_reversion_alpha,
        is_golden_pit_entry_signal,
    };
    let numeric_fields = [
        report.sub_new_observed_conversion_premium_rate,
        report.seasoned_peer_fair_cb_price_yuan,
        report.sub_new_valuation_discount_yuan,
        report.sub_new_valuation_discount_bps,
        report.downside_cushion_to_bond_floor_pct,
        report.chip_settlement_completion_ratio,
        report.expected_annualized_reversion_alpha,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-new listing golden-pit result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingPremiumDecaySpec {
    pub conversion_value_yuan: f64,
    pub current_cb_market_price_yuan: f64,
    pub seasoned_peer_fair_premium_rate: f64,
    pub days_until_conversion_period_entry: f64,
    pub premium_decay_half_life_days: f64,
    pub controlling_shareholder_remaining_lockup_days: f64,
    pub annualized_stock_volatility: f64,
}

impl CbSubNewListingPremiumDecaySpec {
    /// Bridge bounded parity, dirty quote, volatility and calendar days to entry.
    /// Entry is bounded to one through 180 days; peer premium, decay half-life
    /// and shareholder lockup are illustrative assumptions, not observed terms.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            conversion_value_yuan: bridge.parity_per_100.clamp(50.0, 220.0),
            current_cb_market_price_yuan: bridge.effective_dirty_price_per_100.clamp(80.0, 320.0),
            seasoned_peer_fair_premium_rate: 0.15,
            days_until_conversion_period_entry: (ctx.contract.spec.spec.conversion.window_start
                - ctx.contract.valuation_date)
                .clamp(1, 180) as f64,
            premium_decay_half_life_days: 45.0,
            controlling_shareholder_remaining_lockup_days: 90.0,
            annualized_stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility.clamp(0.15, 1.00)),
        };
        let _ = evaluate_cb_sub_new_listing_premium_decay_and_non_call_window(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingPremiumDecayReport {
    pub current_conversion_premium_rate: f64,
    pub excess_sub_new_scarcity_premium_rate: f64,
    pub theoretical_non_call_time_value_cushion_yuan: f64,
    pub thirty_day_retained_excess_premium_fraction: f64,
    pub expected_thirty_day_premium_compression_rate: f64,
    pub seasoned_peer_benchmark_price_yuan: f64,
    pub expected_price_at_conversion_entry_yuan: f64,
    pub is_lockup_protected_over_next_thirty_days: bool,
}

pub fn evaluate_cb_sub_new_listing_premium_decay_and_non_call_window(
    spec: &CbSubNewListingPremiumDecaySpec,
) -> Result<CbSubNewListingPremiumDecayReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.conversion_value_yuan,
        spec.current_cb_market_price_yuan,
        spec.seasoned_peer_fair_premium_rate,
        spec.days_until_conversion_period_entry,
        spec.premium_decay_half_life_days,
        spec.controlling_shareholder_remaining_lockup_days,
        spec.annualized_stock_volatility,
    ];
    let valid = all_finite(&finite_fields)
        && (50.0..=220.0).contains(&spec.conversion_value_yuan)
        && (80.0..=320.0).contains(&spec.current_cb_market_price_yuan)
        && spec.current_cb_market_price_yuan >= spec.conversion_value_yuan * 0.90
        && (0.0..=0.80).contains(&spec.seasoned_peer_fair_premium_rate)
        && (1.0..=180.0).contains(&spec.days_until_conversion_period_entry)
        && (10.0..=120.0).contains(&spec.premium_decay_half_life_days)
        && (0.0..=180.0).contains(&spec.controlling_shareholder_remaining_lockup_days)
        && (0.15..=1.00).contains(&spec.annualized_stock_volatility);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-new listing premium decay input is invalid".into(),
        ));
    }

    let current_conversion_premium_rate = (spec.current_cb_market_price_yuan
        - spec.conversion_value_yuan)
        / spec.conversion_value_yuan;
    let excess_sub_new_scarcity_premium_rate =
        (current_conversion_premium_rate - spec.seasoned_peer_fair_premium_rate).max(0.0);
    let non_call_protection_years = spec.days_until_conversion_period_entry / 365.0;
    let theoretical_non_call_time_value_cushion_yuan = spec.conversion_value_yuan
        * (0.40 * spec.annualized_stock_volatility * non_call_protection_years.sqrt());
    let decay_arg = -std::f64::consts::LN_2
        * (30.0_f64.min(spec.days_until_conversion_period_entry))
        / spec.premium_decay_half_life_days;
    let thirty_day_retained_excess_premium_fraction = decay_arg.exp();
    let expected_thirty_day_premium_compression_rate =
        excess_sub_new_scarcity_premium_rate * -decay_arg.exp_m1();
    let seasoned_peer_benchmark_price_yuan =
        spec.conversion_value_yuan * (1.0 + spec.seasoned_peer_fair_premium_rate);
    let entry_retained_excess_premium_fraction = (-std::f64::consts::LN_2
        * spec.days_until_conversion_period_entry
        / spec.premium_decay_half_life_days)
        .exp();
    let expected_price_at_conversion_entry_yuan = spec.conversion_value_yuan
        * (1.0
            + spec.seasoned_peer_fair_premium_rate
            + excess_sub_new_scarcity_premium_rate * entry_retained_excess_premium_fraction);
    let is_lockup_protected_over_next_thirty_days =
        spec.controlling_shareholder_remaining_lockup_days >= 30.0;
    let report = CbSubNewListingPremiumDecayReport {
        current_conversion_premium_rate,
        excess_sub_new_scarcity_premium_rate,
        theoretical_non_call_time_value_cushion_yuan,
        thirty_day_retained_excess_premium_fraction,
        expected_thirty_day_premium_compression_rate,
        seasoned_peer_benchmark_price_yuan,
        expected_price_at_conversion_entry_yuan,
        is_lockup_protected_over_next_thirty_days,
    };
    let numeric_fields = [
        report.current_conversion_premium_rate,
        report.excess_sub_new_scarcity_premium_rate,
        report.theoretical_non_call_time_value_cushion_yuan,
        report.thirty_day_retained_excess_premium_fraction,
        report.expected_thirty_day_premium_compression_rate,
        report.seasoned_peer_benchmark_price_yuan,
        report.expected_price_at_conversion_entry_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-new listing premium decay result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for pre-emptive convertible-bond allotment bridge financing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAllotmentBridgeFinancingSpec {
    pub underlying_stock_holding_market_value_yuan: f64,
    pub allotment_ratio_cb_par_per_stock_value: f64,
    pub own_capital_margin_ratio: f64,
    pub bridge_loan_annual_rate: f64,
    pub lockup_carry_days: usize,
    pub expected_debut_cb_price_per_100: f64,
    pub expected_stock_ex_rights_drop_pct: f64,
    pub transaction_fee_rate: f64,
}

impl CbAllotmentBridgeFinancingSpec {
    /// Use the effective dirty quote per 100 as the scenario's debut price.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        underlying_stock_holding_market_value_yuan: f64,
        allotment_ratio_cb_par_per_stock_value: f64,
        own_capital_margin_ratio: f64,
        bridge_loan_annual_rate: f64,
        lockup_carry_days: usize,
        expected_stock_ex_rights_drop_pct: f64,
        transaction_fee_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            underlying_stock_holding_market_value_yuan,
            allotment_ratio_cb_par_per_stock_value,
            own_capital_margin_ratio,
            bridge_loan_annual_rate,
            lockup_carry_days,
            expected_debut_cb_price_per_100: bridge.effective_dirty_price_per_100,
            expected_stock_ex_rights_drop_pct,
            transaction_fee_rate,
        };
        let _ = evaluate_cb_allotment_bridge_financing_and_breakeven(&candidate)?;
        Ok(candidate)
    }
}

/// Unit economics of allotment sizing, bridge interest, stock drag, and debut
/// price breakeven.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAllotmentBridgeFinancingReport {
    pub allotted_cb_par_yuan: f64,
    pub own_capital_deployed_yuan: f64,
    pub bridge_loan_principal_yuan: f64,
    pub bridge_interest_cost_yuan: f64,
    pub gross_cb_listing_gain_yuan: f64,
    pub stock_ex_rights_drag_yuan: f64,
    pub net_allotment_pnl_yuan: f64,
    pub return_on_own_capital_pct: f64,
    pub annualized_return_on_own_capital_pct: f64,
    pub breakeven_debut_cb_price_per_100: f64,
}

/// Evaluate pre-emptive allotment financing economics and listing breakeven.
pub fn evaluate_cb_allotment_bridge_financing_and_breakeven(
    spec: &CbAllotmentBridgeFinancingSpec,
) -> Result<CbAllotmentBridgeFinancingReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.underlying_stock_holding_market_value_yuan,
        spec.allotment_ratio_cb_par_per_stock_value,
        spec.own_capital_margin_ratio,
        spec.bridge_loan_annual_rate,
        spec.expected_debut_cb_price_per_100,
        spec.expected_stock_ex_rights_drop_pct,
        spec.transaction_fee_rate,
    ];
    let valid = all_finite(&finite_fields)
        && spec.underlying_stock_holding_market_value_yuan > 0.0
        && spec.allotment_ratio_cb_par_per_stock_value > 0.0
        && spec.allotment_ratio_cb_par_per_stock_value <= 0.50
        && spec.own_capital_margin_ratio > 0.0
        && spec.own_capital_margin_ratio <= 1.0
        && spec.bridge_loan_annual_rate >= 0.0
        && spec.bridge_loan_annual_rate <= 0.36
        && spec.lockup_carry_days > 0
        && spec.lockup_carry_days <= 90
        && spec.expected_debut_cb_price_per_100 > 0.0
        && spec.expected_stock_ex_rights_drop_pct >= 0.0
        && spec.expected_stock_ex_rights_drop_pct <= 0.30
        && spec.transaction_fee_rate >= 0.0
        && spec.transaction_fee_rate <= 0.02;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid allotment bridge-financing input".into(),
        ));
    }

    let allotted_cb_par_yuan = spec.underlying_stock_holding_market_value_yuan
        * spec.allotment_ratio_cb_par_per_stock_value;
    let own_capital_deployed_yuan = allotted_cb_par_yuan * spec.own_capital_margin_ratio;
    let bridge_loan_principal_yuan = allotted_cb_par_yuan - own_capital_deployed_yuan;
    let bridge_interest_cost_yuan = bridge_loan_principal_yuan
        * spec.bridge_loan_annual_rate
        * (spec.lockup_carry_days as f64 / 365.0);
    let debut_proceeds_net_of_fee_yuan = allotted_cb_par_yuan
        * (spec.expected_debut_cb_price_per_100 / 100.0)
        * (1.0 - spec.transaction_fee_rate);
    let gross_cb_listing_gain_yuan = debut_proceeds_net_of_fee_yuan - allotted_cb_par_yuan;
    let stock_ex_rights_drag_yuan =
        spec.underlying_stock_holding_market_value_yuan * spec.expected_stock_ex_rights_drop_pct;
    let net_allotment_pnl_yuan =
        gross_cb_listing_gain_yuan - bridge_interest_cost_yuan - stock_ex_rights_drag_yuan;
    let return_on_own_capital_pct = net_allotment_pnl_yuan / own_capital_deployed_yuan;
    let annualized_return_on_own_capital_pct =
        return_on_own_capital_pct * (365.0 / spec.lockup_carry_days as f64);
    let breakeven_debut_cb_price_per_100 = 100.0
        * (allotted_cb_par_yuan + bridge_interest_cost_yuan + stock_ex_rights_drag_yuan)
        / (allotted_cb_par_yuan * (1.0 - spec.transaction_fee_rate));
    let report = CbAllotmentBridgeFinancingReport {
        allotted_cb_par_yuan,
        own_capital_deployed_yuan,
        bridge_loan_principal_yuan,
        bridge_interest_cost_yuan,
        gross_cb_listing_gain_yuan,
        stock_ex_rights_drag_yuan,
        net_allotment_pnl_yuan,
        return_on_own_capital_pct,
        annualized_return_on_own_capital_pct,
        breakeven_debut_cb_price_per_100,
    };
    let outputs = [
        report.allotted_cb_par_yuan,
        report.own_capital_deployed_yuan,
        report.bridge_loan_principal_yuan,
        report.bridge_interest_cost_yuan,
        report.gross_cb_listing_gain_yuan,
        report.stock_ex_rights_drag_yuan,
        report.net_allotment_pnl_yuan,
        report.return_on_own_capital_pct,
        report.annualized_return_on_own_capital_pct,
        report.breakeven_debut_cb_price_per_100,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "allotment bridge-financing result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeAllotmentRoundingArbitrageSpec {
    pub is_shanghai_exchange_lot_settlement: bool,
    pub stock_spot_price_yuan: f64,
    pub allotment_yuan_per_share: f64,
    pub shanghai_fractional_lot_cutoff: f64,
    pub expected_cb_listing_net_gain_rate: f64,
    pub expected_stock_ex_rights_drop_pct: f64,
    pub stock_round_trip_fee_rate: f64,
    pub stock_board_lot_shares: usize,
}

impl CbExchangeAllotmentRoundingArbitrageSpec {
    /// Derive stock capital and expected listing gain from the validated bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        is_shanghai_exchange_lot_settlement: bool,
        allotment_yuan_per_share: f64,
        shanghai_fractional_lot_cutoff: f64,
        expected_stock_ex_rights_drop_pct: f64,
        stock_round_trip_fee_rate: f64,
        stock_board_lot_shares: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            is_shanghai_exchange_lot_settlement,
            stock_spot_price_yuan: ctx.market.spot,
            allotment_yuan_per_share,
            shanghai_fractional_lot_cutoff,
            expected_cb_listing_net_gain_rate: ((bridge.effective_dirty_price_per_100 - 100.0)
                / 100.0)
                .clamp(-0.50, 2.0),
            expected_stock_ex_rights_drop_pct,
            stock_round_trip_fee_rate,
            stock_board_lot_shares,
        };
        validate_cb_exchange_allotment_rounding_arbitrage_spec(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeAllotmentRoundingArbitrageReport {
    pub settlement_unit_par_yuan: f64,
    pub minimum_qualifying_shares: usize,
    pub required_stock_capital_yuan: f64,
    pub unrounded_entitlement_par_yuan: f64,
    pub actual_allotted_par_yuan: f64,
    pub effective_allotment_amplification_multiple: f64,
    pub expected_cb_allotment_profit_yuan: f64,
    pub expected_stock_hold_and_fee_loss_yuan: f64,
    pub net_single_account_arbitrage_pnl_yuan: f64,
    pub safety_cushion_breakeven_stock_drop_pct: f64,
}

fn validate_cb_exchange_allotment_rounding_arbitrage_spec(
    spec: &CbExchangeAllotmentRoundingArbitrageSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.stock_spot_price_yuan,
        spec.allotment_yuan_per_share,
        spec.shanghai_fractional_lot_cutoff,
        spec.expected_cb_listing_net_gain_rate,
        spec.expected_stock_ex_rights_drop_pct,
        spec.stock_round_trip_fee_rate,
    ];
    if !all_finite(&finite)
        || !(0.0..=2_000.0).contains(&spec.stock_spot_price_yuan)
        || spec.stock_spot_price_yuan <= 0.0
        || !(0.0..=100.0).contains(&spec.allotment_yuan_per_share)
        || spec.allotment_yuan_per_share <= 0.0
        || !(0.50..=0.90).contains(&spec.shanghai_fractional_lot_cutoff)
        || !(-0.50..=2.0).contains(&spec.expected_cb_listing_net_gain_rate)
        || !(0.0..=0.30).contains(&spec.expected_stock_ex_rights_drop_pct)
        || !(0.0..=0.02).contains(&spec.stock_round_trip_fee_rate)
        || (spec.stock_board_lot_shares != 100 && spec.stock_board_lot_shares != 200)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB exchange allotment rounding arbitrage inputs".into(),
        ));
    }
    Ok(())
}

pub fn evaluate_cb_exchange_allotment_rounding_arbitrage(
    spec: &CbExchangeAllotmentRoundingArbitrageSpec,
) -> Result<CbExchangeAllotmentRoundingArbitrageReport, crate::errors::CcbError> {
    validate_cb_exchange_allotment_rounding_arbitrage_spec(spec)?;
    let settlement_unit_par_yuan = if spec.is_shanghai_exchange_lot_settlement {
        1_000.0
    } else {
        100.0
    };
    let target_entitlement_par_yuan = if spec.is_shanghai_exchange_lot_settlement {
        settlement_unit_par_yuan * spec.shanghai_fractional_lot_cutoff
    } else {
        settlement_unit_par_yuan
    };
    let board_lot_shares = spec.stock_board_lot_shares as f64;
    let raw_lots = target_entitlement_par_yuan / (board_lot_shares * spec.allotment_yuan_per_share);
    let required_lots = (raw_lots - 1.0e-12).max(1.0).ceil();
    if !required_lots.is_finite() || required_lots < 1.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB allotment minimum lot calculation is non-finite".into(),
        ));
    }
    let required_lots_usize = required_lots as usize;
    if required_lots_usize == usize::MAX
        || required_lots_usize > usize::MAX / spec.stock_board_lot_shares
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB allotment minimum share count exceeds supported range".into(),
        ));
    }
    let minimum_qualifying_shares = required_lots_usize.max(1) * spec.stock_board_lot_shares;
    let required_stock_capital_yuan = minimum_qualifying_shares as f64 * spec.stock_spot_price_yuan;
    let unrounded_entitlement_par_yuan =
        minimum_qualifying_shares as f64 * spec.allotment_yuan_per_share;
    let q = unrounded_entitlement_par_yuan / settlement_unit_par_yuan;
    let q_floor = q.floor();
    let q_remainder = q - q_floor;
    let allotted_lots = if spec.is_shanghai_exchange_lot_settlement {
        q_floor
            + if q_remainder + 1.0e-12 >= spec.shanghai_fractional_lot_cutoff {
                1.0
            } else {
                0.0
            }
    } else {
        q_floor
    };
    let actual_allotted_par_yuan = settlement_unit_par_yuan * allotted_lots;
    let effective_allotment_amplification_multiple =
        actual_allotted_par_yuan / unrounded_entitlement_par_yuan;
    let expected_cb_allotment_profit_yuan =
        actual_allotted_par_yuan * spec.expected_cb_listing_net_gain_rate;
    let expected_stock_hold_and_fee_loss_yuan = required_stock_capital_yuan
        * (spec.expected_stock_ex_rights_drop_pct + spec.stock_round_trip_fee_rate);
    let net_single_account_arbitrage_pnl_yuan =
        expected_cb_allotment_profit_yuan - expected_stock_hold_and_fee_loss_yuan;
    let safety_cushion_breakeven_stock_drop_pct = (expected_cb_allotment_profit_yuan
        / required_stock_capital_yuan
        - spec.stock_round_trip_fee_rate)
        .max(0.0);
    let report = CbExchangeAllotmentRoundingArbitrageReport {
        settlement_unit_par_yuan,
        minimum_qualifying_shares,
        required_stock_capital_yuan,
        unrounded_entitlement_par_yuan,
        actual_allotted_par_yuan,
        effective_allotment_amplification_multiple,
        expected_cb_allotment_profit_yuan,
        expected_stock_hold_and_fee_loss_yuan,
        net_single_account_arbitrage_pnl_yuan,
        safety_cushion_breakeven_stock_drop_pct,
    };
    let numeric_fields = [
        report.settlement_unit_par_yuan,
        report.required_stock_capital_yuan,
        report.unrounded_entitlement_par_yuan,
        report.actual_allotted_par_yuan,
        report.effective_allotment_amplification_multiple,
        report.expected_cb_allotment_profit_yuan,
        report.expected_stock_hold_and_fee_loss_yuan,
        report.net_single_account_arbitrage_pnl_yuan,
        report.safety_cushion_breakeven_stock_drop_pct,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB exchange allotment rounding result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Subscription-to-listing scenario inputs using a 242-trading-day year.
/// The gap and peer premium parameters are supplied assumptions, not exchange calendars.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubscriptionToListingGapAndBreakParSpec {
    pub subscription_day_stock_price_yuan: f64,
    pub initial_conversion_price_yuan: f64,
    pub lockup_gap_trading_days: usize,
    pub stock_annualized_drift_rate: f64,
    pub stock_annualized_volatility: f64,
    pub peer_atm_conversion_premium_rate: f64,
    pub peer_log_moneyness_convexity_slope: f64,
    pub first_day_flipper_selling_discount_rate: f64,
    pub pure_bond_floor_protection_per_100: f64,
}

impl CbSubscriptionToListingGapAndBreakParSpec {
    /// Use current resolved terms as subscription-day proxies and the engine's bond floor.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        lockup_gap_trading_days: usize,
        stock_annualized_drift_rate: f64,
        peer_atm_conversion_premium_rate: f64,
        peer_log_moneyness_convexity_slope: f64,
        first_day_flipper_selling_discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let initial_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let stock_annualized_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.30, |surface| surface.flat_volatility.clamp(0.06, 1.50));
        let spec = Self {
            subscription_day_stock_price_yuan: ctx.market.spot,
            initial_conversion_price_yuan,
            lockup_gap_trading_days,
            stock_annualized_drift_rate,
            stock_annualized_volatility,
            peer_atm_conversion_premium_rate,
            peer_log_moneyness_convexity_slope,
            first_day_flipper_selling_discount_rate,
            pure_bond_floor_protection_per_100: bridge.engine_bond_floor_per_100.clamp(70.0, 105.0),
        };
        let _ = evaluate_cb_subscription_to_listing_gap_and_break_par_risk(&spec)?;
        Ok(spec)
    }
}

/// Peer-curve price evaluated at expected parity, with an elasticity-proxy break-par tail.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubscriptionToListingGapAndBreakParReport {
    pub subscription_day_parity_per_100: f64,
    pub expected_listing_day_parity_per_100: f64,
    pub expected_listing_day_conversion_premium_rate: f64,
    pub expected_first_day_listing_price_per_100: f64,
    pub expected_first_day_net_return_rate: f64,
    pub effective_listing_price_gap_volatility: f64,
    pub break_par_critical_stock_price_yuan: f64,
    pub first_day_break_par_probability: f64,
    pub is_high_break_par_hazard_issuance: bool,
}

fn cb_subscription_to_listing_gap_inputs_valid(
    spec: &CbSubscriptionToListingGapAndBreakParSpec,
) -> bool {
    let finite_fields = [
        spec.subscription_day_stock_price_yuan,
        spec.initial_conversion_price_yuan,
        spec.stock_annualized_drift_rate,
        spec.stock_annualized_volatility,
        spec.peer_atm_conversion_premium_rate,
        spec.peer_log_moneyness_convexity_slope,
        spec.first_day_flipper_selling_discount_rate,
        spec.pure_bond_floor_protection_per_100,
    ];
    all_finite(&finite_fields)
        && spec.subscription_day_stock_price_yuan > 0.0
        && spec.subscription_day_stock_price_yuan <= 2_000.0
        && spec.initial_conversion_price_yuan > 0.0
        && spec.initial_conversion_price_yuan <= 2_000.0
        && (5..=40).contains(&spec.lockup_gap_trading_days)
        && (-0.50..=0.50).contains(&spec.stock_annualized_drift_rate)
        && spec.stock_annualized_volatility > 0.05
        && spec.stock_annualized_volatility <= 1.50
        && (-0.05..=0.60).contains(&spec.peer_atm_conversion_premium_rate)
        && (0.0..=0.80).contains(&spec.peer_log_moneyness_convexity_slope)
        && (0.0..=0.15).contains(&spec.first_day_flipper_selling_discount_rate)
        && (70.0..=105.0).contains(&spec.pure_bond_floor_protection_per_100)
}

/// Evaluate the prescribed lognormal gap scenario. The break threshold is exact
/// for the constant-elasticity proxy, not an inversion of the logarithmic peer curve;
/// the price at expected parity is not the expectation of a floored nonlinear payoff.
pub fn evaluate_cb_subscription_to_listing_gap_and_break_par(
    spec: &CbSubscriptionToListingGapAndBreakParSpec,
) -> Result<CbSubscriptionToListingGapAndBreakParReport, crate::errors::CcbError> {
    if !cb_subscription_to_listing_gap_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB subscription-to-listing gap and break-par input is invalid".into(),
        ));
    }
    let dt = (spec.lockup_gap_trading_days as f64) / 242.0;
    let subscription_day_parity_per_100 =
        100.0 * (spec.subscription_day_stock_price_yuan / spec.initial_conversion_price_yuan);
    let expected_listing_day_parity_per_100 =
        subscription_day_parity_per_100 * (spec.stock_annualized_drift_rate * dt).exp();
    let expected_listing_day_conversion_premium_rate = (spec.peer_atm_conversion_premium_rate
        + spec.peer_log_moneyness_convexity_slope
            * (100.0 / expected_listing_day_parity_per_100).ln()
        - spec.first_day_flipper_selling_discount_rate)
        .max(-0.05);
    let expected_first_day_listing_price_per_100 = (expected_listing_day_parity_per_100
        * (1.0 + expected_listing_day_conversion_premium_rate))
        .max(spec.pure_bond_floor_protection_per_100);
    let expected_first_day_net_return_rate =
        (expected_first_day_listing_price_per_100 - 100.0) / 100.0;
    let elasticity = (1.0 - spec.peer_log_moneyness_convexity_slope).max(0.15);
    let effective_listing_price_gap_volatility =
        elasticity * spec.stock_annualized_volatility * dt.sqrt();
    let atm_net_multiple = (1.0 + spec.peer_atm_conversion_premium_rate
        - spec.first_day_flipper_selling_discount_rate)
        .max(0.50);
    let break_par_critical_stock_price_yuan =
        spec.initial_conversion_price_yuan * (-atm_net_multiple.ln() / elasticity).exp();
    let first_day_break_par_probability = if spec.pure_bond_floor_protection_per_100 >= 100.0 {
        0.0
    } else {
        let d_break =
            ((break_par_critical_stock_price_yuan / spec.subscription_day_stock_price_yuan).ln()
                - (spec.stock_annualized_drift_rate
                    - 0.5 * spec.stock_annualized_volatility * spec.stock_annualized_volatility)
                    * dt)
                / (spec.stock_annualized_volatility * dt.sqrt());
        ql_math::norm_cdf(d_break).clamp(0.0, 1.0)
    };
    let is_high_break_par_hazard_issuance = first_day_break_par_probability >= 0.25;
    let report = CbSubscriptionToListingGapAndBreakParReport {
        subscription_day_parity_per_100,
        expected_listing_day_parity_per_100,
        expected_listing_day_conversion_premium_rate,
        expected_first_day_listing_price_per_100,
        expected_first_day_net_return_rate,
        effective_listing_price_gap_volatility,
        break_par_critical_stock_price_yuan,
        first_day_break_par_probability,
        is_high_break_par_hazard_issuance,
    };
    if [
        report.subscription_day_parity_per_100,
        report.expected_listing_day_parity_per_100,
        report.expected_listing_day_conversion_premium_rate,
        report.expected_first_day_listing_price_per_100,
        report.expected_first_day_net_return_rate,
        report.effective_listing_price_gap_volatility,
        report.break_par_critical_stock_price_yuan,
        report.first_day_break_par_probability,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB subscription-to-listing gap and break-par result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Descriptive alias retaining the original subscription-gap evaluator API.
pub use self::evaluate_cb_subscription_to_listing_gap_and_break_par as evaluate_cb_subscription_to_listing_gap_and_break_par_risk;

/// Pre-conversion lockup scenario with an externally determined holiday shift.
/// Conversion eligibility, calendars and hedge availability are not inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub trading_days_to_scheduled_conversion_start: usize,
    pub holiday_postponement_calendar_days: usize,
    pub expected_day1_conversion_rush_fraction_of_par: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub stock_average_daily_turnover_million_yuan: f64,
    pub stock_annualized_volatility: f64,
    pub hedge_and_funding_carry_rate_annual: f64,
    pub day1_conversion_selling_impact_coeff: f64,
}

impl CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeSpec {
    /// Bridge the quote, spot, resolved conversion price and million-yuan par.
    /// Use the market's flat volatility, or 30% when absent. Dates, turnover,
    /// rush and costs remain explicit, and out-of-domain candidates are rejected.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        trading_days_to_scheduled_conversion_start: usize,
        holiday_postponement_calendar_days: usize,
        expected_day1_conversion_rush_fraction_of_par: f64,
        stock_average_daily_turnover_million_yuan: f64,
        hedge_and_funding_carry_rate_annual: f64,
        day1_conversion_selling_impact_coeff: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_stock_price_yuan: ctx.market.spot,
            conversion_price_yuan: ctx.contract.state.conversion_price,
            trading_days_to_scheduled_conversion_start,
            holiday_postponement_calendar_days,
            expected_day1_conversion_rush_fraction_of_par,
            outstanding_cb_par_million_yuan: ctx.contract.state.outstanding_principal,
            stock_average_daily_turnover_million_yuan,
            stock_annualized_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
            hedge_and_funding_carry_rate_annual,
            day1_conversion_selling_impact_coeff,
        };
        evaluate_cb_convertible_lockup_start_holiday_shift_and_pre_conversion_squeeze(&candidate)?;
        Ok(candidate)
    }
}

/// Scarcity/discount diagnostics; gap risk is separate from hedged scenario PnL.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeReport {
    pub current_conversion_parity_per_100: f64,
    pub current_conversion_premium_rate: f64,
    pub effective_lockup_and_t1_horizon_years: f64,
    pub vulnerable_lockup_scarcity_premium_per_100: f64,
    pub pre_conversion_discount_spread_per_100: f64,
    pub expected_day1_converted_stock_selling_million_yuan: f64,
    pub expected_day1_t1_selling_slippage_rate: f64,
    pub lockup_wait_carry_cost_per_100: f64,
    pub holiday_shifted_one_sigma_gap_risk_per_100: f64,
    pub net_hedged_pre_conversion_arb_pnl_per_100: f64,
    pub triggers_pre_conversion_premium_collapse_warning: bool,
    pub is_pre_conversion_discount_ambush_profitable: bool,
}

/// Combine trading-day lockup/T+1 carry with calendar-day holiday postponement.
/// Positive modeled hedged PnL is not a guarantee of executable arbitrage.
pub fn evaluate_cb_convertible_lockup_start_holiday_shift_and_pre_conversion_squeeze(
    spec: &CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeSpec,
) -> Result<
    CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB convertible lockup holiday shift and pre-conversion squeeze input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.current_cb_dirty_price_per_100,
        spec.current_stock_price_yuan,
        spec.conversion_price_yuan,
        spec.expected_day1_conversion_rush_fraction_of_par,
        spec.outstanding_cb_par_million_yuan,
        spec.stock_average_daily_turnover_million_yuan,
        spec.stock_annualized_volatility,
        spec.hedge_and_funding_carry_rate_annual,
        spec.day1_conversion_selling_impact_coeff,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (80.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (1.0..=500.0).contains(&spec.current_stock_price_yuan)
        && (1.0..=500.0).contains(&spec.conversion_price_yuan)
        && (1..=30).contains(&spec.trading_days_to_scheduled_conversion_start)
        && (0..=10).contains(&spec.holiday_postponement_calendar_days)
        && (0.0..=0.60).contains(&spec.expected_day1_conversion_rush_fraction_of_par)
        && (30.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (5.0..=50_000.0).contains(&spec.stock_average_daily_turnover_million_yuan)
        && (0.05..=1.50).contains(&spec.stock_annualized_volatility)
        && (0.0..=0.30).contains(&spec.hedge_and_funding_carry_rate_annual)
        && (0.0..=0.30).contains(&spec.day1_conversion_selling_impact_coeff);
    if !valid {
        return Err(invalid());
    }
    let current_conversion_parity_per_100 =
        100.0 * spec.current_stock_price_yuan / spec.conversion_price_yuan;
    let current_conversion_premium_rate =
        spec.current_cb_dirty_price_per_100 / current_conversion_parity_per_100 - 1.0;
    let effective_lockup_and_t1_horizon_years =
        (spec.trading_days_to_scheduled_conversion_start as f64 + 1.0) / 242.0
            + spec.holiday_postponement_calendar_days as f64 / 365.0;
    let vulnerable_lockup_scarcity_premium_per_100 =
        (spec.current_cb_dirty_price_per_100 - current_conversion_parity_per_100).max(0.0);
    let pre_conversion_discount_spread_per_100 =
        (current_conversion_parity_per_100 - spec.current_cb_dirty_price_per_100).max(0.0);
    let expected_day1_converted_stock_selling_million_yuan = spec.outstanding_cb_par_million_yuan
        * (current_conversion_parity_per_100 / 100.0)
        * spec.expected_day1_conversion_rush_fraction_of_par;
    let expected_day1_t1_selling_slippage_rate = (spec.day1_conversion_selling_impact_coeff
        * (expected_day1_converted_stock_selling_million_yuan
            / spec.stock_average_daily_turnover_million_yuan)
            .sqrt())
    .min(0.25);
    let lockup_wait_carry_cost_per_100 = spec.current_cb_dirty_price_per_100
        * spec.hedge_and_funding_carry_rate_annual
        * effective_lockup_and_t1_horizon_years;
    let holiday_shifted_one_sigma_gap_risk_per_100 = current_conversion_parity_per_100
        * spec.stock_annualized_volatility
        * effective_lockup_and_t1_horizon_years.sqrt();
    let net_hedged_pre_conversion_arb_pnl_per_100 = pre_conversion_discount_spread_per_100
        - current_conversion_parity_per_100 * expected_day1_t1_selling_slippage_rate
        - lockup_wait_carry_cost_per_100;
    let triggers_pre_conversion_premium_collapse_warning = current_conversion_parity_per_100
        >= 120.0
        && current_conversion_premium_rate >= 0.15
        && spec.trading_days_to_scheduled_conversion_start <= 10;
    let is_pre_conversion_discount_ambush_profitable = pre_conversion_discount_spread_per_100 > 0.0
        && net_hedged_pre_conversion_arb_pnl_per_100 > 0.0;
    let report = CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeReport {
        current_conversion_parity_per_100,
        current_conversion_premium_rate,
        effective_lockup_and_t1_horizon_years,
        vulnerable_lockup_scarcity_premium_per_100,
        pre_conversion_discount_spread_per_100,
        expected_day1_converted_stock_selling_million_yuan,
        expected_day1_t1_selling_slippage_rate,
        lockup_wait_carry_cost_per_100,
        holiday_shifted_one_sigma_gap_risk_per_100,
        net_hedged_pre_conversion_arb_pnl_per_100,
        triggers_pre_conversion_premium_collapse_warning,
        is_pre_conversion_discount_ambush_profitable,
    };
    if [
        report.current_conversion_parity_per_100,
        report.current_conversion_premium_rate,
        report.effective_lockup_and_t1_horizon_years,
        report.vulnerable_lockup_scarcity_premium_per_100,
        report.pre_conversion_discount_spread_per_100,
        report.expected_day1_converted_stock_selling_million_yuan,
        report.expected_day1_t1_selling_slippage_rate,
        report.lockup_wait_carry_cost_per_100,
        report.holiday_shifted_one_sigma_gap_risk_per_100,
        report.net_hedged_pre_conversion_arb_pnl_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied T+1 registration/entitlement convention and calendar-gap scenario.
/// Actual conversion suspensions and record-date eligibility are external inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapSpec {
    pub cum_dividend_stock_price_yuan: f64,
    pub cum_dividend_conversion_price_yuan: f64,
    pub cash_dividend_per_share_yuan: f64,
    pub bonus_and_transfer_shares_per_share: f64,
    pub dividend_withholding_tax_rate: f64,
    pub calendar_days_between_t_and_t1_listing: usize,
    pub daily_stock_volatility: f64,
    pub t1_execution_slippage_ratio: f64,
    pub risk_aversion_gap_penalty_coeff: f64,
}

impl CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cash_dividend_per_share_yuan: f64,
        bonus_and_transfer_shares_per_share: f64,
        dividend_withholding_tax_rate: f64,
        calendar_days_between_t_and_t1_listing: usize,
        t1_execution_slippage_ratio: f64,
        risk_aversion_gap_penalty_coeff: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cum_dividend_stock_price_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let cum_dividend_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(0.50, 500.0);
        let daily_stock_volatility = (ctx
            .market
            .equity_surface
            .as_ref()
            .map(|s| s.flat_volatility)
            .unwrap_or(0.30)
            / 252.0_f64.sqrt())
        .clamp(0.005, 0.15);
        Ok(Self {
            cum_dividend_stock_price_yuan,
            cum_dividend_conversion_price_yuan,
            cash_dividend_per_share_yuan,
            bonus_and_transfer_shares_per_share,
            dividend_withholding_tax_rate,
            calendar_days_between_t_and_t1_listing,
            daily_stock_volatility,
            t1_execution_slippage_ratio,
            risk_aversion_gap_penalty_coeff,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapReport {
    pub theoretical_ex_dividend_stock_price_yuan: f64,
    pub adjusted_ex_dividend_conversion_price_yuan: f64,
    pub cum_conversion_shares_per_100_par: f64,
    pub ex_conversion_shares_per_100_par: f64,
    pub convert_on_t_minus_1_cum_rights_proceeds_100: f64,
    pub convert_on_record_date_t_trap_proceeds_100: f64,
    pub convert_on_ex_date_t_plus_1_proceeds_100: f64,
    pub record_date_t_conversion_dividend_trap_loss_100: f64,
    pub t_minus_1_vs_ex_date_tax_and_rounding_spread_100: f64,
    pub t1_holiday_overnight_volatility_penalty_100: f64,
    pub risk_adjusted_optimal_conversion_proceeds_100: f64,
    pub is_record_date_t_conversion_strictly_dominated_trap: bool,
}

/// Compare pre-record, record-date and ex-date conversion proceeds, with a
/// square-root calendar-gap volatility penalty; fractional shares are retained.
pub fn evaluate_cb_conversion_shares_t1_listing_calendar_and_holiday_ex_dividend_trap(
    spec: &CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapSpec,
) -> Result<
    CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapReport,
    crate::errors::CcbError,
> {
    let valid = [
        (spec.cum_dividend_stock_price_yuan, 1.0, 500.0),
        (spec.cum_dividend_conversion_price_yuan, 0.50, 500.0),
        (spec.cash_dividend_per_share_yuan, 0.0, 50.0),
        (spec.bonus_and_transfer_shares_per_share, 0.0, 3.0),
        (spec.dividend_withholding_tax_rate, 0.0, 0.30),
        (spec.daily_stock_volatility, 0.005, 0.15),
        (spec.t1_execution_slippage_ratio, 0.0, 0.05),
        (spec.risk_aversion_gap_penalty_coeff, 0.0, 5.0),
    ]
    .iter()
    .all(|(value, lo, hi)| value.is_finite() && (lo..=hi).contains(&value))
        && spec.cash_dividend_per_share_yuan < spec.cum_dividend_stock_price_yuan * 0.50
        && spec.cash_dividend_per_share_yuan < spec.cum_dividend_conversion_price_yuan * 0.80
        && spec.cash_dividend_per_share_yuan + spec.bonus_and_transfer_shares_per_share > 0.0
        && (1..=12).contains(&spec.calendar_days_between_t_and_t1_listing);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb conversion shares T+1 listing calendar and holiday ex-dividend trap inputs"
                .into(),
        ));
    }
    let theoretical_ex_dividend_stock_price_yuan = (spec.cum_dividend_stock_price_yuan
        - spec.cash_dividend_per_share_yuan)
        / (1.0 + spec.bonus_and_transfer_shares_per_share);
    let adjusted_ex_dividend_conversion_price_yuan = ((spec.cum_dividend_conversion_price_yuan
        - spec.cash_dividend_per_share_yuan)
        / (1.0 + spec.bonus_and_transfer_shares_per_share))
        .max(0.01);
    let cum_conversion_shares_per_100_par = 100.0 / spec.cum_dividend_conversion_price_yuan;
    let ex_conversion_shares_per_100_par = 100.0 / adjusted_ex_dividend_conversion_price_yuan;
    let after_tax_dividend_per_share =
        spec.cash_dividend_per_share_yuan * (1.0 - spec.dividend_withholding_tax_rate);
    let convert_on_t_minus_1_cum_rights_proceeds_100 = cum_conversion_shares_per_100_par
        * ((1.0 + spec.bonus_and_transfer_shares_per_share)
            * theoretical_ex_dividend_stock_price_yuan
            * (1.0 - spec.t1_execution_slippage_ratio)
            + after_tax_dividend_per_share);
    let convert_on_record_date_t_trap_proceeds_100 = cum_conversion_shares_per_100_par
        * theoretical_ex_dividend_stock_price_yuan
        * (1.0 - spec.t1_execution_slippage_ratio);
    let convert_on_ex_date_t_plus_1_proceeds_100 = ex_conversion_shares_per_100_par
        * theoretical_ex_dividend_stock_price_yuan
        * (1.0 - spec.t1_execution_slippage_ratio);
    let record_date_t_conversion_dividend_trap_loss_100 = convert_on_ex_date_t_plus_1_proceeds_100
        .max(convert_on_t_minus_1_cum_rights_proceeds_100)
        - convert_on_record_date_t_trap_proceeds_100;
    let t_minus_1_vs_ex_date_tax_and_rounding_spread_100 =
        convert_on_ex_date_t_plus_1_proceeds_100 - convert_on_t_minus_1_cum_rights_proceeds_100;
    let t1_holiday_overnight_volatility_penalty_100 = spec.risk_aversion_gap_penalty_coeff
        * spec.daily_stock_volatility
        * (spec.calendar_days_between_t_and_t1_listing as f64).sqrt()
        * convert_on_ex_date_t_plus_1_proceeds_100;
    let risk_adjusted_optimal_conversion_proceeds_100 = (convert_on_ex_date_t_plus_1_proceeds_100
        .max(convert_on_t_minus_1_cum_rights_proceeds_100)
        - t1_holiday_overnight_volatility_penalty_100)
        .max(0.0);
    let is_record_date_t_conversion_strictly_dominated_trap =
        record_date_t_conversion_dividend_trap_loss_100 > 1e-6;
    let report = CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapReport {
        theoretical_ex_dividend_stock_price_yuan,
        adjusted_ex_dividend_conversion_price_yuan,
        cum_conversion_shares_per_100_par,
        ex_conversion_shares_per_100_par,
        convert_on_t_minus_1_cum_rights_proceeds_100,
        convert_on_record_date_t_trap_proceeds_100,
        convert_on_ex_date_t_plus_1_proceeds_100,
        record_date_t_conversion_dividend_trap_loss_100,
        t_minus_1_vs_ex_date_tax_and_rounding_spread_100,
        t1_holiday_overnight_volatility_penalty_100,
        risk_adjusted_optimal_conversion_proceeds_100,
        is_record_date_t_conversion_strictly_dominated_trap,
    };
    if [
        report.theoretical_ex_dividend_stock_price_yuan,
        report.adjusted_ex_dividend_conversion_price_yuan,
        report.cum_conversion_shares_per_100_par,
        report.ex_conversion_shares_per_100_par,
        report.convert_on_t_minus_1_cum_rights_proceeds_100,
        report.convert_on_record_date_t_trap_proceeds_100,
        report.convert_on_ex_date_t_plus_1_proceeds_100,
        report.record_date_t_conversion_dividend_trap_loss_100,
        report.t_minus_1_vs_ex_date_tax_and_rounding_spread_100,
        report.t1_holiday_overnight_volatility_penalty_100,
        report.risk_adjusted_optimal_conversion_proceeds_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb conversion shares T+1 listing calendar and holiday ex-dividend trap report".into(),
        ));
    }
    Ok(report)
}
