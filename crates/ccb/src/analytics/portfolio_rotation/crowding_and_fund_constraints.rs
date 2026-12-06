//! Investor crowding, herding, redemption stampedes, fund style drift, mutual/bond/private fund mandate caps, and bank wealth-management NAV valuation analytics.

use crate::analytics::common::all_finite;
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};

/// Specification for Chinese convertible bond holder structure, crowding, and fire-sale liquidity impact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInvestorCrowdingSpec {
    /// Outstanding convertible bond par amount (RMB, > 0).
    pub outstanding_par_rmb: f64,
    /// Controlling shareholder / locked-up par fraction in `[0, 1)`.
    pub locked_strategic_holder_share: f64,
    /// Mutual fund (`公募固收+` / bond funds) holding share of total par in `[0, 1]`.
    pub mutual_fund_share: f64,
    /// Pension / annuity / insurance (`年金/社保/险资`) holding share of total par in `[0, 1]`.
    pub pension_and_insurance_share: f64,
    /// Broker prop / hedge fund (`券商自营/私募`) holding share of total par in `[0, 1]`.
    pub broker_and_hedge_fund_share: f64,
    /// Top-10 holder concentration ratio (`前十大持有人占比`) in `(0, 1]`.
    pub top_ten_holder_ratio: f64,
    /// Current clean price per 100 par (`> 0`).
    pub clean_price_100: f64,
    /// Average daily trading value (`日均成交额`, RMB, `> 0`).
    pub average_daily_turnover_rmb: f64,
    /// Daily return volatility of the CB (`> 0`, e.g., `0.015` for 1.5%/day).
    pub daily_return_volatility: f64,
    /// Bid-ask spread in basis points (`>= 0`).
    pub bid_ask_spread_bps: f64,
    /// Own institutional position to liquidate (RMB par amount, `> 0`).
    pub own_position_par_rmb: f64,
    /// Maximum allowed volume participation rate per day in `(0, 1]`.
    pub max_daily_participation_rate: f64,
    /// Stress scenario mutual-fund industry redemption shock fraction in `[0, 1]`.
    pub stress_fund_redemption_shock: f64,
    /// Square-root market impact coefficient `Y` in `(0, 5]`.
    pub square_root_impact_coeff: f64,
}

impl CbInvestorCrowdingSpec {
    /// Derive the clean quote per 100 from the unified bridge. Aggregate issue
    /// size, holder composition and trading assumptions remain explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        outstanding_par_rmb: f64,
        locked_strategic_holder_share: f64,
        mutual_fund_share: f64,
        pension_and_insurance_share: f64,
        broker_and_hedge_fund_share: f64,
        top_ten_holder_ratio: f64,
        average_daily_turnover_rmb: f64,
        daily_return_volatility: f64,
        bid_ask_spread_bps: f64,
        own_position_par_rmb: f64,
        max_daily_participation_rate: f64,
        stress_fund_redemption_shock: f64,
        square_root_impact_coeff: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            outstanding_par_rmb,
            locked_strategic_holder_share,
            mutual_fund_share,
            pension_and_insurance_share,
            broker_and_hedge_fund_share,
            top_ten_holder_ratio,
            clean_price_100: bridge.effective_clean_price_per_100,
            average_daily_turnover_rmb,
            daily_return_volatility,
            bid_ask_spread_bps,
            own_position_par_rmb,
            max_daily_participation_rate,
            stress_fund_redemption_shock,
            square_root_impact_coeff,
        };
        evaluate_cb_investor_crowding_and_liquidation_impact(&candidate)?;
        Ok(candidate)
    }
}

/// Report for Chinese convertible bond holder crowding and fire-sale liquidity impact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInvestorCrowdingReport {
    /// Free-float tradable market value (RMB).
    pub free_float_market_value_rmb: f64,
    /// Implied retail / natural-person holding share of total par in `[0, 1]`.
    pub implied_retail_share: f64,
    /// Institutional share of free-float tradable par in `[0, 1]`.
    pub institutional_free_float_share: f64,
    /// Holder category Herfindahl-Hirschman crowding index in `(0, 1]`.
    pub holder_crowding_hhi: f64,
    /// Free-float daily turnover ratio (`ADV / free_float_market_value_rmb`).
    pub free_float_daily_turnover_rate: f64,
    /// Own position market value (RMB).
    pub own_position_market_value_rmb: f64,
    /// Minimum trading days required to liquidate own position under the participation cap.
    pub days_to_liquidate_own_position: f64,
    /// Normal-market square-root execution cost + half-spread for own position (bps).
    pub normal_liquidation_slippage_bps: f64,
    /// Co-holder forced-selling volume (RMB market value) triggered by fund redemption.
    pub stress_coholder_fire_sale_rmb: f64,
    /// Total stress liquidation slippage (bps).
    pub stress_fire_sale_slippage_bps: f64,
    /// 99% liquidity-adjusted VaR as a fraction of position value.
    pub liquidity_adjusted_var_99_pct: f64,
}

/// Evaluate holder concentration, participation-constrained liquidation, and a
/// correlated fund-redemption fire-sale scenario.
pub fn evaluate_cb_investor_crowding_and_liquidation_impact(
    spec: &CbInvestorCrowdingSpec,
) -> Result<CbInvestorCrowdingReport, crate::errors::CbPricingError> {
    let values = [
        spec.outstanding_par_rmb,
        spec.locked_strategic_holder_share,
        spec.mutual_fund_share,
        spec.pension_and_insurance_share,
        spec.broker_and_hedge_fund_share,
        spec.top_ten_holder_ratio,
        spec.clean_price_100,
        spec.average_daily_turnover_rmb,
        spec.daily_return_volatility,
        spec.bid_ask_spread_bps,
        spec.own_position_par_rmb,
        spec.max_daily_participation_rate,
        spec.stress_fund_redemption_shock,
        spec.square_root_impact_coeff,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "investor crowding inputs must be finite".into(),
        ));
    }
    let category_sum = spec.locked_strategic_holder_share
        + spec.mutual_fund_share
        + spec.pension_and_insurance_share
        + spec.broker_and_hedge_fund_share;
    if spec.outstanding_par_rmb <= 0.0
        || !(0.0..1.0).contains(&spec.locked_strategic_holder_share)
        || !(0.0..=1.0).contains(&spec.mutual_fund_share)
        || !(0.0..=1.0).contains(&spec.pension_and_insurance_share)
        || !(0.0..=1.0).contains(&spec.broker_and_hedge_fund_share)
        || category_sum > 1.0 + 1e-12
        || !(0.0..=1.0).contains(&spec.top_ten_holder_ratio)
        || spec.top_ten_holder_ratio <= 0.0
        || spec.top_ten_holder_ratio + 1e-12 < spec.locked_strategic_holder_share
        || spec.clean_price_100 <= 0.0
        || spec.average_daily_turnover_rmb <= 0.0
        || spec.daily_return_volatility <= 0.0
        || spec.bid_ask_spread_bps < 0.0
        || spec.own_position_par_rmb <= 0.0
        || spec.own_position_par_rmb
            > spec.outstanding_par_rmb * (1.0 - spec.locked_strategic_holder_share) + 1e-9
        || !(0.0..=1.0).contains(&spec.max_daily_participation_rate)
        || spec.max_daily_participation_rate <= 0.0
        || !(0.0..=1.0).contains(&spec.stress_fund_redemption_shock)
        || !(0.0..=5.0).contains(&spec.square_root_impact_coeff)
        || spec.square_root_impact_coeff <= 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "investor crowding inputs are outside their domain".into(),
        ));
    }

    let implied_retail_share = (1.0 - category_sum).max(0.0);
    let free_float_share = 1.0 - spec.locked_strategic_holder_share;
    let total_market_value_rmb = spec.outstanding_par_rmb * (spec.clean_price_100 / 100.0);
    let free_float_market_value_rmb = total_market_value_rmb * free_float_share;
    let institutional_free_float_share = (spec.mutual_fund_share
        + spec.pension_and_insurance_share
        + spec.broker_and_hedge_fund_share)
        / free_float_share;
    let holder_crowding_hhi = 0.5
        * (spec.locked_strategic_holder_share.powi(2)
            + spec.mutual_fund_share.powi(2)
            + spec.pension_and_insurance_share.powi(2)
            + spec.broker_and_hedge_fund_share.powi(2)
            + implied_retail_share.powi(2))
        + 0.5 * spec.top_ten_holder_ratio.powi(2);
    let free_float_daily_turnover_rate =
        spec.average_daily_turnover_rmb / free_float_market_value_rmb;
    let own_position_market_value_rmb = spec.own_position_par_rmb * (spec.clean_price_100 / 100.0);
    let days_to_liquidate_own_position = own_position_market_value_rmb
        / (spec.average_daily_turnover_rmb * spec.max_daily_participation_rate);
    let normal_liquidation_slippage_bps = 0.5 * spec.bid_ask_spread_bps
        + 10_000.0
            * spec.square_root_impact_coeff
            * spec.daily_return_volatility
            * (own_position_market_value_rmb / spec.average_daily_turnover_rmb).sqrt();
    let stress_coholder_fire_sale_rmb = total_market_value_rmb
        * (spec.mutual_fund_share * spec.stress_fund_redemption_shock
            + 0.5 * spec.broker_and_hedge_fund_share * spec.stress_fund_redemption_shock);
    let total_stress_order_rmb = own_position_market_value_rmb + stress_coholder_fire_sale_rmb;
    let crowding_multiplier = 1.0 + holder_crowding_hhi;
    let stress_fire_sale_slippage_bps = 0.5 * spec.bid_ask_spread_bps * crowding_multiplier
        + 10_000.0
            * spec.square_root_impact_coeff
            * spec.daily_return_volatility
            * crowding_multiplier
            * (total_stress_order_rmb / spec.average_daily_turnover_rmb).sqrt();
    let effective_horizon_days = days_to_liquidate_own_position.max(1.0) / 3.0;
    let liquidity_adjusted_var_99_pct =
        2.3263478740408408 * spec.daily_return_volatility * effective_horizon_days.sqrt()
            + 1e-4 * stress_fire_sale_slippage_bps;
    let report = CbInvestorCrowdingReport {
        free_float_market_value_rmb,
        implied_retail_share,
        institutional_free_float_share,
        holder_crowding_hhi,
        free_float_daily_turnover_rate,
        own_position_market_value_rmb,
        days_to_liquidate_own_position,
        normal_liquidation_slippage_bps,
        stress_coholder_fire_sale_rmb,
        stress_fire_sale_slippage_bps,
        liquidity_adjusted_var_99_pct,
    };
    if [
        report.free_float_market_value_rmb,
        report.implied_retail_share,
        report.institutional_free_float_share,
        report.holder_crowding_hhi,
        report.free_float_daily_turnover_rate,
        report.own_position_market_value_rmb,
        report.days_to_liquidate_own_position,
        report.normal_liquidation_slippage_bps,
        report.stress_coholder_fire_sale_rmb,
        report.stress_fire_sale_slippage_bps,
        report.liquidity_adjusted_var_99_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInstitutionalCrowdingAndHerdingSpec {
    pub mutual_fund_holding_fraction_of_float: f64,
    pub top_three_fund_families_share_of_fund_holdings: f64,
    pub quarterly_institutional_net_inflow_fraction_of_float: f64,
    pub observed_conversion_premium_rate: f64,
    pub peer_baseline_conversion_premium_rate: f64,
    pub float_market_value_to_adv_days_to_liquidate: f64,
    pub price_impact_bps_per_day_of_adv_liquidated: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInstitutionalCrowdingAndHerdingReport {
    pub effective_fund_family_herfindahl_proxy: f64,
    pub crowding_concentration_index: f64,
    pub crowding_induced_premium_excess_bps: f64,
    pub institutional_holding_days_of_adv: f64,
    pub stressed_decrowding_stampede_drawdown_bps: f64,
    pub under_crowded_accumulation_alpha_score: f64,
    pub crowding_risk_regime_code: u8,
}

pub fn evaluate_cb_institutional_crowding_herding_and_decrowding_risk(
    spec: &CbInstitutionalCrowdingAndHerdingSpec,
) -> Result<CbInstitutionalCrowdingAndHerdingReport, crate::errors::CcbError> {
    let valid = [
        spec.mutual_fund_holding_fraction_of_float,
        spec.top_three_fund_families_share_of_fund_holdings,
        spec.quarterly_institutional_net_inflow_fraction_of_float,
        spec.observed_conversion_premium_rate,
        spec.peer_baseline_conversion_premium_rate,
        spec.float_market_value_to_adv_days_to_liquidate,
        spec.price_impact_bps_per_day_of_adv_liquidated,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.0..=0.90).contains(&spec.mutual_fund_holding_fraction_of_float)
        && (0.0..=1.0).contains(&spec.top_three_fund_families_share_of_fund_holdings)
        && (-0.50..=0.50).contains(&spec.quarterly_institutional_net_inflow_fraction_of_float)
        && (-0.05..=1.50).contains(&spec.observed_conversion_premium_rate)
        && (0.0..=1.20).contains(&spec.peer_baseline_conversion_premium_rate)
        && (0.2..=50.0).contains(&spec.float_market_value_to_adv_days_to_liquidate)
        && (5.0..=300.0).contains(&spec.price_impact_bps_per_day_of_adv_liquidated);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB institutional crowding and herding input is invalid".into(),
        ));
    }

    let effective_fund_family_herfindahl_proxy =
        (spec.top_three_fund_families_share_of_fund_holdings.powi(2) / 3.0).clamp(0.0, 1.0);
    let crowding_concentration_index = (0.65 * spec.mutual_fund_holding_fraction_of_float
        + 0.35
            * spec.top_three_fund_families_share_of_fund_holdings
            * spec.mutual_fund_holding_fraction_of_float)
        .clamp(0.0, 1.0);
    let crowding_induced_premium_excess_bps = 10_000.0
        * (spec.observed_conversion_premium_rate - spec.peer_baseline_conversion_premium_rate)
            .max(0.0);
    let institutional_holding_days_of_adv = spec.mutual_fund_holding_fraction_of_float
        * spec.float_market_value_to_adv_days_to_liquidate;
    let stressed_decrowding_stampede_drawdown_bps =
        0.30 * institutional_holding_days_of_adv * spec.price_impact_bps_per_day_of_adv_liquidated
            + 0.50 * crowding_induced_premium_excess_bps;
    let under_crowded_accumulation_alpha_score = 100.0
        * (1.0 - crowding_concentration_index)
        * spec.quarterly_institutional_net_inflow_fraction_of_float;
    let crowding_risk_regime_code = if spec.mutual_fund_holding_fraction_of_float >= 0.45
        && institutional_holding_days_of_adv >= 3.0
    {
        3
    } else if spec.mutual_fund_holding_fraction_of_float >= 0.25 {
        2
    } else {
        1
    };
    let report = CbInstitutionalCrowdingAndHerdingReport {
        effective_fund_family_herfindahl_proxy,
        crowding_concentration_index,
        crowding_induced_premium_excess_bps,
        institutional_holding_days_of_adv,
        stressed_decrowding_stampede_drawdown_bps,
        under_crowded_accumulation_alpha_score,
        crowding_risk_regime_code,
    };
    let numeric_fields = [
        report.effective_fund_family_herfindahl_proxy,
        report.crowding_concentration_index,
        report.crowding_induced_premium_excess_bps,
        report.institutional_holding_days_of_adv,
        report.stressed_decrowding_stampede_drawdown_bps,
        report.under_crowded_accumulation_alpha_score,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB institutional crowding and herding result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Institutional ownership, redemption flow, liquidity, and rebound assumptions.
/// Prices are per 100 par; notionals and turnover are in million yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInstitutionalCrowdingAndRedemptionStampedeSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub pre_shock_cb_dirty_price_per_100: f64,
    pub fundamental_fair_cb_price_per_100: f64,
    pub institutional_holding_share_of_par: f64,
    pub top10_holder_hhi_concentration: f64,
    pub fund_redemption_outflow_fraction: f64,
    pub forced_liquidation_window_trading_days: usize,
    pub normal_average_daily_turnover_million_yuan: f64,
    pub stress_liquidity_dryup_haircut: f64,
    pub fire_sale_price_impact_coeff: f64,
    pub post_stampede_mean_reversion_capture_ratio: f64,
}

impl CbInstitutionalCrowdingAndRedemptionStampedeSpec {
    /// Bridge bounded outstanding par, dirty quote, and engine fair value.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        institutional_holding_share_of_par: f64,
        top10_holder_hhi_concentration: f64,
        fund_redemption_outflow_fraction: f64,
        forced_liquidation_window_trading_days: usize,
        normal_average_daily_turnover_million_yuan: f64,
        stress_liquidity_dryup_haircut: f64,
        fire_sale_price_impact_coeff: f64,
        post_stampede_mean_reversion_capture_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(30.0, 50_000.0),
            pre_shock_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(60.0, 300.0),
            fundamental_fair_cb_price_per_100: (bridge.engine_bond_floor_per_100
                + bridge.engine_equity_option_value_per_100)
                .clamp(60.0, 300.0),
            institutional_holding_share_of_par,
            top10_holder_hhi_concentration,
            fund_redemption_outflow_fraction,
            forced_liquidation_window_trading_days,
            normal_average_daily_turnover_million_yuan,
            stress_liquidity_dryup_haircut,
            fire_sale_price_impact_coeff,
            post_stampede_mean_reversion_capture_ratio,
        };
        let _ = evaluate_cb_institutional_crowding_and_redemption_stampede(&spec)?;
        Ok(spec)
    }
}

/// Square-root fire-sale dislocation and conditional mean-reversion diagnostics.
/// Fields ending in `pct` are decimal fractions, not percentage points.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInstitutionalCrowdingAndRedemptionStampedeReport {
    pub institutional_held_market_value_million_yuan: f64,
    pub normal_institutional_days_to_clear: f64,
    pub forced_daily_liquidation_flow_million_yuan: f64,
    pub stressed_daily_participation_multiple: f64,
    pub crowding_amplification_factor: f64,
    pub stampede_fire_sale_discount_pct: f64,
    pub trough_dislocated_cb_price_per_100: f64,
    pub expected_post_stampede_rebound_return_pct: f64,
    pub is_severe_redemption_stampede_overshoot: bool,
}

fn cb_institutional_crowding_stampede_inputs_valid(
    spec: &CbInstitutionalCrowdingAndRedemptionStampedeSpec,
) -> bool {
    [
        spec.outstanding_cb_par_million_yuan,
        spec.pre_shock_cb_dirty_price_per_100,
        spec.fundamental_fair_cb_price_per_100,
        spec.institutional_holding_share_of_par,
        spec.top10_holder_hhi_concentration,
        spec.fund_redemption_outflow_fraction,
        spec.normal_average_daily_turnover_million_yuan,
        spec.stress_liquidity_dryup_haircut,
        spec.fire_sale_price_impact_coeff,
        spec.post_stampede_mean_reversion_capture_ratio,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (30.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (60.0..=300.0).contains(&spec.pre_shock_cb_dirty_price_per_100)
        && (60.0..=300.0).contains(&spec.fundamental_fair_cb_price_per_100)
        && (0.05..=0.95).contains(&spec.institutional_holding_share_of_par)
        && (0.01..=1.0).contains(&spec.top10_holder_hhi_concentration)
        && (0.0..=0.80).contains(&spec.fund_redemption_outflow_fraction)
        && (1..=30).contains(&spec.forced_liquidation_window_trading_days)
        && (1.0..=10_000.0).contains(&spec.normal_average_daily_turnover_million_yuan)
        && (0.0..=0.85).contains(&spec.stress_liquidity_dryup_haircut)
        && (0.01..=0.50).contains(&spec.fire_sale_price_impact_coeff)
        && (0.0..=1.0).contains(&spec.post_stampede_mean_reversion_capture_ratio)
}

/// Compare forced liquidation with stressed turnover using the specified impact
/// cap and price floor. Fair value and the rebound capture ratio are scenarios,
/// not calibrated forecasts or a guarantee that a conversion exit is executable.
pub fn evaluate_cb_institutional_crowding_and_redemption_stampede(
    spec: &CbInstitutionalCrowdingAndRedemptionStampedeSpec,
) -> Result<CbInstitutionalCrowdingAndRedemptionStampedeReport, crate::errors::CcbError> {
    if !cb_institutional_crowding_stampede_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB institutional crowding and redemption stampede input is invalid".into(),
        ));
    }
    let institutional_held_market_value_million_yuan = spec.outstanding_cb_par_million_yuan
        * (spec.pre_shock_cb_dirty_price_per_100 / 100.0)
        * spec.institutional_holding_share_of_par;
    let normal_institutional_days_to_clear = institutional_held_market_value_million_yuan
        / spec.normal_average_daily_turnover_million_yuan;
    let forced_daily_liquidation_flow_million_yuan = (institutional_held_market_value_million_yuan
        * spec.fund_redemption_outflow_fraction)
        / (spec.forced_liquidation_window_trading_days as f64);
    let stressed_adv = spec.normal_average_daily_turnover_million_yuan
        * (1.0 - spec.stress_liquidity_dryup_haircut);
    let stressed_daily_participation_multiple =
        forced_daily_liquidation_flow_million_yuan / stressed_adv;
    let crowding_amplification_factor =
        1.0 + spec.top10_holder_hhi_concentration * spec.institutional_holding_share_of_par;
    let stampede_fire_sale_discount_pct = (spec.fire_sale_price_impact_coeff
        * crowding_amplification_factor
        * stressed_daily_participation_multiple.sqrt())
    .min(0.45);
    let trough_dislocated_cb_price_per_100 =
        (spec.pre_shock_cb_dirty_price_per_100 * (1.0 - stampede_fire_sale_discount_pct)).max(40.0);
    let expected_post_stampede_rebound_return_pct = (spec
        .post_stampede_mean_reversion_capture_ratio
        * (spec.fundamental_fair_cb_price_per_100 - trough_dislocated_cb_price_per_100).max(0.0))
        / trough_dislocated_cb_price_per_100;
    let is_severe_redemption_stampede_overshoot = stampede_fire_sale_discount_pct >= 0.08
        && trough_dislocated_cb_price_per_100 < 0.92 * spec.fundamental_fair_cb_price_per_100;
    let report = CbInstitutionalCrowdingAndRedemptionStampedeReport {
        institutional_held_market_value_million_yuan,
        normal_institutional_days_to_clear,
        forced_daily_liquidation_flow_million_yuan,
        stressed_daily_participation_multiple,
        crowding_amplification_factor,
        stampede_fire_sale_discount_pct,
        trough_dislocated_cb_price_per_100,
        expected_post_stampede_rebound_return_pct,
        is_severe_redemption_stampede_overshoot,
    };
    if [
        report.institutional_held_market_value_million_yuan,
        report.normal_institutional_days_to_clear,
        report.forced_daily_liquidation_flow_million_yuan,
        report.stressed_daily_participation_multiple,
        report.crowding_amplification_factor,
        report.stampede_fire_sale_discount_pct,
        report.trough_dislocated_cb_price_per_100,
        report.expected_post_stampede_rebound_return_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB institutional crowding and redemption stampede result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Quarter-end mandate-reduction scenario in million yuan and per-100 prices.
/// Mandate eligibility, conversion eligibility, and reporting dates are external.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFundQuarterEndStyleDriftAndConversionSwitchSpec {
    pub fund_total_net_assets_million_yuan: f64,
    pub current_cb_portfolio_weight: f64,
    pub mandate_max_cb_portfolio_weight: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub remaining_window_dressing_trading_days: usize,
    pub cb_average_daily_turnover_million_yuan: f64,
    pub cb_secondary_market_impact_coeff_bps: f64,
    pub converted_stock_t1_disposal_slippage_bps: f64,
    pub quarter_end_crowding_multiplier: f64,
}

impl CbFundQuarterEndStyleDriftAndConversionSwitchSpec {
    /// Resolve dirty price and parity without clamping the bridge outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        fund_total_net_assets_million_yuan: f64,
        current_cb_portfolio_weight: f64,
        mandate_max_cb_portfolio_weight: f64,
        remaining_window_dressing_trading_days: usize,
        cb_average_daily_turnover_million_yuan: f64,
        cb_secondary_market_impact_coeff_bps: f64,
        converted_stock_t1_disposal_slippage_bps: f64,
        quarter_end_crowding_multiplier: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            fund_total_net_assets_million_yuan,
            current_cb_portfolio_weight,
            mandate_max_cb_portfolio_weight,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_conversion_parity_per_100: bridge.parity_per_100,
            remaining_window_dressing_trading_days,
            cb_average_daily_turnover_million_yuan,
            cb_secondary_market_impact_coeff_bps,
            converted_stock_t1_disposal_slippage_bps,
            quarter_end_crowding_multiplier,
        };
        if !cb_fund_quarter_end_style_drift_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB fund quarter-end style drift and conversion switch input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Rebalance costs under the prescribed squared cost-ratio allocation rule.
/// The named optimal/minimum fields retain that rule, not a general optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFundQuarterEndStyleDriftAndConversionSwitchReport {
    pub excess_cb_weight_over_mandate: f64,
    pub mandatory_cb_reduction_market_value_million_yuan: f64,
    pub mandatory_cb_reduction_par_million_yuan: f64,
    pub current_conversion_premium_rate: f64,
    pub pure_secondary_sale_daily_adv_participation: f64,
    pub pure_secondary_sale_all_in_cost_bps: f64,
    pub conversion_switch_premium_forfeiture_bps: f64,
    pub conversion_switch_all_in_cost_bps: f64,
    pub optimal_conversion_switch_share_of_reduction: f64,
    pub minimum_compliance_rebalance_cost_million_yuan: f64,
    pub fund_nav_window_dressing_drag_bps: f64,
    pub recommends_conversion_switch_over_secondary_sale: bool,
}

fn cb_fund_quarter_end_style_drift_inputs_valid(
    spec: &CbFundQuarterEndStyleDriftAndConversionSwitchSpec,
) -> bool {
    [
        spec.fund_total_net_assets_million_yuan,
        spec.current_cb_portfolio_weight,
        spec.mandate_max_cb_portfolio_weight,
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.cb_average_daily_turnover_million_yuan,
        spec.cb_secondary_market_impact_coeff_bps,
        spec.converted_stock_t1_disposal_slippage_bps,
        spec.quarter_end_crowding_multiplier,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=500_000.0).contains(&spec.fund_total_net_assets_million_yuan)
        && (0.01..=0.95).contains(&spec.current_cb_portfolio_weight)
        && (0.0..=0.80).contains(&spec.mandate_max_cb_portfolio_weight)
        && spec.mandate_max_cb_portfolio_weight <= spec.current_cb_portfolio_weight
        && (60.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (30.0..=400.0).contains(&spec.current_conversion_parity_per_100)
        && (1..=20).contains(&spec.remaining_window_dressing_trading_days)
        && (1.0..=20_000.0).contains(&spec.cb_average_daily_turnover_million_yuan)
        && (1.0..=500.0).contains(&spec.cb_secondary_market_impact_coeff_bps)
        && (0.0..=300.0).contains(&spec.converted_stock_t1_disposal_slippage_bps)
        && (1.0..=4.0).contains(&spec.quarter_end_crowding_multiplier)
}

/// Compare secondary-market impact with conversion premium forfeiture and T+1
/// disposal slippage. No stock-mandate capacity or execution guarantee is implied.
pub fn evaluate_cb_fund_quarter_end_style_drift_and_conversion_switch(
    spec: &CbFundQuarterEndStyleDriftAndConversionSwitchSpec,
) -> Result<CbFundQuarterEndStyleDriftAndConversionSwitchReport, crate::errors::CcbError> {
    if !cb_fund_quarter_end_style_drift_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fund quarter-end style drift and conversion switch input is invalid".into(),
        ));
    }
    let excess_cb_weight_over_mandate =
        (spec.current_cb_portfolio_weight - spec.mandate_max_cb_portfolio_weight).max(0.0);
    let mandatory_cb_reduction_market_value_million_yuan =
        spec.fund_total_net_assets_million_yuan * excess_cb_weight_over_mandate;
    let mandatory_cb_reduction_par_million_yuan = mandatory_cb_reduction_market_value_million_yuan
        / (spec.current_cb_dirty_price_per_100 / 100.0);
    let current_conversion_premium_rate = (spec.current_cb_dirty_price_per_100
        - spec.current_conversion_parity_per_100)
        / spec.current_conversion_parity_per_100;
    let daily_sale_notional = mandatory_cb_reduction_market_value_million_yuan
        / (spec.remaining_window_dressing_trading_days as f64);
    let pure_secondary_sale_daily_adv_participation =
        daily_sale_notional / spec.cb_average_daily_turnover_million_yuan;
    let pure_secondary_sale_all_in_cost_bps = spec.cb_secondary_market_impact_coeff_bps
        * spec.quarter_end_crowding_multiplier
        * pure_secondary_sale_daily_adv_participation.sqrt();
    let conversion_switch_premium_forfeiture_bps = ((spec.current_cb_dirty_price_per_100
        - spec.current_conversion_parity_per_100)
        / spec.current_cb_dirty_price_per_100)
        * 10_000.0;
    let conversion_switch_all_in_cost_bps = (conversion_switch_premium_forfeiture_bps
        + spec.converted_stock_t1_disposal_slippage_bps)
        .max(0.0);
    let optimal_conversion_switch_share_of_reduction =
        if mandatory_cb_reduction_market_value_million_yuan <= 1e-12 {
            0.0
        } else if conversion_switch_all_in_cost_bps <= 0.0 {
            1.0
        } else {
            let secondary_retain_share = (conversion_switch_all_in_cost_bps
                / pure_secondary_sale_all_in_cost_bps.max(1e-6))
            .powi(2)
            .clamp(0.0, 1.0);
            1.0 - secondary_retain_share
        };
    let w = optimal_conversion_switch_share_of_reduction;
    let effective_blended_cost_bps = w * conversion_switch_all_in_cost_bps
        + (1.0 - w) * pure_secondary_sale_all_in_cost_bps * (1.0 - w).sqrt();
    let minimum_compliance_rebalance_cost_million_yuan =
        mandatory_cb_reduction_market_value_million_yuan * (effective_blended_cost_bps * 1e-4);
    let fund_nav_window_dressing_drag_bps = (minimum_compliance_rebalance_cost_million_yuan
        / spec.fund_total_net_assets_million_yuan)
        * 10_000.0;
    let recommends_conversion_switch_over_secondary_sale =
        conversion_switch_all_in_cost_bps < pure_secondary_sale_all_in_cost_bps;
    let report = CbFundQuarterEndStyleDriftAndConversionSwitchReport {
        excess_cb_weight_over_mandate,
        mandatory_cb_reduction_market_value_million_yuan,
        mandatory_cb_reduction_par_million_yuan,
        current_conversion_premium_rate,
        pure_secondary_sale_daily_adv_participation,
        pure_secondary_sale_all_in_cost_bps,
        conversion_switch_premium_forfeiture_bps,
        conversion_switch_all_in_cost_bps,
        optimal_conversion_switch_share_of_reduction,
        minimum_compliance_rebalance_cost_million_yuan,
        fund_nav_window_dressing_drag_bps,
        recommends_conversion_switch_over_secondary_sale,
    };
    if [
        report.excess_cb_weight_over_mandate,
        report.mandatory_cb_reduction_market_value_million_yuan,
        report.mandatory_cb_reduction_par_million_yuan,
        report.current_conversion_premium_rate,
        report.pure_secondary_sale_daily_adv_participation,
        report.pure_secondary_sale_all_in_cost_bps,
        report.conversion_switch_premium_forfeiture_bps,
        report.conversion_switch_all_in_cost_bps,
        report.optimal_conversion_switch_share_of_reduction,
        report.minimum_compliance_rebalance_cost_million_yuan,
        report.fund_nav_window_dressing_drag_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fund quarter-end style drift and conversion switch result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Fund/manager concentration, contract equity-exposure, and gross-leverage
/// scenario limits. Ratios and the remediation window are caller assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMutualFundMandateConcentrationAndLeverageCapSpec {
    pub fund_nav_yuan: f64,
    pub fund_total_gross_assets_yuan: f64,
    pub statutory_max_leverage_ratio: f64,
    pub target_cb_holding_market_value_yuan: f64,
    pub same_issuer_equity_holding_market_value_yuan: f64,
    pub single_issuer_nav_cap_ratio: f64,
    pub target_cb_total_issue_market_value_yuan: f64,
    pub manager_complex_aggregate_cb_holding_yuan: f64,
    pub single_manager_issue_cap_ratio: f64,
    pub portfolio_total_equity_and_cb_delta_exposure_yuan: f64,
    pub mandate_equity_exposure_cap_ratio: f64,
    pub statutory_remediation_trading_days: usize,
}

impl CbMutualFundMandateConcentrationAndLeverageCapSpec {
    /// Mark par holdings at the effective dirty quote. The issue-size proxy
    /// treats resolved principal as million yuan, with a one-million floor;
    /// the exposure proxy counts the whole CB market value, not a model delta.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        fund_nav_yuan: f64,
        fund_total_gross_assets_yuan: f64,
        statutory_max_leverage_ratio: f64,
        target_cb_holding_par_yuan: f64,
        same_issuer_equity_holding_shares: f64,
        single_issuer_nav_cap_ratio: f64,
        manager_complex_aggregate_cb_par_yuan: f64,
        single_manager_issue_cap_ratio: f64,
        portfolio_other_equity_exposure_yuan: f64,
        mandate_equity_exposure_cap_ratio: f64,
        statutory_remediation_trading_days: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let target_cb_holding_market_value_yuan =
            target_cb_holding_par_yuan * bridge.effective_dirty_price_per_100 / 100.0;
        let same_issuer_equity_holding_market_value_yuan =
            same_issuer_equity_holding_shares * ctx.market.spot;
        let target_cb_total_issue_market_value_yuan =
            (ctx.contract.state.outstanding_principal * 1_000_000.0).max(1_000_000.0)
                * bridge.effective_dirty_price_per_100
                / 100.0;
        let manager_complex_aggregate_cb_holding_yuan =
            manager_complex_aggregate_cb_par_yuan * bridge.effective_dirty_price_per_100 / 100.0;
        let portfolio_total_equity_and_cb_delta_exposure_yuan = portfolio_other_equity_exposure_yuan
            + same_issuer_equity_holding_market_value_yuan
            + target_cb_holding_market_value_yuan;
        let candidate = Self {
            fund_nav_yuan,
            fund_total_gross_assets_yuan,
            statutory_max_leverage_ratio,
            target_cb_holding_market_value_yuan,
            same_issuer_equity_holding_market_value_yuan,
            single_issuer_nav_cap_ratio,
            target_cb_total_issue_market_value_yuan,
            manager_complex_aggregate_cb_holding_yuan,
            single_manager_issue_cap_ratio,
            portfolio_total_equity_and_cb_delta_exposure_yuan,
            mandate_equity_exposure_cap_ratio,
            statutory_remediation_trading_days,
        };
        evaluate_cb_mutual_fund_mandate_concentration_and_leverage_cap(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMutualFundMandateConcentrationAndLeverageCapReport {
    pub current_leverage_ratio: f64,
    pub excess_leverage_deleverage_required_yuan: f64,
    pub single_issuer_combined_nav_weight: f64,
    pub single_issuer_excess_holding_yuan: f64,
    pub manager_complex_issue_concentration_ratio: f64,
    pub manager_complex_excess_holding_yuan: f64,
    pub portfolio_equity_delta_nav_weight: f64,
    pub mandate_equity_delta_excess_yuan: f64,
    pub binding_forced_cb_sell_down_yuan: f64,
    pub daily_remediation_liquidation_pace_yuan: f64,
    pub breaches_double_ten_or_mandate_cap: bool,
}

/// Apply the supplied double-ten/mandate limits and pro-rata manager allocation.
/// Leverage excess is reported separately: it flags a breach but is deliberately
/// excluded from the CB sell-down maximum. Selling all held CBs need not cure
/// a portfolio-wide breach, and the pace is not an executable trading schedule.
pub fn evaluate_cb_mutual_fund_mandate_concentration_and_leverage_cap(
    spec: &CbMutualFundMandateConcentrationAndLeverageCapSpec,
) -> Result<CbMutualFundMandateConcentrationAndLeverageCapReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb mutual fund mandate concentration and leverage cap spec".to_string(),
        )
    };
    if [
        spec.fund_nav_yuan,
        spec.fund_total_gross_assets_yuan,
        spec.statutory_max_leverage_ratio,
        spec.target_cb_holding_market_value_yuan,
        spec.same_issuer_equity_holding_market_value_yuan,
        spec.single_issuer_nav_cap_ratio,
        spec.target_cb_total_issue_market_value_yuan,
        spec.manager_complex_aggregate_cb_holding_yuan,
        spec.single_manager_issue_cap_ratio,
        spec.portfolio_total_equity_and_cb_delta_exposure_yuan,
        spec.mandate_equity_exposure_cap_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.fund_nav_yuan <= 0.0
        || spec.fund_total_gross_assets_yuan < spec.fund_nav_yuan
        || !(1.0..=2.5).contains(&spec.statutory_max_leverage_ratio)
        || spec.target_cb_holding_market_value_yuan < 0.0
        || spec.same_issuer_equity_holding_market_value_yuan < 0.0
        || spec.single_issuer_nav_cap_ratio <= 0.0
        || spec.single_issuer_nav_cap_ratio > 0.50
        || spec.target_cb_total_issue_market_value_yuan <= 0.0
        || spec.manager_complex_aggregate_cb_holding_yuan < spec.target_cb_holding_market_value_yuan
        || spec.single_manager_issue_cap_ratio <= 0.0
        || spec.single_manager_issue_cap_ratio > 0.50
        || spec.portfolio_total_equity_and_cb_delta_exposure_yuan < 0.0
        || spec.mandate_equity_exposure_cap_ratio <= 0.0
        || spec.mandate_equity_exposure_cap_ratio > 1.0
        || !(1..=30).contains(&spec.statutory_remediation_trading_days)
    {
        return Err(invalid());
    }
    let current_leverage_ratio = spec.fund_total_gross_assets_yuan / spec.fund_nav_yuan;
    let excess_leverage_deleverage_required_yuan = (spec.fund_total_gross_assets_yuan
        - spec.fund_nav_yuan * spec.statutory_max_leverage_ratio)
        .max(0.0);
    let single_issuer_combined_nav_weight = (spec.target_cb_holding_market_value_yuan
        + spec.same_issuer_equity_holding_market_value_yuan)
        / spec.fund_nav_yuan;
    let single_issuer_excess_holding_yuan = (spec.target_cb_holding_market_value_yuan
        + spec.same_issuer_equity_holding_market_value_yuan
        - spec.fund_nav_yuan * spec.single_issuer_nav_cap_ratio)
        .max(0.0);
    let manager_complex_issue_concentration_ratio = spec.manager_complex_aggregate_cb_holding_yuan
        / spec.target_cb_total_issue_market_value_yuan;
    let manager_complex_excess_holding_yuan = (spec.manager_complex_aggregate_cb_holding_yuan
        - spec.target_cb_total_issue_market_value_yuan * spec.single_manager_issue_cap_ratio)
        .max(0.0);
    let portfolio_equity_delta_nav_weight =
        spec.portfolio_total_equity_and_cb_delta_exposure_yuan / spec.fund_nav_yuan;
    let mandate_equity_delta_excess_yuan = (spec.portfolio_total_equity_and_cb_delta_exposure_yuan
        - spec.fund_nav_yuan * spec.mandate_equity_exposure_cap_ratio)
        .max(0.0);
    let fund_share_of_manager_excess = if spec.manager_complex_aggregate_cb_holding_yuan > 0.0 {
        manager_complex_excess_holding_yuan
            * (spec.target_cb_holding_market_value_yuan
                / spec.manager_complex_aggregate_cb_holding_yuan)
    } else {
        0.0
    };
    let binding_forced_cb_sell_down_yuan = single_issuer_excess_holding_yuan
        .max(fund_share_of_manager_excess)
        .max(mandate_equity_delta_excess_yuan)
        .min(spec.target_cb_holding_market_value_yuan);
    let daily_remediation_liquidation_pace_yuan =
        binding_forced_cb_sell_down_yuan / spec.statutory_remediation_trading_days as f64;
    let breaches_double_ten_or_mandate_cap = single_issuer_excess_holding_yuan > 0.0
        || manager_complex_excess_holding_yuan > 0.0
        || mandate_equity_delta_excess_yuan > 0.0
        || excess_leverage_deleverage_required_yuan > 0.0;
    let report = CbMutualFundMandateConcentrationAndLeverageCapReport {
        current_leverage_ratio,
        excess_leverage_deleverage_required_yuan,
        single_issuer_combined_nav_weight,
        single_issuer_excess_holding_yuan,
        manager_complex_issue_concentration_ratio,
        manager_complex_excess_holding_yuan,
        portfolio_equity_delta_nav_weight,
        mandate_equity_delta_excess_yuan,
        binding_forced_cb_sell_down_yuan,
        daily_remediation_liquidation_pace_yuan,
        breaches_double_ten_or_mandate_cap,
    };
    if [
        report.current_leverage_ratio,
        report.excess_leverage_deleverage_required_yuan,
        report.single_issuer_combined_nav_weight,
        report.single_issuer_excess_holding_yuan,
        report.manager_complex_issue_concentration_ratio,
        report.manager_complex_excess_holding_yuan,
        report.portfolio_equity_delta_nav_weight,
        report.mandate_equity_delta_excess_yuan,
        report.binding_forced_cb_sell_down_yuan,
        report.daily_remediation_liquidation_pace_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Bank WMP amortized-cost smoothing and one-step redemption/fire-sale scenario.
/// Bucket eligibility, NAV reporting and liquidation priority are caller inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackSpec {
    pub wmp_total_aum_million_yuan: f64,
    pub cb_sleeve_portfolio_weight: f64,
    pub amortized_cost_smoothing_bucket_weight: f64,
    pub pre_shock_unit_nav: f64,
    pub straight_bond_mtm_shock_return: f64,
    pub cb_sleeve_mtm_shock_return: f64,
    pub pre_shock_cb_dirty_price_per_100: f64,
    pub baseline_non_break_par_redemption_rate: f64,
    pub break_par_panic_redemption_slope: f64,
    pub cb_priority_liquidation_multiplier: f64,
    pub cb_basket_average_daily_turnover_million_yuan: f64,
    pub cb_fire_sale_impact_coeff: f64,
}

impl CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackSpec {
    /// Use the bridge's per-100 dirty quote, clamped to the scenario price range.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        wmp_total_aum_million_yuan: f64,
        cb_sleeve_portfolio_weight: f64,
        amortized_cost_smoothing_bucket_weight: f64,
        pre_shock_unit_nav: f64,
        straight_bond_mtm_shock_return: f64,
        cb_sleeve_mtm_shock_return: f64,
        baseline_non_break_par_redemption_rate: f64,
        break_par_panic_redemption_slope: f64,
        cb_priority_liquidation_multiplier: f64,
        cb_basket_average_daily_turnover_million_yuan: f64,
        cb_fire_sale_impact_coeff: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            wmp_total_aum_million_yuan,
            cb_sleeve_portfolio_weight,
            amortized_cost_smoothing_bucket_weight,
            pre_shock_unit_nav,
            straight_bond_mtm_shock_return,
            cb_sleeve_mtm_shock_return,
            pre_shock_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(70.0, 250.0),
            baseline_non_break_par_redemption_rate,
            break_par_panic_redemption_slope,
            cb_priority_liquidation_multiplier,
            cb_basket_average_daily_turnover_million_yuan,
            cb_fire_sale_impact_coeff,
        };
        evaluate_cb_bank_wealth_management_amc_nav_smoothing_and_redemption_feedback(&candidate)?;
        Ok(candidate)
    }
}

/// Reported NAV and bounded liquidation feedback, not an iterated equilibrium.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackReport {
    pub mtm_straight_bond_sleeve_weight: f64,
    pub unsmoothed_full_mtm_portfolio_return: f64,
    pub reported_smoothed_portfolio_return: f64,
    pub post_shock_reported_unit_nav: f64,
    pub breaches_retail_break_par_nav_line: bool,
    pub total_wmp_redemption_outflow_fraction: f64,
    pub total_redemption_cash_demand_million_yuan: f64,
    pub forced_cb_liquidation_notional_million_yuan: f64,
    pub wmp_redemption_cb_fire_sale_discount_per_100: f64,
    pub post_feedback_cb_dirty_price_per_100: f64,
    pub second_round_feedback_nav_drag_bps: f64,
    pub triggers_self_reinforcing_wmp_redemption_spiral: bool,
}

/// Apply a strict NAV-below-par trigger, inventory cap and square-root impact.
/// The feedback drag uses the original CB weight and uncushioned impact rate;
/// the separate price floor does not reduce that diagnostic or the discount.
pub fn evaluate_cb_bank_wealth_management_amc_nav_smoothing_and_redemption_feedback(
    spec: &CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackSpec,
) -> Result<CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB bank WMP NAV smoothing and redemption feedback input is invalid".into(),
        )
    };
    let valid = [
        spec.wmp_total_aum_million_yuan,
        spec.cb_sleeve_portfolio_weight,
        spec.amortized_cost_smoothing_bucket_weight,
        spec.pre_shock_unit_nav,
        spec.straight_bond_mtm_shock_return,
        spec.cb_sleeve_mtm_shock_return,
        spec.pre_shock_cb_dirty_price_per_100,
        spec.baseline_non_break_par_redemption_rate,
        spec.break_par_panic_redemption_slope,
        spec.cb_priority_liquidation_multiplier,
        spec.cb_basket_average_daily_turnover_million_yuan,
        spec.cb_fire_sale_impact_coeff,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=500_000.0).contains(&spec.wmp_total_aum_million_yuan)
        && (0.01..=0.30).contains(&spec.cb_sleeve_portfolio_weight)
        && (0.0..=0.50).contains(&spec.amortized_cost_smoothing_bucket_weight)
        && spec.cb_sleeve_portfolio_weight + spec.amortized_cost_smoothing_bucket_weight <= 0.90
        && (0.95..=1.30).contains(&spec.pre_shock_unit_nav)
        && (-0.15..=0.05).contains(&spec.straight_bond_mtm_shock_return)
        && (-0.35..=0.15).contains(&spec.cb_sleeve_mtm_shock_return)
        && (70.0..=250.0).contains(&spec.pre_shock_cb_dirty_price_per_100)
        && (0.0..=0.10).contains(&spec.baseline_non_break_par_redemption_rate)
        && (1.0..=30.0).contains(&spec.break_par_panic_redemption_slope)
        && (1.0..=5.0).contains(&spec.cb_priority_liquidation_multiplier)
        && (5.0..=50_000.0).contains(&spec.cb_basket_average_daily_turnover_million_yuan)
        && (0.01..=0.40).contains(&spec.cb_fire_sale_impact_coeff);
    if !valid {
        return Err(invalid());
    }
    let mtm_straight_bond_sleeve_weight =
        1.0 - spec.cb_sleeve_portfolio_weight - spec.amortized_cost_smoothing_bucket_weight;
    let unsmoothed_full_mtm_portfolio_return = spec.cb_sleeve_portfolio_weight
        * spec.cb_sleeve_mtm_shock_return
        + (1.0 - spec.cb_sleeve_portfolio_weight) * spec.straight_bond_mtm_shock_return;
    let reported_smoothed_portfolio_return = spec.cb_sleeve_portfolio_weight
        * spec.cb_sleeve_mtm_shock_return
        + mtm_straight_bond_sleeve_weight * spec.straight_bond_mtm_shock_return;
    let post_shock_reported_unit_nav =
        spec.pre_shock_unit_nav * (1.0 + reported_smoothed_portfolio_return);
    let breaches_retail_break_par_nav_line = post_shock_reported_unit_nav < 1.0;
    let break_par_gap = (1.0 - post_shock_reported_unit_nav).max(0.0);
    let total_wmp_redemption_outflow_fraction = (spec.baseline_non_break_par_redemption_rate
        + spec.break_par_panic_redemption_slope * break_par_gap)
        .min(0.80);
    let total_redemption_cash_demand_million_yuan = spec.wmp_total_aum_million_yuan
        * (1.0 + reported_smoothed_portfolio_return)
        * total_wmp_redemption_outflow_fraction;
    let post_shock_cb_sleeve_mv_million_yuan = spec.wmp_total_aum_million_yuan
        * spec.cb_sleeve_portfolio_weight
        * (1.0 + spec.cb_sleeve_mtm_shock_return);
    let cb_share_of_redemption =
        (spec.cb_sleeve_portfolio_weight * spec.cb_priority_liquidation_multiplier).min(1.0);
    let forced_cb_liquidation_notional_million_yuan = (total_redemption_cash_demand_million_yuan
        * cb_share_of_redemption)
        .min(post_shock_cb_sleeve_mv_million_yuan);
    let impact_rate = (spec.cb_fire_sale_impact_coeff
        * (forced_cb_liquidation_notional_million_yuan
            / spec.cb_basket_average_daily_turnover_million_yuan)
            .sqrt())
    .min(0.30);
    let post_shock_cb_price =
        spec.pre_shock_cb_dirty_price_per_100 * (1.0 + spec.cb_sleeve_mtm_shock_return);
    let wmp_redemption_cb_fire_sale_discount_per_100 = post_shock_cb_price * impact_rate;
    let post_feedback_cb_dirty_price_per_100 =
        (post_shock_cb_price - wmp_redemption_cb_fire_sale_discount_per_100).max(40.0);
    let second_round_feedback_nav_drag_bps =
        10_000.0 * spec.cb_sleeve_portfolio_weight * impact_rate;
    let triggers_self_reinforcing_wmp_redemption_spiral =
        breaches_retail_break_par_nav_line && second_round_feedback_nav_drag_bps >= 10.0;
    let report = CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackReport {
        mtm_straight_bond_sleeve_weight,
        unsmoothed_full_mtm_portfolio_return,
        reported_smoothed_portfolio_return,
        post_shock_reported_unit_nav,
        breaches_retail_break_par_nav_line,
        total_wmp_redemption_outflow_fraction,
        total_redemption_cash_demand_million_yuan,
        forced_cb_liquidation_notional_million_yuan,
        wmp_redemption_cb_fire_sale_discount_per_100,
        post_feedback_cb_dirty_price_per_100,
        second_round_feedback_nav_drag_bps,
        triggers_self_reinforcing_wmp_redemption_spiral,
    };
    if [
        report.mtm_straight_bond_sleeve_weight,
        report.unsmoothed_full_mtm_portfolio_return,
        report.reported_smoothed_portfolio_return,
        report.post_shock_reported_unit_nav,
        report.total_wmp_redemption_outflow_fraction,
        report.total_redemption_cash_demand_million_yuan,
        report.forced_cb_liquidation_notional_million_yuan,
        report.wmp_redemption_cb_fire_sale_discount_per_100,
        report.post_feedback_cb_dirty_price_per_100,
        report.second_round_feedback_nav_drag_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied leverage-tier and shadow-pricing stress scenario, not an eligibility determination.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeSpec {
    pub initial_fund_net_assets_million_yuan: f64,
    pub initial_total_assets_million_yuan: f64,
    pub is_closed_end_or_interval_fund: bool,
    pub cb_sleeve_allocation_of_total_assets_fraction: f64,
    pub liquid_cash_buffer_million_yuan: f64,
    pub quarter_end_redemption_fraction_of_nav: f64,
    pub pre_squeeze_shadow_nav_deviation_bps: f64,
    pub cb_market_depth_million_yuan_per_100bps_impact: f64,
    pub pre_squeeze_cb_price_yuan: f64,
    pub expected_post_quarter_rebound_capture_fraction: f64,
}

impl CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        initial_fund_net_assets_million_yuan: f64,
        initial_total_assets_million_yuan: f64,
        is_closed_end_or_interval_fund: bool,
        cb_sleeve_allocation_of_total_assets_fraction: f64,
        liquid_cash_buffer_million_yuan: f64,
        quarter_end_redemption_fraction_of_nav: f64,
        pre_squeeze_shadow_nav_deviation_bps: f64,
        cb_market_depth_million_yuan_per_100bps_impact: f64,
        expected_post_quarter_rebound_capture_fraction: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            initial_fund_net_assets_million_yuan,
            initial_total_assets_million_yuan,
            is_closed_end_or_interval_fund,
            cb_sleeve_allocation_of_total_assets_fraction,
            liquid_cash_buffer_million_yuan,
            quarter_end_redemption_fraction_of_nav,
            pre_squeeze_shadow_nav_deviation_bps,
            cb_market_depth_million_yuan_per_100bps_impact,
            pre_squeeze_cb_price_yuan: bridge.effective_dirty_price_per_100.clamp(60.0, 350.0),
            expected_post_quarter_rebound_capture_fraction,
        };
        let _ = evaluate_cb_bond_fund_leverage_tier_cap_and_shadow_nav_deviation_squeeze(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeReport {
    pub statutory_max_leverage_ratio: f64,
    pub initial_leverage_ratio: f64,
    pub post_redemption_net_assets_million_yuan: f64,
    pub cash_shortfall_for_redemption_million_yuan: f64,
    pub passive_post_redemption_leverage_ratio: f64,
    pub mandatory_deleveraging_asset_sale_million_yuan: f64,
    pub total_forced_cb_liquidation_million_yuan: f64,
    pub forced_cb_fire_sale_impact_bps: f64,
    pub post_squeeze_shadow_nav_deviation_bps: f64,
    pub triggers_25bps_shadow_nav_rebalance_corridor: bool,
    pub triggers_50bps_shadow_nav_revaluation_event: bool,
    pub fire_sale_trough_cb_price_yuan: f64,
    pub expected_liquidity_provider_rebound_return_bps: f64,
}

pub fn evaluate_cb_bond_fund_leverage_tier_cap_and_shadow_nav_deviation_squeeze(
    spec: &CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeSpec,
) -> Result<CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeReport, crate::errors::CcbError> {
    let valid = [
        spec.initial_fund_net_assets_million_yuan,
        spec.initial_total_assets_million_yuan,
        spec.cb_sleeve_allocation_of_total_assets_fraction,
        spec.liquid_cash_buffer_million_yuan,
        spec.quarter_end_redemption_fraction_of_nav,
        spec.pre_squeeze_shadow_nav_deviation_bps,
        spec.cb_market_depth_million_yuan_per_100bps_impact,
        spec.pre_squeeze_cb_price_yuan,
        spec.expected_post_quarter_rebound_capture_fraction,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=200_000.0).contains(&spec.initial_fund_net_assets_million_yuan)
        && (spec.initial_fund_net_assets_million_yuan
            ..=2.2 * spec.initial_fund_net_assets_million_yuan)
            .contains(&spec.initial_total_assets_million_yuan)
        && (0.02..=0.50).contains(&spec.cb_sleeve_allocation_of_total_assets_fraction)
        && (0.0..=0.40 * spec.initial_fund_net_assets_million_yuan)
            .contains(&spec.liquid_cash_buffer_million_yuan)
        && (0.01..=0.60).contains(&spec.quarter_end_redemption_fraction_of_nav)
        && (0.0..=100.0).contains(&spec.pre_squeeze_shadow_nav_deviation_bps)
        && (5.0..=10_000.0).contains(&spec.cb_market_depth_million_yuan_per_100bps_impact)
        && (60.0..=350.0).contains(&spec.pre_squeeze_cb_price_yuan)
        && (0.10..=1.0).contains(&spec.expected_post_quarter_rebound_capture_fraction);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb bond fund leverage tier cap and shadow nav deviation squeeze inputs".into(),
        ));
    }
    let statutory_max_leverage_ratio = if spec.is_closed_end_or_interval_fund {
        2.00
    } else {
        1.40
    };
    let initial_leverage_ratio =
        spec.initial_total_assets_million_yuan / spec.initial_fund_net_assets_million_yuan;
    let r_demand =
        spec.initial_fund_net_assets_million_yuan * spec.quarter_end_redemption_fraction_of_nav;
    let post_redemption_net_assets_million_yuan =
        spec.initial_fund_net_assets_million_yuan - r_demand;
    let c_used = r_demand.min(spec.liquid_cash_buffer_million_yuan);
    let cash_shortfall_for_redemption_million_yuan = (r_demand - c_used).max(0.0);
    let a_after_redeem = (spec.initial_total_assets_million_yuan - r_demand)
        .max(post_redemption_net_assets_million_yuan);
    let passive_post_redemption_leverage_ratio =
        a_after_redeem / post_redemption_net_assets_million_yuan;
    let a_cap = post_redemption_net_assets_million_yuan * statutory_max_leverage_ratio;
    let mandatory_deleveraging_asset_sale_million_yuan = (a_after_redeem - a_cap).max(0.0);
    let s_cb =
        spec.initial_total_assets_million_yuan * spec.cb_sleeve_allocation_of_total_assets_fraction;
    let l_need =
        cash_shortfall_for_redemption_million_yuan + mandatory_deleveraging_asset_sale_million_yuan;
    let total_forced_cb_liquidation_million_yuan = l_need.min(s_cb);
    let forced_cb_fire_sale_impact_bps = ((total_forced_cb_liquidation_million_yuan
        / spec.cb_market_depth_million_yuan_per_100bps_impact)
        * 100.0)
        .min(1500.0);
    let post_squeeze_shadow_nav_deviation_bps = spec.pre_squeeze_shadow_nav_deviation_bps
        + forced_cb_fire_sale_impact_bps * spec.cb_sleeve_allocation_of_total_assets_fraction;
    let triggers_25bps_shadow_nav_rebalance_corridor =
        post_squeeze_shadow_nav_deviation_bps >= 25.0;
    let triggers_50bps_shadow_nav_revaluation_event = post_squeeze_shadow_nav_deviation_bps >= 50.0;
    let fire_sale_trough_cb_price_yuan =
        spec.pre_squeeze_cb_price_yuan * (1.0 - forced_cb_fire_sale_impact_bps / 10_000.0);
    let expected_liquidity_provider_rebound_return_bps = ((spec.pre_squeeze_cb_price_yuan
        - fire_sale_trough_cb_price_yuan)
        / fire_sale_trough_cb_price_yuan)
        * 10_000.0
        * spec.expected_post_quarter_rebound_capture_fraction;
    let report = CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeReport {
        statutory_max_leverage_ratio,
        initial_leverage_ratio,
        post_redemption_net_assets_million_yuan,
        cash_shortfall_for_redemption_million_yuan,
        passive_post_redemption_leverage_ratio,
        mandatory_deleveraging_asset_sale_million_yuan,
        total_forced_cb_liquidation_million_yuan,
        forced_cb_fire_sale_impact_bps,
        post_squeeze_shadow_nav_deviation_bps,
        triggers_25bps_shadow_nav_rebalance_corridor,
        triggers_50bps_shadow_nav_revaluation_event,
        fire_sale_trough_cb_price_yuan,
        expected_liquidity_provider_rebound_return_bps,
    };
    if [
        report.statutory_max_leverage_ratio,
        report.initial_leverage_ratio,
        report.post_redemption_net_assets_million_yuan,
        report.cash_shortfall_for_redemption_million_yuan,
        report.passive_post_redemption_leverage_ratio,
        report.mandatory_deleveraging_asset_sale_million_yuan,
        report.total_forced_cb_liquidation_million_yuan,
        report.forced_cb_fire_sale_impact_bps,
        report.post_squeeze_shadow_nav_deviation_bps,
        report.fire_sale_trough_cb_price_yuan,
        report.expected_liquidity_provider_rebound_return_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb bond fund leverage tier cap and shadow nav deviation squeeze report"
                .into(),
        ));
    }
    Ok(report)
}

/// Supplied contractual NAV warning/stop lines and one-pass forced-sale scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingSpec {
    pub fund_initial_capital_million_yuan: f64,
    pub pre_shock_unit_nav: f64,
    pub nav_warning_line: f64,
    pub nav_stop_loss_liquidation_line: f64,
    pub pre_shock_cb_gross_exposure_to_nav_ratio: f64,
    pub warning_line_max_cb_exposure_to_nav_ratio: f64,
    pub market_cb_index_drawdown_shock_ratio: f64,
    pub portfolio_cb_beta_to_index: f64,
    pub underlying_cb_portfolio_daily_turnover_million_yuan: f64,
    pub fire_sale_linear_impact_bps_per_pct_adv: f64,
    pub custodian_forced_execution_fee_bps: f64,
}

impl CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingSpec {
    /// Derive portfolio turnover from resolved outstanding principal; retain supplied scenarios.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        fund_initial_capital_million_yuan: f64,
        pre_shock_unit_nav: f64,
        nav_warning_line: f64,
        nav_stop_loss_liquidation_line: f64,
        pre_shock_cb_gross_exposure_to_nav_ratio: f64,
        warning_line_max_cb_exposure_to_nav_ratio: f64,
        market_cb_index_drawdown_shock_ratio: f64,
        portfolio_cb_beta_to_index: f64,
        fire_sale_linear_impact_bps_per_pct_adv: f64,
        custodian_forced_execution_fee_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let underlying_cb_portfolio_daily_turnover_million_yuan =
            (ctx.contract.state.outstanding_principal * 0.25).clamp(5.0, 50_000.0);
        Ok(Self {
            fund_initial_capital_million_yuan,
            pre_shock_unit_nav,
            nav_warning_line,
            nav_stop_loss_liquidation_line,
            pre_shock_cb_gross_exposure_to_nav_ratio,
            warning_line_max_cb_exposure_to_nav_ratio,
            market_cb_index_drawdown_shock_ratio,
            portfolio_cb_beta_to_index,
            underlying_cb_portfolio_daily_turnover_million_yuan,
            fire_sale_linear_impact_bps_per_pct_adv,
            custodian_forced_execution_fee_bps,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingReport {
    pub pre_shock_fund_nav_million_yuan: f64,
    pub pre_shock_cb_position_million_yuan: f64,
    pub direct_mark_to_market_loss_million_yuan: f64,
    pub post_shock_pre_deleveraging_unit_nav: f64,
    pub post_shock_pre_deleveraging_cb_exposure_ratio: f64,
    pub mandatory_cb_liquidation_notional_million_yuan: f64,
    pub liquidation_share_of_portfolio_adv_ratio: f64,
    pub fire_sale_slippage_and_fee_cost_bps: f64,
    pub fire_sale_execution_loss_million_yuan: f64,
    pub post_deleveraging_unit_nav: f64,
    pub breaches_warning_line: bool,
    pub triggers_mandatory_full_fund_liquidation: bool,
}

/// Mark the portfolio, sell to the warning cap (or fully below stop), then debit impact.
/// A post-sale stop breach is reported without recursively simulating a second sale.
pub fn evaluate_cb_private_fund_nav_drawdown_stop_loss_and_mandatory_deleveraging(
    spec: &CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingSpec,
) -> Result<CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingReport, crate::errors::CcbError>
{
    let domains = [
        (spec.fund_initial_capital_million_yuan, 10.0, 50_000.0),
        (spec.pre_shock_unit_nav, 0.50, 3.00),
        (spec.nav_warning_line, 0.65, 0.98),
        (
            spec.nav_stop_loss_liquidation_line,
            0.50,
            spec.nav_warning_line - 0.02,
        ),
        (spec.pre_shock_cb_gross_exposure_to_nav_ratio, 0.10, 2.50),
        (spec.warning_line_max_cb_exposure_to_nav_ratio, 0.0, 1.00),
        (spec.market_cb_index_drawdown_shock_ratio, 0.0, 0.35),
        (spec.portfolio_cb_beta_to_index, 0.20, 2.50),
        (
            spec.underlying_cb_portfolio_daily_turnover_million_yuan,
            5.0,
            100_000.0,
        ),
        (spec.fire_sale_linear_impact_bps_per_pct_adv, 0.0, 50.0),
        (spec.custodian_forced_execution_fee_bps, 0.0, 100.0),
    ];
    if domains
        .iter()
        .any(|&(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "private-fund NAV stop-loss inputs are outside their finite domains".into(),
        ));
    }
    let pre_shock_fund_nav_million_yuan =
        spec.fund_initial_capital_million_yuan * spec.pre_shock_unit_nav;
    let pre_shock_cb_position_million_yuan =
        pre_shock_fund_nav_million_yuan * spec.pre_shock_cb_gross_exposure_to_nav_ratio;
    let portfolio_drawdown_ratio =
        (spec.market_cb_index_drawdown_shock_ratio * spec.portfolio_cb_beta_to_index).min(0.95);
    let direct_mark_to_market_loss_million_yuan =
        pre_shock_cb_position_million_yuan * portfolio_drawdown_ratio;
    let post_shock_nav_million =
        (pre_shock_fund_nav_million_yuan - direct_mark_to_market_loss_million_yuan).max(0.01);
    let post_shock_pre_deleveraging_unit_nav =
        post_shock_nav_million / spec.fund_initial_capital_million_yuan;
    let post_shock_cb_position_million =
        pre_shock_cb_position_million_yuan * (1.0 - portfolio_drawdown_ratio);
    let post_shock_pre_deleveraging_cb_exposure_ratio =
        post_shock_cb_position_million / post_shock_nav_million;
    let breaches_warning_line = post_shock_pre_deleveraging_unit_nav < spec.nav_warning_line;
    let mandatory_cb_liquidation_notional_million_yuan =
        if post_shock_pre_deleveraging_unit_nav < spec.nav_stop_loss_liquidation_line {
            post_shock_cb_position_million
        } else if breaches_warning_line {
            (post_shock_cb_position_million
                - spec.warning_line_max_cb_exposure_to_nav_ratio * post_shock_nav_million)
                .max(0.0)
        } else {
            0.0
        };
    let liquidation_share_of_portfolio_adv_ratio = mandatory_cb_liquidation_notional_million_yuan
        / spec.underlying_cb_portfolio_daily_turnover_million_yuan;
    let fire_sale_slippage_and_fee_cost_bps =
        if mandatory_cb_liquidation_notional_million_yuan > 0.0 {
            spec.custodian_forced_execution_fee_bps
                + spec.fire_sale_linear_impact_bps_per_pct_adv
                    * (100.0 * liquidation_share_of_portfolio_adv_ratio)
        } else {
            0.0
        };
    let fire_sale_execution_loss_million_yuan = mandatory_cb_liquidation_notional_million_yuan
        * (fire_sale_slippage_and_fee_cost_bps * 1e-4);
    let post_deleveraging_nav_million =
        (post_shock_nav_million - fire_sale_execution_loss_million_yuan).max(0.0);
    let post_deleveraging_unit_nav =
        post_deleveraging_nav_million / spec.fund_initial_capital_million_yuan;
    let triggers_mandatory_full_fund_liquidation =
        post_deleveraging_unit_nav < spec.nav_stop_loss_liquidation_line;
    let report = CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingReport {
        pre_shock_fund_nav_million_yuan,
        pre_shock_cb_position_million_yuan,
        direct_mark_to_market_loss_million_yuan,
        post_shock_pre_deleveraging_unit_nav,
        post_shock_pre_deleveraging_cb_exposure_ratio,
        mandatory_cb_liquidation_notional_million_yuan,
        liquidation_share_of_portfolio_adv_ratio,
        fire_sale_slippage_and_fee_cost_bps,
        fire_sale_execution_loss_million_yuan,
        post_deleveraging_unit_nav,
        breaches_warning_line,
        triggers_mandatory_full_fund_liquidation,
    };
    if [
        report.pre_shock_fund_nav_million_yuan,
        report.pre_shock_cb_position_million_yuan,
        report.direct_mark_to_market_loss_million_yuan,
        report.post_shock_pre_deleveraging_unit_nav,
        report.post_shock_pre_deleveraging_cb_exposure_ratio,
        report.mandatory_cb_liquidation_notional_million_yuan,
        report.liquidation_share_of_portfolio_adv_ratio,
        report.fire_sale_slippage_and_fee_cost_bps,
        report.fire_sale_execution_loss_million_yuan,
        report.post_deleveraging_unit_nav,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "private-fund NAV stop-loss result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// WMP valuation-switch and redemption stress assumptions, not accounting rules.
/// The pure-bond floor is validated but does not cap the prescribed mark gap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilitySpec
{
    pub wmp_total_aum_million_yuan: f64,
    pub cb_allocation_weight_ratio: f64,
    pub cb_exchange_closing_clean_price_per_100: f64,
    pub cb_third_party_model_valuation_per_100: f64,
    pub cb_pure_bond_floor_per_100: f64,
    pub valuation_deviation_switch_threshold_bps: f64,
    pub wmp_nav_drawdown_warning_threshold_bps: f64,
    pub non_cb_portfolio_drawdown_contribution_bps: f64,
    pub retail_redemption_sensitivity_per_10bps_excess_drawdown: f64,
    pub market_daily_turnover_capacity_million_yuan: f64,
}

impl CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilitySpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_exchange_closing_clean_price_per_100 =
            bridge.effective_clean_price_per_100.clamp(55.0, 280.0);
        let spec = Self {
            wmp_total_aum_million_yuan: 5_000.0,
            cb_allocation_weight_ratio: 0.12,
            cb_exchange_closing_clean_price_per_100,
            cb_third_party_model_valuation_per_100: (cb_exchange_closing_clean_price_per_100
                * 1.018)
                .clamp(55.0, 290.0),
            cb_pure_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(45.0, 140.0),
            valuation_deviation_switch_threshold_bps: 100.0,
            wmp_nav_drawdown_warning_threshold_bps: 50.0,
            non_cb_portfolio_drawdown_contribution_bps: 42.0,
            retail_redemption_sensitivity_per_10bps_excess_drawdown: 0.08,
            market_daily_turnover_capacity_million_yuan: 180.0,
        };
        let _ = evaluate_cb_bank_wealth_management_subsidiary_amortized_cost_valuation_transition_and_net_worth_volatility(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilityReport
{
    pub cb_holdings_market_value_million_yuan: f64,
    pub closing_vs_third_party_valuation_gap_per_100: f64,
    pub closing_vs_third_party_valuation_deviation_bps: f64,
    pub is_mandatory_closing_price_mark_triggered: bool,
    pub nav_impact_from_valuation_switch_bps: f64,
    pub total_portfolio_estimated_drawdown_bps: f64,
    pub excess_drawdown_above_warning_line_bps: f64,
    pub induced_retail_redemption_rate_ratio: f64,
    pub preventive_cb_liquidation_notional_million_yuan: f64,
    pub liquidation_to_daily_turnover_pressure_ratio: f64,
}

/// Compute indicative downside NAV even below the switch threshold; either sign
/// of valuation deviation can trigger the additional 15% de-risking assumption.
pub fn evaluate_cb_bank_wealth_management_subsidiary_amortized_cost_valuation_transition_and_net_worth_volatility(
    spec: &CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilitySpec,
) -> Result<
    CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilityReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.wmp_total_aum_million_yuan,
        spec.cb_allocation_weight_ratio,
        spec.cb_exchange_closing_clean_price_per_100,
        spec.cb_third_party_model_valuation_per_100,
        spec.cb_pure_bond_floor_per_100,
        spec.valuation_deviation_switch_threshold_bps,
        spec.wmp_nav_drawdown_warning_threshold_bps,
        spec.non_cb_portfolio_drawdown_contribution_bps,
        spec.retail_redemption_sensitivity_per_10bps_excess_drawdown,
        spec.market_daily_turnover_capacity_million_yuan,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bank WMP valuation transition spec contains non-finite values".into(),
        ));
    }
    if !(50.0..=500_000.0).contains(&spec.wmp_total_aum_million_yuan)
        || !(0.005..=0.50).contains(&spec.cb_allocation_weight_ratio)
        || !(50.0..=300.0).contains(&spec.cb_exchange_closing_clean_price_per_100)
        || !(50.0..=300.0).contains(&spec.cb_third_party_model_valuation_per_100)
        || !(40.0..=150.0).contains(&spec.cb_pure_bond_floor_per_100)
        || !(10.0..=1_000.0).contains(&spec.valuation_deviation_switch_threshold_bps)
        || !(10.0..=1_000.0).contains(&spec.wmp_nav_drawdown_warning_threshold_bps)
        || !(0.0..=1_000.0).contains(&spec.non_cb_portfolio_drawdown_contribution_bps)
        || !(0.001..=0.50).contains(&spec.retail_redemption_sensitivity_per_10bps_excess_drawdown)
        || !(5.0..=100_000.0).contains(&spec.market_daily_turnover_capacity_million_yuan)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bank WMP valuation transition spec failed domain validation".into(),
        ));
    }

    let cb_holdings_market_value_million_yuan =
        spec.wmp_total_aum_million_yuan * spec.cb_allocation_weight_ratio;
    let closing_vs_third_party_valuation_gap_per_100 =
        spec.cb_exchange_closing_clean_price_per_100 - spec.cb_third_party_model_valuation_per_100;
    let closing_vs_third_party_valuation_deviation_bps =
        (closing_vs_third_party_valuation_gap_per_100.abs()
            / spec.cb_third_party_model_valuation_per_100)
            * 10_000.0;
    let is_mandatory_closing_price_mark_triggered = closing_vs_third_party_valuation_deviation_bps
        >= spec.valuation_deviation_switch_threshold_bps;
    let downward_mark_gap_ratio = ((spec.cb_third_party_model_valuation_per_100
        - spec.cb_exchange_closing_clean_price_per_100)
        .max(0.0))
        / spec.cb_third_party_model_valuation_per_100;
    let nav_impact_from_valuation_switch_bps =
        spec.cb_allocation_weight_ratio * downward_mark_gap_ratio * 10_000.0;
    let total_portfolio_estimated_drawdown_bps =
        spec.non_cb_portfolio_drawdown_contribution_bps + nav_impact_from_valuation_switch_bps;
    let excess_drawdown_above_warning_line_bps = (total_portfolio_estimated_drawdown_bps
        - spec.wmp_nav_drawdown_warning_threshold_bps)
        .max(0.0);
    let induced_retail_redemption_rate_ratio = ((excess_drawdown_above_warning_line_bps / 10.0)
        * spec.retail_redemption_sensitivity_per_10bps_excess_drawdown)
        .clamp(0.0, 0.85);
    let mandatory_switch_de_risk_fraction = if is_mandatory_closing_price_mark_triggered {
        0.15
    } else {
        0.0
    };
    let effective_cb_cut_fraction =
        (induced_retail_redemption_rate_ratio + mandatory_switch_de_risk_fraction).clamp(0.0, 1.0);
    let preventive_cb_liquidation_notional_million_yuan =
        cb_holdings_market_value_million_yuan * effective_cb_cut_fraction;
    let liquidation_to_daily_turnover_pressure_ratio =
        preventive_cb_liquidation_notional_million_yuan
            / spec.market_daily_turnover_capacity_million_yuan;

    let report =
        CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilityReport {
            cb_holdings_market_value_million_yuan,
            closing_vs_third_party_valuation_gap_per_100,
            closing_vs_third_party_valuation_deviation_bps,
            is_mandatory_closing_price_mark_triggered,
            nav_impact_from_valuation_switch_bps,
            total_portfolio_estimated_drawdown_bps,
            excess_drawdown_above_warning_line_bps,
            induced_retail_redemption_rate_ratio,
            preventive_cb_liquidation_notional_million_yuan,
            liquidation_to_daily_turnover_pressure_ratio,
        };
    let report_fields = [
        report.cb_holdings_market_value_million_yuan,
        report.closing_vs_third_party_valuation_gap_per_100,
        report.closing_vs_third_party_valuation_deviation_bps,
        report.nav_impact_from_valuation_switch_bps,
        report.total_portfolio_estimated_drawdown_bps,
        report.excess_drawdown_above_warning_line_bps,
        report.induced_retail_redemption_rate_ratio,
        report.preventive_cb_liquidation_notional_million_yuan,
        report.liquidation_to_daily_turnover_pressure_ratio,
    ];
    if !all_finite(&report_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bank WMP valuation transition report contains non-finite outputs".into(),
        ));
    }
    Ok(report)
}
