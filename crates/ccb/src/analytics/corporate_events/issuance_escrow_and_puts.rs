//! Issuance eligibility, net-asset and sector caps, audit/sponsor pipeline hazards, refinancing rollovers, raised-fund escrow supervision, and fundraising-change additional put analytics.

use super::{cash_products, cash_sum, decimal_product, price_difference};
use crate::analytics::common::{all_finite, validated_bridge};
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use ql_ad::ScaledJetCoeff;
use ql_math::scaled_math::{log_ratio, mul_ratio};
use serde::{Deserialize, Serialize};

fn issuance_headroom(assets: f64, cap: f64, debt: f64) -> f64 {
    cash_products([[assets, cap], [-debt, 1.0]]).max(0.0)
}

// Keep the accrued coupon separate from principal in the exercise comparison.
// Withholding reduces investor proceeds. The issuer funds the gross payout.
fn funded_put(
    principal: f64,
    interest: f64,
    tax_rate: f64,
    dirty: f64,
    funding: f64,
) -> (f64, f64, f64) {
    let withheld = decimal_product(interest, tax_rate);
    let net = cash_sum([principal, interest, -withheld]);
    let spread = cash_sum([principal, interest, -withheld, -dirty, -funding]);
    (principal + interest, net, spread)
}

/// Specification for a Chinese convertible bond fundraising-purpose-change
/// additional put (`附加回售条款`) event.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAdditionalPutEventSpec {
    /// Outstanding CB par amount before the event (RMB, `> 0`).
    pub outstanding_par_rmb: f64,
    /// Reallocated CapEx proceeds amount (RMB, `> 0`, `<= total_raised_proceeds_rmb`).
    pub changed_proceeds_rmb: f64,
    /// Total net proceeds originally raised by the CB (RMB, `> 0`).
    pub total_raised_proceeds_rmb: f64,
    /// Current clean price per 100 par (`> 0`).
    pub current_clean_price_100: f64,
    /// Current accrued interest per 100 par (`>= 0`).
    pub accrued_interest_100: f64,
    /// Additional put clean price per 100 par (typically `100.0`, `>= 100.0`).
    pub additional_put_clean_price_100: f64,
    /// Investor tax rate on accrued interest portion upon put settlement in `[0, 0.5]`.
    pub put_interest_tax_rate: f64,
    /// Current underlying stock price (`> 0`).
    pub current_spot_price: f64,
    /// Current conversion price (`> 0`).
    pub current_conversion_price: f64,
    /// Statutory reset floor (`max(BPS, par, 20D/1D avg)`, `> 0`).
    pub statutory_reset_floor_price: f64,
    /// CB option time-value / valuation premium rate at parity (`>= 0`).
    pub post_reset_valuation_premium_rate: f64,
    /// Daily price volatility of the CB over the announcement-to-put-settlement window (`> 0`).
    pub cb_daily_volatility: f64,
    /// Trading days until additional put settlement (`>= 1`).
    pub settlement_horizon_days: usize,
    /// Round-trip transaction and financing cost in bps (`>= 0`).
    pub transaction_and_financing_cost_bps: f64,
}

/// Report for a Chinese convertible bond fundraising-purpose-change additional
/// put (`附加回售条款`) event.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAdditionalPutEventReport {
    /// Ratio of changed fundraising proceeds to total raised proceeds.
    pub changed_proceeds_ratio: f64,
    /// Pre-tax dirty payout per 100 par.
    pub pre_tax_put_payout_dirty_100: f64,
    /// Post-tax dirty payout per 100 par.
    pub post_tax_put_payout_dirty_100: f64,
    /// Current secondary-market dirty price per 100 par.
    pub current_dirty_price_100: f64,
    /// Net riskless put-arbitrage spread per 100 par.
    pub net_put_arbitrage_spread_100: f64,
    /// Annualized net put-arbitrage yield over the settlement horizon.
    pub annualized_put_arbitrage_yield: f64,
    /// Probability that the secondary dirty price remains below the post-tax payout.
    pub rational_put_exercise_probability: f64,
    /// Expected cash put-back amount if the issuer does not reset conversion price.
    pub expected_unhedged_put_outflow_rmb: f64,
    /// Highest conversion price that reaches the additional-put payout target.
    pub put_deterrence_target_conversion_price: f64,
    /// Whether a preemptive reset is feasible above the statutory floor.
    pub preemptive_reset_deterrence_feasible: bool,
}

/// Evaluate the arbitrage, exercise-probability, and reset-deterrence effects
/// of a fundraising-purpose-change additional put event.
pub fn evaluate_cb_additional_put_capex_change_event(
    spec: &CbAdditionalPutEventSpec,
) -> Result<CbAdditionalPutEventReport, crate::errors::CbPricingError> {
    let finite = [
        spec.outstanding_par_rmb,
        spec.changed_proceeds_rmb,
        spec.total_raised_proceeds_rmb,
        spec.current_clean_price_100,
        spec.accrued_interest_100,
        spec.additional_put_clean_price_100,
        spec.put_interest_tax_rate,
        spec.current_spot_price,
        spec.current_conversion_price,
        spec.statutory_reset_floor_price,
        spec.post_reset_valuation_premium_rate,
        spec.cb_daily_volatility,
        spec.transaction_and_financing_cost_bps,
    ];
    if !all_finite(&finite) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "additional-put inputs must be finite".into(),
        ));
    }
    if spec.outstanding_par_rmb <= 0.0
        || spec.changed_proceeds_rmb <= 0.0
        || spec.total_raised_proceeds_rmb <= 0.0
        || spec.changed_proceeds_rmb > spec.total_raised_proceeds_rmb
        || spec.current_clean_price_100 <= 0.0
        || spec.accrued_interest_100 < 0.0
        || spec.additional_put_clean_price_100 < 100.0
        || !(0.0..=0.5).contains(&spec.put_interest_tax_rate)
        || spec.current_spot_price <= 0.0
        || spec.current_conversion_price <= 0.0
        || spec.statutory_reset_floor_price <= 0.0
        || spec.post_reset_valuation_premium_rate < 0.0
        || spec.cb_daily_volatility <= 0.0
        || !(1..=252).contains(&spec.settlement_horizon_days)
        || spec.transaction_and_financing_cost_bps < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "additional-put inputs are outside their domain".into(),
        ));
    }

    let changed_proceeds_ratio = spec.changed_proceeds_rmb / spec.total_raised_proceeds_rmb;
    let pre_tax_put_payout_dirty_100 =
        spec.additional_put_clean_price_100 + spec.accrued_interest_100;
    let tax = decimal_product(spec.accrued_interest_100, spec.put_interest_tax_rate);
    let post_tax_put_payout_dirty_100 = cash_sum([
        spec.additional_put_clean_price_100,
        spec.accrued_interest_100,
        -tax,
    ]);
    let current_dirty_price_100 = spec.current_clean_price_100 + spec.accrued_interest_100;
    let cost = mul_ratio(
        current_dirty_price_100,
        spec.transaction_and_financing_cost_bps,
        10_000.,
    );
    let all_in_buy_cost_100 = current_dirty_price_100 + cost;
    let gap = cash_sum([
        spec.additional_put_clean_price_100,
        -spec.current_clean_price_100,
        -tax,
    ]);
    let net_put_arbitrage_spread_100 = price_difference(gap, cost);
    let annualized_put_arbitrage_yield = (net_put_arbitrage_spread_100 / all_in_buy_cost_100)
        * (252.0 / spec.settlement_horizon_days as f64);
    let sigma_h = spec.cb_daily_volatility * (spec.settlement_horizon_days as f64).sqrt();
    let log_moneyness = if gap.abs() <= 0.5 * current_dirty_price_100 {
        (gap / current_dirty_price_100).ln_1p()
    } else {
        log_ratio(post_tax_put_payout_dirty_100, current_dirty_price_100)
    };
    let z = log_moneyness / sigma_h + 0.5 * sigma_h;
    let rational_put_exercise_probability = ql_math::norm_cdf(z).clamp(0.0, 1.0);
    let expected_unhedged_put_outflow_rmb = (ScaledJetCoeff::from_f64(spec.outstanding_par_rmb)
        * pre_tax_put_payout_dirty_100
        * rational_put_exercise_probability
        / 100.0)
        .to_f64();
    let put_deterrence_target_conversion_price =
        (ScaledJetCoeff::from_f64(spec.current_spot_price)
            * 100.0
            * (1.0 + spec.post_reset_valuation_premium_rate)
            / spec.additional_put_clean_price_100)
            .to_f64();
    let preemptive_reset_deterrence_feasible =
        put_deterrence_target_conversion_price >= spec.statutory_reset_floor_price;
    let report = CbAdditionalPutEventReport {
        changed_proceeds_ratio,
        pre_tax_put_payout_dirty_100,
        post_tax_put_payout_dirty_100,
        current_dirty_price_100,
        net_put_arbitrage_spread_100,
        annualized_put_arbitrage_yield,
        rational_put_exercise_probability,
        expected_unhedged_put_outflow_rmb,
        put_deterrence_target_conversion_price,
        preemptive_reset_deterrence_feasible,
    };
    if [
        report.changed_proceeds_ratio,
        report.pre_tax_put_payout_dirty_100,
        report.post_tax_put_payout_dirty_100,
        report.current_dirty_price_100,
        report.net_put_arbitrage_spread_100,
        report.annualized_put_arbitrage_yield,
        report.rational_put_exercise_probability,
        report.expected_unhedged_put_outflow_rmb,
        report.put_deterrence_target_conversion_price,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIssuancePipelineEventAlphaSpec {
    pub current_stock_price: f64,
    pub trailing_20d_stock_sma: f64,
    pub trailing_1d_stock_vwap: f64,
    pub audited_book_value_per_share_bps: f64,
    pub planned_cb_issue_to_market_cap_ratio: f64,
    pub expected_cb_listing_premium_ratio: f64,
    pub stage_approval_completion_probability: f64,
    pub expected_days_to_placement_record_date: f64,
    pub pre_record_stock_alpha_drift_annualized: f64,
    pub post_ex_rights_stock_selloff_drop_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIssuancePipelineEventAlphaReport {
    pub market_rule_initial_conversion_price_floor: f64,
    pub statutory_initial_conversion_price: f64,
    pub is_bps_floor_binding_above_market: bool,
    pub initial_conversion_parity_at_spot_100: f64,
    pub expected_cb_listing_price_100: f64,
    pub placement_gain_per_unit_stock_held_ratio: f64,
    pub expected_pre_record_stock_horizon_return: f64,
    pub run_up_only_exit_before_record_expected_return: f64,
    pub hold_through_placement_total_expected_return: f64,
    pub ex_rights_placement_safety_cushion_stock_drop_ratio: f64,
    pub is_hold_through_placement_superior_to_pre_record_exit: bool,
}

pub fn evaluate_cb_issuance_pipeline_event_alpha_and_bps_pricing_floor(
    spec: &CbIssuancePipelineEventAlphaSpec,
) -> Result<CbIssuancePipelineEventAlphaReport, crate::errors::CcbError> {
    if !spec.current_stock_price.is_finite()
        || spec.current_stock_price <= 0.0
        || !spec.trailing_20d_stock_sma.is_finite()
        || spec.trailing_20d_stock_sma <= 0.0
        || !spec.trailing_1d_stock_vwap.is_finite()
        || spec.trailing_1d_stock_vwap <= 0.0
        || !spec.audited_book_value_per_share_bps.is_finite()
        || spec.audited_book_value_per_share_bps <= 0.0
        || !spec.planned_cb_issue_to_market_cap_ratio.is_finite()
        || !(0.01..=0.50).contains(&spec.planned_cb_issue_to_market_cap_ratio)
        || spec.planned_cb_issue_to_market_cap_ratio <= 0.01
        || !spec.expected_cb_listing_premium_ratio.is_finite()
        || !(-0.05..=0.60).contains(&spec.expected_cb_listing_premium_ratio)
        || !spec.stage_approval_completion_probability.is_finite()
        || !(0.0..=1.0).contains(&spec.stage_approval_completion_probability)
        || spec.stage_approval_completion_probability <= 0.0
        || !spec.expected_days_to_placement_record_date.is_finite()
        || !(1.0..=180.0).contains(&spec.expected_days_to_placement_record_date)
        || !spec.pre_record_stock_alpha_drift_annualized.is_finite()
        || !(-0.20..=0.80).contains(&spec.pre_record_stock_alpha_drift_annualized)
        || !spec.post_ex_rights_stock_selloff_drop_ratio.is_finite()
        || !(0.0..=0.15).contains(&spec.post_ex_rights_stock_selloff_drop_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "issuance-pipeline alpha fields are outside their finite domains".into(),
        ));
    }

    let market_rule_initial_conversion_price_floor =
        spec.trailing_20d_stock_sma.max(spec.trailing_1d_stock_vwap);
    let statutory_initial_conversion_price =
        market_rule_initial_conversion_price_floor.max(spec.audited_book_value_per_share_bps);
    let is_bps_floor_binding_above_market =
        spec.audited_book_value_per_share_bps > market_rule_initial_conversion_price_floor;
    let initial_conversion_parity_at_spot_100 =
        100.0 * spec.current_stock_price / statutory_initial_conversion_price;
    let expected_cb_listing_price_100 = (initial_conversion_parity_at_spot_100
        * (1.0 + spec.expected_cb_listing_premium_ratio))
        .max(95.0);
    let placement_gain_per_unit_stock_held_ratio = spec.planned_cb_issue_to_market_cap_ratio
        * ((expected_cb_listing_price_100 - 100.0) / 100.0);
    let expected_pre_record_stock_horizon_return = spec.stage_approval_completion_probability
        * spec.pre_record_stock_alpha_drift_annualized
        * (spec.expected_days_to_placement_record_date / 252.0);
    let run_up_only_exit_before_record_expected_return = expected_pre_record_stock_horizon_return;
    let hold_through_placement_total_expected_return = expected_pre_record_stock_horizon_return
        + spec.stage_approval_completion_probability
            * (placement_gain_per_unit_stock_held_ratio
                - spec.post_ex_rights_stock_selloff_drop_ratio);
    let ex_rights_placement_safety_cushion_stock_drop_ratio =
        placement_gain_per_unit_stock_held_ratio.max(0.0);
    let is_hold_through_placement_superior_to_pre_record_exit =
        hold_through_placement_total_expected_return
            > run_up_only_exit_before_record_expected_return;

    let report = CbIssuancePipelineEventAlphaReport {
        market_rule_initial_conversion_price_floor,
        statutory_initial_conversion_price,
        is_bps_floor_binding_above_market,
        initial_conversion_parity_at_spot_100,
        expected_cb_listing_price_100,
        placement_gain_per_unit_stock_held_ratio,
        expected_pre_record_stock_horizon_return,
        run_up_only_exit_before_record_expected_return,
        hold_through_placement_total_expected_return,
        ex_rights_placement_safety_cushion_stock_drop_ratio,
        is_hold_through_placement_superior_to_pre_record_exit,
    };
    if [
        report.market_rule_initial_conversion_price_floor,
        report.statutory_initial_conversion_price,
        report.initial_conversion_parity_at_spot_100,
        report.expected_cb_listing_price_100,
        report.placement_gain_per_unit_stock_held_ratio,
        report.expected_pre_record_stock_horizon_return,
        report.run_up_only_exit_before_record_expected_return,
        report.hold_through_placement_total_expected_return,
        report.ex_rights_placement_safety_cushion_stock_drop_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "issuance-pipeline alpha result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAdditionalPutFundraisingChangeLegacySpec {
    pub pre_announcement_cb_price_yuan: f64,
    pub put_par_price_yuan: f64,
    pub current_year_accrued_coupon_yuan: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub reallocated_fundraising_amount_million_yuan: f64,
    pub total_initial_fundraising_amount_million_yuan: f64,
    pub is_subject_to_20pct_coupon_withholding_tax: bool,
    pub days_to_put_cash_settlement: usize,
    pub annualized_funding_cost_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAdditionalPutFundraisingChangeLegacyReport {
    pub reallocated_fundraising_fraction: f64,
    pub gross_additional_put_payout_yuan: f64,
    pub after_tax_additional_put_payout_yuan: f64,
    pub net_additional_put_arbitrage_spread_yuan: f64,
    pub annualized_additional_put_arb_return: f64,
    pub rational_put_execution_probability: f64,
    pub expected_issuer_cash_drain_million_yuan: f64,
    pub requires_concurrent_downward_reset_to_prevent_put_run: bool,
}

pub fn evaluate_cb_additional_put_fundraising_change_arbitrage_and_issuer_drain(
    spec: &CbAdditionalPutFundraisingChangeLegacySpec,
) -> Result<CbAdditionalPutFundraisingChangeLegacyReport, crate::errors::CcbError> {
    let valid = [
        spec.pre_announcement_cb_price_yuan,
        spec.put_par_price_yuan,
        spec.current_year_accrued_coupon_yuan,
        spec.outstanding_cb_par_million_yuan,
        spec.reallocated_fundraising_amount_million_yuan,
        spec.total_initial_fundraising_amount_million_yuan,
        spec.annualized_funding_cost_rate,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (60.0..=140.0).contains(&spec.pre_announcement_cb_price_yuan)
        && (98.0..=105.0).contains(&spec.put_par_price_yuan)
        && (0.05..=5.0).contains(&spec.current_year_accrued_coupon_yuan)
        && (10.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (1.0..=50_000.0).contains(&spec.reallocated_fundraising_amount_million_yuan)
        && (10.0..=50_000.0).contains(&spec.total_initial_fundraising_amount_million_yuan)
        && spec.reallocated_fundraising_amount_million_yuan
            <= spec.total_initial_fundraising_amount_million_yuan
        && (5..=45).contains(&spec.days_to_put_cash_settlement)
        && (0.0..=0.20).contains(&spec.annualized_funding_cost_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB additional-put fundraising change input is invalid".into(),
        ));
    }

    let reallocated_fundraising_fraction = spec.reallocated_fundraising_amount_million_yuan
        / spec.total_initial_fundraising_amount_million_yuan;
    let tax = if spec.is_subject_to_20pct_coupon_withholding_tax {
        0.20
    } else {
        0.0
    };
    let funding_cost_yuan = spec.pre_announcement_cb_price_yuan
        * spec.annualized_funding_cost_rate
        * (spec.days_to_put_cash_settlement as f64 / 365.0);
    let (
        gross_additional_put_payout_yuan,
        after_tax_additional_put_payout_yuan,
        net_additional_put_arbitrage_spread_yuan,
    ) = funded_put(
        spec.put_par_price_yuan,
        spec.current_year_accrued_coupon_yuan,
        tax,
        spec.pre_announcement_cb_price_yuan,
        funding_cost_yuan,
    );
    let period_return =
        net_additional_put_arbitrage_spread_yuan / spec.pre_announcement_cb_price_yuan;
    let annualized_additional_put_arb_return =
        period_return * (365.0 / spec.days_to_put_cash_settlement as f64);
    let rational_put_execution_probability =
        (1.0 / (1.0 + (-0.8 * net_additional_put_arbitrage_spread_yuan).exp())).clamp(0.0, 1.0);
    let expected_issuer_cash_drain_million_yuan = spec.outstanding_cb_par_million_yuan
        * (gross_additional_put_payout_yuan / 100.0)
        * rational_put_execution_probability;
    let requires_concurrent_downward_reset_to_prevent_put_run =
        net_additional_put_arbitrage_spread_yuan > 0.50;
    let report = CbAdditionalPutFundraisingChangeLegacyReport {
        reallocated_fundraising_fraction,
        gross_additional_put_payout_yuan,
        after_tax_additional_put_payout_yuan,
        net_additional_put_arbitrage_spread_yuan,
        annualized_additional_put_arb_return,
        rational_put_execution_probability,
        expected_issuer_cash_drain_million_yuan,
        requires_concurrent_downward_reset_to_prevent_put_run,
    };
    let numeric_fields = [
        report.reallocated_fundraising_fraction,
        report.gross_additional_put_payout_yuan,
        report.after_tax_additional_put_payout_yuan,
        report.net_additional_put_arbitrage_spread_yuan,
        report.annualized_additional_put_arb_return,
        report.rational_put_execution_probability,
        report.expected_issuer_cash_drain_million_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB additional-put fundraising change result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRefinancingRolloverBridgeSpec {
    pub issuer_net_assets_billion_yuan: f64,
    pub existing_non_cb_bond_balance_billion_yuan: f64,
    pub old_cb_remaining_balance_billion_yuan: f64,
    pub planned_new_cb_issuance_billion_yuan: f64,
    pub regulatory_bond_to_net_asset_cap: f64,
    pub prior_proceeds_utilization_ratio: f64,
    pub old_cb_conversion_premium_rate: f64,
    pub new_cb_expected_listing_premium_rate: f64,
    pub new_cb_pure_bond_floor_yuan: f64,
}

impl CbRefinancingRolloverBridgeSpec {
    /// Seed a refinancing scenario from the live premium and bond floor. The
    /// balance sheet, issuance size, quota and utilization are scenario defaults;
    /// the per-unit core principal is not treated as an issuer-wide balance.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            issuer_net_assets_billion_yuan: 10.0,
            existing_non_cb_bond_balance_billion_yuan: 2.0,
            old_cb_remaining_balance_billion_yuan: 1.0,
            planned_new_cb_issuance_billion_yuan: 1.0,
            regulatory_bond_to_net_asset_cap: 0.50,
            prior_proceeds_utilization_ratio: 0.80,
            old_cb_conversion_premium_rate: bridge.conversion_premium_rate.clamp(-0.10, 1.50),
            new_cb_expected_listing_premium_rate: 0.15,
            new_cb_pure_bond_floor_yuan: bridge.engine_bond_floor_per_100.clamp(70.0, 115.0),
        };
        let _ = evaluate_cb_refinancing_rollover_and_quota_bridge(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRefinancingRolloverBridgeReport {
    pub maximum_regulatory_bond_quota_billion_yuan: f64,
    pub unconverted_post_issuance_bond_ratio: f64,
    pub post_old_cb_conversion_bond_ratio: f64,
    pub minimum_old_cb_conversion_fraction_for_quota: f64,
    pub is_refinancing_eligible_after_old_cb_conversion: bool,
    pub new_cb_expected_listing_price_yuan: f64,
    pub rollover_premium_compression_advantage: f64,
    pub new_cb_downside_floor_cushion_pct: f64,
}

pub fn evaluate_cb_refinancing_rollover_and_quota_bridge(
    spec: &CbRefinancingRolloverBridgeSpec,
) -> Result<CbRefinancingRolloverBridgeReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.issuer_net_assets_billion_yuan,
        spec.existing_non_cb_bond_balance_billion_yuan,
        spec.old_cb_remaining_balance_billion_yuan,
        spec.planned_new_cb_issuance_billion_yuan,
        spec.regulatory_bond_to_net_asset_cap,
        spec.prior_proceeds_utilization_ratio,
        spec.old_cb_conversion_premium_rate,
        spec.new_cb_expected_listing_premium_rate,
        spec.new_cb_pure_bond_floor_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (0.5..=500.0).contains(&spec.issuer_net_assets_billion_yuan)
        && (0.0..=200.0).contains(&spec.existing_non_cb_bond_balance_billion_yuan)
        && (0.0..=50.0).contains(&spec.old_cb_remaining_balance_billion_yuan)
        && (0.1..=50.0).contains(&spec.planned_new_cb_issuance_billion_yuan)
        && (0.30..=0.80).contains(&spec.regulatory_bond_to_net_asset_cap)
        && (0.0..=1.0).contains(&spec.prior_proceeds_utilization_ratio)
        && (-0.10..=1.50).contains(&spec.old_cb_conversion_premium_rate)
        && (0.0..=0.60).contains(&spec.new_cb_expected_listing_premium_rate)
        && (70.0..=115.0).contains(&spec.new_cb_pure_bond_floor_yuan)
        && spec.existing_non_cb_bond_balance_billion_yuan
            + spec.old_cb_remaining_balance_billion_yuan
            <= spec.issuer_net_assets_billion_yuan * 1.20;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB refinancing rollover and quota bridge input is invalid".into(),
        ));
    }

    let maximum_regulatory_bond_quota_billion_yuan = decimal_product(
        spec.issuer_net_assets_billion_yuan,
        spec.regulatory_bond_to_net_asset_cap,
    );
    let unconverted_post_issuance_bond_ratio = (spec.existing_non_cb_bond_balance_billion_yuan
        + spec.old_cb_remaining_balance_billion_yuan
        + spec.planned_new_cb_issuance_billion_yuan)
        / spec.issuer_net_assets_billion_yuan;
    let post_old_cb_conversion_bond_ratio = (spec.existing_non_cb_bond_balance_billion_yuan
        + spec.planned_new_cb_issuance_billion_yuan)
        / (spec.issuer_net_assets_billion_yuan + spec.old_cb_remaining_balance_billion_yuan);
    let minimum_old_cb_conversion_fraction_for_quota =
        if spec.old_cb_remaining_balance_billion_yuan > 0.0 {
            let excess = cash_sum([
                spec.existing_non_cb_bond_balance_billion_yuan,
                spec.old_cb_remaining_balance_billion_yuan,
                spec.planned_new_cb_issuance_billion_yuan,
                -maximum_regulatory_bond_quota_billion_yuan,
            ]);
            (excess
                / spec.old_cb_remaining_balance_billion_yuan
                / (1.0 + spec.regulatory_bond_to_net_asset_cap))
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
    let is_refinancing_eligible_after_old_cb_conversion = spec.prior_proceeds_utilization_ratio
        >= 0.70
        && post_old_cb_conversion_bond_ratio <= spec.regulatory_bond_to_net_asset_cap;
    let new_cb_expected_listing_price_yuan =
        100.0 * (1.0 + spec.new_cb_expected_listing_premium_rate);
    let rollover_premium_compression_advantage =
        spec.old_cb_conversion_premium_rate - spec.new_cb_expected_listing_premium_rate;
    let new_cb_downside_floor_cushion_pct = (new_cb_expected_listing_price_yuan
        - spec.new_cb_pure_bond_floor_yuan)
        / new_cb_expected_listing_price_yuan;
    let report = CbRefinancingRolloverBridgeReport {
        maximum_regulatory_bond_quota_billion_yuan,
        unconverted_post_issuance_bond_ratio,
        post_old_cb_conversion_bond_ratio,
        minimum_old_cb_conversion_fraction_for_quota,
        is_refinancing_eligible_after_old_cb_conversion,
        new_cb_expected_listing_price_yuan,
        rollover_premium_compression_advantage,
        new_cb_downside_floor_cushion_pct,
    };
    let numeric_fields = [
        report.maximum_regulatory_bond_quota_billion_yuan,
        report.unconverted_post_issuance_bond_ratio,
        report.post_old_cb_conversion_bond_ratio,
        report.minimum_old_cb_conversion_fraction_for_quota,
        report.new_cb_expected_listing_price_yuan,
        report.rollover_premium_compression_advantage,
        report.new_cb_downside_floor_cushion_pct,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB refinancing rollover and quota bridge result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for the unconditional additional-put right created by a change in
/// the committed use of convertible-bond proceeds.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAdditionalPutFundraisingChangeSpec {
    pub secondary_market_dirty_price_per_100: f64,
    pub current_year_accrued_interest_per_100: f64,
    pub untouched_fallback_price_if_cancelled_per_100: f64,
    pub interest_withholding_tax_rate: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub estimated_put_election_participation_rate: f64,
    pub issuer_max_acceptable_put_outflow_million_yuan: f64,
    pub holding_period_calendar_days: usize,
}

impl CbAdditionalPutFundraisingChangeSpec {
    /// Build the additional-put inputs from the resolved contract/market
    /// bridge while retaining the bridge's effective dirty price and floor.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        interest_withholding_tax_rate: f64,
        outstanding_cb_par_million_yuan: f64,
        estimated_put_election_participation_rate: f64,
        issuer_max_acceptable_put_outflow_million_yuan: f64,
        holding_period_calendar_days: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            secondary_market_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_year_accrued_interest_per_100: bridge.accrued_interest_per_100.clamp(0.0, 5.0),
            untouched_fallback_price_if_cancelled_per_100: bridge
                .engine_bond_floor_per_100
                .min(bridge.effective_dirty_price_per_100),
            interest_withholding_tax_rate,
            outstanding_cb_par_million_yuan,
            estimated_put_election_participation_rate,
            issuer_max_acceptable_put_outflow_million_yuan,
            holding_period_calendar_days,
        };
        if !cb_additional_put_fundraising_change_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB additional-put fundraising-change input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Payout, issuer-withdrawal, and probability-weighted return outputs for an
/// additional-put fundraising-change arbitrage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAdditionalPutFundraisingChangeReport {
    pub gross_additional_put_price_per_100: f64,
    pub after_tax_additional_put_proceeds_per_100: f64,
    pub unconditional_put_spread_per_100: f64,
    pub projected_total_put_cash_demand_million_yuan: f64,
    pub proposal_completion_probability: f64,
    pub expected_risk_adjusted_pnl_per_100: f64,
    pub annualized_expected_arbitrage_return: f64,
    pub is_additional_put_in_the_money: bool,
}

fn cb_additional_put_fundraising_change_inputs_valid(
    spec: &CbAdditionalPutFundraisingChangeSpec,
) -> bool {
    let finite_fields = [
        spec.secondary_market_dirty_price_per_100,
        spec.current_year_accrued_interest_per_100,
        spec.untouched_fallback_price_if_cancelled_per_100,
        spec.interest_withholding_tax_rate,
        spec.outstanding_cb_par_million_yuan,
        spec.estimated_put_election_participation_rate,
        spec.issuer_max_acceptable_put_outflow_million_yuan,
    ];
    all_finite(&finite_fields)
        && spec.secondary_market_dirty_price_per_100 > 0.0
        && (0.0..=5.0).contains(&spec.current_year_accrued_interest_per_100)
        && spec.untouched_fallback_price_if_cancelled_per_100 > 0.0
        && spec.untouched_fallback_price_if_cancelled_per_100
            <= spec.secondary_market_dirty_price_per_100
        && (0.0..=0.25).contains(&spec.interest_withholding_tax_rate)
        && spec.outstanding_cb_par_million_yuan > 0.0
        && (0.0..=1.0).contains(&spec.estimated_put_election_participation_rate)
        && spec.issuer_max_acceptable_put_outflow_million_yuan > 0.0
        && (1..=90).contains(&spec.holding_period_calendar_days)
}

/// Evaluate the unconditional additional-put payout and issuer withdrawal
/// risk following a fundraising-use change proposal.
pub fn evaluate_cb_additional_put_fundraising_change_arbitrage(
    spec: &CbAdditionalPutFundraisingChangeSpec,
) -> Result<CbAdditionalPutFundraisingChangeReport, crate::errors::CcbError> {
    if !cb_additional_put_fundraising_change_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB additional-put fundraising-change input is invalid".into(),
        ));
    }

    let (
        gross_additional_put_price_per_100,
        after_tax_additional_put_proceeds_per_100,
        unconditional_put_spread_per_100,
    ) = funded_put(
        100.0,
        spec.current_year_accrued_interest_per_100,
        spec.interest_withholding_tax_rate,
        spec.secondary_market_dirty_price_per_100,
        0.0,
    );
    let is_additional_put_in_the_money = unconditional_put_spread_per_100 > 0.0;
    let projected_total_put_cash_demand_million_yuan = if is_additional_put_in_the_money {
        spec.outstanding_cb_par_million_yuan
            * spec.estimated_put_election_participation_rate
            * (gross_additional_put_price_per_100 / 100.0)
    } else {
        0.0
    };
    let proposal_completion_probability = if projected_total_put_cash_demand_million_yuan
        <= spec.issuer_max_acceptable_put_outflow_million_yuan
    {
        1.0
    } else {
        let overrun_ratio = projected_total_put_cash_demand_million_yuan
            / spec.issuer_max_acceptable_put_outflow_million_yuan;
        (-(overrun_ratio - 1.0)).exp().clamp(0.05, 1.0)
    };
    let loss_if_cancelled_per_100 = spec.untouched_fallback_price_if_cancelled_per_100
        - spec.secondary_market_dirty_price_per_100;
    let expected_risk_adjusted_pnl_per_100 = proposal_completion_probability
        * unconditional_put_spread_per_100
        + (1.0 - proposal_completion_probability) * loss_if_cancelled_per_100;
    let annualized_expected_arbitrage_return = (expected_risk_adjusted_pnl_per_100
        / spec.secondary_market_dirty_price_per_100)
        * (365.0 / spec.holding_period_calendar_days as f64);
    let report = CbAdditionalPutFundraisingChangeReport {
        gross_additional_put_price_per_100,
        after_tax_additional_put_proceeds_per_100,
        unconditional_put_spread_per_100,
        projected_total_put_cash_demand_million_yuan,
        proposal_completion_probability,
        expected_risk_adjusted_pnl_per_100,
        annualized_expected_arbitrage_return,
        is_additional_put_in_the_money,
    };
    let outputs = [
        report.gross_additional_put_price_per_100,
        report.after_tax_additional_put_proceeds_per_100,
        report.unconditional_put_spread_per_100,
        report.projected_total_put_cash_demand_million_yuan,
        report.proposal_completion_probability,
        report.expected_risk_adjusted_pnl_per_100,
        report.annualized_expected_arbitrage_return,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB additional-put fundraising-change result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for the supervised raised-fund escrow, temporary working-capital
/// lending, and capex burn-rate solvency monitor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRaisedFundEscrowBurnRateSpec {
    pub net_cb_proceeds_raised_million_yuan: f64,
    pub working_capital_replenishment_share: f64,
    pub cumulative_capex_disbursed_million_yuan: f64,
    pub temporary_working_capital_loan_from_escrow_million_yuan: f64,
    pub structured_deposit_cash_management_million_yuan: f64,
    pub structured_deposit_annual_yield: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub scheduled_project_completion_ratio: f64,
}

impl CbRaisedFundEscrowBurnRateSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        net_cb_proceeds_raised_million_yuan: f64,
        working_capital_replenishment_share: f64,
        cumulative_capex_disbursed_million_yuan: f64,
        temporary_working_capital_loan_from_escrow_million_yuan: f64,
        structured_deposit_cash_management_million_yuan: f64,
        structured_deposit_annual_yield: f64,
        scheduled_project_completion_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let spec = Self {
            net_cb_proceeds_raised_million_yuan,
            working_capital_replenishment_share,
            cumulative_capex_disbursed_million_yuan,
            temporary_working_capital_loan_from_escrow_million_yuan,
            structured_deposit_cash_management_million_yuan,
            structured_deposit_annual_yield,
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 50_000.0),
            scheduled_project_completion_ratio,
        };
        evaluate_cb_raised_fund_escrow_burn_rate_and_solvency(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRaisedFundEscrowBurnRateReport {
    pub dedicated_capex_escrow_budget_million_yuan: f64,
    pub unspent_escrow_total_balance_million_yuan: f64,
    pub immediately_recoverable_escrow_cash_million_yuan: f64,
    pub annual_escrow_cash_management_income_million_yuan: f64,
    pub realized_capex_completion_ratio: f64,
    pub capex_schedule_lag_gap: f64,
    pub liquid_escrow_to_cb_par_coverage_ratio: f64,
    pub working_capital_diversion_intensity_ratio: f64,
    pub triggers_escrow_depletion_or_diversion_warning: bool,
}

pub fn evaluate_cb_raised_fund_escrow_burn_rate_and_solvency(
    spec: &CbRaisedFundEscrowBurnRateSpec,
) -> Result<CbRaisedFundEscrowBurnRateReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.net_cb_proceeds_raised_million_yuan,
        spec.working_capital_replenishment_share,
        spec.cumulative_capex_disbursed_million_yuan,
        spec.temporary_working_capital_loan_from_escrow_million_yuan,
        spec.structured_deposit_cash_management_million_yuan,
        spec.structured_deposit_annual_yield,
        spec.outstanding_cb_par_million_yuan,
        spec.scheduled_project_completion_ratio,
    ];
    let finite_and_bounded = all_finite(&finite_fields)
        && (50.0..=50_000.0).contains(&spec.net_cb_proceeds_raised_million_yuan)
        && (0.0..=0.30).contains(&spec.working_capital_replenishment_share)
        && spec.cumulative_capex_disbursed_million_yuan >= 0.0
        && spec.temporary_working_capital_loan_from_escrow_million_yuan >= 0.0
        && spec.structured_deposit_cash_management_million_yuan >= 0.0
        && (0.0..=0.10).contains(&spec.structured_deposit_annual_yield)
        && (10.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (0.0..=1.0).contains(&spec.scheduled_project_completion_ratio);
    let invalid = || {
        crate::errors::CcbError::InvalidSpec("invalid cb raised fund escrow burn rate spec".into())
    };
    if !finite_and_bounded {
        return Err(invalid());
    }
    let dedicated_capex_escrow_budget_million_yuan = decimal_product(
        spec.net_cb_proceeds_raised_million_yuan,
        price_difference(1.0, spec.working_capital_replenishment_share),
    );
    let unspent_escrow_total_balance_million_yuan = price_difference(
        dedicated_capex_escrow_budget_million_yuan,
        spec.cumulative_capex_disbursed_million_yuan,
    );
    let remaining_cash = |deposit: f64| {
        cash_sum([
            dedicated_capex_escrow_budget_million_yuan,
            -spec.cumulative_capex_disbursed_million_yuan,
            -spec.temporary_working_capital_loan_from_escrow_million_yuan,
            -deposit,
        ])
    };
    // Deposits remain recoverable, but cannot also fund capex or a temporary loan.
    if remaining_cash(spec.structured_deposit_cash_management_million_yuan) < 0.0 {
        return Err(invalid());
    }
    let immediately_recoverable_escrow_cash_million_yuan = remaining_cash(0.0);
    let annual_escrow_cash_management_income_million_yuan =
        spec.structured_deposit_cash_management_million_yuan * spec.structured_deposit_annual_yield;
    let realized_capex_completion_ratio =
        spec.cumulative_capex_disbursed_million_yuan / dedicated_capex_escrow_budget_million_yuan;
    let capex_schedule_lag_gap =
        (spec.scheduled_project_completion_ratio - realized_capex_completion_ratio).max(0.0);
    let liquid_escrow_to_cb_par_coverage_ratio =
        immediately_recoverable_escrow_cash_million_yuan / spec.outstanding_cb_par_million_yuan;
    let working_capital_diversion_intensity_ratio = (spec.net_cb_proceeds_raised_million_yuan
        * spec.working_capital_replenishment_share
        + spec.temporary_working_capital_loan_from_escrow_million_yuan)
        / spec.net_cb_proceeds_raised_million_yuan;
    let report = CbRaisedFundEscrowBurnRateReport {
        dedicated_capex_escrow_budget_million_yuan,
        unspent_escrow_total_balance_million_yuan,
        immediately_recoverable_escrow_cash_million_yuan,
        annual_escrow_cash_management_income_million_yuan,
        realized_capex_completion_ratio,
        capex_schedule_lag_gap,
        liquid_escrow_to_cb_par_coverage_ratio,
        working_capital_diversion_intensity_ratio,
        triggers_escrow_depletion_or_diversion_warning: capex_schedule_lag_gap > 0.35
            || working_capital_diversion_intensity_ratio > 0.50,
    };
    let numeric_fields = [
        report.dedicated_capex_escrow_budget_million_yuan,
        report.unspent_escrow_total_balance_million_yuan,
        report.immediately_recoverable_escrow_cash_million_yuan,
        report.annual_escrow_cash_management_income_million_yuan,
        report.realized_capex_completion_ratio,
        report.capex_schedule_lag_gap,
        report.liquid_escrow_to_cb_par_coverage_ratio,
        report.working_capital_diversion_intensity_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb raised fund escrow burn rate spec".to_string(),
        ));
    }
    Ok(report)
}

/// Financial-statement validity and registration-approval clocks for a
/// pre-placement holding scenario; day counts are explicit model conventions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIssuanceAuditValidityPipelineSpec {
    pub days_elapsed_since_last_financial_statement_cutoff: usize,
    pub has_one_month_regulatory_validity_extension: bool,
    pub days_remaining_on_csrc_registration_approval: usize,
    pub expected_audit_rollover_suspension_days: usize,
    pub current_stock_price_yuan: f64,
    pub latest_audited_bps_yuan: f64,
    pub ambush_holding_funding_cost_annual: f64,
    pub expected_placement_allotment_gain_pct_of_stock: f64,
}

impl CbIssuanceAuditValidityPipelineSpec {
    /// Validate the analytics bridge and source the current underlying spot.
    /// Explicit pipeline parameters retain evaluator-side validation for compatibility.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        days_elapsed_since_last_financial_statement_cutoff: usize,
        has_one_month_regulatory_validity_extension: bool,
        days_remaining_on_csrc_registration_approval: usize,
        expected_audit_rollover_suspension_days: usize,
        latest_audited_bps_yuan: f64,
        ambush_holding_funding_cost_annual: f64,
        expected_placement_allotment_gain_pct_of_stock: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        Ok(Self {
            days_elapsed_since_last_financial_statement_cutoff,
            has_one_month_regulatory_validity_extension,
            days_remaining_on_csrc_registration_approval,
            expected_audit_rollover_suspension_days,
            current_stock_price_yuan: ctx.market.spot,
            latest_audited_bps_yuan,
            ambush_holding_funding_cost_annual,
            expected_placement_allotment_gain_pct_of_stock,
        })
    }
}

/// Issuance gates, scenario launch probability, and funding-adjusted return.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIssuanceAuditValidityPipelineReport {
    pub maximum_financial_statement_validity_days: usize,
    pub remaining_days_before_audit_suspension_cliff: usize,
    pub is_currently_in_audit_validity_suspension: bool,
    pub is_issuance_blocked_by_price_below_bps: bool,
    pub effective_expected_days_to_launch_or_lapse: f64,
    pub thirty_day_imminent_launch_hazard_probability: f64,
    pub expected_ambush_carry_cost_pct_of_stock: f64,
    pub net_ambush_expected_return_pct_of_stock: f64,
    pub is_high_conviction_pre_launch_ambush_window: bool,
}

/// Apply the specified 180/210-day cliff and at-most-365-day approval clock.
/// Launch hazard is a heuristic, not a calibrated probability or a legal
/// eligibility determination; percentage-of-stock returns are decimal fractions.
pub fn evaluate_cb_issuance_audit_validity_cliff_and_pipeline_decay(
    spec: &CbIssuanceAuditValidityPipelineSpec,
) -> Result<CbIssuanceAuditValidityPipelineReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.current_stock_price_yuan,
        spec.latest_audited_bps_yuan,
        spec.ambush_holding_funding_cost_annual,
        spec.expected_placement_allotment_gain_pct_of_stock,
    ];
    let valid = all_finite(&finite_fields)
        && (1..=365).contains(&spec.days_elapsed_since_last_financial_statement_cutoff)
        && (1..=365).contains(&spec.days_remaining_on_csrc_registration_approval)
        && (5..=120).contains(&spec.expected_audit_rollover_suspension_days)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (0.1..=500.0).contains(&spec.latest_audited_bps_yuan)
        && (0.0..=0.25).contains(&spec.ambush_holding_funding_cost_annual)
        && (0.0..=0.25).contains(&spec.expected_placement_allotment_gain_pct_of_stock);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb issuance audit validity pipeline spec".to_string(),
        ));
    }

    let maximum_financial_statement_validity_days: usize =
        if spec.has_one_month_regulatory_validity_extension {
            210
        } else {
            180
        };
    let remaining_days_before_audit_suspension_cliff = maximum_financial_statement_validity_days
        .saturating_sub(spec.days_elapsed_since_last_financial_statement_cutoff);
    let is_currently_in_audit_validity_suspension = spec
        .days_elapsed_since_last_financial_statement_cutoff
        > maximum_financial_statement_validity_days;
    let is_issuance_blocked_by_price_below_bps =
        spec.current_stock_price_yuan < spec.latest_audited_bps_yuan;
    let rollover_delay = if is_currently_in_audit_validity_suspension
        || remaining_days_before_audit_suspension_cliff < 10
    {
        spec.expected_audit_rollover_suspension_days as f64
    } else {
        0.0
    };
    let effective_expected_days_to_launch_or_lapse =
        (spec.days_remaining_on_csrc_registration_approval as f64)
            .min(0.50 * spec.days_remaining_on_csrc_registration_approval as f64 + rollover_delay);
    let thirty_day_imminent_launch_hazard_probability =
        if is_currently_in_audit_validity_suspension || is_issuance_blocked_by_price_below_bps {
            0.0
        } else {
            (30.0 / effective_expected_days_to_launch_or_lapse.max(30.0)).clamp(0.05, 0.98)
        };
    let expected_ambush_carry_cost_pct_of_stock = spec.ambush_holding_funding_cost_annual
        * (effective_expected_days_to_launch_or_lapse / 365.0);
    let net_ambush_expected_return_pct_of_stock = thirty_day_imminent_launch_hazard_probability
        * spec.expected_placement_allotment_gain_pct_of_stock
        - expected_ambush_carry_cost_pct_of_stock;
    let is_high_conviction_pre_launch_ambush_window = thirty_day_imminent_launch_hazard_probability
        >= 0.40
        && net_ambush_expected_return_pct_of_stock > 0.005;
    if [
        effective_expected_days_to_launch_or_lapse,
        thirty_day_imminent_launch_hazard_probability,
        expected_ambush_carry_cost_pct_of_stock,
        net_ambush_expected_return_pct_of_stock,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb issuance audit validity pipeline spec".to_string(),
        ));
    }
    Ok(CbIssuanceAuditValidityPipelineReport {
        maximum_financial_statement_validity_days,
        remaining_days_before_audit_suspension_cliff,
        is_currently_in_audit_validity_suspension,
        is_issuance_blocked_by_price_below_bps,
        effective_expected_days_to_launch_or_lapse,
        thirty_day_imminent_launch_hazard_probability,
        expected_ambush_carry_cost_pct_of_stock,
        net_ambush_expected_return_pct_of_stock,
        is_high_conviction_pre_launch_ambush_window,
    })
}

/// Change-of-use additional put with withdrawal and optional reset-sweetener branches.
/// The supplied event probabilities do not depend on a conditional stock-price put test.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFundChangeOfUseAdditionalPutAndSweetenerArbitrageSpec {
    /// Current dirty market price before the change-of-use resolution; positive.
    pub pre_event_cb_dirty_price_yuan: f64,
    /// Positive fallback dirty price after withdrawal or veto.
    pub proposal_withdrawn_fallback_price_yuan: f64,
    /// Positive base put principal, typically 100 yuan.
    pub additional_put_base_principal_yuan: f64,
    /// Non-negative accrued interest included in the additional put payout.
    pub additional_put_accrued_interest_yuan: f64,
    /// Effective coupon withholding tax rate in [0, 1).
    pub investor_coupon_tax_rate: f64,
    /// Non-negative dirty price under the companion downward-reset scenario.
    pub companion_reset_sweetener_cb_price_yuan: f64,
    /// Probability of proposal withdrawal or shareholder/bondholder veto.
    pub proposal_withdrawal_or_veto_probability: f64,
    /// Conditional reset adoption probability given passage of the resolution.
    pub companion_reset_adoption_probability: f64,
    /// Non-negative annualized funding/opportunity cost through cash receipt.
    pub declaration_to_payout_funding_rate: f64,
    /// Calendar days from entry through put cash arrival, in 1..=365.
    pub total_settlement_cycle_days: usize,
}

impl CbFundChangeOfUseAdditionalPutAndSweetenerArbitrageSpec {
    /// Use the effective dirty quote and non-negative accrued interest per 100.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        proposal_withdrawn_fallback_price_yuan: f64,
        additional_put_base_principal_yuan: f64,
        investor_coupon_tax_rate: f64,
        companion_reset_sweetener_cb_price_yuan: f64,
        proposal_withdrawal_or_veto_probability: f64,
        companion_reset_adoption_probability: f64,
        declaration_to_payout_funding_rate: f64,
        total_settlement_cycle_days: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            pre_event_cb_dirty_price_yuan: bridge.effective_dirty_price_per_100,
            proposal_withdrawn_fallback_price_yuan,
            additional_put_base_principal_yuan,
            additional_put_accrued_interest_yuan: bridge.accrued_interest_per_100.max(0.0),
            investor_coupon_tax_rate,
            companion_reset_sweetener_cb_price_yuan,
            proposal_withdrawal_or_veto_probability,
            companion_reset_adoption_probability,
            declaration_to_payout_funding_rate,
            total_settlement_cycle_days,
        };
        evaluate_cb_fund_change_of_use_additional_put_and_sweetener_arbitrage(&spec)?;
        Ok(spec)
    }
}

/// After-tax, funding-adjusted branch P&Ls and the minimum passage probability.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFundChangeOfUseAdditionalPutAndSweetenerArbitrageReport {
    pub gross_additional_put_payout_yuan: f64,
    pub net_after_tax_put_payout_yuan: f64,
    pub settlement_funding_drag_yuan: f64,
    pub direct_put_execution_net_profit_yuan: f64,
    pub companion_reset_sweetener_net_profit_yuan: f64,
    pub proposal_withdrawn_net_pnl_yuan: f64,
    pub expected_risk_arbitrage_pnl_yuan: f64,
    pub expected_annualized_arbitrage_return: f64,
    pub minimum_break_even_pass_probability: f64,
    pub profitable_risk_arbitrage_entry: bool,
}

/// Evaluate the three-outcome additional-put scenario, retaining the cash-put
/// alternative when the reset sweetener is inferior. Timely declaration and
/// receipt of the modeled payout are assumed; waived rights are not restored.
pub fn evaluate_cb_fund_change_of_use_additional_put_and_sweetener_arbitrage(
    spec: &CbFundChangeOfUseAdditionalPutAndSweetenerArbitrageSpec,
) -> Result<CbFundChangeOfUseAdditionalPutAndSweetenerArbitrageReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb fund change of use additional put and sweetener arbitrage spec".to_string(),
        )
    };
    if [
        spec.pre_event_cb_dirty_price_yuan,
        spec.proposal_withdrawn_fallback_price_yuan,
        spec.additional_put_base_principal_yuan,
        spec.additional_put_accrued_interest_yuan,
        spec.investor_coupon_tax_rate,
        spec.companion_reset_sweetener_cb_price_yuan,
        spec.proposal_withdrawal_or_veto_probability,
        spec.companion_reset_adoption_probability,
        spec.declaration_to_payout_funding_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.pre_event_cb_dirty_price_yuan <= 0.0
        || spec.proposal_withdrawn_fallback_price_yuan <= 0.0
        || spec.additional_put_base_principal_yuan <= 0.0
        || spec.additional_put_accrued_interest_yuan < 0.0
        || !(0.0..1.0).contains(&spec.investor_coupon_tax_rate)
        || spec.companion_reset_sweetener_cb_price_yuan < 0.0
        || !(0.0..=1.0).contains(&spec.proposal_withdrawal_or_veto_probability)
        || !(0.0..=1.0).contains(&spec.companion_reset_adoption_probability)
        || spec.declaration_to_payout_funding_rate < 0.0
        || spec.total_settlement_cycle_days == 0
        || spec.total_settlement_cycle_days > 365
    {
        return Err(invalid());
    }
    let settlement_funding_drag_yuan =
        (ScaledJetCoeff::from_f64(spec.pre_event_cb_dirty_price_yuan)
            * spec.declaration_to_payout_funding_rate
            * spec.total_settlement_cycle_days as f64
            / 365.0)
            .to_f64();
    let (
        gross_additional_put_payout_yuan,
        net_after_tax_put_payout_yuan,
        direct_put_execution_net_profit_yuan,
    ) = funded_put(
        spec.additional_put_base_principal_yuan,
        spec.additional_put_accrued_interest_yuan,
        spec.investor_coupon_tax_rate,
        spec.pre_event_cb_dirty_price_yuan,
        settlement_funding_drag_yuan,
    );
    let profit = |proceeds| {
        cash_sum([
            proceeds,
            -spec.pre_event_cb_dirty_price_yuan,
            -settlement_funding_drag_yuan,
        ])
    };
    let companion_reset_sweetener_net_profit_yuan =
        profit(spec.companion_reset_sweetener_cb_price_yuan)
            .max(direct_put_execution_net_profit_yuan);
    let proposal_withdrawn_net_pnl_yuan = profit(spec.proposal_withdrawn_fallback_price_yuan);
    let pass_probability = 1.0 - spec.proposal_withdrawal_or_veto_probability;
    let conditional_pass_pnl = (1.0 - spec.companion_reset_adoption_probability)
        * direct_put_execution_net_profit_yuan
        + spec.companion_reset_adoption_probability * companion_reset_sweetener_net_profit_yuan;
    let expected_risk_arbitrage_pnl_yuan = pass_probability * conditional_pass_pnl
        + spec.proposal_withdrawal_or_veto_probability * proposal_withdrawn_net_pnl_yuan;
    let expected_annualized_arbitrage_return = expected_risk_arbitrage_pnl_yuan
        / spec.pre_event_cb_dirty_price_yuan
        * (365.0 / spec.total_settlement_cycle_days as f64);
    let pass_vs_withdraw = conditional_pass_pnl - proposal_withdrawn_net_pnl_yuan;
    let minimum_break_even_pass_probability = if proposal_withdrawn_net_pnl_yuan >= 0.0 {
        0.0
    } else if conditional_pass_pnl <= 0.0 || pass_vs_withdraw <= 0.0 {
        1.0
    } else {
        (-proposal_withdrawn_net_pnl_yuan / pass_vs_withdraw).clamp(0.0, 1.0)
    };
    let profitable_risk_arbitrage_entry =
        expected_risk_arbitrage_pnl_yuan > 0.0 && direct_put_execution_net_profit_yuan > 0.0;
    let report = CbFundChangeOfUseAdditionalPutAndSweetenerArbitrageReport {
        gross_additional_put_payout_yuan,
        net_after_tax_put_payout_yuan,
        settlement_funding_drag_yuan,
        direct_put_execution_net_profit_yuan,
        companion_reset_sweetener_net_profit_yuan,
        proposal_withdrawn_net_pnl_yuan,
        expected_risk_arbitrage_pnl_yuan,
        expected_annualized_arbitrage_return,
        minimum_break_even_pass_probability,
        profitable_risk_arbitrage_entry,
    };
    if [
        report.gross_additional_put_payout_yuan,
        report.net_after_tax_put_payout_yuan,
        report.settlement_funding_drag_yuan,
        report.direct_put_execution_net_profit_yuan,
        report.companion_reset_sweetener_net_profit_yuan,
        report.proposal_withdrawn_net_pnl_yuan,
        report.expected_risk_arbitrage_pnl_yuan,
        report.expected_annualized_arbitrage_return,
        report.minimum_break_even_pass_probability,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Fixed refinancing-gate and sector-scarcity scenario, not a legal approval
/// determination or a calibrated forecast of secondary-market premiums.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRegistrationRegimeSectorNegativeListAndIssuanceCapSpec {
    pub latest_audited_net_assets_cny: f64,
    pub existing_bond_and_cb_balance_cny: f64,
    pub proposed_cb_issuance_size_cny: f64,
    pub quasi_financial_investment_cny: f64,
    pub months_since_last_equity_fundraising: f64,
    pub prior_fundraising_utilization_ratio: f64,
    pub in_overcapacity_or_restricted_sector: bool,
    pub sector_annual_maturing_cb_stock_cny: f64,
    pub sector_outstanding_cb_float_cny: f64,
    pub scarcity_elasticity_bps_per_pct_shrinkage: f64,
}

impl CbRegistrationRegimeSectorNegativeListAndIssuanceCapSpec {
    /// Use the bounded outstanding principal as the proposed issuance scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        latest_audited_net_assets_cny: f64,
        existing_bond_and_cb_balance_cny: f64,
        quasi_financial_investment_cny: f64,
        months_since_last_equity_fundraising: f64,
        prior_fundraising_utilization_ratio: f64,
        in_overcapacity_or_restricted_sector: bool,
        sector_annual_maturing_cb_stock_cny: f64,
        sector_outstanding_cb_float_cny: f64,
        scarcity_elasticity_bps_per_pct_shrinkage: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let candidate = Self {
            latest_audited_net_assets_cny,
            existing_bond_and_cb_balance_cny,
            proposed_cb_issuance_size_cny: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(50.0, 50_000.0),
            quasi_financial_investment_cny,
            months_since_last_equity_fundraising,
            prior_fundraising_utilization_ratio,
            in_overcapacity_or_restricted_sector,
            sector_annual_maturing_cb_stock_cny,
            sector_outstanding_cb_float_cny,
            scarcity_elasticity_bps_per_pct_shrinkage,
        };
        let _ = evaluate_cb_registration_regime_sector_negative_list_and_issuance_cap(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRegistrationRegimeSectorNegativeListAndIssuanceCapReport {
    pub max_statutory_bond_balance_50pct_cny: f64,
    pub remaining_statutory_issuance_headroom_cny: f64,
    pub effective_permissible_cb_issuance_cny: f64,
    pub quasi_financial_to_net_assets_ratio: f64,
    pub passes_50pct_cumulative_bond_cap: bool,
    pub passes_quasi_financial_negative_list: bool,
    pub passes_prior_fundraising_interval_and_use: bool,
    pub primary_issuance_regulatory_approved: bool,
    pub net_sector_cb_supply_shrinkage_pct: f64,
    pub secondary_scarcity_valuation_uplift_bps: f64,
}

pub fn evaluate_cb_registration_regime_sector_negative_list_and_issuance_cap(
    spec: &CbRegistrationRegimeSectorNegativeListAndIssuanceCapSpec,
) -> Result<CbRegistrationRegimeSectorNegativeListAndIssuanceCapReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB registration regime sector negative list and issuance cap input is invalid".into(),
        )
    };
    let valid = [
        spec.latest_audited_net_assets_cny,
        spec.existing_bond_and_cb_balance_cny,
        spec.proposed_cb_issuance_size_cny,
        spec.quasi_financial_investment_cny,
        spec.months_since_last_equity_fundraising,
        spec.prior_fundraising_utilization_ratio,
        spec.sector_annual_maturing_cb_stock_cny,
        spec.sector_outstanding_cb_float_cny,
        spec.scarcity_elasticity_bps_per_pct_shrinkage,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.latest_audited_net_assets_cny > 0.0
        && spec.existing_bond_and_cb_balance_cny >= 0.0
        && spec.proposed_cb_issuance_size_cny > 0.0
        && spec.quasi_financial_investment_cny >= 0.0
        && spec.months_since_last_equity_fundraising >= 0.0
        && spec.months_since_last_equity_fundraising <= 240.0
        && (0.0..=1.0).contains(&spec.prior_fundraising_utilization_ratio)
        && spec.sector_annual_maturing_cb_stock_cny >= 0.0
        && spec.sector_outstanding_cb_float_cny > 0.0
        && (0.0..=200.0).contains(&spec.scarcity_elasticity_bps_per_pct_shrinkage);
    if !valid {
        return Err(invalid());
    }
    let max_statutory_bond_balance_50pct_cny = 0.50 * spec.latest_audited_net_assets_cny;
    let remaining_statutory_issuance_headroom_cny = issuance_headroom(
        spec.latest_audited_net_assets_cny,
        0.5,
        spec.existing_bond_and_cb_balance_cny,
    );
    let passes_50pct_cumulative_bond_cap =
        spec.proposed_cb_issuance_size_cny <= remaining_statutory_issuance_headroom_cny;
    let quasi_financial_to_net_assets_ratio =
        spec.quasi_financial_investment_cny / spec.latest_audited_net_assets_cny;
    let passes_quasi_financial_negative_list =
        quasi_financial_to_net_assets_ratio <= 0.30 && !spec.in_overcapacity_or_restricted_sector;
    let passes_prior_fundraising_interval_and_use = spec.months_since_last_equity_fundraising
        >= 18.0
        && spec.prior_fundraising_utilization_ratio >= 0.70;
    let primary_issuance_regulatory_approved = passes_50pct_cumulative_bond_cap
        && passes_quasi_financial_negative_list
        && passes_prior_fundraising_interval_and_use;
    let effective_permissible_cb_issuance_cny =
        if passes_quasi_financial_negative_list && passes_prior_fundraising_interval_and_use {
            spec.proposed_cb_issuance_size_cny
                .min(remaining_statutory_issuance_headroom_cny)
        } else {
            0.0
        };
    let net_supply_change_cny =
        effective_permissible_cb_issuance_cny - spec.sector_annual_maturing_cb_stock_cny;
    let net_sector_cb_supply_shrinkage_pct =
        ((-net_supply_change_cny).max(0.0) / spec.sector_outstanding_cb_float_cny).min(1.0);
    let secondary_scarcity_valuation_uplift_bps = (net_sector_cb_supply_shrinkage_pct * 100.0)
        * spec.scarcity_elasticity_bps_per_pct_shrinkage;
    let report = CbRegistrationRegimeSectorNegativeListAndIssuanceCapReport {
        max_statutory_bond_balance_50pct_cny,
        remaining_statutory_issuance_headroom_cny,
        effective_permissible_cb_issuance_cny,
        quasi_financial_to_net_assets_ratio,
        passes_50pct_cumulative_bond_cap,
        passes_quasi_financial_negative_list,
        passes_prior_fundraising_interval_and_use,
        primary_issuance_regulatory_approved,
        net_sector_cb_supply_shrinkage_pct,
        secondary_scarcity_valuation_uplift_bps,
    };
    if ![
        report.max_statutory_bond_balance_50pct_cny,
        report.remaining_statutory_issuance_headroom_cny,
        report.effective_permissible_cb_issuance_cny,
        report.quasi_financial_to_net_assets_ratio,
        report.net_sector_cb_supply_shrinkage_pct,
        report.secondary_scarcity_valuation_uplift_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Registration-based issuance screening assumptions, not a legal eligibility opinion.
/// Ratios and category flags implement the supplied financial-redline scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleIssuanceFinancialRedlineAndCategoryEligibilitySpec {
    pub latest_net_assets_million_yuan: f64,
    pub existing_cumulative_bond_balance_million_yuan: f64,
    pub proposed_cb_issue_par_million_yuan: f64,
    pub year1_weighted_roe_min_deducted: f64,
    pub year2_weighted_roe_min_deducted: f64,
    pub year3_weighted_roe_min_deducted: f64,
    pub latest_year_deducted_net_profit_million_yuan: f64,
    pub three_year_avg_distributable_profit_million_yuan: f64,
    pub three_year_cumulative_cash_dividends_million_yuan: f64,
    pub current_financial_type_investments_million_yuan: f64,
    pub recent_6m_new_or_committed_financial_investments_million_yuan: f64,
    pub statutory_bond_to_net_asset_cap_ratio: f64,
    pub statutory_min_three_year_avg_roe: f64,
    pub statutory_min_three_year_dividend_payout_ratio: f64,
    pub statutory_max_financial_investment_to_net_asset_ratio: f64,
}

impl CbConvertibleIssuanceFinancialRedlineAndCategoryEligibilitySpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        latest_net_assets_million_yuan: f64,
        existing_cumulative_bond_balance_million_yuan: f64,
        year1_weighted_roe_min_deducted: f64,
        year2_weighted_roe_min_deducted: f64,
        year3_weighted_roe_min_deducted: f64,
        latest_year_deducted_net_profit_million_yuan: f64,
        three_year_avg_distributable_profit_million_yuan: f64,
        three_year_cumulative_cash_dividends_million_yuan: f64,
        current_financial_type_investments_million_yuan: f64,
        recent_6m_new_or_committed_financial_investments_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let proposed_cb_issue_par_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(10.0, 50_000.0);
        Ok(Self {
            latest_net_assets_million_yuan,
            existing_cumulative_bond_balance_million_yuan,
            proposed_cb_issue_par_million_yuan,
            year1_weighted_roe_min_deducted,
            year2_weighted_roe_min_deducted,
            year3_weighted_roe_min_deducted,
            latest_year_deducted_net_profit_million_yuan,
            three_year_avg_distributable_profit_million_yuan,
            three_year_cumulative_cash_dividends_million_yuan,
            current_financial_type_investments_million_yuan,
            recent_6m_new_or_committed_financial_investments_million_yuan,
            statutory_bond_to_net_asset_cap_ratio: 0.50,
            statutory_min_three_year_avg_roe: 0.06,
            statutory_min_three_year_dividend_payout_ratio: 0.30,
            statutory_max_financial_investment_to_net_asset_ratio: 0.30,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleIssuanceFinancialRedlineAndCategoryEligibilityReport {
    pub three_year_average_weighted_roe: f64,
    pub post_issue_cumulative_bond_balance_million_yuan: f64,
    pub post_issue_bond_to_net_asset_ratio: f64,
    pub max_bond_cap_headroom_million_yuan: f64,
    pub financial_investment_to_net_asset_ratio: f64,
    pub three_year_cumulative_dividend_payout_ratio: f64,
    pub mandatory_6m_financial_investment_deduction_million_yuan: f64,
    pub net_permissible_cb_issue_scale_million_yuan: f64,
    pub proposed_scale_cutback_million_yuan: f64,
    pub passes_roe_and_profitability_redline: bool,
    pub passes_50pct_cumulative_bond_balance_redline: bool,
    pub passes_30pct_financial_investment_redline: bool,
    pub passes_30pct_cash_dividend_redline: bool,
    pub qualifies_for_public_cb_issuance: bool,
    pub qualifies_for_targeted_private_cb_only: bool,
}

/// Apply supplied ROE, cumulative debt, financial-investment and cash-dividend
/// thresholds, with the six-month investment deduction applied before the debt cap.
/// The debt, investment and payout ratio screens each allow 1e-12 tolerance.
pub fn evaluate_cb_convertible_issuance_financial_redline_and_category_eligibility(
    spec: &CbConvertibleIssuanceFinancialRedlineAndCategoryEligibilitySpec,
) -> Result<
    CbConvertibleIssuanceFinancialRedlineAndCategoryEligibilityReport,
    crate::errors::CcbError,
> {
    let valid = [
        (spec.latest_net_assets_million_yuan, 50.0, 1_000_000.0),
        (
            spec.existing_cumulative_bond_balance_million_yuan,
            0.0,
            500_000.0,
        ),
        (spec.proposed_cb_issue_par_million_yuan, 10.0, 100_000.0),
        (spec.year1_weighted_roe_min_deducted, -0.50, 1.00),
        (spec.year2_weighted_roe_min_deducted, -0.50, 1.00),
        (spec.year3_weighted_roe_min_deducted, -0.50, 1.00),
        (
            spec.latest_year_deducted_net_profit_million_yuan,
            -50_000.0,
            200_000.0,
        ),
        (
            spec.three_year_avg_distributable_profit_million_yuan,
            1.0,
            200_000.0,
        ),
        (
            spec.three_year_cumulative_cash_dividends_million_yuan,
            0.0,
            300_000.0,
        ),
        (
            spec.current_financial_type_investments_million_yuan,
            0.0,
            300_000.0,
        ),
        (
            spec.recent_6m_new_or_committed_financial_investments_million_yuan,
            0.0,
            50_000.0,
        ),
        (spec.statutory_bond_to_net_asset_cap_ratio, 0.30, 0.80),
        (spec.statutory_min_three_year_avg_roe, 0.0, 0.20),
        (
            spec.statutory_min_three_year_dividend_payout_ratio,
            0.0,
            1.0,
        ),
        (
            spec.statutory_max_financial_investment_to_net_asset_ratio,
            0.05,
            0.50,
        ),
    ]
    .iter()
    .all(|(value, lo, hi)| value.is_finite() && (lo..=hi).contains(&value));
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb convertible issuance financial redline and category eligibility inputs"
                .into(),
        ));
    }
    let three_year_average_weighted_roe = (spec.year1_weighted_roe_min_deducted
        + spec.year2_weighted_roe_min_deducted
        + spec.year3_weighted_roe_min_deducted)
        / 3.0;
    let post_issue_cumulative_bond_balance_million_yuan = spec
        .existing_cumulative_bond_balance_million_yuan
        + spec.proposed_cb_issue_par_million_yuan;
    let post_issue_bond_to_net_asset_ratio =
        post_issue_cumulative_bond_balance_million_yuan / spec.latest_net_assets_million_yuan;
    let max_bond_cap_headroom_million_yuan = issuance_headroom(
        spec.latest_net_assets_million_yuan,
        spec.statutory_bond_to_net_asset_cap_ratio,
        spec.existing_cumulative_bond_balance_million_yuan,
    );
    let financial_investment_to_net_asset_ratio =
        spec.current_financial_type_investments_million_yuan / spec.latest_net_assets_million_yuan;
    let three_year_cumulative_dividend_payout_ratio = spec
        .three_year_cumulative_cash_dividends_million_yuan
        / spec.three_year_avg_distributable_profit_million_yuan;
    let mandatory_6m_financial_investment_deduction_million_yuan =
        spec.recent_6m_new_or_committed_financial_investments_million_yuan;
    let net_permissible_cb_issue_scale_million_yuan = (spec.proposed_cb_issue_par_million_yuan
        - mandatory_6m_financial_investment_deduction_million_yuan)
        .max(0.0)
        .min(max_bond_cap_headroom_million_yuan);
    let proposed_scale_cutback_million_yuan = (spec.proposed_cb_issue_par_million_yuan
        - net_permissible_cb_issue_scale_million_yuan)
        .max(0.0);
    let passes_roe_and_profitability_redline = three_year_average_weighted_roe
        >= spec.statutory_min_three_year_avg_roe
        && spec.latest_year_deducted_net_profit_million_yuan > 0.0
        && spec.year1_weighted_roe_min_deducted > 0.0
        && spec.year2_weighted_roe_min_deducted > 0.0
        && spec.year3_weighted_roe_min_deducted > 0.0;
    let passes_50pct_cumulative_bond_balance_redline =
        post_issue_bond_to_net_asset_ratio <= spec.statutory_bond_to_net_asset_cap_ratio + 1e-12;
    let passes_30pct_financial_investment_redline = financial_investment_to_net_asset_ratio
        <= spec.statutory_max_financial_investment_to_net_asset_ratio + 1e-12;
    let passes_30pct_cash_dividend_redline = three_year_cumulative_dividend_payout_ratio
        >= spec.statutory_min_three_year_dividend_payout_ratio - 1e-12;
    let qualifies_for_public_cb_issuance = passes_roe_and_profitability_redline
        && passes_50pct_cumulative_bond_balance_redline
        && passes_30pct_financial_investment_redline
        && passes_30pct_cash_dividend_redline
        && net_permissible_cb_issue_scale_million_yuan > 0.0;
    let qualifies_for_targeted_private_cb_only = !qualifies_for_public_cb_issuance
        && passes_30pct_financial_investment_redline
        && max_bond_cap_headroom_million_yuan > 0.0;
    let report = CbConvertibleIssuanceFinancialRedlineAndCategoryEligibilityReport {
        three_year_average_weighted_roe,
        post_issue_cumulative_bond_balance_million_yuan,
        post_issue_bond_to_net_asset_ratio,
        max_bond_cap_headroom_million_yuan,
        financial_investment_to_net_asset_ratio,
        three_year_cumulative_dividend_payout_ratio,
        mandatory_6m_financial_investment_deduction_million_yuan,
        net_permissible_cb_issue_scale_million_yuan,
        proposed_scale_cutback_million_yuan,
        passes_roe_and_profitability_redline,
        passes_50pct_cumulative_bond_balance_redline,
        passes_30pct_financial_investment_redline,
        passes_30pct_cash_dividend_redline,
        qualifies_for_public_cb_issuance,
        qualifies_for_targeted_private_cb_only,
    };
    if [
        report.three_year_average_weighted_roe,
        report.post_issue_cumulative_bond_balance_million_yuan,
        report.post_issue_bond_to_net_asset_ratio,
        report.max_bond_cap_headroom_million_yuan,
        report.financial_investment_to_net_asset_ratio,
        report.three_year_cumulative_dividend_payout_ratio,
        report.mandatory_6m_financial_investment_deduction_million_yuan,
        report.net_permissible_cb_issue_scale_million_yuan,
        report.proposed_scale_cutback_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb convertible issuance financial redline and category eligibility report"
                .into(),
        ));
    }
    Ok(report)
}

/// Supplied raised-proceeds allocations, capex progress and idle-account carry scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleIssuanceEscrowAccountSupervisionAndWorkingCapitalCapSpec {
    pub gross_cb_issuance_proceeds_million_yuan: f64,
    pub underwriting_and_issuance_fees_million_yuan: f64,
    pub proposed_direct_working_capital_and_debt_repay_million_yuan: f64,
    pub proposed_capex_project_non_capitalized_spend_million_yuan: f64,
    pub cumulative_disbursed_capex_million_yuan: f64,
    pub scheduled_cumulative_capex_target_million_yuan: f64,
    pub temporary_working_capital_loan_from_idle_escrow_million_yuan: f64,
    pub structured_deposit_annual_yield_rate: f64,
    pub replaced_short_term_bank_loan_annual_rate: f64,
    pub cb_effective_annual_interest_cost_rate: f64,
}

impl CbConvertibleIssuanceEscrowAccountSupervisionAndWorkingCapitalCapSpec {
    /// Use the supplied outstanding-principal proxy for issuance proceeds.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        underwriting_and_issuance_fees_million_yuan: f64,
        proposed_direct_working_capital_and_debt_repay_million_yuan: f64,
        proposed_capex_project_non_capitalized_spend_million_yuan: f64,
        cumulative_disbursed_capex_million_yuan: f64,
        scheduled_cumulative_capex_target_million_yuan: f64,
        temporary_working_capital_loan_from_idle_escrow_million_yuan: f64,
        structured_deposit_annual_yield_rate: f64,
        replaced_short_term_bank_loan_annual_rate: f64,
        cb_effective_annual_interest_cost_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let gross_cb_issuance_proceeds_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(50.0, 50_000.0);
        Ok(Self {
            gross_cb_issuance_proceeds_million_yuan,
            underwriting_and_issuance_fees_million_yuan,
            proposed_direct_working_capital_and_debt_repay_million_yuan,
            proposed_capex_project_non_capitalized_spend_million_yuan,
            cumulative_disbursed_capex_million_yuan,
            scheduled_cumulative_capex_target_million_yuan,
            temporary_working_capital_loan_from_idle_escrow_million_yuan,
            structured_deposit_annual_yield_rate,
            replaced_short_term_bank_loan_annual_rate,
            cb_effective_annual_interest_cost_rate,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleIssuanceEscrowAccountSupervisionAndWorkingCapitalCapReport {
    pub net_escrow_proceeds_million_yuan: f64,
    pub total_non_capital_expenditure_allocation_million_yuan: f64,
    pub non_capital_expenditure_ratio_of_gross_proceeds: f64,
    pub disallowed_working_capital_excess_million_yuan: f64,
    pub remaining_undisbursed_escrow_balance_million_yuan: f64,
    pub idle_escrow_in_structured_deposits_million_yuan: f64,
    pub capex_schedule_execution_completion_ratio: f64,
    pub annual_escrow_cash_management_and_loan_savings_million_yuan: f64,
    pub net_annual_cb_carrying_cost_after_escrow_yield_million_yuan: f64,
    pub complies_with_csrc_thirty_percent_working_capital_cap: bool,
    pub triggers_capex_delay_or_purpose_change_put_risk: bool,
}

/// Evaluate the specified 30% allocation cap and clipped escrow carry model.
/// The allocation flag allows 1e-12 in the ratio. Excess is reported in full.
/// Capex completion below 50% is a proxy for put risk. Loan tenor, project
/// IRR and bondholder approvals are outside this scenario.
pub fn evaluate_cb_convertible_issuance_escrow_account_supervision_and_working_capital_cap(
    spec: &CbConvertibleIssuanceEscrowAccountSupervisionAndWorkingCapitalCapSpec,
) -> Result<
    CbConvertibleIssuanceEscrowAccountSupervisionAndWorkingCapitalCapReport,
    crate::errors::CcbError,
> {
    let gross = spec.gross_cb_issuance_proceeds_million_yuan;
    let domains = [
        (gross, 50.0, 50_000.0),
        (
            spec.underwriting_and_issuance_fees_million_yuan,
            0.5,
            0.08 * gross,
        ),
        (
            spec.proposed_direct_working_capital_and_debt_repay_million_yuan,
            0.0,
            gross,
        ),
        (
            spec.proposed_capex_project_non_capitalized_spend_million_yuan,
            0.0,
            gross,
        ),
        (spec.cumulative_disbursed_capex_million_yuan, 0.0, gross),
        (
            spec.scheduled_cumulative_capex_target_million_yuan,
            1.0,
            gross,
        ),
        (
            spec.temporary_working_capital_loan_from_idle_escrow_million_yuan,
            0.0,
            gross,
        ),
        (spec.structured_deposit_annual_yield_rate, 0.005, 0.06),
        (spec.replaced_short_term_bank_loan_annual_rate, 0.015, 0.12),
        (spec.cb_effective_annual_interest_cost_rate, 0.005, 0.10),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB escrow supervision and working-capital cap specification".into(),
        ));
    }
    let net_escrow_proceeds_million_yuan = spec.gross_cb_issuance_proceeds_million_yuan
        - spec.underwriting_and_issuance_fees_million_yuan;
    let total_non_capital_expenditure_allocation_million_yuan = spec
        .proposed_direct_working_capital_and_debt_repay_million_yuan
        + spec.proposed_capex_project_non_capitalized_spend_million_yuan;
    let non_capital_expenditure_ratio_of_gross_proceeds =
        total_non_capital_expenditure_allocation_million_yuan
            / spec.gross_cb_issuance_proceeds_million_yuan;
    let max_allowed_non_capex_million = 0.30 * spec.gross_cb_issuance_proceeds_million_yuan;
    let disallowed_working_capital_excess_million_yuan =
        (total_non_capital_expenditure_allocation_million_yuan - max_allowed_non_capex_million)
            .max(0.0);
    let effective_permitted_direct_wc = spec
        .proposed_direct_working_capital_and_debt_repay_million_yuan
        .min(max_allowed_non_capex_million);
    let remaining_undisbursed_escrow_balance_million_yuan = (net_escrow_proceeds_million_yuan
        - effective_permitted_direct_wc
        - spec.cumulative_disbursed_capex_million_yuan)
        .max(0.0);
    let effective_temp_wc_loan = spec
        .temporary_working_capital_loan_from_idle_escrow_million_yuan
        .min(remaining_undisbursed_escrow_balance_million_yuan);
    let idle_escrow_in_structured_deposits_million_yuan =
        (remaining_undisbursed_escrow_balance_million_yuan - effective_temp_wc_loan).max(0.0);
    let capex_schedule_execution_completion_ratio = spec.cumulative_disbursed_capex_million_yuan
        / spec.scheduled_cumulative_capex_target_million_yuan;
    let annual_escrow_cash_management_and_loan_savings_million_yuan =
        idle_escrow_in_structured_deposits_million_yuan * spec.structured_deposit_annual_yield_rate
            + effective_temp_wc_loan * spec.replaced_short_term_bank_loan_annual_rate;
    let gross_annual_cb_interest_cost =
        spec.gross_cb_issuance_proceeds_million_yuan * spec.cb_effective_annual_interest_cost_rate;
    let net_annual_cb_carrying_cost_after_escrow_yield_million_yuan =
        gross_annual_cb_interest_cost - annual_escrow_cash_management_and_loan_savings_million_yuan;
    let complies_with_csrc_thirty_percent_working_capital_cap =
        non_capital_expenditure_ratio_of_gross_proceeds <= 0.30 + 1e-12;
    let triggers_capex_delay_or_purpose_change_put_risk =
        capex_schedule_execution_completion_ratio < 0.50;
    let report = CbConvertibleIssuanceEscrowAccountSupervisionAndWorkingCapitalCapReport {
        net_escrow_proceeds_million_yuan,
        total_non_capital_expenditure_allocation_million_yuan,
        non_capital_expenditure_ratio_of_gross_proceeds,
        disallowed_working_capital_excess_million_yuan,
        remaining_undisbursed_escrow_balance_million_yuan,
        idle_escrow_in_structured_deposits_million_yuan,
        capex_schedule_execution_completion_ratio,
        annual_escrow_cash_management_and_loan_savings_million_yuan,
        net_annual_cb_carrying_cost_after_escrow_yield_million_yuan,
        complies_with_csrc_thirty_percent_working_capital_cap,
        triggers_capex_delay_or_purpose_change_put_risk,
    };
    if [
        report.net_escrow_proceeds_million_yuan,
        report.total_non_capital_expenditure_allocation_million_yuan,
        report.non_capital_expenditure_ratio_of_gross_proceeds,
        report.disallowed_working_capital_excess_million_yuan,
        report.remaining_undisbursed_escrow_balance_million_yuan,
        report.idle_escrow_in_structured_deposits_million_yuan,
        report.capex_schedule_execution_completion_ratio,
        report.annual_escrow_cash_management_and_loan_savings_million_yuan,
        report.net_annual_cb_carrying_cost_after_escrow_yield_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB escrow supervision and working-capital cap result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Configurable issuance-cap scenario; counted balances and limits are caller inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleIssuanceNetAssetCapAndCumulativeCorporateBondCeilingSpec {
    pub latest_audited_net_assets_million_yuan: f64,
    pub statutory_cumulative_bond_to_net_asset_cap_ratio: f64,
    pub existing_counted_corporate_bond_balance_million_yuan: f64,
    pub three_year_average_distributable_profit_million_yuan: f64,
    pub expected_weighted_average_annual_cb_coupon_rate: f64,
    pub planned_cb_issuance_size_million_yuan: f64,
    pub working_capital_and_debt_repayment_tranche_ratio: f64,
    pub regulatory_working_capital_tranche_cap_ratio: f64,
}

impl CbConvertibleIssuanceNetAssetCapAndCumulativeCorporateBondCeilingSpec {
    /// Source the annual rate from the market's one-year discount-curve zero rate.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let risk_free_rate = ctx
            .market
            .discount_view(crate::market::CurveExtrapolation::FlatForward)
            .zero_rate(1.0)?;
        let planned_cb_issuance_size_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(50.0, 20_000.0);
        let latest_audited_net_assets_million_yuan =
            (planned_cb_issuance_size_million_yuan * 3.2).clamp(200.0, 200_000.0);
        let spec = Self {
            planned_cb_issuance_size_million_yuan,
            latest_audited_net_assets_million_yuan,
            existing_counted_corporate_bond_balance_million_yuan:
                (latest_audited_net_assets_million_yuan * 0.12).clamp(0.0, 80_000.0),
            three_year_average_distributable_profit_million_yuan:
                (planned_cb_issuance_size_million_yuan * 0.08).clamp(5.0, 20_000.0),
            expected_weighted_average_annual_cb_coupon_rate: (risk_free_rate * 0.65)
                .clamp(0.005, 0.045),
            statutory_cumulative_bond_to_net_asset_cap_ratio: 0.50,
            working_capital_and_debt_repayment_tranche_ratio: 0.25,
            regulatory_working_capital_tranche_cap_ratio: 0.30,
        };
        let _ =
            evaluate_cb_convertible_issuance_net_asset_cap_and_cumulative_corporate_bond_ceiling(
                &spec,
            )?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleIssuanceNetAssetCapAndCumulativeCorporateBondCeilingReport {
    pub max_cumulative_bond_balance_million_yuan: f64,
    pub net_asset_headroom_for_new_cb_million_yuan: f64,
    pub profit_coverage_implied_max_cb_size_million_yuan: f64,
    pub binding_statutory_max_cb_issuance_million_yuan: f64,
    pub approved_truncated_cb_issuance_size_million_yuan: f64,
    pub mandatory_issuance_size_haircut_million_yuan: f64,
    pub mandatory_issuance_size_haircut_ratio: f64,
    pub post_issuance_cumulative_bond_to_net_asset_ratio: f64,
    pub is_working_capital_tranche_compliant: bool,
}

/// Apply net-asset and profit ceilings; report tranche compliance independently.
/// A truncated size is a numerical scenario result, not regulatory approval.
pub fn evaluate_cb_convertible_issuance_net_asset_cap_and_cumulative_corporate_bond_ceiling(
    spec: &CbConvertibleIssuanceNetAssetCapAndCumulativeCorporateBondCeilingSpec,
) -> Result<
    CbConvertibleIssuanceNetAssetCapAndCumulativeCorporateBondCeilingReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.latest_audited_net_assets_million_yuan,
        spec.statutory_cumulative_bond_to_net_asset_cap_ratio,
        spec.existing_counted_corporate_bond_balance_million_yuan,
        spec.three_year_average_distributable_profit_million_yuan,
        spec.expected_weighted_average_annual_cb_coupon_rate,
        spec.planned_cb_issuance_size_million_yuan,
        spec.working_capital_and_debt_repayment_tranche_ratio,
        spec.regulatory_working_capital_tranche_cap_ratio,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible issuance net asset cap spec contains non-finite values".into(),
        ));
    }
    if !(100.0..=500_000.0).contains(&spec.latest_audited_net_assets_million_yuan)
        || !(0.35..=0.55).contains(&spec.statutory_cumulative_bond_to_net_asset_cap_ratio)
        || !(0.0..=250_000.0).contains(&spec.existing_counted_corporate_bond_balance_million_yuan)
        || !(1.0..=100_000.0).contains(&spec.three_year_average_distributable_profit_million_yuan)
        || !(0.002..=0.06).contains(&spec.expected_weighted_average_annual_cb_coupon_rate)
        || !(10.0..=100_000.0).contains(&spec.planned_cb_issuance_size_million_yuan)
        || !(0.0..=0.60).contains(&spec.working_capital_and_debt_repayment_tranche_ratio)
        || !(0.15..=0.35).contains(&spec.regulatory_working_capital_tranche_cap_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible issuance net asset cap spec failed domain validation".into(),
        ));
    }

    let max_cumulative_bond_balance_million_yuan = decimal_product(
        spec.latest_audited_net_assets_million_yuan,
        spec.statutory_cumulative_bond_to_net_asset_cap_ratio,
    );
    let net_asset_headroom_for_new_cb_million_yuan = issuance_headroom(
        spec.latest_audited_net_assets_million_yuan,
        spec.statutory_cumulative_bond_to_net_asset_cap_ratio,
        spec.existing_counted_corporate_bond_balance_million_yuan,
    );
    let profit_coverage_implied_max_cb_size_million_yuan = spec
        .three_year_average_distributable_profit_million_yuan
        / spec.expected_weighted_average_annual_cb_coupon_rate;
    let binding_statutory_max_cb_issuance_million_yuan = net_asset_headroom_for_new_cb_million_yuan
        .min(profit_coverage_implied_max_cb_size_million_yuan);
    let approved_truncated_cb_issuance_size_million_yuan = spec
        .planned_cb_issuance_size_million_yuan
        .min(binding_statutory_max_cb_issuance_million_yuan);
    let mandatory_issuance_size_haircut_million_yuan = (spec.planned_cb_issuance_size_million_yuan
        - approved_truncated_cb_issuance_size_million_yuan)
        .max(0.0);
    let mandatory_issuance_size_haircut_ratio =
        mandatory_issuance_size_haircut_million_yuan / spec.planned_cb_issuance_size_million_yuan;
    let post_issuance_cumulative_bond_to_net_asset_ratio = (spec
        .existing_counted_corporate_bond_balance_million_yuan
        + approved_truncated_cb_issuance_size_million_yuan)
        / spec.latest_audited_net_assets_million_yuan;
    let is_working_capital_tranche_compliant = spec
        .working_capital_and_debt_repayment_tranche_ratio
        <= spec.regulatory_working_capital_tranche_cap_ratio;

    let report = CbConvertibleIssuanceNetAssetCapAndCumulativeCorporateBondCeilingReport {
        max_cumulative_bond_balance_million_yuan,
        net_asset_headroom_for_new_cb_million_yuan,
        profit_coverage_implied_max_cb_size_million_yuan,
        binding_statutory_max_cb_issuance_million_yuan,
        approved_truncated_cb_issuance_size_million_yuan,
        mandatory_issuance_size_haircut_million_yuan,
        mandatory_issuance_size_haircut_ratio,
        post_issuance_cumulative_bond_to_net_asset_ratio,
        is_working_capital_tranche_compliant,
    };
    let report_fields = [
        report.max_cumulative_bond_balance_million_yuan,
        report.net_asset_headroom_for_new_cb_million_yuan,
        report.profit_coverage_implied_max_cb_size_million_yuan,
        report.binding_statutory_max_cb_issuance_million_yuan,
        report.approved_truncated_cb_issuance_size_million_yuan,
        report.mandatory_issuance_size_haircut_million_yuan,
        report.mandatory_issuance_size_haircut_ratio,
        report.post_issuance_cumulative_bond_to_net_asset_ratio,
    ];
    if !all_finite(&report_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible issuance net asset cap report contains non-finite outputs".into(),
        ));
    }
    Ok(report)
}

/// Sponsor supervision and issuance withdrawal scenario. Penalty coefficients,
/// profit thresholds and secondary-market scarcity are modeling assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleIssuanceSponsorDueDiligencePenaltyAndRegistrationWithdrawalHazardSpec {
    pub applicant_yoy_deducted_net_profit_change_rate: f64,
    pub sponsor_broker_recent_project_withdrawal_rate: f64,
    pub audit_inquiry_rounds_completed: usize,
    pub is_selected_for_exchange_on_site_supervision: bool,
    pub working_capital_and_non_core_capex_ratio: f64,
    pub pre_allotment_ambush_stock_position_million_yuan: f64,
    pub historical_withdrawal_stock_event_drawdown_rate: f64,
    pub market_monthly_new_cb_issuance_billion_yuan: f64,
    pub market_monthly_cb_redemption_and_call_billion_yuan: f64,
    pub secondary_sub_new_cb_price_yuan: f64,
}

impl CbConvertibleIssuanceSponsorDueDiligencePenaltyAndRegistrationWithdrawalHazardSpec {
    /// Bridge the secondary-market quote. Issuer performance, supervision,
    /// positioning and aggregate supply are explicit scenario defaults, not
    /// facts inferred from one resolved bond.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            applicant_yoy_deducted_net_profit_change_rate: -0.35,
            sponsor_broker_recent_project_withdrawal_rate: 0.15,
            audit_inquiry_rounds_completed: 3,
            is_selected_for_exchange_on_site_supervision: false,
            working_capital_and_non_core_capex_ratio: 0.30,
            pre_allotment_ambush_stock_position_million_yuan: 20.0,
            historical_withdrawal_stock_event_drawdown_rate: 0.12,
            market_monthly_new_cb_issuance_billion_yuan: 8.0,
            market_monthly_cb_redemption_and_call_billion_yuan: 12.0,
            secondary_sub_new_cb_price_yuan: bridge
                .effective_dirty_price_per_100
                .clamp(85.0, 240.0),
        };
        let _ = evaluate_cb_convertible_issuance_sponsor_due_diligence_penalty_and_registration_withdrawal_hazard(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleIssuanceSponsorDueDiligencePenaltyAndRegistrationWithdrawalHazardReport {
    pub performance_fifty_percent_slump_red_line_breached: bool,
    pub sponsor_supervision_penalty_score: f64,
    pub registration_withdrawal_or_veto_probability: f64,
    pub expected_pre_allotment_ambush_drawdown_million_yuan: f64,
    pub monthly_net_cb_supply_contraction_billion_yuan: f64,
    pub secondary_sub_new_scarcity_premium_bps: f64,
    pub scarcity_adjusted_sub_new_cb_fair_value_yuan: f64,
    pub high_withdrawal_hazard_and_supply_scarcity_regime: bool,
}

pub fn evaluate_cb_convertible_issuance_sponsor_due_diligence_penalty_and_registration_withdrawal_hazard(
    spec: &CbConvertibleIssuanceSponsorDueDiligencePenaltyAndRegistrationWithdrawalHazardSpec,
) -> Result<
    CbConvertibleIssuanceSponsorDueDiligencePenaltyAndRegistrationWithdrawalHazardReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.applicant_yoy_deducted_net_profit_change_rate,
        spec.sponsor_broker_recent_project_withdrawal_rate,
        spec.working_capital_and_non_core_capex_ratio,
        spec.pre_allotment_ambush_stock_position_million_yuan,
        spec.historical_withdrawal_stock_event_drawdown_rate,
        spec.market_monthly_new_cb_issuance_billion_yuan,
        spec.market_monthly_cb_redemption_and_call_billion_yuan,
        spec.secondary_sub_new_cb_price_yuan,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "all sponsor due diligence penalty and registration withdrawal hazard inputs must be finite".into(),
        ));
    }
    if !(-0.98..=3.0).contains(&spec.applicant_yoy_deducted_net_profit_change_rate)
        || !(0.0..=0.90).contains(&spec.sponsor_broker_recent_project_withdrawal_rate)
        || !(1..=8).contains(&spec.audit_inquiry_rounds_completed)
        || !(0.0..=0.60).contains(&spec.working_capital_and_non_core_capex_ratio)
        || !(0.0..=2_000.0).contains(&spec.pre_allotment_ambush_stock_position_million_yuan)
        || !(0.01..=0.35).contains(&spec.historical_withdrawal_stock_event_drawdown_rate)
        || !(0.0..=50.0).contains(&spec.market_monthly_new_cb_issuance_billion_yuan)
        || !(0.0..=80.0).contains(&spec.market_monthly_cb_redemption_and_call_billion_yuan)
        || !(85.0..=240.0).contains(&spec.secondary_sub_new_cb_price_yuan)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "sponsor due diligence penalty and registration withdrawal hazard inputs failed domain validation".into(),
        ));
    }

    let performance_fifty_percent_slump_red_line_breached =
        spec.applicant_yoy_deducted_net_profit_change_rate <= -0.50;
    let profit_slump_penalty = if performance_fifty_percent_slump_red_line_breached {
        0.38 + ((-0.50 - spec.applicant_yoy_deducted_net_profit_change_rate).max(0.0) * 0.45)
    } else if spec.applicant_yoy_deducted_net_profit_change_rate < -0.30 {
        (-0.30 - spec.applicant_yoy_deducted_net_profit_change_rate) * 0.85
    } else {
        0.0
    };
    let supervision_flag_penalty = if spec.is_selected_for_exchange_on_site_supervision {
        0.28
    } else {
        0.0
    };
    let inquiry_round_penalty =
        (spec.audit_inquiry_rounds_completed.saturating_sub(2) as f64) * 0.07;
    let capex_excess_penalty =
        (spec.working_capital_and_non_core_capex_ratio - 0.30).max(0.0) * 0.80;
    let sponsor_supervision_penalty_score = (0.45
        * spec.sponsor_broker_recent_project_withdrawal_rate
        + supervision_flag_penalty
        + inquiry_round_penalty
        + capex_excess_penalty)
        .clamp(0.0, 1.0);
    let registration_withdrawal_or_veto_probability =
        (0.06 + profit_slump_penalty + 0.55 * sponsor_supervision_penalty_score).clamp(0.02, 0.98);
    let expected_pre_allotment_ambush_drawdown_million_yuan = spec
        .pre_allotment_ambush_stock_position_million_yuan
        * registration_withdrawal_or_veto_probability
        * spec.historical_withdrawal_stock_event_drawdown_rate;
    let monthly_net_cb_supply_contraction_billion_yuan = spec
        .market_monthly_cb_redemption_and_call_billion_yuan
        - spec.market_monthly_new_cb_issuance_billion_yuan;
    let secondary_sub_new_scarcity_premium_bps =
        (monthly_net_cb_supply_contraction_billion_yuan.max(0.0) * 14.0
            + registration_withdrawal_or_veto_probability * 65.0)
            .clamp(0.0, 450.0);
    let scarcity_adjusted_sub_new_cb_fair_value_yuan = spec.secondary_sub_new_cb_price_yuan
        * (1.0 + secondary_sub_new_scarcity_premium_bps * 1e-4);
    let high_withdrawal_hazard_and_supply_scarcity_regime =
        registration_withdrawal_or_veto_probability >= 0.45
            && monthly_net_cb_supply_contraction_billion_yuan > 0.0;

    let report =
        CbConvertibleIssuanceSponsorDueDiligencePenaltyAndRegistrationWithdrawalHazardReport {
            performance_fifty_percent_slump_red_line_breached,
            sponsor_supervision_penalty_score,
            registration_withdrawal_or_veto_probability,
            expected_pre_allotment_ambush_drawdown_million_yuan,
            monthly_net_cb_supply_contraction_billion_yuan,
            secondary_sub_new_scarcity_premium_bps,
            scarcity_adjusted_sub_new_cb_fair_value_yuan,
            high_withdrawal_hazard_and_supply_scarcity_regime,
        };
    if [
        report.sponsor_supervision_penalty_score,
        report.registration_withdrawal_or_veto_probability,
        report.expected_pre_allotment_ambush_drawdown_million_yuan,
        report.monthly_net_cb_supply_contraction_billion_yuan,
        report.secondary_sub_new_scarcity_premium_bps,
        report.scarcity_adjusted_sub_new_cb_fair_value_yuan,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite output in evaluate_cb_convertible_issuance_sponsor_due_diligence_penalty_and_registration_withdrawal_hazard".into(),
        ));
    }
    Ok(report)
}
