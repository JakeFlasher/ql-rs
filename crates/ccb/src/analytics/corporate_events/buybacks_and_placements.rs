//! Share buyback cancellation, treasury-share conversion sources, follow-on offerings, private placements, rights placements, and lockup/exit analytics.

use crate::analytics::common::all_finite;
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareBuybackTreasuryConversionSpec {
    pub pre_buyback_total_shares_million: f64,
    pub buyback_shares_million: f64,
    pub buyback_execution_price_per_share: f64,
    pub stock_spot_price: f64,
    pub current_conversion_price: f64,
    pub cb_outstanding_principal_million_cny: f64,
    pub maturity_redemption_dirty_price_100: f64,
}

impl CbShareBuybackTreasuryConversionSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_buyback_total_shares_million: f64,
        buyback_shares_million: f64,
        buyback_execution_price_per_share: f64,
        cb_outstanding_principal_million_cny: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            stock_spot_price: ctx.market.spot,
            pre_buyback_total_shares_million,
            buyback_shares_million,
            buyback_execution_price_per_share,
            cb_outstanding_principal_million_cny,
            current_conversion_price,
            maturity_redemption_dirty_price_100: ctx
                .contract
                .spec
                .spec
                .maturity_redemption_pct
                .clamp(100.0, 130.0),
        };
        let _ = evaluate_cb_share_buyback_cancellation_vs_treasury_conversion(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareBuybackTreasuryConversionReport {
    pub buyback_share_capital_ratio_k: f64,
    pub buyback_total_cash_outlay_million_cny: f64,
    pub post_cancellation_adjusted_conversion_price: f64,
    pub cancellation_conversion_price_change: f64,
    pub full_conversion_new_shares_under_cancellation_million: f64,
    pub post_conversion_total_shares_under_cancellation_million: f64,
    pub total_shares_required_for_full_conversion_million: f64,
    pub treasury_shares_allocated_to_conversion_million: f64,
    pub incremental_new_shares_issued_under_treasury_plan_million: f64,
    pub post_conversion_total_shares_under_treasury_plan_million: f64,
    pub treasury_coverage_of_conversion_demand_ratio: f64,
    pub full_maturity_redemption_cash_liability_million_cny: f64,
    pub net_cash_saved_by_treasury_conversion_vs_redemption_million_cny: f64,
}

pub fn evaluate_cb_share_buyback_cancellation_vs_treasury_conversion(
    spec: &CbShareBuybackTreasuryConversionSpec,
) -> Result<CbShareBuybackTreasuryConversionReport, crate::errors::CcbError> {
    if !spec.pre_buyback_total_shares_million.is_finite()
        || spec.pre_buyback_total_shares_million <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-buyback total shares must be finite and positive".into(),
        ));
    }
    if !spec.buyback_shares_million.is_finite()
        || spec.buyback_shares_million <= 0.0
        || spec.buyback_shares_million > 0.30 * spec.pre_buyback_total_shares_million
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "buyback shares must be finite, positive, and no more than 30% of pre-buyback shares"
                .into(),
        ));
    }
    if !spec.buyback_execution_price_per_share.is_finite()
        || spec.buyback_execution_price_per_share <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "buyback execution price must be finite and positive".into(),
        ));
    }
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
    if !spec.cb_outstanding_principal_million_cny.is_finite()
        || spec.cb_outstanding_principal_million_cny <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB outstanding principal must be finite and positive".into(),
        ));
    }
    if !spec.maturity_redemption_dirty_price_100.is_finite()
        || !(100.0..=130.0).contains(&spec.maturity_redemption_dirty_price_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "maturity redemption dirty price must be finite and in [100, 130]".into(),
        ));
    }

    let buyback_share_capital_ratio_k =
        spec.buyback_shares_million / spec.pre_buyback_total_shares_million;
    let buyback_total_cash_outlay_million_cny =
        spec.buyback_shares_million * spec.buyback_execution_price_per_share;
    let post_cancellation_adjusted_conversion_price = ((spec.current_conversion_price
        - spec.buyback_execution_price_per_share * buyback_share_capital_ratio_k)
        / (1.0 - buyback_share_capital_ratio_k))
        .max(1.0);
    let cancellation_conversion_price_change =
        post_cancellation_adjusted_conversion_price - spec.current_conversion_price;
    let full_conversion_new_shares_under_cancellation_million =
        spec.cb_outstanding_principal_million_cny / post_cancellation_adjusted_conversion_price;
    let post_conversion_total_shares_under_cancellation_million =
        (spec.pre_buyback_total_shares_million - spec.buyback_shares_million)
            + full_conversion_new_shares_under_cancellation_million;
    let total_shares_required_for_full_conversion_million =
        spec.cb_outstanding_principal_million_cny / spec.current_conversion_price;
    let treasury_shares_allocated_to_conversion_million = spec
        .buyback_shares_million
        .min(total_shares_required_for_full_conversion_million);
    let incremental_new_shares_issued_under_treasury_plan_million =
        (total_shares_required_for_full_conversion_million
            - treasury_shares_allocated_to_conversion_million)
            .max(0.0);
    let post_conversion_total_shares_under_treasury_plan_million = spec
        .pre_buyback_total_shares_million
        + incremental_new_shares_issued_under_treasury_plan_million;
    let treasury_coverage_of_conversion_demand_ratio =
        (treasury_shares_allocated_to_conversion_million
            / total_shares_required_for_full_conversion_million)
            .clamp(0.0, 1.0);
    let full_maturity_redemption_cash_liability_million_cny = spec
        .cb_outstanding_principal_million_cny
        * (spec.maturity_redemption_dirty_price_100 / 100.0);
    let net_cash_saved_by_treasury_conversion_vs_redemption_million_cny =
        full_maturity_redemption_cash_liability_million_cny - buyback_total_cash_outlay_million_cny;

    let report = CbShareBuybackTreasuryConversionReport {
        buyback_share_capital_ratio_k,
        buyback_total_cash_outlay_million_cny,
        post_cancellation_adjusted_conversion_price,
        cancellation_conversion_price_change,
        full_conversion_new_shares_under_cancellation_million,
        post_conversion_total_shares_under_cancellation_million,
        total_shares_required_for_full_conversion_million,
        treasury_shares_allocated_to_conversion_million,
        incremental_new_shares_issued_under_treasury_plan_million,
        post_conversion_total_shares_under_treasury_plan_million,
        treasury_coverage_of_conversion_demand_ratio,
        full_maturity_redemption_cash_liability_million_cny,
        net_cash_saved_by_treasury_conversion_vs_redemption_million_cny,
    };
    if [
        report.buyback_share_capital_ratio_k,
        report.buyback_total_cash_outlay_million_cny,
        report.post_cancellation_adjusted_conversion_price,
        report.cancellation_conversion_price_change,
        report.full_conversion_new_shares_under_cancellation_million,
        report.post_conversion_total_shares_under_cancellation_million,
        report.total_shares_required_for_full_conversion_million,
        report.treasury_shares_allocated_to_conversion_million,
        report.incremental_new_shares_issued_under_treasury_plan_million,
        report.post_conversion_total_shares_under_treasury_plan_million,
        report.treasury_coverage_of_conversion_demand_ratio,
        report.full_maturity_redemption_cash_liability_million_cny,
        report.net_cash_saved_by_treasury_conversion_vs_redemption_million_cny,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "share buyback conversion report is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareRepurchaseCancellationAdjustmentSpec {
    pub pre_cancellation_total_shares_million: f64,
    pub cancelled_repurchased_shares_million: f64,
    pub average_repurchase_price_per_share_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub pre_cancellation_conversion_price_yuan: f64,
    pub pre_cancellation_audited_bps_yuan: f64,
    pub conditional_put_trigger_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareRepurchaseCancellationAdjustmentReport {
    pub cancelled_share_fraction_k: f64,
    pub post_cancellation_conversion_price_yuan: f64,
    pub conversion_price_passive_change_yuan: f64,
    pub pre_cancellation_parity_100: f64,
    pub post_cancellation_parity_100: f64,
    pub post_cancellation_audited_bps_floor_yuan: f64,
    pub bps_floor_change_yuan: f64,
    pub pre_cancellation_put_trigger_stock_price_yuan: f64,
    pub post_cancellation_put_trigger_stock_price_yuan: f64,
    pub does_repurchase_passively_raise_conversion_price: bool,
}

pub fn evaluate_cb_share_repurchase_cancellation_conversion_price_and_bps_shift(
    spec: &CbShareRepurchaseCancellationAdjustmentSpec,
) -> Result<CbShareRepurchaseCancellationAdjustmentReport, crate::errors::CcbError> {
    let finite_domain = spec.pre_cancellation_total_shares_million.is_finite()
        && spec.cancelled_repurchased_shares_million.is_finite()
        && spec.average_repurchase_price_per_share_yuan.is_finite()
        && spec.current_stock_price_yuan.is_finite()
        && spec.pre_cancellation_conversion_price_yuan.is_finite()
        && spec.pre_cancellation_audited_bps_yuan.is_finite()
        && spec.conditional_put_trigger_ratio.is_finite()
        && spec.pre_cancellation_total_shares_million > 10.0
        && spec.pre_cancellation_total_shares_million <= 100_000.0
        && spec.cancelled_repurchased_shares_million > 0.0
        && spec.cancelled_repurchased_shares_million
            < 0.25 * spec.pre_cancellation_total_shares_million
        && spec.average_repurchase_price_per_share_yuan > 0.5
        && spec.average_repurchase_price_per_share_yuan <= 1_000.0
        && spec.current_stock_price_yuan > 0.5
        && spec.current_stock_price_yuan <= 1_000.0
        && spec.pre_cancellation_conversion_price_yuan > 0.5
        && spec.pre_cancellation_conversion_price_yuan <= 1_000.0
        && spec.pre_cancellation_audited_bps_yuan > 0.5
        && spec.pre_cancellation_audited_bps_yuan <= 500.0
        && (0.50..=0.85).contains(&spec.conditional_put_trigger_ratio);
    let cancelled_share_fraction_k =
        spec.cancelled_repurchased_shares_million / spec.pre_cancellation_total_shares_million;
    let minimum_price_buffer =
        spec.average_repurchase_price_per_share_yuan * cancelled_share_fraction_k + 0.05;
    let price_relationships_hold = spec.pre_cancellation_conversion_price_yuan
        > minimum_price_buffer
        && spec.pre_cancellation_audited_bps_yuan > minimum_price_buffer;
    if !finite_domain || !price_relationships_hold {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB share repurchase cancellation adjustment input is invalid".into(),
        ));
    }

    let post_cancellation_conversion_price_yuan = (spec.pre_cancellation_conversion_price_yuan
        - spec.average_repurchase_price_per_share_yuan * cancelled_share_fraction_k)
        / (1.0 - cancelled_share_fraction_k);
    let conversion_price_passive_change_yuan =
        post_cancellation_conversion_price_yuan - spec.pre_cancellation_conversion_price_yuan;
    let pre_cancellation_parity_100 =
        100.0 * spec.current_stock_price_yuan / spec.pre_cancellation_conversion_price_yuan;
    let post_cancellation_parity_100 =
        100.0 * spec.current_stock_price_yuan / post_cancellation_conversion_price_yuan;
    let post_cancellation_audited_bps_floor_yuan = (spec.pre_cancellation_audited_bps_yuan
        - spec.average_repurchase_price_per_share_yuan * cancelled_share_fraction_k)
        / (1.0 - cancelled_share_fraction_k);
    let bps_floor_change_yuan =
        post_cancellation_audited_bps_floor_yuan - spec.pre_cancellation_audited_bps_yuan;
    let pre_cancellation_put_trigger_stock_price_yuan =
        spec.conditional_put_trigger_ratio * spec.pre_cancellation_conversion_price_yuan;
    let post_cancellation_put_trigger_stock_price_yuan =
        spec.conditional_put_trigger_ratio * post_cancellation_conversion_price_yuan;
    let report = CbShareRepurchaseCancellationAdjustmentReport {
        cancelled_share_fraction_k,
        post_cancellation_conversion_price_yuan,
        conversion_price_passive_change_yuan,
        pre_cancellation_parity_100,
        post_cancellation_parity_100,
        post_cancellation_audited_bps_floor_yuan,
        bps_floor_change_yuan,
        pre_cancellation_put_trigger_stock_price_yuan,
        post_cancellation_put_trigger_stock_price_yuan,
        does_repurchase_passively_raise_conversion_price: post_cancellation_conversion_price_yuan
            > spec.pre_cancellation_conversion_price_yuan,
    };
    let numeric_fields = [
        report.cancelled_share_fraction_k,
        report.post_cancellation_conversion_price_yuan,
        report.conversion_price_passive_change_yuan,
        report.pre_cancellation_parity_100,
        report.post_cancellation_parity_100,
        report.post_cancellation_audited_bps_floor_yuan,
        report.bps_floor_change_yuan,
        report.pre_cancellation_put_trigger_stock_price_yuan,
        report.post_cancellation_put_trigger_stock_price_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB share repurchase cancellation adjustment result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreIssuanceRightsPlacementSafetyCushionSpec {
    pub record_date_stock_price_yuan: f64,
    pub shares_held_count: f64,
    pub cb_par_allocated_per_share_yuan: f64,
    pub expected_cb_listing_price_yuan: f64,
    pub ex_rights_day_expected_stock_drop_fraction: f64,
    pub round_trip_transaction_cost_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreIssuanceRightsPlacementSafetyCushionReport {
    pub stock_position_market_value_yuan: f64,
    pub allocated_cb_par_yuan: f64,
    pub cb_allocation_to_stock_value_ratio: f64,
    pub expected_cb_listing_profit_yuan: f64,
    pub ex_rights_stock_tolerable_drop_safety_cushion_fraction: f64,
    pub breakeven_cb_listing_price_yuan: f64,
    pub expected_net_rights_arb_return_on_equity_capital_bps: f64,
}

pub fn evaluate_cb_pre_issuance_rights_placement_safety_cushion(
    spec: &CbPreIssuanceRightsPlacementSafetyCushionSpec,
) -> Result<CbPreIssuanceRightsPlacementSafetyCushionReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.record_date_stock_price_yuan,
        spec.shares_held_count,
        spec.cb_par_allocated_per_share_yuan,
        spec.expected_cb_listing_price_yuan,
        spec.ex_rights_day_expected_stock_drop_fraction,
        spec.round_trip_transaction_cost_bps,
    ];
    let valid = all_finite(&finite_fields)
        && (2.0..=500.0).contains(&spec.record_date_stock_price_yuan)
        && (100.0..=10_000_000.0).contains(&spec.shares_held_count)
        && (0.10..=20.0).contains(&spec.cb_par_allocated_per_share_yuan)
        && (95.0..=180.0).contains(&spec.expected_cb_listing_price_yuan)
        && (0.0..=0.20).contains(&spec.ex_rights_day_expected_stock_drop_fraction)
        && (0.0..=150.0).contains(&spec.round_trip_transaction_cost_bps)
        && (spec.cb_par_allocated_per_share_yuan / spec.record_date_stock_price_yuan) <= 0.50;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB pre-issuance rights placement safety cushion input is invalid".into(),
        ));
    }

    let stock_position_market_value_yuan =
        spec.record_date_stock_price_yuan * spec.shares_held_count;
    let allocated_cb_par_yuan = spec.shares_held_count * spec.cb_par_allocated_per_share_yuan;
    let cb_allocation_to_stock_value_ratio =
        allocated_cb_par_yuan / stock_position_market_value_yuan;
    let expected_cb_listing_profit_yuan =
        allocated_cb_par_yuan * ((spec.expected_cb_listing_price_yuan - 100.0) / 100.0);
    let transaction_cost_yuan =
        stock_position_market_value_yuan * (spec.round_trip_transaction_cost_bps / 10_000.0);
    let ex_rights_stock_tolerable_drop_safety_cushion_fraction = ((expected_cb_listing_profit_yuan
        - transaction_cost_yuan)
        / stock_position_market_value_yuan)
        .max(0.0);
    let expected_stock_drop_loss_yuan =
        stock_position_market_value_yuan * spec.ex_rights_day_expected_stock_drop_fraction;
    let breakeven_cb_listing_price_yuan = 100.0
        * (1.0 + (expected_stock_drop_loss_yuan + transaction_cost_yuan) / allocated_cb_par_yuan);
    let expected_net_rights_arb_return_on_equity_capital_bps = 10_000.0
        * (expected_cb_listing_profit_yuan - expected_stock_drop_loss_yuan - transaction_cost_yuan)
        / stock_position_market_value_yuan;
    let report = CbPreIssuanceRightsPlacementSafetyCushionReport {
        stock_position_market_value_yuan,
        allocated_cb_par_yuan,
        cb_allocation_to_stock_value_ratio,
        expected_cb_listing_profit_yuan,
        ex_rights_stock_tolerable_drop_safety_cushion_fraction,
        breakeven_cb_listing_price_yuan,
        expected_net_rights_arb_return_on_equity_capital_bps,
    };
    let numeric_fields = [
        report.stock_position_market_value_yuan,
        report.allocated_cb_par_yuan,
        report.cb_allocation_to_stock_value_ratio,
        report.expected_cb_listing_profit_yuan,
        report.ex_rights_stock_tolerable_drop_safety_cushion_fraction,
        report.breakeven_cb_listing_price_yuan,
        report.expected_net_rights_arb_return_on_equity_capital_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB pre-issuance rights placement safety cushion result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFollowOnOfferingConversionPriceShiftSpec {
    pub stock_price_yuan: f64,
    pub pre_offering_conversion_price_yuan: f64,
    pub offering_issue_price_yuan: f64,
    pub newly_issued_share_ratio_k: f64,
    pub pre_offering_bps_yuan: f64,
    pub has_anti_upward_adjustment_protection_clause: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFollowOnOfferingConversionPriceShiftReport {
    pub raw_formula_conversion_price_yuan: f64,
    pub effective_post_offering_conversion_price_yuan: f64,
    pub pre_offering_parity_yuan: f64,
    pub post_offering_parity_yuan: f64,
    pub parity_shift_yuan: f64,
    pub post_offering_bps_yuan: f64,
    pub was_upward_conversion_price_adjustment_blocked: bool,
}

pub fn evaluate_cb_follow_on_offering_conversion_price_and_parity_shift(
    spec: &CbFollowOnOfferingConversionPriceShiftSpec,
) -> Result<CbFollowOnOfferingConversionPriceShiftReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.stock_price_yuan,
        spec.pre_offering_conversion_price_yuan,
        spec.offering_issue_price_yuan,
        spec.newly_issued_share_ratio_k,
        spec.pre_offering_bps_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (1.0..=500.0).contains(&spec.stock_price_yuan)
        && (1.0..=500.0).contains(&spec.pre_offering_conversion_price_yuan)
        && (1.0..=500.0).contains(&spec.offering_issue_price_yuan)
        && (0.01..=0.50).contains(&spec.newly_issued_share_ratio_k)
        && (0.50..=200.0).contains(&spec.pre_offering_bps_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB follow-on offering conversion price shift input is invalid".into(),
        ));
    }

    let raw_formula_conversion_price_yuan = (spec.pre_offering_conversion_price_yuan
        + spec.offering_issue_price_yuan * spec.newly_issued_share_ratio_k)
        / (1.0 + spec.newly_issued_share_ratio_k);
    let was_upward_conversion_price_adjustment_blocked = spec
        .has_anti_upward_adjustment_protection_clause
        && raw_formula_conversion_price_yuan > spec.pre_offering_conversion_price_yuan;
    let effective_post_offering_conversion_price_yuan =
        if was_upward_conversion_price_adjustment_blocked {
            spec.pre_offering_conversion_price_yuan
        } else {
            raw_formula_conversion_price_yuan
        };
    let pre_offering_parity_yuan =
        (100.0 / spec.pre_offering_conversion_price_yuan) * spec.stock_price_yuan;
    let post_offering_parity_yuan =
        (100.0 / effective_post_offering_conversion_price_yuan) * spec.stock_price_yuan;
    let parity_shift_yuan = post_offering_parity_yuan - pre_offering_parity_yuan;
    let post_offering_bps_yuan = (spec.pre_offering_bps_yuan
        + spec.offering_issue_price_yuan * spec.newly_issued_share_ratio_k)
        / (1.0 + spec.newly_issued_share_ratio_k);
    let report = CbFollowOnOfferingConversionPriceShiftReport {
        raw_formula_conversion_price_yuan,
        effective_post_offering_conversion_price_yuan,
        pre_offering_parity_yuan,
        post_offering_parity_yuan,
        parity_shift_yuan,
        post_offering_bps_yuan,
        was_upward_conversion_price_adjustment_blocked,
    };
    let numeric_fields = [
        report.raw_formula_conversion_price_yuan,
        report.effective_post_offering_conversion_price_yuan,
        report.pre_offering_parity_yuan,
        report.post_offering_parity_yuan,
        report.parity_shift_yuan,
        report.post_offering_bps_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB follow-on offering conversion price shift result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for the share-cancellation anti-dilution adjustment used by a
/// Chinese convertible bond prospectus.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareBuybackCancellationAntiDilutionSpec {
    pub pre_cancellation_conversion_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub pre_cancellation_total_shares_million: f64,
    pub cancelled_buyback_shares_million: f64,
    pub average_buyback_execution_price_yuan: f64,
    pub put_trigger_ratio: f64,
}

impl CbShareBuybackCancellationAntiDilutionSpec {
    /// Construct the anti-dilution inputs from the resolved CB analytics
    /// context and the issuer's cancellation terms.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_cancellation_total_shares_million: f64,
        cancelled_buyback_shares_million: f64,
        average_buyback_execution_price_yuan: f64,
        put_trigger_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        if !ctx.market.spot.is_finite() || ctx.market.spot <= 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "current stock price must be finite and positive".into(),
            ));
        }
        let pre_cancellation_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            pre_cancellation_conversion_price_yuan,
            current_stock_price_yuan: ctx.market.spot,
            pre_cancellation_total_shares_million,
            cancelled_buyback_shares_million,
            average_buyback_execution_price_yuan,
            put_trigger_ratio,
        };
        if !spec.pre_cancellation_conversion_price_yuan.is_finite()
            || spec.pre_cancellation_conversion_price_yuan <= 0.0
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "current conversion price must be finite and positive".into(),
            ));
        }
        if !cb_share_buyback_cancellation_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB share buyback cancellation anti-dilution input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Conversion-price, parity, and conditional-put consequences of a share
/// buyback cancellation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareBuybackCancellationAntiDilutionReport {
    pub share_capital_change_rate_k: f64,
    pub unrounded_post_cancellation_conversion_price_yuan: f64,
    pub post_cancellation_conversion_price_yuan: f64,
    pub conversion_price_shift_yuan: f64,
    pub is_paradoxical_upward_conversion_price_hike: bool,
    pub pre_cancellation_parity_per_100: f64,
    pub post_cancellation_parity_per_100: f64,
    pub parity_change_per_100: f64,
    pub pre_cancellation_put_trigger_stock_price_yuan: f64,
    pub post_cancellation_put_trigger_stock_price_yuan: f64,
}

fn cb_share_buyback_cancellation_inputs_valid(
    spec: &CbShareBuybackCancellationAntiDilutionSpec,
) -> bool {
    let finite_fields = [
        spec.pre_cancellation_conversion_price_yuan,
        spec.current_stock_price_yuan,
        spec.pre_cancellation_total_shares_million,
        spec.cancelled_buyback_shares_million,
        spec.average_buyback_execution_price_yuan,
        spec.put_trigger_ratio,
    ];
    all_finite(&finite_fields)
        && spec.pre_cancellation_conversion_price_yuan > 0.0
        && spec.current_stock_price_yuan > 0.0
        && spec.pre_cancellation_total_shares_million > 0.0
        && spec.cancelled_buyback_shares_million > 0.0
        && spec.cancelled_buyback_shares_million < spec.pre_cancellation_total_shares_million * 0.30
        && spec.average_buyback_execution_price_yuan > 0.0
        && spec.put_trigger_ratio > 0.0
        && spec.put_trigger_ratio <= 1.0
}

/// Evaluate the prospectus negative-share-change anti-dilution formula.
pub fn evaluate_cb_share_buyback_cancellation_anti_dilution(
    spec: &CbShareBuybackCancellationAntiDilutionSpec,
) -> Result<CbShareBuybackCancellationAntiDilutionReport, crate::errors::CcbError> {
    if !cb_share_buyback_cancellation_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB share buyback cancellation anti-dilution input is invalid".into(),
        ));
    }

    let share_capital_change_rate_k =
        -spec.cancelled_buyback_shares_million / spec.pre_cancellation_total_shares_million;
    let unrounded_post_cancellation_conversion_price_yuan = (spec
        .pre_cancellation_conversion_price_yuan
        + spec.average_buyback_execution_price_yuan * share_capital_change_rate_k)
        / (1.0 + share_capital_change_rate_k);
    if !unrounded_post_cancellation_conversion_price_yuan.is_finite()
        || unrounded_post_cancellation_conversion_price_yuan <= 0.01
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "post-cancellation conversion price is invalid".into(),
        ));
    }
    let post_cancellation_conversion_price_yuan =
        (unrounded_post_cancellation_conversion_price_yuan * 100.0).round() / 100.0;
    let conversion_price_shift_yuan =
        post_cancellation_conversion_price_yuan - spec.pre_cancellation_conversion_price_yuan;
    let pre_cancellation_parity_per_100 =
        (100.0 / spec.pre_cancellation_conversion_price_yuan) * spec.current_stock_price_yuan;
    let post_cancellation_parity_per_100 =
        (100.0 / post_cancellation_conversion_price_yuan) * spec.current_stock_price_yuan;
    let parity_change_per_100 = post_cancellation_parity_per_100 - pre_cancellation_parity_per_100;
    let pre_cancellation_put_trigger_stock_price_yuan =
        spec.pre_cancellation_conversion_price_yuan * spec.put_trigger_ratio;
    let post_cancellation_put_trigger_stock_price_yuan =
        post_cancellation_conversion_price_yuan * spec.put_trigger_ratio;
    let report = CbShareBuybackCancellationAntiDilutionReport {
        share_capital_change_rate_k,
        unrounded_post_cancellation_conversion_price_yuan,
        post_cancellation_conversion_price_yuan,
        conversion_price_shift_yuan,
        is_paradoxical_upward_conversion_price_hike: conversion_price_shift_yuan > 0.0,
        pre_cancellation_parity_per_100,
        post_cancellation_parity_per_100,
        parity_change_per_100,
        pre_cancellation_put_trigger_stock_price_yuan,
        post_cancellation_put_trigger_stock_price_yuan,
    };
    let outputs = [
        report.share_capital_change_rate_k,
        report.unrounded_post_cancellation_conversion_price_yuan,
        report.post_cancellation_conversion_price_yuan,
        report.conversion_price_shift_yuan,
        report.pre_cancellation_parity_per_100,
        report.post_cancellation_parity_per_100,
        report.parity_change_per_100,
        report.pre_cancellation_put_trigger_stock_price_yuan,
        report.post_cancellation_put_trigger_stock_price_yuan,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "share buyback cancellation anti-dilution result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// State-control and reset-lock scenario inputs, not a legal compliance determination.
/// Subscription fraction is the take-up of the state holder's pro-rata entitlement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSoeStateShareholderSubscriptionAndLockSpec {
    pub total_common_shares_million: f64,
    pub state_shareholder_initial_ownership_ratio: f64,
    pub sasac_minimum_control_redline_ratio: f64,
    pub state_shareholder_planned_subscription_fraction: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub latest_audited_bps_yuan: f64,
    pub soe_pure_bond_floor_per_100: f64,
    pub unblocked_embedded_option_value_per_100: f64,
    pub reset_lock_option_decay_factor: f64,
}

impl CbSoeStateShareholderSubscriptionAndLockSpec {
    /// Bridge resolved principal, conversion state, and per-100 engine components.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        total_common_shares_million: f64,
        state_shareholder_initial_ownership_ratio: f64,
        sasac_minimum_control_redline_ratio: f64,
        state_shareholder_planned_subscription_fraction: f64,
        latest_audited_bps_yuan: f64,
        reset_lock_option_decay_factor: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            total_common_shares_million,
            state_shareholder_initial_ownership_ratio,
            sasac_minimum_control_redline_ratio,
            state_shareholder_planned_subscription_fraction,
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 100_000.0),
            current_stock_price_yuan: ctx.market.spot,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            latest_audited_bps_yuan,
            soe_pure_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(70.0, 120.0),
            unblocked_embedded_option_value_per_100: bridge
                .engine_equity_option_value_per_100
                .clamp(0.0, 150.0),
            reset_lock_option_decay_factor,
        };
        let _ = evaluate_cb_soe_state_shareholder_subscription_and_lock(&spec)?;
        Ok(spec)
    }
}

/// Full-conversion dilution and the supplied low-PB option-decay scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSoeStateShareholderSubscriptionAndLockReport {
    pub current_price_to_book_ratio: f64,
    pub is_downward_reset_frozen_by_low_pb: bool,
    pub sasac_floor_locked_conversion_price_yuan: f64,
    pub full_conversion_new_shares_million: f64,
    pub post_conversion_state_ownership_ratio: f64,
    pub required_min_preemptive_subscription_fraction: f64,
    pub required_state_subscription_cash_million_yuan: f64,
    pub breaches_sasac_control_redline_without_topup: bool,
    pub reset_lock_adjusted_cb_fair_value_per_100: f64,
    pub option_value_destruction_from_sasac_lock_per_100: f64,
}

fn cb_soe_state_shareholder_subscription_inputs_valid(
    spec: &CbSoeStateShareholderSubscriptionAndLockSpec,
) -> bool {
    let finite_fields = [
        spec.total_common_shares_million,
        spec.state_shareholder_initial_ownership_ratio,
        spec.sasac_minimum_control_redline_ratio,
        spec.state_shareholder_planned_subscription_fraction,
        spec.outstanding_cb_par_million_yuan,
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.latest_audited_bps_yuan,
        spec.soe_pure_bond_floor_per_100,
        spec.unblocked_embedded_option_value_per_100,
        spec.reset_lock_option_decay_factor,
    ];
    all_finite(&finite_fields)
        && spec.total_common_shares_million > 0.0
        && spec.total_common_shares_million <= 500_000.0
        && (0.20..=0.90).contains(&spec.state_shareholder_initial_ownership_ratio)
        && (0.10..=0.75).contains(&spec.sasac_minimum_control_redline_ratio)
        && spec.sasac_minimum_control_redline_ratio
            <= spec.state_shareholder_initial_ownership_ratio
        && (0.0..=1.0).contains(&spec.state_shareholder_planned_subscription_fraction)
        && spec.outstanding_cb_par_million_yuan > 0.0
        && spec.outstanding_cb_par_million_yuan <= 100_000.0
        && spec.current_stock_price_yuan > 0.0
        && spec.current_stock_price_yuan <= 500.0
        && spec.current_conversion_price_yuan > 0.0
        && spec.current_conversion_price_yuan <= 500.0
        && spec.latest_audited_bps_yuan > 0.0
        && spec.latest_audited_bps_yuan <= 500.0
        && (70.0..=120.0).contains(&spec.soe_pure_bond_floor_per_100)
        && (0.0..=150.0).contains(&spec.unblocked_embedded_option_value_per_100)
        && (0.0..=1.0).contains(&spec.reset_lock_option_decay_factor)
}

/// Evaluate caller-specified control red-lines and a BPS-based reset restriction.
/// The boolean lock is a scenario assumption, not a permanent statutory prohibition.
pub fn evaluate_cb_soe_state_shareholder_subscription_and_lock(
    spec: &CbSoeStateShareholderSubscriptionAndLockSpec,
) -> Result<CbSoeStateShareholderSubscriptionAndLockReport, crate::errors::CcbError> {
    if !cb_soe_state_shareholder_subscription_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB SOE state-shareholder subscription and lock input is invalid".into(),
        ));
    }
    let current_price_to_book_ratio = spec.current_stock_price_yuan / spec.latest_audited_bps_yuan;
    let is_downward_reset_frozen_by_low_pb = spec.current_stock_price_yuan
        < spec.latest_audited_bps_yuan
        || spec.current_conversion_price_yuan <= spec.latest_audited_bps_yuan;
    let sasac_floor_locked_conversion_price_yuan =
        if spec.current_conversion_price_yuan > spec.latest_audited_bps_yuan {
            spec.current_conversion_price_yuan.min(
                spec.latest_audited_bps_yuan
                    .max(spec.current_stock_price_yuan),
            )
        } else {
            spec.current_conversion_price_yuan
        };
    let full_conversion_new_shares_million =
        spec.outstanding_cb_par_million_yuan / sasac_floor_locked_conversion_price_yuan;
    let state_initial_shares =
        spec.state_shareholder_initial_ownership_ratio * spec.total_common_shares_million;
    let post_conversion_state_ownership_ratio = (state_initial_shares
        + spec.state_shareholder_initial_ownership_ratio
            * spec.state_shareholder_planned_subscription_fraction
            * full_conversion_new_shares_million)
        / (spec.total_common_shares_million + full_conversion_new_shares_million);
    let required_min_preemptive_subscription_fraction = ((spec
        .sasac_minimum_control_redline_ratio
        * (spec.total_common_shares_million + full_conversion_new_shares_million)
        - state_initial_shares)
        / (spec.state_shareholder_initial_ownership_ratio * full_conversion_new_shares_million))
        .clamp(0.0, 1.0);
    let required_state_subscription_cash_million_yuan = spec
        .state_shareholder_initial_ownership_ratio
        * required_min_preemptive_subscription_fraction
        * spec.outstanding_cb_par_million_yuan;
    let breaches_sasac_control_redline_without_topup =
        post_conversion_state_ownership_ratio < spec.sasac_minimum_control_redline_ratio;
    let option_value_destruction_from_sasac_lock_per_100 = if is_downward_reset_frozen_by_low_pb {
        spec.unblocked_embedded_option_value_per_100 * (1.0 - spec.reset_lock_option_decay_factor)
    } else {
        0.0
    };
    let reset_lock_adjusted_cb_fair_value_per_100 = spec.soe_pure_bond_floor_per_100
        + (spec.unblocked_embedded_option_value_per_100
            - option_value_destruction_from_sasac_lock_per_100);
    let report = CbSoeStateShareholderSubscriptionAndLockReport {
        current_price_to_book_ratio,
        is_downward_reset_frozen_by_low_pb,
        sasac_floor_locked_conversion_price_yuan,
        full_conversion_new_shares_million,
        post_conversion_state_ownership_ratio,
        required_min_preemptive_subscription_fraction,
        required_state_subscription_cash_million_yuan,
        breaches_sasac_control_redline_without_topup,
        reset_lock_adjusted_cb_fair_value_per_100,
        option_value_destruction_from_sasac_lock_per_100,
    };
    if [
        report.current_price_to_book_ratio,
        report.sasac_floor_locked_conversion_price_yuan,
        report.full_conversion_new_shares_million,
        report.post_conversion_state_ownership_ratio,
        report.required_min_preemptive_subscription_fraction,
        report.required_state_subscription_cash_million_yuan,
        report.reset_lock_adjusted_cb_fair_value_per_100,
        report.option_value_destruction_from_sasac_lock_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB SOE state-shareholder subscription and lock result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Follow-on placement scenario with prospectus-specific downward protection and BPS floor.
/// The regulatory flag screens only the supplied 80% VWAP and 30% share limits.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFollowOnPrivatePlacementAntiDilutionAndFloorGameSpec {
    pub pre_placement_stock_price_yuan: f64,
    pub pre_placement_20d_vwap_yuan: f64,
    pub pre_placement_conversion_price_yuan: f64,
    pub pre_placement_total_shares_million: f64,
    pub placement_new_shares_issued_million: f64,
    pub placement_issue_price_yuan: f64,
    pub latest_audited_bps_floor_yuan: f64,
    pub has_downward_only_adjustment_clause: bool,
    pub placement_underwriting_fee_rate: f64,
    pub project_npv_surplus_per_new_share_yuan: f64,
}

impl CbFollowOnPrivatePlacementAntiDilutionAndFloorGameSpec {
    /// Use the resolved current conversion price rather than the original issue terms.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_placement_20d_vwap_yuan: f64,
        pre_placement_total_shares_million: f64,
        placement_new_shares_issued_million: f64,
        placement_issue_price_yuan: f64,
        latest_audited_bps_floor_yuan: f64,
        has_downward_only_adjustment_clause: bool,
        placement_underwriting_fee_rate: f64,
        project_npv_surplus_per_new_share_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            pre_placement_stock_price_yuan: ctx.market.spot,
            pre_placement_20d_vwap_yuan,
            pre_placement_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            pre_placement_total_shares_million,
            placement_new_shares_issued_million,
            placement_issue_price_yuan,
            latest_audited_bps_floor_yuan,
            has_downward_only_adjustment_clause,
            placement_underwriting_fee_rate,
            project_npv_surplus_per_new_share_yuan,
        };
        let _ = evaluate_cb_follow_on_private_placement_anti_dilution_and_floor_game(&spec)?;
        Ok(spec)
    }
}

/// Cent-rounded conversion adjustment and net parity change, not a full CB valuation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFollowOnPrivatePlacementAntiDilutionAndFloorGameReport {
    pub share_expansion_rate_k: f64,
    pub csrc_80pct_vwap_pricing_floor_yuan: f64,
    pub complies_with_csrc_80pct_vwap_and_30pct_share_cap: bool,
    pub unrounded_formula_conversion_price_yuan: f64,
    pub rounded_formula_conversion_price_yuan: f64,
    pub effective_post_placement_conversion_price_yuan: f64,
    pub conversion_price_change_yuan: f64,
    pub triggers_paradoxical_upward_conversion_price_hike: bool,
    pub theoretical_post_placement_stock_price_yuan: f64,
    pub pre_placement_conversion_parity_per_100: f64,
    pub post_placement_effective_conversion_parity_per_100: f64,
    pub net_cb_parity_accretion_or_dilution_per_100: f64,
}

/// Evaluate the weighted placement adjustment, downward-only clause, then audited floor.
pub fn evaluate_cb_follow_on_private_placement_anti_dilution_and_floor_game(
    spec: &CbFollowOnPrivatePlacementAntiDilutionAndFloorGameSpec,
) -> Result<CbFollowOnPrivatePlacementAntiDilutionAndFloorGameReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.pre_placement_stock_price_yuan,
        spec.pre_placement_20d_vwap_yuan,
        spec.pre_placement_conversion_price_yuan,
        spec.pre_placement_total_shares_million,
        spec.placement_new_shares_issued_million,
        spec.placement_issue_price_yuan,
        spec.latest_audited_bps_floor_yuan,
        spec.placement_underwriting_fee_rate,
        spec.project_npv_surplus_per_new_share_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && spec.pre_placement_stock_price_yuan > 0.5
        && spec.pre_placement_stock_price_yuan <= 2_000.0
        && spec.pre_placement_20d_vwap_yuan > 0.5
        && spec.pre_placement_20d_vwap_yuan <= 2_000.0
        && spec.pre_placement_conversion_price_yuan > 0.5
        && spec.pre_placement_conversion_price_yuan <= 2_000.0
        && spec.pre_placement_total_shares_million > 1.0
        && spec.pre_placement_total_shares_million <= 500_000.0
        && spec.placement_new_shares_issued_million > 0.0
        && spec.placement_new_shares_issued_million
            <= spec.pre_placement_total_shares_million * 0.50
        && spec.placement_issue_price_yuan > 0.5
        && spec.placement_issue_price_yuan <= 2_000.0
        && (0.0..=2_000.0).contains(&spec.latest_audited_bps_floor_yuan)
        && spec.latest_audited_bps_floor_yuan <= spec.pre_placement_conversion_price_yuan
        && (0.0..=0.10).contains(&spec.placement_underwriting_fee_rate)
        && (-500.0..=500.0).contains(&spec.project_npv_surplus_per_new_share_yuan)
        && spec.placement_issue_price_yuan * (1.0 - spec.placement_underwriting_fee_rate)
            + spec.project_npv_surplus_per_new_share_yuan
            > 0.0;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB follow-on private placement anti-dilution input is invalid".into(),
        ));
    }
    let share_expansion_rate_k =
        spec.placement_new_shares_issued_million / spec.pre_placement_total_shares_million;
    let csrc_80pct_vwap_pricing_floor_yuan = 0.80 * spec.pre_placement_20d_vwap_yuan;
    let complies_with_csrc_80pct_vwap_and_30pct_share_cap = spec.placement_issue_price_yuan + 1e-9
        >= csrc_80pct_vwap_pricing_floor_yuan
        && share_expansion_rate_k <= 0.30 + 1e-9;
    let unrounded_formula_conversion_price_yuan = (spec.pre_placement_conversion_price_yuan
        + spec.placement_issue_price_yuan * share_expansion_rate_k)
        / (1.0 + share_expansion_rate_k);
    let rounded_formula_conversion_price_yuan =
        ((unrounded_formula_conversion_price_yuan * 100.0).round() / 100.0).max(0.01);
    let clause_price = if spec.has_downward_only_adjustment_clause {
        rounded_formula_conversion_price_yuan.min(spec.pre_placement_conversion_price_yuan)
    } else {
        rounded_formula_conversion_price_yuan
    };
    let effective_post_placement_conversion_price_yuan =
        clause_price.max(spec.latest_audited_bps_floor_yuan);
    let conversion_price_change_yuan =
        effective_post_placement_conversion_price_yuan - spec.pre_placement_conversion_price_yuan;
    let triggers_paradoxical_upward_conversion_price_hike = conversion_price_change_yuan > 0.0;
    let net_value_added_per_new_share = spec.placement_issue_price_yuan
        * (1.0 - spec.placement_underwriting_fee_rate)
        + spec.project_npv_surplus_per_new_share_yuan;
    let theoretical_post_placement_stock_price_yuan = (spec.pre_placement_stock_price_yuan
        + share_expansion_rate_k * net_value_added_per_new_share)
        / (1.0 + share_expansion_rate_k);
    let pre_placement_conversion_parity_per_100 =
        100.0 * spec.pre_placement_stock_price_yuan / spec.pre_placement_conversion_price_yuan;
    let post_placement_effective_conversion_parity_per_100 = 100.0
        * theoretical_post_placement_stock_price_yuan
        / effective_post_placement_conversion_price_yuan;
    let net_cb_parity_accretion_or_dilution_per_100 =
        post_placement_effective_conversion_parity_per_100
            - pre_placement_conversion_parity_per_100;
    let report = CbFollowOnPrivatePlacementAntiDilutionAndFloorGameReport {
        share_expansion_rate_k,
        csrc_80pct_vwap_pricing_floor_yuan,
        complies_with_csrc_80pct_vwap_and_30pct_share_cap,
        unrounded_formula_conversion_price_yuan,
        rounded_formula_conversion_price_yuan,
        effective_post_placement_conversion_price_yuan,
        conversion_price_change_yuan,
        triggers_paradoxical_upward_conversion_price_hike,
        theoretical_post_placement_stock_price_yuan,
        pre_placement_conversion_parity_per_100,
        post_placement_effective_conversion_parity_per_100,
        net_cb_parity_accretion_or_dilution_per_100,
    };
    if [
        report.share_expansion_rate_k,
        report.csrc_80pct_vwap_pricing_floor_yuan,
        report.unrounded_formula_conversion_price_yuan,
        report.rounded_formula_conversion_price_yuan,
        report.effective_post_placement_conversion_price_yuan,
        report.conversion_price_change_yuan,
        report.theoretical_post_placement_stock_price_yuan,
        report.pre_placement_conversion_parity_per_100,
        report.post_placement_effective_conversion_parity_per_100,
        report.net_cb_parity_accretion_or_dilution_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB follow-on private placement anti-dilution result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Supplied cancellation adjustment clause and stylized buyback price support.
/// Treasury retention is exempt; the put flag is a spot threshold, not a window count.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareBuybackCancellationConversionPriceResetAndPutAvoidanceSpec {
    pub pre_buyback_total_shares_million: f64,
    pub repurchased_shares_million: f64,
    pub repurchase_execution_vwap_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub pre_buyback_conversion_price_yuan: f64,
    pub retain_as_treasury_without_cancellation: bool,
    pub prospectus_min_adjustment_threshold_yuan: f64,
    pub put_trigger_ratio_of_conversion_price: f64,
    pub buyback_daily_adv_participation_ratio: f64,
    pub buyback_price_support_elasticity: f64,
}

impl CbShareBuybackCancellationConversionPriceResetAndPutAvoidanceSpec {
    /// Validate the full bridge before passing through spot and conversion price.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_buyback_total_shares_million: f64,
        repurchased_shares_million: f64,
        repurchase_execution_vwap_yuan: f64,
        retain_as_treasury_without_cancellation: bool,
        prospectus_min_adjustment_threshold_yuan: f64,
        put_trigger_ratio_of_conversion_price: f64,
        buyback_daily_adv_participation_ratio: f64,
        buyback_price_support_elasticity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            pre_buyback_total_shares_million,
            repurchased_shares_million,
            repurchase_execution_vwap_yuan,
            current_stock_price_yuan: ctx.market.spot,
            pre_buyback_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            retain_as_treasury_without_cancellation,
            prospectus_min_adjustment_threshold_yuan,
            put_trigger_ratio_of_conversion_price,
            buyback_daily_adv_participation_ratio,
            buyback_price_support_elasticity,
        };
        let _ = evaluate_cb_share_buyback_cancellation_conversion_price_reset_and_put_avoidance(
            &candidate,
        )?;
        Ok(candidate)
    }
}

/// Formula-only parity change is separated from the assumed stock-price support.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareBuybackCancellationConversionPriceResetAndPutAvoidanceReport {
    pub signed_share_change_rate_k: f64,
    pub unrounded_formula_conversion_price_yuan: f64,
    pub effective_post_buyback_conversion_price_yuan: f64,
    pub conversion_price_change_yuan: f64,
    pub triggers_paradoxical_upward_conversion_price_reset: bool,
    pub pre_buyback_parity_per_100: f64,
    pub post_buyback_formula_parity_per_100: f64,
    pub formula_induced_parity_change_per_100: f64,
    pub buyback_supported_stock_price_yuan: f64,
    pub post_buyback_put_trigger_stock_price_yuan: f64,
    pub safety_margin_above_put_trigger_pct: f64,
    pub successfully_defends_against_put_trigger: bool,
}

/// Apply negative share-change arithmetic, cent rounding, and the strict exemption
/// threshold. Contractual applicability and buyback execution are external inputs.
pub fn evaluate_cb_share_buyback_cancellation_conversion_price_reset_and_put_avoidance(
    spec: &CbShareBuybackCancellationConversionPriceResetAndPutAvoidanceSpec,
) -> Result<
    CbShareBuybackCancellationConversionPriceResetAndPutAvoidanceReport,
    crate::errors::CcbError,
> {
    let valid = [
        spec.pre_buyback_total_shares_million,
        spec.repurchased_shares_million,
        spec.repurchase_execution_vwap_yuan,
        spec.current_stock_price_yuan,
        spec.pre_buyback_conversion_price_yuan,
        spec.prospectus_min_adjustment_threshold_yuan,
        spec.put_trigger_ratio_of_conversion_price,
        spec.buyback_daily_adv_participation_ratio,
        spec.buyback_price_support_elasticity,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (20.0..=500_000.0).contains(&spec.pre_buyback_total_shares_million)
        && (0.1..=50_000.0).contains(&spec.repurchased_shares_million)
        && spec.repurchased_shares_million <= 0.10 * spec.pre_buyback_total_shares_million
        && (0.5..=500.0).contains(&spec.repurchase_execution_vwap_yuan)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (0.5..=500.0).contains(&spec.pre_buyback_conversion_price_yuan)
        && (0.0..=1.0).contains(&spec.prospectus_min_adjustment_threshold_yuan)
        && (0.50..=0.85).contains(&spec.put_trigger_ratio_of_conversion_price)
        && (0.0..=0.50).contains(&spec.buyback_daily_adv_participation_ratio)
        && (0.0..=0.80).contains(&spec.buyback_price_support_elasticity);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb share buyback cancellation conversion price reset spec".into(),
        ));
    }
    let signed_share_change_rate_k = if spec.retain_as_treasury_without_cancellation {
        0.0
    } else {
        -(spec.repurchased_shares_million / spec.pre_buyback_total_shares_million)
    };
    let unrounded_formula_conversion_price_yuan = ((spec.pre_buyback_conversion_price_yuan
        + spec.repurchase_execution_vwap_yuan * signed_share_change_rate_k)
        / (1.0 + signed_share_change_rate_k))
        .max(0.01);
    let rounded_formula_conversion_price_yuan =
        ((unrounded_formula_conversion_price_yuan * 100.0).round() / 100.0).max(0.01);
    let raw_price_diff =
        (rounded_formula_conversion_price_yuan - spec.pre_buyback_conversion_price_yuan).abs();
    let effective_post_buyback_conversion_price_yuan = if spec
        .retain_as_treasury_without_cancellation
        || raw_price_diff < spec.prospectus_min_adjustment_threshold_yuan
    {
        spec.pre_buyback_conversion_price_yuan
    } else {
        rounded_formula_conversion_price_yuan
    };
    let conversion_price_change_yuan =
        effective_post_buyback_conversion_price_yuan - spec.pre_buyback_conversion_price_yuan;
    let triggers_paradoxical_upward_conversion_price_reset = conversion_price_change_yuan > 0.0;
    let pre_buyback_parity_per_100 =
        (100.0 / spec.pre_buyback_conversion_price_yuan) * spec.current_stock_price_yuan;
    let post_buyback_formula_parity_per_100 =
        (100.0 / effective_post_buyback_conversion_price_yuan) * spec.current_stock_price_yuan;
    let formula_induced_parity_change_per_100 =
        post_buyback_formula_parity_per_100 - pre_buyback_parity_per_100;
    let buyback_supported_stock_price_yuan = spec.current_stock_price_yuan
        * (1.0
            + spec.buyback_price_support_elasticity
                * spec.buyback_daily_adv_participation_ratio.sqrt());
    let post_buyback_put_trigger_stock_price_yuan =
        effective_post_buyback_conversion_price_yuan * spec.put_trigger_ratio_of_conversion_price;
    let safety_margin_above_put_trigger_pct = (buyback_supported_stock_price_yuan
        - post_buyback_put_trigger_stock_price_yuan)
        / post_buyback_put_trigger_stock_price_yuan;
    let successfully_defends_against_put_trigger =
        buyback_supported_stock_price_yuan >= post_buyback_put_trigger_stock_price_yuan;
    let report = CbShareBuybackCancellationConversionPriceResetAndPutAvoidanceReport {
        signed_share_change_rate_k,
        unrounded_formula_conversion_price_yuan,
        effective_post_buyback_conversion_price_yuan,
        conversion_price_change_yuan,
        triggers_paradoxical_upward_conversion_price_reset,
        pre_buyback_parity_per_100,
        post_buyback_formula_parity_per_100,
        formula_induced_parity_change_per_100,
        buyback_supported_stock_price_yuan,
        post_buyback_put_trigger_stock_price_yuan,
        safety_margin_above_put_trigger_pct,
        successfully_defends_against_put_trigger,
    };
    if [
        report.signed_share_change_rate_k,
        report.unrounded_formula_conversion_price_yuan,
        report.effective_post_buyback_conversion_price_yuan,
        report.conversion_price_change_yuan,
        report.pre_buyback_parity_per_100,
        report.post_buyback_formula_parity_per_100,
        report.formula_induced_parity_change_per_100,
        report.buyback_supported_stock_price_yuan,
        report.post_buyback_put_trigger_stock_price_yuan,
        report.safety_margin_above_put_trigger_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb share buyback cancellation conversion price reset spec".into(),
        ));
    }
    Ok(report)
}

/// Dedicated-account treasury-first conversion scenario, with caller-supplied
/// carrying value and elapsed months; no legal-purpose eligibility is inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbListedCompanyTreasuryShareDedicatedAccountConversionSourceSpec {
    pub pre_conversion_total_issued_shares_million: f64,
    pub dedicated_repurchase_treasury_shares_million: f64,
    pub average_treasury_repurchase_cost_per_share_yuan: f64,
    pub converted_cb_par_million_yuan: f64,
    pub conversion_price_yuan: f64,
    pub derecognized_cb_carrying_value_per_100: f64,
    pub controlling_shareholder_shares_million: f64,
    pub annual_net_profit_attributable_million_yuan: f64,
    pub months_elapsed_since_repurchase_completion: usize,
}

impl CbListedCompanyTreasuryShareDedicatedAccountConversionSourceSpec {
    /// Use the resolved principal and conversion price with the bridged floor
    /// as a carrying-value proxy, leaving accounting/share scenarios explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_conversion_total_issued_shares_million: f64,
        dedicated_repurchase_treasury_shares_million: f64,
        average_treasury_repurchase_cost_per_share_yuan: f64,
        controlling_shareholder_shares_million: f64,
        annual_net_profit_attributable_million_yuan: f64,
        months_elapsed_since_repurchase_completion: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let converted_cb_par_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(10.0, 50_000.0);
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let derecognized_cb_carrying_value_per_100 =
            bridge.engine_bond_floor_per_100.clamp(90.0, 140.0);
        Ok(Self {
            pre_conversion_total_issued_shares_million,
            dedicated_repurchase_treasury_shares_million,
            average_treasury_repurchase_cost_per_share_yuan,
            converted_cb_par_million_yuan,
            conversion_price_yuan,
            derecognized_cb_carrying_value_per_100,
            controlling_shareholder_shares_million,
            annual_net_profit_attributable_million_yuan,
            months_elapsed_since_repurchase_completion,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbListedCompanyTreasuryShareDedicatedAccountConversionSourceReport {
    pub total_conversion_shares_required_million: f64,
    pub treasury_shares_delivered_million: f64,
    pub newly_minted_shares_issued_million: f64,
    pub remaining_unconverted_treasury_shares_million: f64,
    pub post_conversion_total_issued_shares_million: f64,
    pub pure_new_issuance_counterfactual_shares_million: f64,
    pub eps_with_treasury_share_source_yuan: f64,
    pub eps_under_pure_new_issuance_yuan: f64,
    pub treasury_source_eps_accretion_bps: f64,
    pub controller_voting_stake_preservation_bps: f64,
    pub capital_reserve_share_premium_adjustment_million_yuan: f64,
    pub faces_36month_mandatory_treasury_cancellation_cliff: bool,
}

/// Use the specified total-issued-share denominators for EPS/stake comparisons,
/// not a time-weighted outstanding-share accounting calculation. The cliff flag
/// is an early-warning scenario at month 30, not a cancellation instruction.
pub fn evaluate_cb_listed_company_treasury_share_dedicated_account_conversion_source(
    spec: &CbListedCompanyTreasuryShareDedicatedAccountConversionSourceSpec,
) -> Result<
    CbListedCompanyTreasuryShareDedicatedAccountConversionSourceReport,
    crate::errors::CcbError,
> {
    let domains = [
        (
            spec.pre_conversion_total_issued_shares_million,
            50.0,
            50_000.0,
        ),
        (
            spec.dedicated_repurchase_treasury_shares_million,
            0.5,
            0.10 * spec.pre_conversion_total_issued_shares_million,
        ),
        (
            spec.average_treasury_repurchase_cost_per_share_yuan,
            1.0,
            500.0,
        ),
        (spec.converted_cb_par_million_yuan, 10.0, 50_000.0),
        (spec.conversion_price_yuan, 1.0, 500.0),
        (spec.derecognized_cb_carrying_value_per_100, 90.0, 140.0),
        (
            spec.controlling_shareholder_shares_million,
            5.0,
            0.85 * spec.pre_conversion_total_issued_shares_million,
        ),
        (
            spec.annual_net_profit_attributable_million_yuan,
            10.0,
            100_000.0,
        ),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
        || !(1..=36).contains(&spec.months_elapsed_since_repurchase_completion)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB treasury share dedicated account conversion source specification".into(),
        ));
    }
    let total_conversion_shares_required_million =
        spec.converted_cb_par_million_yuan / spec.conversion_price_yuan;
    let treasury_shares_delivered_million = total_conversion_shares_required_million
        .min(spec.dedicated_repurchase_treasury_shares_million);
    let newly_minted_shares_issued_million =
        (total_conversion_shares_required_million - treasury_shares_delivered_million).max(0.0);
    let remaining_unconverted_treasury_shares_million =
        (spec.dedicated_repurchase_treasury_shares_million - treasury_shares_delivered_million)
            .max(0.0);
    let post_conversion_total_issued_shares_million =
        spec.pre_conversion_total_issued_shares_million + newly_minted_shares_issued_million;
    let pure_new_issuance_counterfactual_shares_million =
        spec.pre_conversion_total_issued_shares_million + total_conversion_shares_required_million;
    let eps_with_treasury_share_source_yuan = spec.annual_net_profit_attributable_million_yuan
        / post_conversion_total_issued_shares_million;
    let eps_under_pure_new_issuance_yuan = spec.annual_net_profit_attributable_million_yuan
        / pure_new_issuance_counterfactual_shares_million;
    let treasury_source_eps_accretion_bps =
        10_000.0 * (eps_with_treasury_share_source_yuan / eps_under_pure_new_issuance_yuan - 1.0);
    let stake_with_treasury =
        spec.controlling_shareholder_shares_million / post_conversion_total_issued_shares_million;
    let stake_pure_new = spec.controlling_shareholder_shares_million
        / pure_new_issuance_counterfactual_shares_million;
    let controller_voting_stake_preservation_bps =
        10_000.0 * (stake_with_treasury - stake_pure_new);
    let total_derecognized_cb_carrying_million_yuan =
        spec.converted_cb_par_million_yuan * (spec.derecognized_cb_carrying_value_per_100 / 100.0);
    let treasury_cost_released_million_yuan =
        treasury_shares_delivered_million * spec.average_treasury_repurchase_cost_per_share_yuan;
    let new_share_par_capital_million_yuan = newly_minted_shares_issued_million * 1.0;
    let capital_reserve_share_premium_adjustment_million_yuan =
        total_derecognized_cb_carrying_million_yuan
            - treasury_cost_released_million_yuan
            - new_share_par_capital_million_yuan;
    let faces_36month_mandatory_treasury_cancellation_cliff =
        remaining_unconverted_treasury_shares_million > 0.0
            && spec.months_elapsed_since_repurchase_completion >= 30;
    let report = CbListedCompanyTreasuryShareDedicatedAccountConversionSourceReport {
        total_conversion_shares_required_million,
        treasury_shares_delivered_million,
        newly_minted_shares_issued_million,
        remaining_unconverted_treasury_shares_million,
        post_conversion_total_issued_shares_million,
        pure_new_issuance_counterfactual_shares_million,
        eps_with_treasury_share_source_yuan,
        eps_under_pure_new_issuance_yuan,
        treasury_source_eps_accretion_bps,
        controller_voting_stake_preservation_bps,
        capital_reserve_share_premium_adjustment_million_yuan,
        faces_36month_mandatory_treasury_cancellation_cliff,
    };
    if [
        report.total_conversion_shares_required_million,
        report.treasury_shares_delivered_million,
        report.newly_minted_shares_issued_million,
        report.remaining_unconverted_treasury_shares_million,
        report.post_conversion_total_issued_shares_million,
        report.pure_new_issuance_counterfactual_shares_million,
        report.eps_with_treasury_share_source_yuan,
        report.eps_under_pure_new_issuance_yuan,
        report.treasury_source_eps_accretion_bps,
        report.controller_voting_stake_preservation_bps,
        report.capital_reserve_share_premium_adjustment_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB treasury share dedicated account conversion source result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Cancellation-repurchase scenario with caller-supplied creditor participation.
/// The audited book-value input is validated, not applied as an adjustment floor.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareCancellationRepurchaseAndPassiveConversionPriceUpwardAdjustmentSpec {
    pub pre_repurchase_total_shares_million: f64,
    pub cancelled_repurchase_shares_million: f64,
    pub average_repurchase_price_yuan: f64,
    pub pre_repurchase_conversion_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub post_repurchase_audited_bps_floor_yuan: f64,
    pub outstanding_cb_balance_million_yuan: f64,
    pub unrestricted_cash_after_repurchase_million_yuan: f64,
    pub creditor_early_repayment_claim_participation_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareCancellationRepurchaseAndPassiveConversionPriceUpwardAdjustmentReport {
    pub share_cancellation_shrinkage_ratio: f64,
    pub theoretical_post_cancellation_conversion_price_yuan: f64,
    pub rounded_post_cancellation_conversion_price_yuan: f64,
    pub conversion_price_passive_shift_yuan: f64,
    pub conversion_price_passive_shift_bps: f64,
    pub is_passive_upward_adjustment_triggered: bool,
    pub pre_cancellation_parity_per_100_yuan: f64,
    pub post_cancellation_parity_per_100_yuan: f64,
    pub parity_dilution_or_accretion_per_100_yuan: f64,
    pub potential_creditor_repayment_demand_million_yuan: f64,
    pub cash_coverage_ratio_for_creditor_claims: f64,
}

impl CbShareCancellationRepurchaseAndPassiveConversionPriceUpwardAdjustmentSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let pre_repurchase_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let current_stock_price_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let outstanding_cb_balance_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(10.0, 50_000.0);
        let spec = Self {
            pre_repurchase_total_shares_million: 500.0,
            cancelled_repurchase_shares_million: 15.0,
            average_repurchase_price_yuan: (current_stock_price_yuan * 0.96).clamp(1.0, 500.0),
            pre_repurchase_conversion_price_yuan,
            current_stock_price_yuan,
            post_repurchase_audited_bps_floor_yuan: (pre_repurchase_conversion_price_yuan * 0.65)
                .clamp(0.5, 300.0),
            outstanding_cb_balance_million_yuan,
            unrestricted_cash_after_repurchase_million_yuan: (outstanding_cb_balance_million_yuan
                * 0.85)
                .clamp(5.0, 50_000.0),
            creditor_early_repayment_claim_participation_ratio: 0.12,
        };
        let _ =
            evaluate_cb_share_cancellation_repurchase_and_passive_conversion_price_upward_adjustment(
                &spec,
            )?;
        Ok(spec)
    }
}

/// Apply the general capital-change formula and cent rounding at fixed stock spot.
/// Coverage is a cash-only scenario, not a determination of creditor entitlement
/// or security sufficiency; zero participation uses the finite sentinel 100.
pub fn evaluate_cb_share_cancellation_repurchase_and_passive_conversion_price_upward_adjustment(
    spec: &CbShareCancellationRepurchaseAndPassiveConversionPriceUpwardAdjustmentSpec,
) -> Result<
    CbShareCancellationRepurchaseAndPassiveConversionPriceUpwardAdjustmentReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.pre_repurchase_total_shares_million,
        spec.cancelled_repurchase_shares_million,
        spec.average_repurchase_price_yuan,
        spec.pre_repurchase_conversion_price_yuan,
        spec.current_stock_price_yuan,
        spec.post_repurchase_audited_bps_floor_yuan,
        spec.outstanding_cb_balance_million_yuan,
        spec.unrestricted_cash_after_repurchase_million_yuan,
        spec.creditor_early_repayment_claim_participation_ratio,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "share cancellation repurchase spec contains non-finite values".into(),
        ));
    }
    if !(10.0..=100_000.0).contains(&spec.pre_repurchase_total_shares_million)
        || !(0.01..=spec.pre_repurchase_total_shares_million * 0.25)
            .contains(&spec.cancelled_repurchase_shares_million)
        || !(0.5..=1_000.0).contains(&spec.average_repurchase_price_yuan)
        || !(0.5..=1_000.0).contains(&spec.pre_repurchase_conversion_price_yuan)
        || !(0.5..=1_000.0).contains(&spec.current_stock_price_yuan)
        || !(0.1..=500.0).contains(&spec.post_repurchase_audited_bps_floor_yuan)
        || !(1.0..=100_000.0).contains(&spec.outstanding_cb_balance_million_yuan)
        || !(0.0..=200_000.0).contains(&spec.unrestricted_cash_after_repurchase_million_yuan)
        || !(0.0..=1.0).contains(&spec.creditor_early_repayment_claim_participation_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "share cancellation repurchase spec failed domain validation".into(),
        ));
    }

    let post_shares =
        spec.pre_repurchase_total_shares_million - spec.cancelled_repurchase_shares_million;
    let numerator = spec.pre_repurchase_conversion_price_yuan
        * spec.pre_repurchase_total_shares_million
        - spec.average_repurchase_price_yuan * spec.cancelled_repurchase_shares_million;
    if post_shares <= 0.0 || numerator <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "share cancellation repurchase yields non-positive post-cancellation denominator or numerator"
                .into(),
        ));
    }

    let share_cancellation_shrinkage_ratio =
        spec.cancelled_repurchase_shares_million / spec.pre_repurchase_total_shares_million;
    let theoretical_post_cancellation_conversion_price_yuan = (numerator / post_shares).max(0.01);
    let rounded_post_cancellation_conversion_price_yuan =
        ((theoretical_post_cancellation_conversion_price_yuan * 100.0).round() / 100.0).max(0.01);
    let conversion_price_passive_shift_yuan =
        rounded_post_cancellation_conversion_price_yuan - spec.pre_repurchase_conversion_price_yuan;
    let conversion_price_passive_shift_bps = (conversion_price_passive_shift_yuan
        / spec.pre_repurchase_conversion_price_yuan)
        * 10_000.0;
    let is_passive_upward_adjustment_triggered =
        rounded_post_cancellation_conversion_price_yuan > spec.pre_repurchase_conversion_price_yuan;
    let pre_cancellation_parity_per_100_yuan =
        (100.0 / spec.pre_repurchase_conversion_price_yuan) * spec.current_stock_price_yuan;
    let post_cancellation_parity_per_100_yuan =
        (100.0 / rounded_post_cancellation_conversion_price_yuan) * spec.current_stock_price_yuan;
    let parity_dilution_or_accretion_per_100_yuan =
        post_cancellation_parity_per_100_yuan - pre_cancellation_parity_per_100_yuan;
    let potential_creditor_repayment_demand_million_yuan = spec.outstanding_cb_balance_million_yuan
        * spec.creditor_early_repayment_claim_participation_ratio;
    let cash_coverage_ratio_for_creditor_claims =
        if potential_creditor_repayment_demand_million_yuan > 0.0 {
            spec.unrestricted_cash_after_repurchase_million_yuan
                / potential_creditor_repayment_demand_million_yuan
        } else {
            100.0
        };

    let report = CbShareCancellationRepurchaseAndPassiveConversionPriceUpwardAdjustmentReport {
        share_cancellation_shrinkage_ratio,
        theoretical_post_cancellation_conversion_price_yuan,
        rounded_post_cancellation_conversion_price_yuan,
        conversion_price_passive_shift_yuan,
        conversion_price_passive_shift_bps,
        is_passive_upward_adjustment_triggered,
        pre_cancellation_parity_per_100_yuan,
        post_cancellation_parity_per_100_yuan,
        parity_dilution_or_accretion_per_100_yuan,
        potential_creditor_repayment_demand_million_yuan,
        cash_coverage_ratio_for_creditor_claims,
    };
    let report_fields = [
        report.share_cancellation_shrinkage_ratio,
        report.theoretical_post_cancellation_conversion_price_yuan,
        report.rounded_post_cancellation_conversion_price_yuan,
        report.conversion_price_passive_shift_yuan,
        report.conversion_price_passive_shift_bps,
        report.pre_cancellation_parity_per_100_yuan,
        report.post_cancellation_parity_per_100_yuan,
        report.parity_dilution_or_accretion_per_100_yuan,
        report.potential_creditor_repayment_demand_million_yuan,
        report.cash_coverage_ratio_for_creditor_claims,
    ];
    if !all_finite(&report_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "share cancellation repurchase report contains non-finite outputs".into(),
        ));
    }
    Ok(report)
}

/// Controller subscription financing and a negotiated post-lockup block exit.
/// Lockup days and discount limits are scenario inputs, not legal eligibility checks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrivatePlacementPreAllotmentLockupAndControllerBlockTradeExitSpec {
    pub current_cb_price_yuan: f64,
    pub pure_bond_floor_yuan: f64,
    pub controller_pre_allotment_par_million_yuan: f64,
    pub controller_subscription_financing_rate_annual: f64,
    pub remaining_short_swing_lockup_days: usize,
    pub cb_annualized_volatility: f64,
    pub negotiated_block_trade_discount_rate: f64,
    pub exchange_max_block_discount_limit_rate: f64,
    pub secondary_market_daily_turnover_million_yuan: f64,
    pub arbitrageur_drip_liquidation_days: usize,
    pub delta_hedge_borrow_cost_annual: f64,
}

impl CbPrivatePlacementPreAllotmentLockupAndControllerBlockTradeExitSpec {
    /// Derive prices and financing from the bridge, with explicit scenario defaults.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_cb_price_yuan = bridge.effective_dirty_price_per_100.clamp(90.0, 240.0);
        let spec = Self {
            current_cb_price_yuan,
            pure_bond_floor_yuan: bridge
                .engine_bond_floor_per_100
                .clamp(72.0, current_cb_price_yuan.min(120.0)),
            controller_pre_allotment_par_million_yuan: (ctx.contract.state.outstanding_principal
                * 0.45)
                .clamp(10.0, 4_000.0),
            controller_subscription_financing_rate_annual: (ctx
                .market
                .discount_view(crate::market::CurveExtrapolation::FlatForward)
                .zero_rate(1.0)
                .unwrap_or(0.025)
                + 0.022)
                .clamp(0.02, 0.10),
            remaining_short_swing_lockup_days: 12,
            cb_annualized_volatility: (ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |s| s.flat_volatility)
                * 0.65)
                .clamp(0.08, 0.85),
            negotiated_block_trade_discount_rate: 0.032,
            exchange_max_block_discount_limit_rate: 0.10,
            secondary_market_daily_turnover_million_yuan: 45.0,
            arbitrageur_drip_liquidation_days: 8,
            delta_hedge_borrow_cost_annual: 0.065,
        };
        let _ = evaluate_cb_private_placement_pre_allotment_lockup_and_controller_block_trade_exit(
            &spec,
        )?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrivatePlacementPreAllotmentLockupAndControllerBlockTradeExitReport {
    pub effective_block_trade_discount_rate: f64,
    pub block_trade_execution_price_yuan: f64,
    pub controller_six_month_financing_cost_per_bond_yuan: f64,
    pub controller_lockup_illiquidity_haircut_yuan: f64,
    pub controller_net_pre_allotment_profit_million_yuan: f64,
    pub arbitrageur_daily_participation_rate: f64,
    pub arbitrageur_drip_market_impact_bps: f64,
    pub arbitrageur_net_spread_bps: f64,
    pub block_trade_arbitrage_viable_and_exit_imminent: bool,
}

/// Compare the controller's net proceeds and a desk's discounted block spread
/// after capped participation impact, hedge carry and an eight-basis-point fee.
pub fn evaluate_cb_private_placement_pre_allotment_lockup_and_controller_block_trade_exit(
    spec: &CbPrivatePlacementPreAllotmentLockupAndControllerBlockTradeExitSpec,
) -> Result<
    CbPrivatePlacementPreAllotmentLockupAndControllerBlockTradeExitReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.current_cb_price_yuan,
        spec.pure_bond_floor_yuan,
        spec.controller_pre_allotment_par_million_yuan,
        spec.controller_subscription_financing_rate_annual,
        spec.cb_annualized_volatility,
        spec.negotiated_block_trade_discount_rate,
        spec.exchange_max_block_discount_limit_rate,
        spec.secondary_market_daily_turnover_million_yuan,
        spec.delta_hedge_borrow_cost_annual,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "all pre-allotment lockup and controller block trade inputs must be finite".into(),
        ));
    }
    if !(85.0..=260.0).contains(&spec.current_cb_price_yuan)
        || !(70.0..=125.0).contains(&spec.pure_bond_floor_yuan)
        || spec.pure_bond_floor_yuan > spec.current_cb_price_yuan + 15.0
        || !(5.0..=10_000.0).contains(&spec.controller_pre_allotment_par_million_yuan)
        || !(0.01..=0.15).contains(&spec.controller_subscription_financing_rate_annual)
        || spec.remaining_short_swing_lockup_days > 365
        || !(0.05..=1.20).contains(&spec.cb_annualized_volatility)
        || !(0.002..=0.20).contains(&spec.negotiated_block_trade_discount_rate)
        || !(0.02..=0.30).contains(&spec.exchange_max_block_discount_limit_rate)
        || !(1.0..=5_000.0).contains(&spec.secondary_market_daily_turnover_million_yuan)
        || !(1..=60).contains(&spec.arbitrageur_drip_liquidation_days)
        || !(0.0..=0.25).contains(&spec.delta_hedge_borrow_cost_annual)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-allotment lockup and controller block trade inputs failed domain validation"
                .into(),
        ));
    }

    let effective_block_trade_discount_rate = spec
        .negotiated_block_trade_discount_rate
        .min(spec.exchange_max_block_discount_limit_rate);
    let block_trade_execution_price_yuan =
        spec.current_cb_price_yuan * (1.0 - effective_block_trade_discount_rate);
    let lockup_year_fraction = (spec.remaining_short_swing_lockup_days as f64 / 365.0).max(0.0);
    let controller_six_month_financing_cost_per_bond_yuan =
        100.0 * spec.controller_subscription_financing_rate_annual * 0.5;
    let upside_above_floor = (spec.current_cb_price_yuan - spec.pure_bond_floor_yuan).max(0.0);
    let controller_lockup_illiquidity_haircut_yuan = upside_above_floor
        * (1.0 - (-0.45 * spec.cb_annualized_volatility * lockup_year_fraction.sqrt()).exp());
    let net_exit_price_per_bond = block_trade_execution_price_yuan
        - controller_six_month_financing_cost_per_bond_yuan
        - controller_lockup_illiquidity_haircut_yuan;
    let controller_net_pre_allotment_profit_million_yuan = spec
        .controller_pre_allotment_par_million_yuan
        * ((net_exit_price_per_bond - 100.0) / 100.0);

    let block_market_value_million_yuan =
        spec.controller_pre_allotment_par_million_yuan * (spec.current_cb_price_yuan / 100.0);
    let daily_liquidation_million_yuan =
        block_market_value_million_yuan / (spec.arbitrageur_drip_liquidation_days as f64);
    let arbitrageur_daily_participation_rate = (daily_liquidation_million_yuan
        / spec.secondary_market_daily_turnover_million_yuan)
        .clamp(0.0, 2.0);
    let arbitrageur_drip_market_impact_bps = (110.0 * arbitrageur_daily_participation_rate.sqrt()
        + 45.0 * arbitrageur_daily_participation_rate)
        .clamp(0.0, 1_500.0);
    let hedge_holding_cost_bps = spec.delta_hedge_borrow_cost_annual
        * ((spec.arbitrageur_drip_liquidation_days as f64) / 252.0)
        * 10_000.0;
    let arbitrageur_net_spread_bps = effective_block_trade_discount_rate * 10_000.0
        - arbitrageur_drip_market_impact_bps
        - hedge_holding_cost_bps
        - 8.0;
    let block_trade_arbitrage_viable_and_exit_imminent = spec.remaining_short_swing_lockup_days
        <= 15
        && arbitrageur_net_spread_bps >= 35.0
        && controller_net_pre_allotment_profit_million_yuan > 0.0;

    let report = CbPrivatePlacementPreAllotmentLockupAndControllerBlockTradeExitReport {
        effective_block_trade_discount_rate,
        block_trade_execution_price_yuan,
        controller_six_month_financing_cost_per_bond_yuan,
        controller_lockup_illiquidity_haircut_yuan,
        controller_net_pre_allotment_profit_million_yuan,
        arbitrageur_daily_participation_rate,
        arbitrageur_drip_market_impact_bps,
        arbitrageur_net_spread_bps,
        block_trade_arbitrage_viable_and_exit_imminent,
    };
    if [
        report.effective_block_trade_discount_rate,
        report.block_trade_execution_price_yuan,
        report.controller_six_month_financing_cost_per_bond_yuan,
        report.controller_lockup_illiquidity_haircut_yuan,
        report.controller_net_pre_allotment_profit_million_yuan,
        report.arbitrageur_daily_participation_rate,
        report.arbitrageur_drip_market_impact_bps,
        report.arbitrageur_net_spread_bps,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite output in evaluate_cb_private_placement_pre_allotment_lockup_and_controller_block_trade_exit".into(),
        ));
    }
    Ok(report)
}

/// Cancellation-price and board-waiver scenario under supplied prospectus terms.
/// The formula and minimum step are modeling inputs, not a regulatory ruling.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbTreasuryStockRepurchaseCancellationPassiveResetVsBoardExemptionGameSpec {
    pub pre_cancellation_total_shares_million: f64,
    pub cancelled_repurchased_shares_million: f64,
    pub average_repurchase_execution_price_yuan: f64,
    pub pre_cancellation_conversion_price_yuan: f64,
    pub current_stock_spot_price_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub prospectus_minimum_adjustment_step_yuan: f64,
    pub board_waives_adverse_upward_adjustment: bool,
    pub cb_option_delta_to_parity: f64,
}

impl CbTreasuryStockRepurchaseCancellationPassiveResetVsBoardExemptionGameSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_cancellation_total_shares_million: f64,
        cancelled_repurchased_shares_million: f64,
        average_repurchase_execution_price_yuan: f64,
        prospectus_minimum_adjustment_step_yuan: f64,
        board_waives_adverse_upward_adjustment: bool,
        cb_option_delta_to_parity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            pre_cancellation_total_shares_million,
            cancelled_repurchased_shares_million,
            average_repurchase_execution_price_yuan,
            pre_cancellation_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            current_stock_spot_price_yuan: ctx.market.spot,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            prospectus_minimum_adjustment_step_yuan,
            board_waives_adverse_upward_adjustment,
            cb_option_delta_to_parity,
        };
        let _ = evaluate_cb_treasury_stock_repurchase_cancellation_passive_reset_vs_board_exemption_game(
            &candidate,
        )?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbTreasuryStockRepurchaseCancellationPassiveResetVsBoardExemptionGameReport {
    pub share_shrinkage_ratio_abs: f64,
    pub unrounded_formula_post_cancellation_conversion_price_yuan: f64,
    pub rounded_formula_post_cancellation_conversion_price_yuan: f64,
    pub formula_conversion_price_shift_yuan: f64,
    pub is_adverse_upward_conversion_price_shift: bool,
    pub is_deferred_by_minimum_step_threshold: bool,
    pub effective_post_cancellation_conversion_price_yuan: f64,
    pub unwaived_parity_change_per_100_yuan: f64,
    pub effective_parity_change_per_100_yuan: f64,
    pub board_waiver_preserved_cb_value_per_100_yuan: f64,
}

/// Evaluate the prescribed cancellation formula, cent rounding and strict
/// minimum-step deferral. The dirty quote is validated context, not a value cap.
pub fn evaluate_cb_treasury_stock_repurchase_cancellation_passive_reset_vs_board_exemption_game(
    spec: &CbTreasuryStockRepurchaseCancellationPassiveResetVsBoardExemptionGameSpec,
) -> Result<
    CbTreasuryStockRepurchaseCancellationPassiveResetVsBoardExemptionGameReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB treasury stock repurchase cancellation passive reset input is invalid".into(),
        )
    };
    let valid = [
        spec.pre_cancellation_total_shares_million,
        spec.cancelled_repurchased_shares_million,
        spec.average_repurchase_execution_price_yuan,
        spec.pre_cancellation_conversion_price_yuan,
        spec.current_stock_spot_price_yuan,
        spec.current_cb_dirty_price_per_100,
        spec.prospectus_minimum_adjustment_step_yuan,
        spec.cb_option_delta_to_parity,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (20.0..=500_000.0).contains(&spec.pre_cancellation_total_shares_million)
        && spec.cancelled_repurchased_shares_million > 0.0
        && spec.cancelled_repurchased_shares_million
            <= spec.pre_cancellation_total_shares_million * 0.15
        && (0.5..=1_000.0).contains(&spec.average_repurchase_execution_price_yuan)
        && (0.5..=1_000.0).contains(&spec.pre_cancellation_conversion_price_yuan)
        && (0.5..=1_000.0).contains(&spec.current_stock_spot_price_yuan)
        && (50.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (0.0..=1.0).contains(&spec.prospectus_minimum_adjustment_step_yuan)
        && (0.05..=1.0).contains(&spec.cb_option_delta_to_parity);
    if !valid {
        return Err(invalid());
    }

    let share_shrinkage_ratio_abs =
        spec.cancelled_repurchased_shares_million / spec.pre_cancellation_total_shares_million;
    let numerator = spec.pre_cancellation_conversion_price_yuan
        - spec.average_repurchase_execution_price_yuan * share_shrinkage_ratio_abs;
    let denominator = (1.0 - share_shrinkage_ratio_abs).max(0.50);
    if numerator <= 0.05 {
        return Err(invalid());
    }
    let unrounded_formula_post_cancellation_conversion_price_yuan = numerator / denominator;
    let rounded_formula_post_cancellation_conversion_price_yuan =
        ((unrounded_formula_post_cancellation_conversion_price_yuan * 100.0).round() / 100.0)
            .max(0.01);
    let formula_conversion_price_shift_yuan =
        rounded_formula_post_cancellation_conversion_price_yuan
            - spec.pre_cancellation_conversion_price_yuan;
    let is_adverse_upward_conversion_price_shift = formula_conversion_price_shift_yuan > 0.0;
    let is_deferred_by_minimum_step_threshold =
        formula_conversion_price_shift_yuan.abs() < spec.prospectus_minimum_adjustment_step_yuan;

    let effective_post_cancellation_conversion_price_yuan = if is_deferred_by_minimum_step_threshold
        || (is_adverse_upward_conversion_price_shift && spec.board_waives_adverse_upward_adjustment)
    {
        spec.pre_cancellation_conversion_price_yuan
    } else {
        rounded_formula_post_cancellation_conversion_price_yuan
    };

    let pre_parity =
        (100.0 / spec.pre_cancellation_conversion_price_yuan) * spec.current_stock_spot_price_yuan;
    let unwaived_post_price = if is_deferred_by_minimum_step_threshold {
        spec.pre_cancellation_conversion_price_yuan
    } else {
        rounded_formula_post_cancellation_conversion_price_yuan
    };
    let unwaived_post_parity = (100.0 / unwaived_post_price) * spec.current_stock_spot_price_yuan;
    let effective_post_parity = (100.0 / effective_post_cancellation_conversion_price_yuan)
        * spec.current_stock_spot_price_yuan;

    let unwaived_parity_change_per_100_yuan = unwaived_post_parity - pre_parity;
    let effective_parity_change_per_100_yuan = effective_post_parity - pre_parity;
    let board_waiver_preserved_cb_value_per_100_yuan =
        (effective_parity_change_per_100_yuan - unwaived_parity_change_per_100_yuan).max(0.0)
            * spec.cb_option_delta_to_parity;

    let report = CbTreasuryStockRepurchaseCancellationPassiveResetVsBoardExemptionGameReport {
        share_shrinkage_ratio_abs,
        unrounded_formula_post_cancellation_conversion_price_yuan,
        rounded_formula_post_cancellation_conversion_price_yuan,
        formula_conversion_price_shift_yuan,
        is_adverse_upward_conversion_price_shift,
        is_deferred_by_minimum_step_threshold,
        effective_post_cancellation_conversion_price_yuan,
        unwaived_parity_change_per_100_yuan,
        effective_parity_change_per_100_yuan,
        board_waiver_preserved_cb_value_per_100_yuan,
    };
    if ![
        report.share_shrinkage_ratio_abs,
        report.unrounded_formula_post_cancellation_conversion_price_yuan,
        report.rounded_formula_post_cancellation_conversion_price_yuan,
        report.formula_conversion_price_shift_yuan,
        report.effective_post_cancellation_conversion_price_yuan,
        report.unwaived_parity_change_per_100_yuan,
        report.effective_parity_change_per_100_yuan,
        report.board_waiver_preserved_cb_value_per_100_yuan,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
