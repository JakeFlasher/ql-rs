//! Put redemption defense, liquidity backstops, conditional put window accrual, declaration vs secondary sale, revocation squeezes, mandatory put cancellation float ratchets, and five-day execution freeze windows.

use crate::analytics::CbAnalyticsContext;
use crate::analytics::common::{all_finite, cash_products, validated_bridge};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutRedemptionDefenseLiquiditySpec {
    pub cb_market_dirty_price_100: f64,
    pub put_clean_price_100: f64,
    pub current_year_accrued_coupon_100: f64,
    pub conversion_parity_100: f64,
    pub put_trigger_parity_threshold_100: f64,
    pub outstanding_cb_principal_million_cny: f64,
    pub issuer_unrestricted_cash_million_cny: f64,
    pub issuer_unused_credit_facility_million_cny: f64,
    pub put_exercise_price_sensitivity: f64,
}

impl CbPutRedemptionDefenseLiquiditySpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        put_clean_price_100: f64,
        current_year_accrued_coupon_100: f64,
        put_trigger_parity_threshold_100: f64,
        outstanding_cb_principal_million_cny: f64,
        issuer_unrestricted_cash_million_cny: f64,
        issuer_unused_credit_facility_million_cny: f64,
        put_exercise_price_sensitivity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            cb_market_dirty_price_100: bridge.effective_dirty_price_per_100,
            put_clean_price_100,
            current_year_accrued_coupon_100,
            conversion_parity_100: bridge.parity_per_100,
            put_trigger_parity_threshold_100,
            outstanding_cb_principal_million_cny,
            issuer_unrestricted_cash_million_cny,
            issuer_unused_credit_facility_million_cny,
            put_exercise_price_sensitivity,
        };
        evaluate_cb_put_redemption_defense_and_liquidity_stress(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutRedemptionDefenseLiquidityReport {
    pub put_dirty_execution_price_100: f64,
    pub put_in_the_money_spread_100: f64,
    pub is_put_parity_breached: bool,
    pub estimated_put_tender_participation_ratio: f64,
    pub expected_put_cash_outflow_million_cny: f64,
    pub total_available_liquidity_million_cny: f64,
    pub unrestricted_cash_put_coverage_ratio: f64,
    pub total_liquidity_put_coverage_ratio: f64,
    pub liquidity_shortfall_million_cny: f64,
    pub required_parity_uplift_to_disarm_put_100: f64,
    pub forced_reset_defense_urgency_score: f64,
}

pub fn evaluate_cb_put_redemption_defense_and_liquidity_stress(
    spec: &CbPutRedemptionDefenseLiquiditySpec,
) -> Result<CbPutRedemptionDefenseLiquidityReport, crate::errors::CcbError> {
    if !spec.cb_market_dirty_price_100.is_finite()
        || spec.cb_market_dirty_price_100 <= 0.0
        || !spec.put_clean_price_100.is_finite()
        || !(95.0..=115.0).contains(&spec.put_clean_price_100)
        || !spec.current_year_accrued_coupon_100.is_finite()
        || !(0.0..=10.0).contains(&spec.current_year_accrued_coupon_100)
        || !spec.conversion_parity_100.is_finite()
        || spec.conversion_parity_100 <= 0.0
        || !spec.put_trigger_parity_threshold_100.is_finite()
        || !(50.0..=90.0).contains(&spec.put_trigger_parity_threshold_100)
        || !spec.outstanding_cb_principal_million_cny.is_finite()
        || spec.outstanding_cb_principal_million_cny <= 0.0
        || !spec.issuer_unrestricted_cash_million_cny.is_finite()
        || spec.issuer_unrestricted_cash_million_cny < 0.0
        || !spec.issuer_unused_credit_facility_million_cny.is_finite()
        || spec.issuer_unused_credit_facility_million_cny < 0.0
        || !spec.put_exercise_price_sensitivity.is_finite()
        || spec.put_exercise_price_sensitivity <= 0.0
        || spec.put_exercise_price_sensitivity > 1.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond put redemption defense inputs are outside their domains".into(),
        ));
    }

    let put_dirty_execution_price_100 =
        spec.put_clean_price_100 + spec.current_year_accrued_coupon_100;
    let put_in_the_money_spread_100 =
        (put_dirty_execution_price_100 - spec.cb_market_dirty_price_100).max(0.0);
    let is_put_parity_breached = spec.conversion_parity_100 < spec.put_trigger_parity_threshold_100;
    let estimated_put_tender_participation_ratio =
        if is_put_parity_breached && put_in_the_money_spread_100 > 0.0 {
            ((put_in_the_money_spread_100 / put_dirty_execution_price_100)
                / spec.put_exercise_price_sensitivity)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
    let expected_put_cash_outflow_million_cny = spec.outstanding_cb_principal_million_cny
        * estimated_put_tender_participation_ratio
        * (put_dirty_execution_price_100 / 100.0);
    let total_available_liquidity_million_cny =
        spec.issuer_unrestricted_cash_million_cny + spec.issuer_unused_credit_facility_million_cny;
    let unrestricted_cash_put_coverage_ratio = if expected_put_cash_outflow_million_cny > 0.0 {
        spec.issuer_unrestricted_cash_million_cny / expected_put_cash_outflow_million_cny
    } else {
        100.0
    };
    let total_liquidity_put_coverage_ratio = if expected_put_cash_outflow_million_cny > 0.0 {
        total_available_liquidity_million_cny / expected_put_cash_outflow_million_cny
    } else {
        100.0
    };
    let liquidity_shortfall_million_cny =
        (expected_put_cash_outflow_million_cny - total_available_liquidity_million_cny).max(0.0);
    let required_parity_uplift_to_disarm_put_100 =
        (spec.put_trigger_parity_threshold_100 - spec.conversion_parity_100).max(0.0);
    let forced_reset_defense_urgency_score = 0.60 * estimated_put_tender_participation_ratio
        + 0.40 * (1.0 - unrestricted_cash_put_coverage_ratio.min(1.0));
    let report = CbPutRedemptionDefenseLiquidityReport {
        put_dirty_execution_price_100,
        put_in_the_money_spread_100,
        is_put_parity_breached,
        estimated_put_tender_participation_ratio,
        expected_put_cash_outflow_million_cny,
        total_available_liquidity_million_cny,
        unrestricted_cash_put_coverage_ratio,
        total_liquidity_put_coverage_ratio,
        liquidity_shortfall_million_cny,
        required_parity_uplift_to_disarm_put_100,
        forced_reset_defense_urgency_score,
    };
    if [
        report.put_dirty_execution_price_100,
        report.put_in_the_money_spread_100,
        report.estimated_put_tender_participation_ratio,
        report.expected_put_cash_outflow_million_cny,
        report.total_available_liquidity_million_cny,
        report.unrestricted_cash_put_coverage_ratio,
        report.total_liquidity_put_coverage_ratio,
        report.liquidity_shortfall_million_cny,
        report.required_parity_uplift_to_disarm_put_100,
        report.forced_reset_defense_urgency_score,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond put redemption defense result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutDeclarationVsSecondarySaleSpec {
    pub put_par_price_yuan: f64,
    pub current_year_accrued_coupon_yuan: f64,
    pub secondary_market_bid_price_yuan: f64,
    pub is_subject_to_20pct_coupon_withholding_tax: bool,
    pub put_cash_settlement_lag_days: usize,
    pub annualized_opportunity_funding_rate: f64,
    pub secondary_sale_commission_and_slippage_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutDeclarationVsSecondarySaleReport {
    pub gross_put_exercise_payout_yuan: f64,
    pub coupon_withholding_tax_deduction_yuan: f64,
    pub settlement_lag_funding_cost_yuan: f64,
    pub net_present_put_exercise_proceeds_yuan: f64,
    pub net_secondary_market_sale_proceeds_yuan: f64,
    pub put_exercise_minus_secondary_sale_edge_bps: f64,
    pub no_arbitrage_put_floor_bid_price_yuan: f64,
    pub is_formal_put_declaration_preferable: bool,
}

pub fn evaluate_cb_put_declaration_vs_secondary_sale_net_proceeds(
    spec: &CbPutDeclarationVsSecondarySaleSpec,
) -> Result<CbPutDeclarationVsSecondarySaleReport, crate::errors::CcbError> {
    let valid = spec.put_par_price_yuan.is_finite()
        && spec.current_year_accrued_coupon_yuan.is_finite()
        && spec.secondary_market_bid_price_yuan.is_finite()
        && spec.annualized_opportunity_funding_rate.is_finite()
        && spec.secondary_sale_commission_and_slippage_bps.is_finite()
        && (98.0..=105.0).contains(&spec.put_par_price_yuan)
        && (0.05..=5.0).contains(&spec.current_year_accrued_coupon_yuan)
        && (95.0..=110.0).contains(&spec.secondary_market_bid_price_yuan)
        && (1..=20).contains(&spec.put_cash_settlement_lag_days)
        && (0.0..=0.20).contains(&spec.annualized_opportunity_funding_rate)
        && (0.0..=100.0).contains(&spec.secondary_sale_commission_and_slippage_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB put declaration versus secondary sale input is invalid".into(),
        ));
    }

    let gross_put_exercise_payout_yuan =
        spec.put_par_price_yuan + spec.current_year_accrued_coupon_yuan;
    let coupon_withholding_tax_deduction_yuan = if spec.is_subject_to_20pct_coupon_withholding_tax {
        0.20 * spec.current_year_accrued_coupon_yuan
    } else {
        0.0
    };
    let after_tax_put_payout_yuan =
        gross_put_exercise_payout_yuan - coupon_withholding_tax_deduction_yuan;
    let settlement_lag_funding_cost_yuan = after_tax_put_payout_yuan
        * spec.annualized_opportunity_funding_rate
        * (spec.put_cash_settlement_lag_days as f64 / 365.0);
    let net_present_put_exercise_proceeds_yuan =
        after_tax_put_payout_yuan - settlement_lag_funding_cost_yuan;
    let net_fraction = 1. - spec.secondary_sale_commission_and_slippage_bps / 10_000.;
    let net_secondary_market_sale_proceeds_yuan =
        spec.secondary_market_bid_price_yuan * net_fraction;
    let no_arbitrage_put_floor_bid_price_yuan =
        net_present_put_exercise_proceeds_yuan / net_fraction;
    let bid_gap = no_arbitrage_put_floor_bid_price_yuan - spec.secondary_market_bid_price_yuan;
    let put_exercise_minus_secondary_sale_edge_bps =
        10_000. * bid_gap * net_fraction / spec.secondary_market_bid_price_yuan;
    let is_formal_put_declaration_preferable = bid_gap > 0.;

    let report = CbPutDeclarationVsSecondarySaleReport {
        gross_put_exercise_payout_yuan,
        coupon_withholding_tax_deduction_yuan,
        settlement_lag_funding_cost_yuan,
        net_present_put_exercise_proceeds_yuan,
        net_secondary_market_sale_proceeds_yuan,
        put_exercise_minus_secondary_sale_edge_bps,
        no_arbitrage_put_floor_bid_price_yuan,
        is_formal_put_declaration_preferable,
    };
    let numeric_fields = [
        report.gross_put_exercise_payout_yuan,
        report.coupon_withholding_tax_deduction_yuan,
        report.settlement_lag_funding_cost_yuan,
        report.net_present_put_exercise_proceeds_yuan,
        report.net_secondary_market_sale_proceeds_yuan,
        report.put_exercise_minus_secondary_sale_edge_bps,
        report.no_arbitrage_put_floor_bid_price_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB put declaration versus secondary sale result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConditionalPutWindowAndAccrualGameSpec {
    pub market_cb_price_yuan: f64,
    pub stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub remaining_years_to_maturity: f64,
    pub current_accrual_year_coupon_rate: f64,
    pub elapsed_fraction_of_current_accrual_year: f64,
    pub has_already_exercised_or_triggered_in_current_year: bool,
    pub consecutive_days_below_70pct_trigger: usize,
    pub credit_discount_rate_annual: f64,
}

impl CbConditionalPutWindowAndAccrualGameSpec {
    /// Bridge prices and maturity into the existing accrual-year put model.
    /// Coupon, annual exercise status and trigger observations remain explicit.
    /// The evaluator owns the narrower stock and conversion-price domains.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        current_accrual_year_coupon_rate: f64,
        elapsed_fraction_of_current_accrual_year: f64,
        has_already_exercised_or_triggered_in_current_year: bool,
        consecutive_days_below_70pct_trigger: usize,
        credit_discount_rate_annual: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        Ok(Self {
            market_cb_price_yuan: bridge.effective_dirty_price_per_100.clamp(60.0, 150.0),
            stock_price_yuan: ctx.market.spot.clamp(1.0, 1_000.0),
            conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date)
                .clamp(1.0, 1_000.0),
            remaining_years_to_maturity: bridge.remaining_maturity_years.clamp(0.10, 6.0),
            current_accrual_year_coupon_rate,
            elapsed_fraction_of_current_accrual_year,
            has_already_exercised_or_triggered_in_current_year,
            consecutive_days_below_70pct_trigger,
            credit_discount_rate_annual,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConditionalPutWindowAndAccrualGameReport {
    pub is_inside_final_two_accrual_years_put_window: bool,
    pub put_trigger_stock_price_yuan: f64,
    pub contractual_put_exercise_price_with_accrued_yuan: f64,
    /// Waiting time capped at maturity, even when no further exercise is possible.
    pub effective_years_until_put_exercisable: f64,
    /// Put-only protection. Zero when no right can vest by maturity.
    pub discounted_put_protection_floor_yuan: f64,
    pub downside_cushion_to_put_floor_yuan: f64,
    pub issuer_annual_put_quota_exhausted_flag: bool,
}

/// Apply the supplied close counter and a 242-session year. The projected
/// exercise amount uses today's accrued interest and excludes settlement lag.
/// The annual quota renews only if another interest year remains.
pub fn evaluate_cb_conditional_put_window_accrual_and_issuer_defense(
    spec: &CbConditionalPutWindowAndAccrualGameSpec,
) -> Result<CbConditionalPutWindowAndAccrualGameReport, crate::errors::CcbError> {
    let valid = [
        spec.market_cb_price_yuan,
        spec.stock_price_yuan,
        spec.conversion_price_yuan,
        spec.remaining_years_to_maturity,
        spec.current_accrual_year_coupon_rate,
        spec.elapsed_fraction_of_current_accrual_year,
        spec.credit_discount_rate_annual,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (60.0..=150.0).contains(&spec.market_cb_price_yuan)
        && (1.0..=200.0).contains(&spec.stock_price_yuan)
        && (1.0..=300.0).contains(&spec.conversion_price_yuan)
        && (0.10..=6.0).contains(&spec.remaining_years_to_maturity)
        && (0.001..=0.05).contains(&spec.current_accrual_year_coupon_rate)
        && (0.0..=1.0).contains(&spec.elapsed_fraction_of_current_accrual_year)
        && spec.consecutive_days_below_70pct_trigger <= 30
        && (0.01..=0.25).contains(&spec.credit_discount_rate_annual);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conditional put window and accrual game input is invalid".into(),
        ));
    }

    let is_inside_final_two_accrual_years_put_window = spec.remaining_years_to_maturity <= 2.0;
    let put_trigger_stock_price_yuan = 0.70 * spec.conversion_price_yuan;
    let contractual_put_exercise_price_with_accrued_yuan = 100.0
        * (1.0
            + spec.current_accrual_year_coupon_rate
                * spec.elapsed_fraction_of_current_accrual_year);
    let issuer_annual_put_quota_exhausted_flag = is_inside_final_two_accrual_years_put_window
        && spec.has_already_exercised_or_triggered_in_current_year;
    let wait = if !is_inside_final_two_accrual_years_put_window {
        (spec.remaining_years_to_maturity - 2.0) + (30.0 / 242.0)
    } else if issuer_annual_put_quota_exhausted_flag {
        (1.0 - spec.elapsed_fraction_of_current_accrual_year) + (30.0 / 242.0)
    } else {
        (30 - spec.consecutive_days_below_70pct_trigger) as f64 / 242.0
    };
    let effective_years_until_put_exercisable = wait.min(spec.remaining_years_to_maturity);
    let used_final_right =
        issuer_annual_put_quota_exhausted_flag && spec.remaining_years_to_maturity <= 1.;
    let discounted_put_protection_floor_yuan =
        if used_final_right || wait > spec.remaining_years_to_maturity {
            0.
        } else {
            contractual_put_exercise_price_with_accrued_yuan
                * (-spec.credit_discount_rate_annual * wait).exp()
        };
    let downside_cushion_to_put_floor_yuan =
        discounted_put_protection_floor_yuan - spec.market_cb_price_yuan;
    let report = CbConditionalPutWindowAndAccrualGameReport {
        is_inside_final_two_accrual_years_put_window,
        put_trigger_stock_price_yuan,
        contractual_put_exercise_price_with_accrued_yuan,
        effective_years_until_put_exercisable,
        discounted_put_protection_floor_yuan,
        downside_cushion_to_put_floor_yuan,
        issuer_annual_put_quota_exhausted_flag,
    };
    let numeric_fields = [
        report.put_trigger_stock_price_yuan,
        report.contractual_put_exercise_price_with_accrued_yuan,
        report.effective_years_until_put_exercisable,
        report.discounted_put_protection_floor_yuan,
        report.downside_cushion_to_put_floor_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conditional put window and accrual game result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutLiquidityBackstopCoverageSpec {
    pub outstanding_cb_par_billion_yuan: f64,
    pub put_trigger_price_per_note_yuan: f64,
    pub current_cb_secondary_price_yuan: f64,
    pub unrestricted_cash_billion_yuan: f64,
    pub minimum_operating_cash_floor_billion_yuan: f64,
    pub committed_undrawn_bank_credit_billion_yuan: f64,
    pub credit_line_drawdown_haircut: f64,
    pub quarterly_operating_cash_flow_billion_yuan: f64,
}

impl CbPutLiquidityBackstopCoverageSpec {
    /// Bridge the bounded dirty quote. Put price, aggregate issue size, cash,
    /// bank credit and operating cash flow are illustrative scenario defaults;
    /// the contract's per-unit principal is not an issuer-wide balance sheet.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            outstanding_cb_par_billion_yuan: 1.0,
            put_trigger_price_per_note_yuan: 103.0,
            current_cb_secondary_price_yuan: bridge
                .effective_dirty_price_per_100
                .clamp(60.0, 150.0),
            unrestricted_cash_billion_yuan: 1.5,
            minimum_operating_cash_floor_billion_yuan: 0.5,
            committed_undrawn_bank_credit_billion_yuan: 1.0,
            credit_line_drawdown_haircut: 0.20,
            quarterly_operating_cash_flow_billion_yuan: 0.20,
        };
        let _ = evaluate_cb_put_liquidity_backstop_and_credit_coverage(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutLiquidityBackstopCoverageReport {
    pub put_exercise_arbitrage_spread_yuan: f64,
    pub rational_put_exercise_probability: f64,
    pub expected_put_repayment_outflow_billion_yuan: f64,
    pub deployable_internal_cash_billion_yuan: f64,
    pub effective_bank_credit_backstop_billion_yuan: f64,
    pub total_liquidity_buffer_billion_yuan: f64,
    pub put_liquidity_coverage_ratio: f64,
    pub is_put_fully_covered_without_distress: bool,
}

pub fn evaluate_cb_put_liquidity_backstop_and_credit_coverage(
    spec: &CbPutLiquidityBackstopCoverageSpec,
) -> Result<CbPutLiquidityBackstopCoverageReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_cb_par_billion_yuan,
        spec.put_trigger_price_per_note_yuan,
        spec.current_cb_secondary_price_yuan,
        spec.unrestricted_cash_billion_yuan,
        spec.minimum_operating_cash_floor_billion_yuan,
        spec.committed_undrawn_bank_credit_billion_yuan,
        spec.credit_line_drawdown_haircut,
        spec.quarterly_operating_cash_flow_billion_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (0.05..=100.0).contains(&spec.outstanding_cb_par_billion_yuan)
        && (100.0..=110.0).contains(&spec.put_trigger_price_per_note_yuan)
        && (60.0..=150.0).contains(&spec.current_cb_secondary_price_yuan)
        && (0.0..=200.0).contains(&spec.unrestricted_cash_billion_yuan)
        && (0.0..=100.0).contains(&spec.minimum_operating_cash_floor_billion_yuan)
        && spec.minimum_operating_cash_floor_billion_yuan
            <= spec.unrestricted_cash_billion_yuan * 1.50 + 1.0
        && (0.0..=200.0).contains(&spec.committed_undrawn_bank_credit_billion_yuan)
        && (0.0..=0.60).contains(&spec.credit_line_drawdown_haircut)
        && (-20.0..=100.0).contains(&spec.quarterly_operating_cash_flow_billion_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB put liquidity backstop and credit coverage input is invalid".into(),
        ));
    }

    let put_exercise_arbitrage_spread_yuan =
        spec.put_trigger_price_per_note_yuan - spec.current_cb_secondary_price_yuan;
    let rational_put_exercise_probability =
        (1.0 / (1.0 + (-0.50 * put_exercise_arbitrage_spread_yuan).exp())).clamp(0.0, 1.0);
    let expected_put_repayment_outflow_billion_yuan = spec.outstanding_cb_par_billion_yuan
        * (spec.put_trigger_price_per_note_yuan / 100.0)
        * rational_put_exercise_probability;
    let deployable_internal_cash_billion_yuan = (spec.unrestricted_cash_billion_yuan
        - spec.minimum_operating_cash_floor_billion_yuan)
        .max(0.0)
        + spec.quarterly_operating_cash_flow_billion_yuan.max(0.0);
    let effective_bank_credit_backstop_billion_yuan =
        spec.committed_undrawn_bank_credit_billion_yuan * (1.0 - spec.credit_line_drawdown_haircut);
    let total_liquidity_buffer_billion_yuan =
        deployable_internal_cash_billion_yuan + effective_bank_credit_backstop_billion_yuan;
    let put_liquidity_coverage_ratio =
        total_liquidity_buffer_billion_yuan / expected_put_repayment_outflow_billion_yuan;
    let is_put_fully_covered_without_distress = put_liquidity_coverage_ratio >= 1.10;
    let report = CbPutLiquidityBackstopCoverageReport {
        put_exercise_arbitrage_spread_yuan,
        rational_put_exercise_probability,
        expected_put_repayment_outflow_billion_yuan,
        deployable_internal_cash_billion_yuan,
        effective_bank_credit_backstop_billion_yuan,
        total_liquidity_buffer_billion_yuan,
        put_liquidity_coverage_ratio,
        is_put_fully_covered_without_distress,
    };
    let numeric_fields = [
        report.put_exercise_arbitrage_spread_yuan,
        report.rational_put_exercise_probability,
        report.expected_put_repayment_outflow_billion_yuan,
        report.deployable_internal_cash_billion_yuan,
        report.effective_bank_credit_backstop_billion_yuan,
        report.total_liquidity_buffer_billion_yuan,
        report.put_liquidity_coverage_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB put liquidity backstop and credit coverage result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Put-window revocation and post-cancellation residual-float scenario inputs.
/// The declaration window is expressed in trading days (normally five).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutDeclarationAndResidualSqueezeSpec {
    pub pre_put_outstanding_par_million_yuan: f64,
    pub net_after_tax_put_payout_per_100: f64,
    pub declaration_window_cb_volatility: f64,
    pub declaration_window_trading_days: usize,
    pub realized_put_execution_fraction: f64,
    pub post_put_fundamental_cb_value_per_100: f64,
    pub small_float_scarcity_elasticity: f64,
}

impl CbPutDeclarationAndResidualSqueezeSpec {
    /// Bridge the dirty quote, volatility, and existing resolved-principal proxy.
    /// Issue-level outstanding par should be supplied explicitly when available.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        net_after_tax_put_payout_per_100: f64,
        declaration_window_trading_days: usize,
        realized_put_execution_fraction: f64,
        small_float_scarcity_elasticity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            pre_put_outstanding_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(30.0, 50_000.0),
            net_after_tax_put_payout_per_100,
            declaration_window_cb_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility.clamp(0.02, 1.50)),
            declaration_window_trading_days,
            realized_put_execution_fraction,
            post_put_fundamental_cb_value_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(60.0, 200.0),
            small_float_scarcity_elasticity,
        };
        evaluate_cb_put_declaration_revocation_and_residual_squeeze(&spec)?;
        Ok(spec)
    }
}

/// Revocation optionality, scarcity uplift, and the thirty-million-par screen.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutDeclarationAndResidualSqueezeReport {
    pub declaration_window_revocation_option_value_per_100: f64,
    pub put_cancelled_par_million_yuan: f64,
    pub surviving_residual_par_million_yuan: f64,
    pub float_contraction_multiplier: f64,
    pub post_put_scarcity_premium_uplift_per_100: f64,
    pub expected_post_put_secondary_price_per_100: f64,
    /// Strict outstanding-par screen only. Actual trading suspension
    /// depends on the venue notice, dates and redemption exceptions.
    pub breaches_thirty_million_delisting_floor: bool,
    pub enters_post_put_mini_float_squeeze_regime: bool,
}

/// Value the specified revocation approximation and residual-float scarcity rule.
/// Below thirty million yuan of remaining par, the scarcity uplift is suppressed.
pub fn evaluate_cb_put_declaration_revocation_and_residual_squeeze(
    spec: &CbPutDeclarationAndResidualSqueezeSpec,
) -> Result<CbPutDeclarationAndResidualSqueezeReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.pre_put_outstanding_par_million_yuan,
        spec.net_after_tax_put_payout_per_100,
        spec.declaration_window_cb_volatility,
        spec.realized_put_execution_fraction,
        spec.post_put_fundamental_cb_value_per_100,
        spec.small_float_scarcity_elasticity,
    ];
    let valid = all_finite(&finite_fields)
        && (30.0..=50_000.0).contains(&spec.pre_put_outstanding_par_million_yuan)
        && (95.0..=115.0).contains(&spec.net_after_tax_put_payout_per_100)
        && (0.02..=1.50).contains(&spec.declaration_window_cb_volatility)
        && (1..=15).contains(&spec.declaration_window_trading_days)
        && (0.0..=0.999).contains(&spec.realized_put_execution_fraction)
        && (60.0..=200.0).contains(&spec.post_put_fundamental_cb_value_per_100)
        && (0.0..=30.0).contains(&spec.small_float_scarcity_elasticity);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb put declaration and residual squeeze spec".to_string(),
        ));
    }

    let sqrt_two_over_pi = (2.0 / std::f64::consts::PI).sqrt();
    let declaration_window_revocation_option_value_per_100 = 0.50
        * sqrt_two_over_pi
        * spec.net_after_tax_put_payout_per_100
        * spec.declaration_window_cb_volatility
        * (spec.declaration_window_trading_days as f64 / 242.0).sqrt();
    let put_cancelled_par_million_yuan =
        spec.pre_put_outstanding_par_million_yuan * spec.realized_put_execution_fraction;
    let par = spec.pre_put_outstanding_par_million_yuan;
    let surviving_residual_par_million_yuan =
        cash_products([[par, 1.], [-par, spec.realized_put_execution_fraction]]);
    let float_contraction_multiplier =
        spec.pre_put_outstanding_par_million_yuan / surviving_residual_par_million_yuan.max(1.0);
    let breaches_thirty_million_delisting_floor = surviving_residual_par_million_yuan < 30.0;
    let post_put_scarcity_premium_uplift_per_100 = if breaches_thirty_million_delisting_floor {
        0.0
    } else {
        spec.small_float_scarcity_elasticity * float_contraction_multiplier.ln()
    };
    let expected_post_put_secondary_price_per_100 =
        spec.post_put_fundamental_cb_value_per_100 + post_put_scarcity_premium_uplift_per_100;
    let enters_post_put_mini_float_squeeze_regime = (30.0..=150.0)
        .contains(&surviving_residual_par_million_yuan)
        && spec.realized_put_execution_fraction >= 0.50;
    let report = CbPutDeclarationAndResidualSqueezeReport {
        declaration_window_revocation_option_value_per_100,
        put_cancelled_par_million_yuan,
        surviving_residual_par_million_yuan,
        float_contraction_multiplier,
        post_put_scarcity_premium_uplift_per_100,
        expected_post_put_secondary_price_per_100,
        breaches_thirty_million_delisting_floor,
        enters_post_put_mini_float_squeeze_regime,
    };
    if [
        report.declaration_window_revocation_option_value_per_100,
        report.put_cancelled_par_million_yuan,
        report.surviving_residual_par_million_yuan,
        report.float_contraction_multiplier,
        report.post_put_scarcity_premium_uplift_per_100,
        report.expected_post_put_secondary_price_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb put declaration and residual squeeze spec".to_string(),
        ));
    }
    Ok(report)
}

/// Supplied permanent put cancellation and surviving-float scarcity scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetSpec {
    pub pre_put_outstanding_cb_par_million_yuan: f64,
    pub put_execution_cancellation_fraction: f64,
    pub put_settlement_payout_per_100_yuan: f64,
    pub pre_put_common_shares_million: f64,
    pub controlling_shareholder_ownership_ratio: f64,
    pub pre_reset_conversion_price_yuan: f64,
    pub target_post_reset_conversion_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub baseline_surviving_cb_fair_price_per_100: f64,
    pub micro_float_scarcity_elasticity_per_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetReport {
    pub permanently_cancelled_cb_par_million_yuan: f64,
    pub surviving_unconverted_cb_par_million_yuan: f64,
    pub issuer_put_cash_outflow_million_yuan: f64,
    pub pre_cancellation_reset_controller_dilution_pct: f64,
    pub post_cancellation_reset_controller_dilution_pct: f64,
    pub controller_dilution_relief_from_cancellation_pct: f64,
    pub surviving_float_scarcity_valuation_uplift_per_100: f64,
    pub post_cancellation_surviving_cb_equilibrium_price_per_100: f64,
    pub enters_sub_200m_micro_float_regime: bool,
}

/// Remove put-back par permanently and apply the prescribed dilution/scarcity proxy.
pub fn evaluate_cb_mandatory_put_cancellation_no_resale_and_surviving_float_ratchet(
    spec: &CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetSpec,
) -> Result<CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB mandatory put cancellation no-resale and surviving float ratchet input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.pre_put_outstanding_cb_par_million_yuan,
        spec.put_execution_cancellation_fraction,
        spec.put_settlement_payout_per_100_yuan,
        spec.pre_put_common_shares_million,
        spec.controlling_shareholder_ownership_ratio,
        spec.pre_reset_conversion_price_yuan,
        spec.target_post_reset_conversion_price_yuan,
        spec.current_stock_price_yuan,
        spec.baseline_surviving_cb_fair_price_per_100,
        spec.micro_float_scarcity_elasticity_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=50_000.0).contains(&spec.pre_put_outstanding_cb_par_million_yuan)
        && (0.05..=0.98).contains(&spec.put_execution_cancellation_fraction)
        && (100.0..=110.0).contains(&spec.put_settlement_payout_per_100_yuan)
        && (20.0..=500_000.0).contains(&spec.pre_put_common_shares_million)
        && (0.10..=0.85).contains(&spec.controlling_shareholder_ownership_ratio)
        && (1.0..=500.0).contains(&spec.pre_reset_conversion_price_yuan)
        && (0.5..=500.0).contains(&spec.target_post_reset_conversion_price_yuan)
        && spec.target_post_reset_conversion_price_yuan <= spec.pre_reset_conversion_price_yuan
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (70.0..=200.0).contains(&spec.baseline_surviving_cb_fair_price_per_100)
        && (0.0..=30.0).contains(&spec.micro_float_scarcity_elasticity_per_100);
    if !valid {
        return Err(invalid());
    }
    let permanently_cancelled_cb_par_million_yuan =
        spec.pre_put_outstanding_cb_par_million_yuan * spec.put_execution_cancellation_fraction;
    let surviving_unconverted_cb_par_million_yuan =
        spec.pre_put_outstanding_cb_par_million_yuan - permanently_cancelled_cb_par_million_yuan;
    let issuer_put_cash_outflow_million_yuan = permanently_cancelled_cb_par_million_yuan
        * (spec.put_settlement_payout_per_100_yuan / 100.0);
    let pre_cancel_reset_shares =
        spec.pre_put_outstanding_cb_par_million_yuan / spec.target_post_reset_conversion_price_yuan;
    let post_cancel_reset_shares =
        surviving_unconverted_cb_par_million_yuan / spec.target_post_reset_conversion_price_yuan;
    let controller_shares =
        spec.pre_put_common_shares_million * spec.controlling_shareholder_ownership_ratio;
    let post_reset_stake_without_cancel =
        controller_shares / (spec.pre_put_common_shares_million + pre_cancel_reset_shares);
    let post_reset_stake_with_cancel =
        controller_shares / (spec.pre_put_common_shares_million + post_cancel_reset_shares);
    let pre_cancellation_reset_controller_dilution_pct =
        spec.controlling_shareholder_ownership_ratio - post_reset_stake_without_cancel;
    let post_cancellation_reset_controller_dilution_pct =
        spec.controlling_shareholder_ownership_ratio - post_reset_stake_with_cancel;
    let controller_dilution_relief_from_cancellation_pct =
        (pre_cancellation_reset_controller_dilution_pct
            - post_cancellation_reset_controller_dilution_pct)
            .max(0.0);
    let scarcity_factor = (200.0 / surviving_unconverted_cb_par_million_yuan.max(15.0))
        .ln()
        .max(0.0);
    let surviving_float_scarcity_valuation_uplift_per_100 =
        spec.micro_float_scarcity_elasticity_per_100 * scarcity_factor;
    let post_cancellation_surviving_cb_equilibrium_price_per_100 = spec
        .baseline_surviving_cb_fair_price_per_100
        + surviving_float_scarcity_valuation_uplift_per_100;
    let enters_sub_200m_micro_float_regime = surviving_unconverted_cb_par_million_yuan <= 200.0;
    let report = CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetReport {
        permanently_cancelled_cb_par_million_yuan,
        surviving_unconverted_cb_par_million_yuan,
        issuer_put_cash_outflow_million_yuan,
        pre_cancellation_reset_controller_dilution_pct,
        post_cancellation_reset_controller_dilution_pct,
        controller_dilution_relief_from_cancellation_pct,
        surviving_float_scarcity_valuation_uplift_per_100,
        post_cancellation_surviving_cb_equilibrium_price_per_100,
        enters_sub_200m_micro_float_regime,
    };
    if ![
        report.permanently_cancelled_cb_par_million_yuan,
        report.surviving_unconverted_cb_par_million_yuan,
        report.issuer_put_cash_outflow_million_yuan,
        report.pre_cancellation_reset_controller_dilution_pct,
        report.post_cancellation_reset_controller_dilution_pct,
        report.controller_dilution_relief_from_cancellation_pct,
        report.surviving_float_scarcity_valuation_uplift_per_100,
        report.post_cancellation_surviving_cb_equilibrium_price_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Conditional put declaration, interest-tax and funding-cost scenario inputs.
/// Day counts and withdrawal eligibility are caller assumptions, not venue rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowSpec {
    pub put_clean_price_per_100: f64,
    pub current_year_accrued_interest_per_100: f64,
    pub individual_investor_tax_rate_on_interest: f64,
    pub declaration_window_trading_days: u8,
    pub post_window_settlement_freeze_days: u8,
    pub annualized_funding_opportunity_cost_rate: f64,
    pub pre_declaration_cb_dirty_price_per_100: f64,
    pub intraday_rebound_parity_per_100: f64,
    pub intraday_rebound_cb_market_dirty_price_per_100: f64,
    pub put_execution_handling_fee_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowReport {
    pub gross_put_payout_per_100_yuan: f64,
    pub net_after_tax_put_payout_per_100_yuan: f64,
    pub total_capital_freeze_days: u8,
    pub freeze_window_funding_cost_per_100_yuan: f64,
    pub economic_net_put_proceeds_per_100_yuan: f64,
    pub put_arbitrage_spread_over_pre_declaration_price_yuan: f64,
    pub rebound_exit_advantage_over_put_yuan: f64,
    pub is_put_declaration_withdrawal_optimal: bool,
    /// 1 retains the put, 2 converts, 3 sells the CB; conversion wins exit ties.
    pub optimal_exit_channel_code: u8,
}

impl CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let pre_declaration_cb_dirty_price_per_100 =
            bridge.effective_dirty_price_per_100.clamp(70.0, 200.0);
        let intraday_rebound_parity_per_100 = (bridge.parity_per_100 * 1.06).clamp(30.0, 250.0);
        let intraday_rebound_cb_market_dirty_price_per_100 =
            (pre_declaration_cb_dirty_price_per_100 * 1.03)
                .max(intraday_rebound_parity_per_100)
                .clamp(70.0, 260.0);
        let spec = Self {
            put_clean_price_per_100: 100.0,
            current_year_accrued_interest_per_100: 1.50,
            individual_investor_tax_rate_on_interest: 0.20,
            declaration_window_trading_days: 5,
            post_window_settlement_freeze_days: 3,
            annualized_funding_opportunity_cost_rate: 0.025,
            pre_declaration_cb_dirty_price_per_100,
            intraday_rebound_parity_per_100,
            intraday_rebound_cb_market_dirty_price_per_100,
            put_execution_handling_fee_bps: 0.5,
        };
        let _ = evaluate_cb_put_execution_five_trading_day_declaration_and_freeze_window(&spec)?;
        Ok(spec)
    }
}

/// Apply the supplied 242-day funding convention and compare immediate exits.
/// The payout deducts the handling fee. A tie with the put retains the put.
/// The exit code ranks available alternatives before instructions are sent.
/// The venue resolves simultaneous submissions separately.
pub fn evaluate_cb_put_execution_five_trading_day_declaration_and_freeze_window(
    spec: &CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowSpec,
) -> Result<CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.put_clean_price_per_100,
        spec.current_year_accrued_interest_per_100,
        spec.individual_investor_tax_rate_on_interest,
        spec.annualized_funding_opportunity_cost_rate,
        spec.pre_declaration_cb_dirty_price_per_100,
        spec.intraday_rebound_parity_per_100,
        spec.intraday_rebound_cb_market_dirty_price_per_100,
        spec.put_execution_handling_fee_bps,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put execution declaration and freeze window spec contains non-finite values".into(),
        ));
    }
    if !(95.0..=115.0).contains(&spec.put_clean_price_per_100)
        || !(0.0..=6.0).contains(&spec.current_year_accrued_interest_per_100)
        || !(0.0..=0.30).contains(&spec.individual_investor_tax_rate_on_interest)
        || !(3..=10).contains(&spec.declaration_window_trading_days)
        || !(1..=10).contains(&spec.post_window_settlement_freeze_days)
        || !(0.001..=0.20).contains(&spec.annualized_funding_opportunity_cost_rate)
        || !(50.0..=250.0).contains(&spec.pre_declaration_cb_dirty_price_per_100)
        || !(20.0..=300.0).contains(&spec.intraday_rebound_parity_per_100)
        || !(50.0..=300.0).contains(&spec.intraday_rebound_cb_market_dirty_price_per_100)
        || !(0.0..=20.0).contains(&spec.put_execution_handling_fee_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put execution declaration and freeze window spec failed domain validation".into(),
        ));
    }

    let gross_put_payout_per_100_yuan =
        spec.put_clean_price_per_100 + spec.current_year_accrued_interest_per_100;
    let interest_tax_yuan =
        spec.current_year_accrued_interest_per_100 * spec.individual_investor_tax_rate_on_interest;
    let handling_fee_yuan =
        gross_put_payout_per_100_yuan * (spec.put_execution_handling_fee_bps / 10_000.0);
    let net_after_tax_put_payout_per_100_yuan =
        gross_put_payout_per_100_yuan - interest_tax_yuan - handling_fee_yuan;
    let total_capital_freeze_days = spec
        .declaration_window_trading_days
        .saturating_add(spec.post_window_settlement_freeze_days);
    let freeze_window_funding_cost_per_100_yuan = net_after_tax_put_payout_per_100_yuan
        * spec.annualized_funding_opportunity_cost_rate
        * (f64::from(total_capital_freeze_days) / 242.0);
    let economic_net_put_proceeds_per_100_yuan =
        net_after_tax_put_payout_per_100_yuan - freeze_window_funding_cost_per_100_yuan;
    let put_arbitrage_spread_over_pre_declaration_price_yuan =
        economic_net_put_proceeds_per_100_yuan - spec.pre_declaration_cb_dirty_price_per_100;
    let best_rebound_alternative_yuan = spec
        .intraday_rebound_parity_per_100
        .max(spec.intraday_rebound_cb_market_dirty_price_per_100);
    let rebound_exit_advantage_over_put_yuan =
        best_rebound_alternative_yuan - economic_net_put_proceeds_per_100_yuan;
    let is_put_declaration_withdrawal_optimal = rebound_exit_advantage_over_put_yuan > 0.0;
    let optimal_exit_channel_code = if !is_put_declaration_withdrawal_optimal {
        1
    } else if spec.intraday_rebound_parity_per_100
        >= spec.intraday_rebound_cb_market_dirty_price_per_100
    {
        2
    } else {
        3
    };

    let report = CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowReport {
        gross_put_payout_per_100_yuan,
        net_after_tax_put_payout_per_100_yuan,
        total_capital_freeze_days,
        freeze_window_funding_cost_per_100_yuan,
        economic_net_put_proceeds_per_100_yuan,
        put_arbitrage_spread_over_pre_declaration_price_yuan,
        rebound_exit_advantage_over_put_yuan,
        is_put_declaration_withdrawal_optimal,
        optimal_exit_channel_code,
    };
    let report_fields = [
        report.gross_put_payout_per_100_yuan,
        report.net_after_tax_put_payout_per_100_yuan,
        report.freeze_window_funding_cost_per_100_yuan,
        report.economic_net_put_proceeds_per_100_yuan,
        report.put_arbitrage_spread_over_pre_declaration_price_yuan,
        report.rebound_exit_advantage_over_put_yuan,
    ];
    if !all_finite(&report_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put execution declaration and freeze window report contains non-finite outputs".into(),
        ));
    }
    Ok(report)
}
