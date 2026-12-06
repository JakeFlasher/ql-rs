//! Exchangeable-bond share pledge maintenance and liquidation, CB-vs-EB capital structure arbitrage, and controlling-shareholder equity pledge analytics.

use super::super::common::all_finite;
use super::super::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};

/// Exchangeable-bond share-pledge status buckets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExchangeablePledgeStatus {
    ComfortableAboveInitial,
    NormalMaintenance,
    WarningZone,
    MaintenanceBreachTopUpRequired,
}

/// Inputs for exchangeable-bond pledge coverage and margin analytics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExchangeablePledgeSpec {
    pub pledged_shares: f64,
    pub escrow_cash: f64,
    pub spot_price: f64,
    pub conversion_price: f64,
    pub outstanding_principal: f64,
    pub unpaid_interest_reserve: f64,
    pub initial_coverage_ratio: f64,
    pub warning_coverage_ratio: f64,
    pub maintenance_coverage_ratio: f64,
    pub top_up_target_ratio: f64,
    pub equity_volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub horizon_years: f64,
}

/// Exchangeable-bond pledge coverage report, including deterministic top-up
/// quantities and terminal/first-passage breach probabilities.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExchangeablePledgeReport {
    pub collateral_market_value: f64,
    pub secured_liability_amount: f64,
    pub current_coverage_ratio: f64,
    pub share_exchange_coverage_ratio: f64,
    pub status: ExchangeablePledgeStatus,
    pub warning_trigger_spot: f64,
    pub maintenance_trigger_spot: f64,
    pub required_top_up_cash: f64,
    pub required_top_up_shares: f64,
    pub releasable_excess_shares: f64,
    pub terminal_maintenance_breach_probability: f64,
    pub first_passage_maintenance_breach_probability: f64,
}

/// Evaluate SSE/SZSE exchangeable-bond pledge coverage and maintenance
/// margin top-up requirements.
pub fn evaluate_exchangeable_bond_pledge_coverage(
    spec: &ExchangeablePledgeSpec,
) -> Result<ExchangeablePledgeReport, crate::errors::CcbError> {
    let finite = [
        spec.pledged_shares,
        spec.escrow_cash,
        spec.spot_price,
        spec.conversion_price,
        spec.outstanding_principal,
        spec.unpaid_interest_reserve,
        spec.initial_coverage_ratio,
        spec.warning_coverage_ratio,
        spec.maintenance_coverage_ratio,
        spec.top_up_target_ratio,
        spec.equity_volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.horizon_years,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || spec.pledged_shares <= 0.0
        || spec.escrow_cash < 0.0
        || spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.outstanding_principal <= 0.0
        || spec.unpaid_interest_reserve < 0.0
        || spec.equity_volatility < 0.0
        || spec.horizon_years <= 0.0
        || spec.maintenance_coverage_ratio < 1.0
        || spec.maintenance_coverage_ratio > spec.warning_coverage_ratio
        || spec.warning_coverage_ratio > spec.initial_coverage_ratio
        || spec.top_up_target_ratio < spec.maintenance_coverage_ratio
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "exchangeable pledge inputs are outside their finite domain".into(),
        ));
    }

    let secured_liability_amount = spec.outstanding_principal + spec.unpaid_interest_reserve;
    let collateral_market_value = spec.pledged_shares * spec.spot_price + spec.escrow_cash;
    let current_coverage_ratio = collateral_market_value / secured_liability_amount;
    let required_exchange_shares = spec.outstanding_principal / spec.conversion_price;
    let share_exchange_coverage_ratio = spec.pledged_shares / required_exchange_shares;
    let warning_trigger_spot = ((spec.warning_coverage_ratio * secured_liability_amount
        - spec.escrow_cash)
        / spec.pledged_shares)
        .max(0.0);
    let maintenance_trigger_spot = ((spec.maintenance_coverage_ratio * secured_liability_amount
        - spec.escrow_cash)
        / spec.pledged_shares)
        .max(0.0);
    let status = if current_coverage_ratio >= spec.initial_coverage_ratio {
        ExchangeablePledgeStatus::ComfortableAboveInitial
    } else if current_coverage_ratio >= spec.warning_coverage_ratio {
        ExchangeablePledgeStatus::NormalMaintenance
    } else if current_coverage_ratio >= spec.maintenance_coverage_ratio {
        ExchangeablePledgeStatus::WarningZone
    } else {
        ExchangeablePledgeStatus::MaintenanceBreachTopUpRequired
    };
    let required_top_up_cash = if current_coverage_ratio < spec.maintenance_coverage_ratio {
        (spec.top_up_target_ratio * secured_liability_amount - collateral_market_value).max(0.0)
    } else {
        0.0
    };
    let required_top_up_shares = required_top_up_cash / spec.spot_price;
    let releasable_excess_shares = ((collateral_market_value
        - spec.initial_coverage_ratio * secured_liability_amount)
        / spec.spot_price)
        .max(0.0)
        .min((spec.pledged_shares - required_exchange_shares).max(0.0));

    let (terminal_probability, first_passage_probability) = if maintenance_trigger_spot <= 0.0 {
        (0.0, 0.0)
    } else if spec.equity_volatility == 0.0 {
        let terminal_spot = spec.spot_price
            * ((spec.risk_free_rate - spec.dividend_yield) * spec.horizon_years).exp();
        let terminal = if terminal_spot <= maintenance_trigger_spot {
            1.0
        } else {
            0.0
        };
        let first = if spec.spot_price <= maintenance_trigger_spot || terminal > 0.0 {
            1.0
        } else {
            0.0
        };
        (terminal, first)
    } else {
        let sigma = spec.equity_volatility;
        let sigma_sqrt_t = sigma * spec.horizon_years.sqrt();
        let mu = spec.risk_free_rate - spec.dividend_yield - 0.5 * sigma * sigma;
        let spot_ratio = maintenance_trigger_spot / spec.spot_price;
        let b = if spot_ratio.is_finite() && spot_ratio > 0.0 {
            spot_ratio.ln()
        } else {
            maintenance_trigger_spot.ln() - spec.spot_price.ln()
        };
        let terminal_z = (b - mu * spec.horizon_years) / sigma_sqrt_t;
        let reflected_z = (b + mu * spec.horizon_years) / sigma_sqrt_t;
        let terminal = ql_math::norm_cdf(terminal_z).clamp(0.0, 1.0);
        let reflection_term = {
            let n = ql_math::norm_cdf(reflected_z);
            if n == 0.0 {
                0.0
            } else {
                (2.0 * mu * b / (sigma * sigma) + n.ln()).exp()
            }
        };
        let first = (terminal + reflection_term).clamp(0.0, 1.0);
        let first = if spec.spot_price <= maintenance_trigger_spot {
            1.0
        } else {
            first
        };
        (terminal, first)
    };
    let outputs = [
        collateral_market_value,
        secured_liability_amount,
        current_coverage_ratio,
        share_exchange_coverage_ratio,
        warning_trigger_spot,
        maintenance_trigger_spot,
        required_top_up_cash,
        required_top_up_shares,
        releasable_excess_shares,
        terminal_probability,
        first_passage_probability,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(ExchangeablePledgeReport {
        collateral_market_value,
        secured_liability_amount,
        current_coverage_ratio,
        share_exchange_coverage_ratio,
        status,
        warning_trigger_spot,
        maintenance_trigger_spot,
        required_top_up_cash,
        required_top_up_shares,
        releasable_excess_shares,
        terminal_maintenance_breach_probability: terminal_probability,
        first_passage_maintenance_breach_probability: first_passage_probability,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareholderPledgeResetRescueSpec {
    pub spot_stock_price: f64,
    pub major_shareholder_total_shares_million: f64,
    pub pledged_shares_million: f64,
    pub pledge_loan_principal_million_cny: f64,
    pub warning_line_maintenance_ratio: f64,
    pub liquidation_line_maintenance_ratio: f64,
    pub cb_outstanding_principal_million_cny: f64,
    pub issuer_unrestricted_cash_million_cny: f64,
    pub reset_trigger_is_active: bool,
}

impl CbShareholderPledgeResetRescueSpec {
    /// Validate the core bridge before adding the shareholder's pledge scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        major_shareholder_total_shares_million: f64,
        pledged_shares_million: f64,
        pledge_loan_principal_million_cny: f64,
        warning_line_maintenance_ratio: f64,
        liquidation_line_maintenance_ratio: f64,
        cb_outstanding_principal_million_cny: f64,
        issuer_unrestricted_cash_million_cny: f64,
        reset_trigger_is_active: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            spot_stock_price: ctx.market.spot,
            major_shareholder_total_shares_million,
            pledged_shares_million,
            pledge_loan_principal_million_cny,
            warning_line_maintenance_ratio,
            liquidation_line_maintenance_ratio,
            cb_outstanding_principal_million_cny,
            issuer_unrestricted_cash_million_cny,
            reset_trigger_is_active,
        };
        evaluate_cb_shareholder_pledge_margin_and_reset_rescue(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareholderPledgeResetRescueReport {
    pub shareholder_pledge_ratio: f64,
    pub pledged_collateral_market_value_million_cny: f64,
    pub current_maintenance_coverage_ratio: f64,
    pub warning_line_stock_price: f64,
    pub liquidation_line_stock_price: f64,
    pub distance_to_liquidation_ratio: f64,
    pub is_below_warning_line: bool,
    pub is_below_liquidation_line: bool,
    pub required_cash_margin_cure_to_warning_million_cny: f64,
    pub issuer_cb_cash_shortfall_ratio: f64,
    pub pledge_distress_intensity: f64,
    pub board_reset_rescue_incentive_score: f64,
}

pub fn evaluate_cb_shareholder_pledge_margin_and_reset_rescue(
    spec: &CbShareholderPledgeResetRescueSpec,
) -> Result<CbShareholderPledgeResetRescueReport, crate::errors::CcbError> {
    if !spec.spot_stock_price.is_finite()
        || spec.spot_stock_price <= 0.0
        || !spec.major_shareholder_total_shares_million.is_finite()
        || spec.major_shareholder_total_shares_million <= 0.0
        || !spec.pledged_shares_million.is_finite()
        || !(spec.pledged_shares_million > 0.0
            && spec.pledged_shares_million <= spec.major_shareholder_total_shares_million)
        || !spec.pledge_loan_principal_million_cny.is_finite()
        || spec.pledge_loan_principal_million_cny <= 0.0
        || !spec.warning_line_maintenance_ratio.is_finite()
        || !(spec.warning_line_maintenance_ratio > 1.0
            && spec.warning_line_maintenance_ratio <= 3.0)
        || !spec.liquidation_line_maintenance_ratio.is_finite()
        || !(spec.liquidation_line_maintenance_ratio > 1.0
            && spec.liquidation_line_maintenance_ratio < spec.warning_line_maintenance_ratio)
        || !spec.cb_outstanding_principal_million_cny.is_finite()
        || spec.cb_outstanding_principal_million_cny <= 0.0
        || !spec.issuer_unrestricted_cash_million_cny.is_finite()
        || spec.issuer_unrestricted_cash_million_cny < 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "shareholder pledge and reset-rescue inputs are outside their domains".into(),
        ));
    }

    let shareholder_pledge_ratio =
        spec.pledged_shares_million / spec.major_shareholder_total_shares_million;
    let pledged_collateral_market_value_million_cny =
        spec.spot_stock_price * spec.pledged_shares_million;
    let current_maintenance_coverage_ratio =
        pledged_collateral_market_value_million_cny / spec.pledge_loan_principal_million_cny;
    let warning_line_stock_price = (spec.pledge_loan_principal_million_cny
        * spec.warning_line_maintenance_ratio)
        / spec.pledged_shares_million;
    let liquidation_line_stock_price = (spec.pledge_loan_principal_million_cny
        * spec.liquidation_line_maintenance_ratio)
        / spec.pledged_shares_million;
    let distance_to_liquidation_ratio =
        (spec.spot_stock_price - liquidation_line_stock_price) / spec.spot_stock_price;
    let is_below_warning_line = spec.spot_stock_price < warning_line_stock_price;
    let is_below_liquidation_line = spec.spot_stock_price < liquidation_line_stock_price;
    let required_cash_margin_cure_to_warning_million_cny = ((spec.warning_line_maintenance_ratio
        * spec.pledge_loan_principal_million_cny
        - pledged_collateral_market_value_million_cny)
        / spec.warning_line_maintenance_ratio)
        .max(0.0);
    let issuer_cb_cash_shortfall_ratio = ((spec.cb_outstanding_principal_million_cny
        - spec.issuer_unrestricted_cash_million_cny)
        .max(0.0)
        / spec.cb_outstanding_principal_million_cny)
        .clamp(0.0, 1.0);
    let pledge_distress_intensity = ((spec.warning_line_maintenance_ratio
        - current_maintenance_coverage_ratio)
        / (spec.warning_line_maintenance_ratio - 1.0))
        .clamp(0.0, 1.0);
    let board_reset_rescue_incentive_score = if spec.reset_trigger_is_active {
        (0.45 * shareholder_pledge_ratio
            + 0.35 * pledge_distress_intensity
            + 0.20 * issuer_cb_cash_shortfall_ratio)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    let report = CbShareholderPledgeResetRescueReport {
        shareholder_pledge_ratio,
        pledged_collateral_market_value_million_cny,
        current_maintenance_coverage_ratio,
        warning_line_stock_price,
        liquidation_line_stock_price,
        distance_to_liquidation_ratio,
        is_below_warning_line,
        is_below_liquidation_line,
        required_cash_margin_cure_to_warning_million_cny,
        issuer_cb_cash_shortfall_ratio,
        pledge_distress_intensity,
        board_reset_rescue_incentive_score,
    };
    if [
        report.shareholder_pledge_ratio,
        report.pledged_collateral_market_value_million_cny,
        report.current_maintenance_coverage_ratio,
        report.warning_line_stock_price,
        report.liquidation_line_stock_price,
        report.distance_to_liquidation_ratio,
        report.required_cash_margin_cure_to_warning_million_cny,
        report.issuer_cb_cash_shortfall_ratio,
        report.pledge_distress_intensity,
        report.board_reset_rescue_incentive_score,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "shareholder pledge and reset-rescue result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondShareReductionComparisonSpec {
    pub eb_issue_par_million_yuan: f64,
    pub current_stock_price: f64,
    pub initial_exchange_price: f64,
    pub pledged_shares_million: f64,
    pub contractual_collateral_coverage_floor_ratio: f64,
    pub proposed_downward_reset_exchange_price: f64,
    pub eb_annual_coupon_rate: f64,
    pub comparable_pledge_loan_interest_rate: f64,
    pub expected_holding_years_to_exchange: f64,
    pub direct_block_sale_discount_and_impact_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondShareReductionComparisonReport {
    pub initial_required_exchange_shares_million: f64,
    pub current_collateral_market_value_million_yuan: f64,
    pub current_collateral_coverage_ratio: f64,
    pub min_exchange_price_without_additional_share_topup: f64,
    pub post_reset_required_exchange_shares_million: f64,
    pub additional_shares_topup_required_million: f64,
    pub breaches_collateral_coverage_floor: bool,
    pub coupon_interest_savings_million_yuan: f64,
    pub direct_block_sale_net_proceeds_million_yuan: f64,
    pub eb_exchange_effective_proceeds_million_yuan: f64,
    pub eb_over_direct_block_sale_net_advantage_million_yuan: f64,
    pub effective_exit_premium_over_spot_ratio: f64,
}

pub fn evaluate_cb_exchangeable_bond_pledge_cap_and_share_reduction_advantage(
    spec: &CbExchangeableBondShareReductionComparisonSpec,
) -> Result<CbExchangeableBondShareReductionComparisonReport, crate::errors::CcbError> {
    if !spec.eb_issue_par_million_yuan.is_finite()
        || !(10.0..=50_000.0).contains(&spec.eb_issue_par_million_yuan)
        || spec.eb_issue_par_million_yuan <= 10.0
        || !spec.current_stock_price.is_finite()
        || spec.current_stock_price <= 0.0
        || !spec.initial_exchange_price.is_finite()
        || !(0.5 * spec.current_stock_price..=2.5 * spec.current_stock_price)
            .contains(&spec.initial_exchange_price)
        || !spec.pledged_shares_million.is_finite()
        || spec.pledged_shares_million
            < spec.eb_issue_par_million_yuan / spec.initial_exchange_price
        || !spec.contractual_collateral_coverage_floor_ratio.is_finite()
        || !(1.0..=2.5).contains(&spec.contractual_collateral_coverage_floor_ratio)
        || !spec.proposed_downward_reset_exchange_price.is_finite()
        || spec.proposed_downward_reset_exchange_price <= 0.0
        || spec.proposed_downward_reset_exchange_price > spec.initial_exchange_price
        || !spec.eb_annual_coupon_rate.is_finite()
        || !(0.0..=0.10).contains(&spec.eb_annual_coupon_rate)
        || !spec.comparable_pledge_loan_interest_rate.is_finite()
        || spec.comparable_pledge_loan_interest_rate < spec.eb_annual_coupon_rate
        || spec.comparable_pledge_loan_interest_rate > 0.20
        || !spec.expected_holding_years_to_exchange.is_finite()
        || !(0.25..=5.0).contains(&spec.expected_holding_years_to_exchange)
        || spec.expected_holding_years_to_exchange <= 0.25
        || !spec.direct_block_sale_discount_and_impact_ratio.is_finite()
        || !(0.0..=0.20).contains(&spec.direct_block_sale_discount_and_impact_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable-bond pledge and share-reduction fields are outside their finite domains"
                .into(),
        ));
    }

    let initial_required_exchange_shares_million =
        spec.eb_issue_par_million_yuan / spec.initial_exchange_price;
    let current_collateral_market_value_million_yuan =
        spec.pledged_shares_million * spec.current_stock_price;
    let current_collateral_coverage_ratio =
        current_collateral_market_value_million_yuan / spec.eb_issue_par_million_yuan;
    let min_exchange_price_without_additional_share_topup =
        spec.eb_issue_par_million_yuan / spec.pledged_shares_million;
    let post_reset_required_exchange_shares_million =
        spec.eb_issue_par_million_yuan / spec.proposed_downward_reset_exchange_price;
    let additional_shares_topup_required_million =
        (post_reset_required_exchange_shares_million - spec.pledged_shares_million).max(0.0);
    let breaches_collateral_coverage_floor =
        current_collateral_coverage_ratio < spec.contractual_collateral_coverage_floor_ratio;
    let coupon_interest_savings_million_yuan = spec.eb_issue_par_million_yuan
        * (spec.comparable_pledge_loan_interest_rate - spec.eb_annual_coupon_rate)
        * spec.expected_holding_years_to_exchange;
    let direct_block_sale_net_proceeds_million_yuan = initial_required_exchange_shares_million
        * spec.current_stock_price
        * (1.0 - spec.direct_block_sale_discount_and_impact_ratio);
    let eb_exchange_effective_proceeds_million_yuan =
        spec.eb_issue_par_million_yuan + coupon_interest_savings_million_yuan;
    let eb_over_direct_block_sale_net_advantage_million_yuan =
        eb_exchange_effective_proceeds_million_yuan - direct_block_sale_net_proceeds_million_yuan;
    let effective_exit_premium_over_spot_ratio = (eb_exchange_effective_proceeds_million_yuan
        / (initial_required_exchange_shares_million * spec.current_stock_price))
        - 1.0;

    let report = CbExchangeableBondShareReductionComparisonReport {
        initial_required_exchange_shares_million,
        current_collateral_market_value_million_yuan,
        current_collateral_coverage_ratio,
        min_exchange_price_without_additional_share_topup,
        post_reset_required_exchange_shares_million,
        additional_shares_topup_required_million,
        breaches_collateral_coverage_floor,
        coupon_interest_savings_million_yuan,
        direct_block_sale_net_proceeds_million_yuan,
        eb_exchange_effective_proceeds_million_yuan,
        eb_over_direct_block_sale_net_advantage_million_yuan,
        effective_exit_premium_over_spot_ratio,
    };
    if [
        report.initial_required_exchange_shares_million,
        report.current_collateral_market_value_million_yuan,
        report.current_collateral_coverage_ratio,
        report.min_exchange_price_without_additional_share_topup,
        report.post_reset_required_exchange_shares_million,
        report.additional_shares_topup_required_million,
        report.coupon_interest_savings_million_yuan,
        report.direct_block_sale_net_proceeds_million_yuan,
        report.eb_exchange_effective_proceeds_million_yuan,
        report.eb_over_direct_block_sale_net_advantage_million_yuan,
        report.effective_exit_premium_over_spot_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable-bond pledge and share-reduction result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareholderEquityPledgePressureSpec {
    pub current_stock_price_yuan: f64,
    pub pledge_initial_stock_price_yuan: f64,
    pub initial_loan_to_value_ratio: f64,
    pub warning_collateral_coverage_ratio: f64,
    pub liquidation_collateral_coverage_ratio: f64,
    pub insider_ownership_fraction: f64,
    pub pledged_fraction_of_insider_shares: f64,
    pub cb_outstanding_to_market_cap_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareholderEquityPledgePressureReport {
    pub loan_per_pledged_share_yuan: f64,
    pub current_collateral_coverage_ratio: f64,
    pub warning_trigger_stock_price_yuan: f64,
    pub liquidation_trigger_stock_price_yuan: f64,
    pub distance_to_liquidation_drawdown_fraction: f64,
    pub pledged_share_fraction_of_total_equity: f64,
    pub downward_reset_urgency_score: f64,
    pub pledge_distress_regime_code: u8,
}

pub fn evaluate_cb_shareholder_equity_pledge_margin_call_and_reset_urgency(
    spec: &CbShareholderEquityPledgePressureSpec,
) -> Result<CbShareholderEquityPledgePressureReport, crate::errors::CcbError> {
    let valid = spec.current_stock_price_yuan.is_finite()
        && spec.pledge_initial_stock_price_yuan.is_finite()
        && spec.initial_loan_to_value_ratio.is_finite()
        && spec.warning_collateral_coverage_ratio.is_finite()
        && spec.liquidation_collateral_coverage_ratio.is_finite()
        && spec.insider_ownership_fraction.is_finite()
        && spec.pledged_fraction_of_insider_shares.is_finite()
        && spec.cb_outstanding_to_market_cap_ratio.is_finite()
        && spec.current_stock_price_yuan > 1.0
        && spec.current_stock_price_yuan <= 1_000.0
        && spec.pledge_initial_stock_price_yuan > 1.0
        && spec.pledge_initial_stock_price_yuan <= 1_000.0
        && (0.20..=0.70).contains(&spec.initial_loan_to_value_ratio)
        && (1.35..=1.80).contains(&spec.warning_collateral_coverage_ratio)
        && (1.15..=1.50).contains(&spec.liquidation_collateral_coverage_ratio)
        && spec.liquidation_collateral_coverage_ratio < spec.warning_collateral_coverage_ratio
        && (0.05..=0.85).contains(&spec.insider_ownership_fraction)
        && (0.05..=1.0).contains(&spec.pledged_fraction_of_insider_shares)
        && (0.01..=0.50).contains(&spec.cb_outstanding_to_market_cap_ratio);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB shareholder equity-pledge pressure input is invalid".into(),
        ));
    }

    let loan_per_pledged_share_yuan =
        spec.pledge_initial_stock_price_yuan * spec.initial_loan_to_value_ratio;
    let current_collateral_coverage_ratio =
        spec.current_stock_price_yuan / loan_per_pledged_share_yuan;
    let warning_trigger_stock_price_yuan =
        loan_per_pledged_share_yuan * spec.warning_collateral_coverage_ratio;
    let liquidation_trigger_stock_price_yuan =
        loan_per_pledged_share_yuan * spec.liquidation_collateral_coverage_ratio;
    let distance_to_liquidation_drawdown_fraction = ((spec.current_stock_price_yuan
        - liquidation_trigger_stock_price_yuan)
        / spec.current_stock_price_yuan)
        .max(0.0);
    let pledged_share_fraction_of_total_equity =
        spec.insider_ownership_fraction * spec.pledged_fraction_of_insider_shares;
    let coverage_shortfall = ((spec.warning_collateral_coverage_ratio
        - current_collateral_coverage_ratio)
        / (spec.warning_collateral_coverage_ratio - spec.liquidation_collateral_coverage_ratio))
        .clamp(0.0, 1.5);
    let downward_reset_urgency_score = (0.50 * spec.pledged_fraction_of_insider_shares
        + 0.30 * coverage_shortfall
        + 0.20 * (spec.cb_outstanding_to_market_cap_ratio / 0.25).min(1.0))
    .clamp(0.0, 1.0);
    let pledge_distress_regime_code =
        if spec.current_stock_price_yuan <= liquidation_trigger_stock_price_yuan {
            3
        } else if spec.current_stock_price_yuan <= warning_trigger_stock_price_yuan {
            2
        } else {
            1
        };
    let report = CbShareholderEquityPledgePressureReport {
        loan_per_pledged_share_yuan,
        current_collateral_coverage_ratio,
        warning_trigger_stock_price_yuan,
        liquidation_trigger_stock_price_yuan,
        distance_to_liquidation_drawdown_fraction,
        pledged_share_fraction_of_total_equity,
        downward_reset_urgency_score,
        pledge_distress_regime_code,
    };
    let numeric_fields = [
        report.loan_per_pledged_share_yuan,
        report.current_collateral_coverage_ratio,
        report.warning_trigger_stock_price_yuan,
        report.liquidation_trigger_stock_price_yuan,
        report.distance_to_liquidation_drawdown_fraction,
        report.pledged_share_fraction_of_total_equity,
        report.downward_reset_urgency_score,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB shareholder equity-pledge pressure result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbVsExchangeableBondRelativeValueSpec {
    pub underlying_stock_price_yuan: f64,
    pub eb_market_price_yuan: f64,
    pub eb_exchange_price_yuan: f64,
    pub eb_pure_bond_floor_yuan: f64,
    pub eb_pledged_shares_to_full_exchange_shares_ratio: f64,
    pub eb_issuer_pre_exchange_ownership_fraction: f64,
    pub eb_full_exchange_ownership_dilution_to_issuer: f64,
    pub eb_issuer_minimum_control_ownership_floor: f64,
    pub sibling_cb_market_price_yuan: f64,
    pub sibling_cb_conversion_price_yuan: f64,
    pub sibling_cb_total_equity_dilution_fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbVsExchangeableBondRelativeValueReport {
    pub eb_exchange_parity_100: f64,
    pub eb_exchange_premium_rate: f64,
    pub eb_pledge_collateral_coverage_ratio: f64,
    pub eb_issuer_post_exchange_ownership_fraction: f64,
    pub does_full_eb_exchange_breach_control_floor: bool,
    pub sibling_cb_dilution_adjusted_parity_100: f64,
    pub sibling_cb_effective_conversion_premium_rate: f64,
    pub cb_minus_eb_effective_premium_spread_bps: f64,
    pub is_eb_cheaper_on_dilution_adjusted_basis: bool,
}

pub fn evaluate_cb_vs_exchangeable_bond_collateral_and_relative_value(
    spec: &CbVsExchangeableBondRelativeValueSpec,
) -> Result<CbVsExchangeableBondRelativeValueReport, crate::errors::CcbError> {
    let valid = [
        spec.underlying_stock_price_yuan,
        spec.eb_market_price_yuan,
        spec.eb_exchange_price_yuan,
        spec.eb_pure_bond_floor_yuan,
        spec.eb_pledged_shares_to_full_exchange_shares_ratio,
        spec.eb_issuer_pre_exchange_ownership_fraction,
        spec.eb_full_exchange_ownership_dilution_to_issuer,
        spec.eb_issuer_minimum_control_ownership_floor,
        spec.sibling_cb_market_price_yuan,
        spec.sibling_cb_conversion_price_yuan,
        spec.sibling_cb_total_equity_dilution_fraction,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.underlying_stock_price_yuan > 1.0
        && spec.underlying_stock_price_yuan <= 1_000.0
        && (60.0..=300.0).contains(&spec.eb_market_price_yuan)
        && spec.eb_exchange_price_yuan > 1.0
        && spec.eb_exchange_price_yuan <= 1_000.0
        && (50.0..=130.0).contains(&spec.eb_pure_bond_floor_yuan)
        && spec.eb_pure_bond_floor_yuan <= spec.eb_market_price_yuan
        && (1.0..=3.0).contains(&spec.eb_pledged_shares_to_full_exchange_shares_ratio)
        && (0.05..=0.85).contains(&spec.eb_issuer_pre_exchange_ownership_fraction)
        && (0.005..=0.40).contains(&spec.eb_full_exchange_ownership_dilution_to_issuer)
        && spec.eb_full_exchange_ownership_dilution_to_issuer
            < spec.eb_issuer_pre_exchange_ownership_fraction
        && (0.0..=0.70).contains(&spec.eb_issuer_minimum_control_ownership_floor)
        && (60.0..=300.0).contains(&spec.sibling_cb_market_price_yuan)
        && spec.sibling_cb_conversion_price_yuan > 1.0
        && spec.sibling_cb_conversion_price_yuan <= 1_000.0
        && (0.005..=0.40).contains(&spec.sibling_cb_total_equity_dilution_fraction);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB versus exchangeable bond relative-value input is invalid".into(),
        ));
    }

    let eb_exchange_parity_100 =
        100.0 * spec.underlying_stock_price_yuan / spec.eb_exchange_price_yuan;
    let eb_exchange_premium_rate =
        (spec.eb_market_price_yuan - eb_exchange_parity_100) / eb_exchange_parity_100;
    let eb_pledge_collateral_coverage_ratio =
        spec.eb_pledged_shares_to_full_exchange_shares_ratio * (eb_exchange_parity_100 / 100.0);
    let eb_issuer_post_exchange_ownership_fraction = spec.eb_issuer_pre_exchange_ownership_fraction
        - spec.eb_full_exchange_ownership_dilution_to_issuer;
    let does_full_eb_exchange_breach_control_floor =
        eb_issuer_post_exchange_ownership_fraction < spec.eb_issuer_minimum_control_ownership_floor;
    let raw_cb_parity_100 =
        100.0 * spec.underlying_stock_price_yuan / spec.sibling_cb_conversion_price_yuan;
    let sibling_cb_dilution_adjusted_parity_100 =
        raw_cb_parity_100 / (1.0 + spec.sibling_cb_total_equity_dilution_fraction);
    let sibling_cb_effective_conversion_premium_rate = (spec.sibling_cb_market_price_yuan
        - sibling_cb_dilution_adjusted_parity_100)
        / sibling_cb_dilution_adjusted_parity_100;
    let cb_minus_eb_effective_premium_spread_bps =
        10_000.0 * (sibling_cb_effective_conversion_premium_rate - eb_exchange_premium_rate);
    let report = CbVsExchangeableBondRelativeValueReport {
        eb_exchange_parity_100,
        eb_exchange_premium_rate,
        eb_pledge_collateral_coverage_ratio,
        eb_issuer_post_exchange_ownership_fraction,
        does_full_eb_exchange_breach_control_floor,
        sibling_cb_dilution_adjusted_parity_100,
        sibling_cb_effective_conversion_premium_rate,
        cb_minus_eb_effective_premium_spread_bps,
        is_eb_cheaper_on_dilution_adjusted_basis: cb_minus_eb_effective_premium_spread_bps > 1e-6,
    };
    let numeric_fields = [
        report.eb_exchange_parity_100,
        report.eb_exchange_premium_rate,
        report.eb_pledge_collateral_coverage_ratio,
        report.eb_issuer_post_exchange_ownership_fraction,
        report.sibling_cb_dilution_adjusted_parity_100,
        report.sibling_cb_effective_conversion_premium_rate,
        report.cb_minus_eb_effective_premium_spread_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB versus exchangeable bond relative-value result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Two-tier collateral maintenance inputs for an exchangeable bond (EB).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondCollateralMaintenanceSpec {
    pub outstanding_eb_principal_million_yuan: f64,
    pub unpaid_accrued_interest_million_yuan: f64,
    pub pledged_shares_million: f64,
    pub current_underlying_stock_price_yuan: f64,
    pub additional_cash_collateral_million_yuan: f64,
    pub warning_maintenance_ratio: f64,
    pub replenishment_trigger_ratio: f64,
    pub target_post_replenishment_ratio: f64,
    pub excess_release_threshold_ratio: f64,
}

impl CbExchangeableBondCollateralMaintenanceSpec {
    /// Resolve principal and spot while retaining the two-tier maintenance schema.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        unpaid_accrued_interest_million_yuan: f64,
        pledged_shares_million: f64,
        additional_cash_collateral_million_yuan: f64,
        warning_maintenance_ratio: f64,
        replenishment_trigger_ratio: f64,
        target_post_replenishment_ratio: f64,
        excess_release_threshold_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _ = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            outstanding_eb_principal_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 50_000.0),
            unpaid_accrued_interest_million_yuan,
            pledged_shares_million,
            current_underlying_stock_price_yuan: ctx.market.spot.clamp(1.0, 500.0),
            additional_cash_collateral_million_yuan,
            warning_maintenance_ratio,
            replenishment_trigger_ratio,
            target_post_replenishment_ratio,
            excess_release_threshold_ratio,
        };
        let _ = evaluate_cb_exchangeable_bond_collateral_maintenance_and_release(&spec)?;
        Ok(spec)
    }
}

/// Maintenance, replenishment, and excess-release actions for an exchangeable
/// bond collateral pool.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondCollateralMaintenanceReport {
    pub total_secured_obligation_million_yuan: f64,
    pub total_collateral_market_value_million_yuan: f64,
    pub current_collateral_maintenance_ratio: f64,
    pub is_below_warning_line: bool,
    pub is_replenishment_triggered: bool,
    pub required_top_up_collateral_million_yuan: f64,
    pub required_top_up_shares_million: f64,
    pub releasable_excess_shares_million: f64,
}

/// Evaluate warning-line replenishment and above-threshold excess collateral
/// release for a two-tier exchangeable-bond collateral arrangement.
pub fn evaluate_cb_exchangeable_bond_collateral_maintenance_and_release(
    spec: &CbExchangeableBondCollateralMaintenanceSpec,
) -> Result<CbExchangeableBondCollateralMaintenanceReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_eb_principal_million_yuan,
        spec.unpaid_accrued_interest_million_yuan,
        spec.pledged_shares_million,
        spec.current_underlying_stock_price_yuan,
        spec.additional_cash_collateral_million_yuan,
        spec.warning_maintenance_ratio,
        spec.replenishment_trigger_ratio,
        spec.target_post_replenishment_ratio,
        spec.excess_release_threshold_ratio,
    ];
    let valid = all_finite(&finite_fields)
        && (10.0..=50_000.0).contains(&spec.outstanding_eb_principal_million_yuan)
        && (0.0..=5_000.0).contains(&spec.unpaid_accrued_interest_million_yuan)
        && (1.0..=10_000.0).contains(&spec.pledged_shares_million)
        && (1.0..=500.0).contains(&spec.current_underlying_stock_price_yuan)
        && (0.0..=10_000.0).contains(&spec.additional_cash_collateral_million_yuan)
        && (1.05..=2.00).contains(&spec.replenishment_trigger_ratio)
        && (1.10..=2.20).contains(&spec.warning_maintenance_ratio)
        && spec.warning_maintenance_ratio >= spec.replenishment_trigger_ratio
        && (1.15..=2.50).contains(&spec.target_post_replenishment_ratio)
        && spec.target_post_replenishment_ratio >= spec.warning_maintenance_ratio
        && (1.30..=3.00).contains(&spec.excess_release_threshold_ratio)
        && spec.excess_release_threshold_ratio > spec.target_post_replenishment_ratio;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable-bond collateral maintenance input is invalid".into(),
        ));
    }

    let total_secured_obligation_million_yuan =
        spec.outstanding_eb_principal_million_yuan + spec.unpaid_accrued_interest_million_yuan;
    let total_collateral_market_value_million_yuan = spec.pledged_shares_million
        * spec.current_underlying_stock_price_yuan
        + spec.additional_cash_collateral_million_yuan;
    let current_collateral_maintenance_ratio =
        total_collateral_market_value_million_yuan / total_secured_obligation_million_yuan;
    let is_below_warning_line =
        current_collateral_maintenance_ratio < spec.warning_maintenance_ratio;
    let is_replenishment_triggered =
        current_collateral_maintenance_ratio < spec.replenishment_trigger_ratio;
    let required_top_up_collateral_million_yuan = if is_replenishment_triggered {
        (spec.target_post_replenishment_ratio * total_secured_obligation_million_yuan
            - total_collateral_market_value_million_yuan)
            .max(0.0)
    } else {
        0.0
    };
    let required_top_up_shares_million =
        required_top_up_collateral_million_yuan / spec.current_underlying_stock_price_yuan;
    let releasable_excess_value_million_yuan = (total_collateral_market_value_million_yuan
        - spec.excess_release_threshold_ratio * total_secured_obligation_million_yuan)
        .max(0.0);
    let releasable_excess_shares_million = (releasable_excess_value_million_yuan
        / spec.current_underlying_stock_price_yuan)
        .min(spec.pledged_shares_million);
    let report = CbExchangeableBondCollateralMaintenanceReport {
        total_secured_obligation_million_yuan,
        total_collateral_market_value_million_yuan,
        current_collateral_maintenance_ratio,
        is_below_warning_line,
        is_replenishment_triggered,
        required_top_up_collateral_million_yuan,
        required_top_up_shares_million,
        releasable_excess_shares_million,
    };
    let numeric_fields = [
        report.total_secured_obligation_million_yuan,
        report.total_collateral_market_value_million_yuan,
        report.current_collateral_maintenance_ratio,
        report.required_top_up_collateral_million_yuan,
        report.required_top_up_shares_million,
        report.releasable_excess_shares_million,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable-bond collateral maintenance result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderPledgeResetGameSpec {
    pub total_common_shares_million: f64,
    pub controller_ownership_fraction: f64,
    pub controller_pledged_share_fraction_of_holdings: f64,
    pub controller_pledge_loan_balance_million_yuan: f64,
    pub broker_margin_call_coverage_ratio: f64,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub proposed_reset_conversion_price_yuan: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub minimum_control_retention_ownership_floor: f64,
}

impl CbControllingShareholderPledgeResetGameSpec {
    /// Combine current contract terms with caller-supplied ownership and pledge assumptions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        total_common_shares_million: f64,
        controller_ownership_fraction: f64,
        controller_pledged_share_fraction_of_holdings: f64,
        controller_pledge_loan_balance_million_yuan: f64,
        broker_margin_call_coverage_ratio: f64,
        proposed_reset_conversion_price_yuan: f64,
        minimum_control_retention_ownership_floor: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            total_common_shares_million,
            controller_ownership_fraction,
            controller_pledged_share_fraction_of_holdings,
            controller_pledge_loan_balance_million_yuan,
            broker_margin_call_coverage_ratio,
            current_stock_price_yuan: ctx.market.spot,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            proposed_reset_conversion_price_yuan,
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 50_000.0),
            minimum_control_retention_ownership_floor,
        };
        evaluate_cb_controlling_shareholder_pledge_and_reset_game(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderPledgeResetGameReport {
    pub controller_pledged_shares_million: f64,
    pub current_pledge_collateral_coverage_ratio: f64,
    pub margin_call_trigger_stock_price_yuan: f64,
    pub stock_distance_to_margin_call_pct: f64,
    pub pre_reset_full_conversion_controller_stake: f64,
    pub post_reset_full_conversion_controller_stake: f64,
    pub additional_controller_dilution_from_reset: f64,
    pub minimum_conversion_price_preserving_control_yuan: f64,
    pub is_forced_reset_incentive_aligned_and_control_safe: bool,
}

pub fn evaluate_cb_controlling_shareholder_pledge_and_reset_game(
    spec: &CbControllingShareholderPledgeResetGameSpec,
) -> Result<CbControllingShareholderPledgeResetGameReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.total_common_shares_million,
        spec.controller_ownership_fraction,
        spec.controller_pledged_share_fraction_of_holdings,
        spec.controller_pledge_loan_balance_million_yuan,
        spec.broker_margin_call_coverage_ratio,
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.proposed_reset_conversion_price_yuan,
        spec.outstanding_cb_par_million_yuan,
        spec.minimum_control_retention_ownership_floor,
    ];
    let valid = all_finite(&finite_fields)
        && (10.0..=500_000.0).contains(&spec.total_common_shares_million)
        && (0.10..=0.90).contains(&spec.controller_ownership_fraction)
        && (0.05..=1.0).contains(&spec.controller_pledged_share_fraction_of_holdings)
        && (5.0..=100_000.0).contains(&spec.controller_pledge_loan_balance_million_yuan)
        && (1.10..=2.00).contains(&spec.broker_margin_call_coverage_ratio)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (0.5..=500.0).contains(&spec.current_conversion_price_yuan)
        && (0.5..=500.0).contains(&spec.proposed_reset_conversion_price_yuan)
        && spec.proposed_reset_conversion_price_yuan <= spec.current_conversion_price_yuan
        && (10.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (0.05..=0.75).contains(&spec.minimum_control_retention_ownership_floor)
        && spec.minimum_control_retention_ownership_floor < spec.controller_ownership_fraction;
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb controlling shareholder pledge reset game spec".to_string(),
        ));
    }

    let controller_pledged_shares_million = spec.total_common_shares_million
        * spec.controller_ownership_fraction
        * spec.controller_pledged_share_fraction_of_holdings;
    let current_pledge_collateral_coverage_ratio = (controller_pledged_shares_million
        * spec.current_stock_price_yuan)
        / spec.controller_pledge_loan_balance_million_yuan;
    let margin_call_trigger_stock_price_yuan = (spec.controller_pledge_loan_balance_million_yuan
        * spec.broker_margin_call_coverage_ratio)
        / controller_pledged_shares_million;
    let stock_distance_to_margin_call_pct = (spec.current_stock_price_yuan
        - margin_call_trigger_stock_price_yuan)
        / spec.current_stock_price_yuan;
    let pre_reset_new_shares =
        spec.outstanding_cb_par_million_yuan / spec.current_conversion_price_yuan;
    let post_reset_new_shares =
        spec.outstanding_cb_par_million_yuan / spec.proposed_reset_conversion_price_yuan;
    let controller_shares = spec.total_common_shares_million * spec.controller_ownership_fraction;
    let pre_reset_full_conversion_controller_stake =
        controller_shares / (spec.total_common_shares_million + pre_reset_new_shares);
    let post_reset_full_conversion_controller_stake =
        controller_shares / (spec.total_common_shares_million + post_reset_new_shares);
    let additional_controller_dilution_from_reset =
        pre_reset_full_conversion_controller_stake - post_reset_full_conversion_controller_stake;
    let minimum_conversion_price_preserving_control_yuan = (spec.outstanding_cb_par_million_yuan
        * spec.minimum_control_retention_ownership_floor)
        / (spec.total_common_shares_million
            * (spec.controller_ownership_fraction
                - spec.minimum_control_retention_ownership_floor)
                .max(1e-4));
    let report = CbControllingShareholderPledgeResetGameReport {
        controller_pledged_shares_million,
        current_pledge_collateral_coverage_ratio,
        margin_call_trigger_stock_price_yuan,
        stock_distance_to_margin_call_pct,
        pre_reset_full_conversion_controller_stake,
        post_reset_full_conversion_controller_stake,
        additional_controller_dilution_from_reset,
        minimum_conversion_price_preserving_control_yuan,
        is_forced_reset_incentive_aligned_and_control_safe: current_pledge_collateral_coverage_ratio
            < 1.80
            && post_reset_full_conversion_controller_stake
                >= spec.minimum_control_retention_ownership_floor
            && spec.proposed_reset_conversion_price_yuan < spec.current_conversion_price_yuan,
    };
    let numeric_fields = [
        report.controller_pledged_shares_million,
        report.current_pledge_collateral_coverage_ratio,
        report.margin_call_trigger_stock_price_yuan,
        report.stock_distance_to_margin_call_pct,
        report.pre_reset_full_conversion_controller_stake,
        report.post_reset_full_conversion_controller_stake,
        report.additional_controller_dilution_from_reset,
        report.minimum_conversion_price_preserving_control_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb controlling shareholder pledge reset game spec".to_string(),
        ));
    }
    Ok(report)
}

/// Same-underlying CB new-share dilution versus EB existing pledged-share exchange.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDualInstrumentCbVsEbArbitrageSpec {
    pub underlying_stock_price_yuan: f64,
    pub cb_dirty_price_per_100: f64,
    pub cb_conversion_price_yuan: f64,
    pub cb_bond_floor_per_100: f64,
    pub cb_outstanding_par_million_yuan: f64,
    pub eb_dirty_price_per_100: f64,
    pub eb_exchange_price_yuan: f64,
    pub eb_bond_floor_per_100: f64,
    pub listed_company_total_shares_million: f64,
    pub round_trip_pair_execution_cost_bps: f64,
}

impl CbDualInstrumentCbVsEbArbitrageSpec {
    /// Bridge prices and floor using the existing resolved-principal proxy
    /// convention. The core state holds per-unit principal, not issue-level
    /// million-yuan par; replace the explicit outstanding par with issue data.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        eb_dirty_price_per_100: f64,
        eb_exchange_price_yuan: f64,
        eb_bond_floor_per_100: f64,
        listed_company_total_shares_million: f64,
        round_trip_pair_execution_cost_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            underlying_stock_price_yuan: ctx.market.spot,
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            cb_conversion_price_yuan,
            cb_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 120.0),
            cb_outstanding_par_million_yuan: ctx.contract.state.outstanding_principal.max(10.0),
            eb_dirty_price_per_100,
            eb_exchange_price_yuan,
            eb_bond_floor_per_100,
            listed_company_total_shares_million,
            round_trip_pair_execution_cost_bps,
        };
        let _ = evaluate_cb_dual_instrument_cb_vs_eb_capital_structure_arbitrage(&spec)?;
        Ok(spec)
    }
}

/// Dilution-adjusted premium spread, parity hedge, and friction-net relative value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDualInstrumentCbVsEbArbitrageReport {
    pub cb_undiluted_parity_per_100: f64,
    pub cb_dilution_adjusted_parity_per_100: f64,
    pub eb_non_dilutive_parity_per_100: f64,
    pub cb_effective_conversion_premium_rate: f64,
    pub eb_effective_exchange_premium_rate: f64,
    pub cb_minus_eb_premium_spread_bps: f64,
    pub bond_floor_cushion_differential_per_100: f64,
    pub parity_neutral_eb_to_cb_hedge_ratio: f64,
    pub net_capital_structure_arbitrage_edge_bps: f64,
    pub recommends_long_eb_short_cb_convergence: bool,
}

/// Compare a listed-company CB with a shareholder EB on the same A-share.
/// Only CB conversion adds shares; EB exchange transfers existing pledged
/// shares. The directional flag is a premium-convergence screen, not a claim
/// that borrow, credit, collateral, or contractual risks are eliminated.
pub fn evaluate_cb_dual_instrument_cb_vs_eb_capital_structure_arbitrage(
    spec: &CbDualInstrumentCbVsEbArbitrageSpec,
) -> Result<CbDualInstrumentCbVsEbArbitrageReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.underlying_stock_price_yuan,
        spec.cb_dirty_price_per_100,
        spec.cb_conversion_price_yuan,
        spec.cb_bond_floor_per_100,
        spec.cb_outstanding_par_million_yuan,
        spec.eb_dirty_price_per_100,
        spec.eb_exchange_price_yuan,
        spec.eb_bond_floor_per_100,
        spec.listed_company_total_shares_million,
        spec.round_trip_pair_execution_cost_bps,
    ];
    let valid = all_finite(&finite_fields)
        && (0.5..=500.0).contains(&spec.underlying_stock_price_yuan)
        && (50.0..=300.0).contains(&spec.cb_dirty_price_per_100)
        && (0.5..=500.0).contains(&spec.cb_conversion_price_yuan)
        && (40.0..=130.0).contains(&spec.cb_bond_floor_per_100)
        && (10.0..=50_000.0).contains(&spec.cb_outstanding_par_million_yuan)
        && (50.0..=300.0).contains(&spec.eb_dirty_price_per_100)
        && (0.5..=500.0).contains(&spec.eb_exchange_price_yuan)
        && (40.0..=130.0).contains(&spec.eb_bond_floor_per_100)
        && (10.0..=500_000.0).contains(&spec.listed_company_total_shares_million)
        && (0.0..=300.0).contains(&spec.round_trip_pair_execution_cost_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb dual instrument cb vs eb arbitrage spec".to_string(),
        ));
    }

    let cb_new_shares_million =
        spec.cb_outstanding_par_million_yuan / spec.cb_conversion_price_yuan;
    let cb_dilution_ratio = cb_new_shares_million / spec.listed_company_total_shares_million;
    let cb_undiluted_parity_per_100 =
        (100.0 / spec.cb_conversion_price_yuan) * spec.underlying_stock_price_yuan;
    let cb_dilution_adjusted_parity_per_100 =
        cb_undiluted_parity_per_100 / (1.0 + cb_dilution_ratio);
    let eb_non_dilutive_parity_per_100 =
        (100.0 / spec.eb_exchange_price_yuan) * spec.underlying_stock_price_yuan;
    let cb_effective_conversion_premium_rate = (spec.cb_dirty_price_per_100
        - cb_dilution_adjusted_parity_per_100)
        / cb_dilution_adjusted_parity_per_100;
    let eb_effective_exchange_premium_rate = (spec.eb_dirty_price_per_100
        - eb_non_dilutive_parity_per_100)
        / eb_non_dilutive_parity_per_100;
    let cb_minus_eb_premium_spread_bps =
        (cb_effective_conversion_premium_rate - eb_effective_exchange_premium_rate) * 10_000.0;
    let bond_floor_cushion_differential_per_100 =
        spec.eb_bond_floor_per_100 - spec.cb_bond_floor_per_100;
    let parity_neutral_eb_to_cb_hedge_ratio =
        cb_dilution_adjusted_parity_per_100 / eb_non_dilutive_parity_per_100;
    let net_capital_structure_arbitrage_edge_bps =
        (cb_minus_eb_premium_spread_bps.abs() - spec.round_trip_pair_execution_cost_bps).max(0.0);
    let recommends_long_eb_short_cb_convergence =
        cb_minus_eb_premium_spread_bps > spec.round_trip_pair_execution_cost_bps;
    if [
        cb_undiluted_parity_per_100,
        cb_dilution_adjusted_parity_per_100,
        eb_non_dilutive_parity_per_100,
        cb_effective_conversion_premium_rate,
        eb_effective_exchange_premium_rate,
        cb_minus_eb_premium_spread_bps,
        bond_floor_cushion_differential_per_100,
        parity_neutral_eb_to_cb_hedge_ratio,
        net_capital_structure_arbitrage_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb dual instrument cb vs eb arbitrage spec".to_string(),
        ));
    }
    Ok(CbDualInstrumentCbVsEbArbitrageReport {
        cb_undiluted_parity_per_100,
        cb_dilution_adjusted_parity_per_100,
        eb_non_dilutive_parity_per_100,
        cb_effective_conversion_premium_rate,
        eb_effective_exchange_premium_rate,
        cb_minus_eb_premium_spread_bps,
        bond_floor_cushion_differential_per_100,
        parity_neutral_eb_to_cb_hedge_ratio,
        net_capital_structure_arbitrage_edge_bps,
        recommends_long_eb_short_cb_convergence,
    })
}

/// Reset-vote counterfactuals with CB-holder abstention and pledge pressure.
/// Minority opposition enters the eligible pool, not an additional legal veto.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainSpec {
    pub controlling_shareholder_equity_stake_ratio: f64,
    pub controlling_shareholder_still_holds_cb: bool,
    pub non_controlling_cb_holder_equity_stake_ratio: f64,
    pub minority_non_cb_shareholder_turnout_ratio: f64,
    pub minority_shareholder_opposition_rate_ratio: f64,
    pub controlling_shareholder_pledged_shares_collateral_coverage_ratio: f64,
    pub pledge_margin_call_liquidation_line_ratio: f64,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub proposed_reset_conversion_price_yuan: f64,
    /// Validated scenario quote; the prescribed urgency score uses parity uplift.
    pub pre_reset_cb_dirty_price_per_100: f64,
}

impl CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainSpec {
    /// Construct a validated reset-vote and pledge-pressure scenario.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let current_stock_price_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let proposed_reset_conversion_price_yuan = (current_conversion_price_yuan * 0.82)
            .max(current_stock_price_yuan * 1.02)
            .min(current_conversion_price_yuan)
            .clamp(0.5, 500.0);
        let spec = Self {
            controlling_shareholder_equity_stake_ratio: 0.34,
            controlling_shareholder_still_holds_cb: true,
            non_controlling_cb_holder_equity_stake_ratio: 0.08,
            minority_non_cb_shareholder_turnout_ratio: 0.28,
            minority_shareholder_opposition_rate_ratio: 0.38,
            controlling_shareholder_pledged_shares_collateral_coverage_ratio: 1.32,
            pledge_margin_call_liquidation_line_ratio: 1.35,
            current_stock_price_yuan,
            current_conversion_price_yuan,
            proposed_reset_conversion_price_yuan,
            pre_reset_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(60.0, 220.0),
        };
        let _ = evaluate_cb_related_party_transaction_abstention_and_controlling_shareholder_reset_pledge_chain(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainReport {
    pub eligible_voting_equity_pool_if_abstaining_ratio: f64,
    pub eligible_voting_equity_pool_if_cb_cleared_ratio: f64,
    pub approval_share_under_mandatory_abstention_ratio: f64,
    pub approval_share_if_controlling_clears_cb_first_ratio: f64,
    pub passes_two_thirds_supermajority_under_current_holdings: bool,
    pub passes_two_thirds_supermajority_if_cb_cleared: bool,
    pub is_pledge_margin_call_breached: bool,
    pub parity_uplift_from_reset_per_100_yuan: f64,
    pub controlling_shareholder_reset_urgency_score: f64,
}

pub fn evaluate_cb_related_party_transaction_abstention_and_controlling_shareholder_reset_pledge_chain(
    spec: &CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainSpec,
) -> Result<
    CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.controlling_shareholder_equity_stake_ratio,
        spec.non_controlling_cb_holder_equity_stake_ratio,
        spec.minority_non_cb_shareholder_turnout_ratio,
        spec.minority_shareholder_opposition_rate_ratio,
        spec.controlling_shareholder_pledged_shares_collateral_coverage_ratio,
        spec.pledge_margin_call_liquidation_line_ratio,
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.proposed_reset_conversion_price_yuan,
        spec.pre_reset_cb_dirty_price_per_100,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "related party abstention and reset pledge chain spec contains non-finite values"
                .into(),
        ));
    }
    if !(0.05..=0.80).contains(&spec.controlling_shareholder_equity_stake_ratio)
        || !(0.0..=0.30).contains(&spec.non_controlling_cb_holder_equity_stake_ratio)
        || spec.controlling_shareholder_equity_stake_ratio
            + spec.non_controlling_cb_holder_equity_stake_ratio
            >= 0.95
        || !(0.05..=1.0).contains(&spec.minority_non_cb_shareholder_turnout_ratio)
        || !(0.0..=1.0).contains(&spec.minority_shareholder_opposition_rate_ratio)
        || !(0.80..=4.00)
            .contains(&spec.controlling_shareholder_pledged_shares_collateral_coverage_ratio)
        || !(1.10..=2.00).contains(&spec.pledge_margin_call_liquidation_line_ratio)
        || !(0.5..=500.0).contains(&spec.current_stock_price_yuan)
        || !(0.5..=500.0).contains(&spec.current_conversion_price_yuan)
        || !(0.5..=spec.current_conversion_price_yuan)
            .contains(&spec.proposed_reset_conversion_price_yuan)
        || !(50.0..=250.0).contains(&spec.pre_reset_cb_dirty_price_per_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "related party abstention and reset pledge chain spec failed domain validation".into(),
        ));
    }

    let minority_non_cb_pool = (1.0
        - spec.controlling_shareholder_equity_stake_ratio
        - spec.non_controlling_cb_holder_equity_stake_ratio)
        .max(0.01);
    let attending_minority_votes =
        minority_non_cb_pool * spec.minority_non_cb_shareholder_turnout_ratio;
    let supporting_minority_votes =
        attending_minority_votes * (1.0 - spec.minority_shareholder_opposition_rate_ratio);
    let eligible_voting_equity_pool_if_abstaining_ratio = attending_minority_votes;
    let eligible_voting_equity_pool_if_cb_cleared_ratio =
        spec.controlling_shareholder_equity_stake_ratio + attending_minority_votes;
    let approval_share_under_mandatory_abstention_ratio =
        1.0 - spec.minority_shareholder_opposition_rate_ratio;
    let approval_share_if_controlling_clears_cb_first_ratio =
        (spec.controlling_shareholder_equity_stake_ratio + supporting_minority_votes)
            / eligible_voting_equity_pool_if_cb_cleared_ratio;
    let effective_current_approval_ratio = if spec.controlling_shareholder_still_holds_cb {
        approval_share_under_mandatory_abstention_ratio
    } else {
        approval_share_if_controlling_clears_cb_first_ratio
    };
    let supermajority_threshold = 2.0 / 3.0;
    let passes_two_thirds_supermajority_under_current_holdings =
        effective_current_approval_ratio >= supermajority_threshold;
    let passes_two_thirds_supermajority_if_cb_cleared =
        approval_share_if_controlling_clears_cb_first_ratio >= supermajority_threshold;
    let is_pledge_margin_call_breached = spec
        .controlling_shareholder_pledged_shares_collateral_coverage_ratio
        <= spec.pledge_margin_call_liquidation_line_ratio;
    let pre_reset_parity =
        (100.0 / spec.current_conversion_price_yuan) * spec.current_stock_price_yuan;
    let post_reset_parity =
        (100.0 / spec.proposed_reset_conversion_price_yuan) * spec.current_stock_price_yuan;
    let parity_uplift_from_reset_per_100_yuan = (post_reset_parity - pre_reset_parity).max(0.0);
    let pledge_shortfall_ratio = ((spec.pledge_margin_call_liquidation_line_ratio
        - spec.controlling_shareholder_pledged_shares_collateral_coverage_ratio)
        / spec.pledge_margin_call_liquidation_line_ratio)
        .clamp(0.0, 1.0);
    let controlling_shareholder_reset_urgency_score = (0.60 * pledge_shortfall_ratio
        + 0.40 * (parity_uplift_from_reset_per_100_yuan / 100.0).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);

    let report =
        CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainReport {
            eligible_voting_equity_pool_if_abstaining_ratio,
            eligible_voting_equity_pool_if_cb_cleared_ratio,
            approval_share_under_mandatory_abstention_ratio,
            approval_share_if_controlling_clears_cb_first_ratio,
            passes_two_thirds_supermajority_under_current_holdings,
            passes_two_thirds_supermajority_if_cb_cleared,
            is_pledge_margin_call_breached,
            parity_uplift_from_reset_per_100_yuan,
            controlling_shareholder_reset_urgency_score,
        };
    let report_fields = [
        report.eligible_voting_equity_pool_if_abstaining_ratio,
        report.eligible_voting_equity_pool_if_cb_cleared_ratio,
        report.approval_share_under_mandatory_abstention_ratio,
        report.approval_share_if_controlling_clears_cb_first_ratio,
        report.parity_uplift_from_reset_per_100_yuan,
        report.controlling_shareholder_reset_urgency_score,
    ];
    if !all_finite(&report_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "related party abstention and reset pledge chain report contains non-finite outputs"
                .into(),
        ));
    }
    Ok(report)
}

/// Trust-account EB collateral and shareholder top-up capacity scenario.
/// Warning, mandatory and target ratios are supplied covenant assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerSpec {
    pub outstanding_eb_principal_and_interest_million_yuan: f64,
    pub pledged_shares_in_trust_account_million: f64,
    pub cash_collateral_in_trust_account_million_yuan: f64,
    pub current_underlying_stock_price_yuan: f64,
    pub current_exchange_price_yuan: f64,
    pub shareholder_unencumbered_free_shares_million: f64,
    pub shareholder_available_cash_million_yuan: f64,
    pub warning_coverage_ratio_threshold: f64,
    pub mandatory_top_up_coverage_ratio_threshold: f64,
    pub post_top_up_target_coverage_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerReport {
    pub current_collateral_market_value_million_yuan: f64,
    pub current_maintenance_coverage_ratio: f64,
    pub collateral_top_up_shortfall_million_yuan: f64,
    pub required_additional_pledged_shares_million: f64,
    pub unencumbered_share_top_up_sufficiency_ratio: f64,
    pub cash_plus_share_total_top_up_capacity_million_yuan: f64,
    pub forced_exchange_price_downward_reset_target_yuan: f64,
    pub forced_collateral_liquidation_hazard_score: f64,
    pub top_up_breach_or_forced_exchange_reset_imminent: bool,
}

impl CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let outstanding_eb_principal_and_interest_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(50.0, 10_000.0);
        let current_underlying_stock_price_yuan = ctx.market.spot.clamp(2.0, 250.0);
        let pledged_shares_in_trust_account_million =
            ((outstanding_eb_principal_and_interest_million_yuan * 1.24)
                / current_underlying_stock_price_yuan)
                .clamp(2.0, 5_000.0);
        let spec = Self {
            outstanding_eb_principal_and_interest_million_yuan,
            current_underlying_stock_price_yuan,
            current_exchange_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date)
                .clamp(2.5, 280.0),
            pledged_shares_in_trust_account_million,
            cash_collateral_in_trust_account_million_yuan: 15.0,
            shareholder_unencumbered_free_shares_million: (pledged_shares_in_trust_account_million
                * 0.12)
                .clamp(0.5, 1_000.0),
            shareholder_available_cash_million_yuan: 40.0,
            warning_coverage_ratio_threshold: 1.50,
            mandatory_top_up_coverage_ratio_threshold: 1.30,
            post_top_up_target_coverage_ratio: 1.50,
        };
        let _ =
            evaluate_cb_exchangeable_bond_pledged_share_maintenance_coverage_and_top_up_trigger(
                &spec,
            )?;
        Ok(spec)
    }
}

/// Compute the mandatory-breach top-up and capped liquidation score. The warning
/// ratio is validated but does not independently trigger a top-up in this model;
/// the reset target is indicative, not an assertion of contractual reset rights.
pub fn evaluate_cb_exchangeable_bond_pledged_share_maintenance_coverage_and_top_up_trigger(
    spec: &CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerSpec,
) -> Result<
    CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.outstanding_eb_principal_and_interest_million_yuan,
        spec.pledged_shares_in_trust_account_million,
        spec.cash_collateral_in_trust_account_million_yuan,
        spec.current_underlying_stock_price_yuan,
        spec.current_exchange_price_yuan,
        spec.shareholder_unencumbered_free_shares_million,
        spec.shareholder_available_cash_million_yuan,
        spec.warning_coverage_ratio_threshold,
        spec.mandatory_top_up_coverage_ratio_threshold,
        spec.post_top_up_target_coverage_ratio,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "all exchangeable bond pledged share coverage inputs must be finite".into(),
        ));
    }
    if !(10.0..=50_000.0).contains(&spec.outstanding_eb_principal_and_interest_million_yuan)
        || !(1.0..=10_000.0).contains(&spec.pledged_shares_in_trust_account_million)
        || !(0.0..=10_000.0).contains(&spec.cash_collateral_in_trust_account_million_yuan)
        || !(1.0..=300.0).contains(&spec.current_underlying_stock_price_yuan)
        || !(1.0..=350.0).contains(&spec.current_exchange_price_yuan)
        || !(0.0..=10_000.0).contains(&spec.shareholder_unencumbered_free_shares_million)
        || !(0.0..=20_000.0).contains(&spec.shareholder_available_cash_million_yuan)
        || !(1.10..=2.00).contains(&spec.mandatory_top_up_coverage_ratio_threshold)
        || !(spec.mandatory_top_up_coverage_ratio_threshold..=2.50)
            .contains(&spec.warning_coverage_ratio_threshold)
        || !(spec.mandatory_top_up_coverage_ratio_threshold..=2.50)
            .contains(&spec.post_top_up_target_coverage_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable bond pledged share coverage inputs failed domain validation".into(),
        ));
    }

    let current_collateral_market_value_million_yuan = spec.pledged_shares_in_trust_account_million
        * spec.current_underlying_stock_price_yuan
        + spec.cash_collateral_in_trust_account_million_yuan;
    let current_maintenance_coverage_ratio = current_collateral_market_value_million_yuan
        / spec.outstanding_eb_principal_and_interest_million_yuan;
    let collateral_top_up_shortfall_million_yuan =
        if current_maintenance_coverage_ratio < spec.mandatory_top_up_coverage_ratio_threshold {
            (spec.post_top_up_target_coverage_ratio
                * spec.outstanding_eb_principal_and_interest_million_yuan
                - current_collateral_market_value_million_yuan)
                .max(0.0)
        } else {
            0.0
        };
    let required_additional_pledged_shares_million =
        collateral_top_up_shortfall_million_yuan / spec.current_underlying_stock_price_yuan;
    let unencumbered_share_top_up_sufficiency_ratio =
        if required_additional_pledged_shares_million > 1e-6 {
            (spec.shareholder_unencumbered_free_shares_million
                / required_additional_pledged_shares_million)
                .clamp(0.0, 10.0)
        } else {
            10.0
        };
    let cash_plus_share_total_top_up_capacity_million_yuan = spec
        .shareholder_unencumbered_free_shares_million
        * spec.current_underlying_stock_price_yuan
        + spec.shareholder_available_cash_million_yuan;
    let forced_exchange_price_downward_reset_target_yuan =
        (spec.current_underlying_stock_price_yuan * 1.03).min(spec.current_exchange_price_yuan);
    let coverage_deficit = (spec.mandatory_top_up_coverage_ratio_threshold
        - current_maintenance_coverage_ratio)
        .max(0.0);
    let capacity_deficit_ratio = if collateral_top_up_shortfall_million_yuan > 1e-6 {
        ((collateral_top_up_shortfall_million_yuan
            - cash_plus_share_total_top_up_capacity_million_yuan)
            / collateral_top_up_shortfall_million_yuan)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    let forced_collateral_liquidation_hazard_score =
        (coverage_deficit * 1.8 + capacity_deficit_ratio * 0.65).clamp(0.0, 1.0);
    let top_up_breach_or_forced_exchange_reset_imminent = current_maintenance_coverage_ratio
        < spec.mandatory_top_up_coverage_ratio_threshold
        || forced_collateral_liquidation_hazard_score >= 0.35;

    let report = CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerReport {
        current_collateral_market_value_million_yuan,
        current_maintenance_coverage_ratio,
        collateral_top_up_shortfall_million_yuan,
        required_additional_pledged_shares_million,
        unencumbered_share_top_up_sufficiency_ratio,
        cash_plus_share_total_top_up_capacity_million_yuan,
        forced_exchange_price_downward_reset_target_yuan,
        forced_collateral_liquidation_hazard_score,
        top_up_breach_or_forced_exchange_reset_imminent,
    };
    if [
        report.current_collateral_market_value_million_yuan,
        report.current_maintenance_coverage_ratio,
        report.collateral_top_up_shortfall_million_yuan,
        report.required_additional_pledged_shares_million,
        report.unencumbered_share_top_up_sufficiency_ratio,
        report.cash_plus_share_total_top_up_capacity_million_yuan,
        report.forced_exchange_price_downward_reset_target_yuan,
        report.forced_collateral_liquidation_hazard_score,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite output in evaluate_cb_exchangeable_bond_pledged_share_maintenance_coverage_and_top_up_trigger".into(),
        ));
    }
    Ok(report)
}

/// Trust-collateral maintenance scenario. The optional disposal cap is an input
/// assumption, not a determination of a shareholder's regulatory eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationSpec {
    pub eb_claim_principal_and_interest_million_yuan: f64,
    pub pledged_trust_shares_million: f64,
    pub unencumbered_shareholder_shares_million: f64,
    pub total_company_shares_million: f64,
    pub current_stock_spot_price_yuan: f64,
    pub maintenance_top_up_coverage_ratio: f64,
    pub forced_liquidation_coverage_ratio: f64,
    pub disposal_fire_sale_discount_rate: f64,
    pub subject_to_csrc_90day_three_pct_disposal_cap: bool,
}

impl CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pledged_trust_shares_million: f64,
        unencumbered_shareholder_shares_million: f64,
        total_company_shares_million: f64,
        maintenance_top_up_coverage_ratio: f64,
        forced_liquidation_coverage_ratio: f64,
        disposal_fire_sale_discount_rate: f64,
        subject_to_csrc_90day_three_pct_disposal_cap: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let claim_factor = (100.0 + bridge.accrued_interest_per_100.max(0.0)) / 100.0;
        let spec = Self {
            eb_claim_principal_and_interest_million_yuan: (ctx
                .contract
                .state
                .outstanding_principal
                * claim_factor)
                .clamp(10.0, 50_000.0),
            pledged_trust_shares_million,
            unencumbered_shareholder_shares_million,
            total_company_shares_million,
            current_stock_spot_price_yuan: ctx.market.spot,
            maintenance_top_up_coverage_ratio,
            forced_liquidation_coverage_ratio,
            disposal_fire_sale_discount_rate,
            subject_to_csrc_90day_three_pct_disposal_cap,
        };
        evaluate_cb_exchangeable_bond_trust_pledge_maintenance_and_forced_liquidation(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationReport {
    pub current_trust_collateral_value_million_yuan: f64,
    pub pre_cure_collateral_coverage_ratio: f64,
    pub required_top_up_shares_million: f64,
    pub post_cure_collateral_coverage_ratio: f64,
    pub triggers_trustee_forced_liquidation: bool,
    pub immediate_90day_disposable_shares_million: f64,
    pub immediate_90day_disposal_proceeds_million_yuan: f64,
    pub total_collateral_liquidation_value_million_yuan: f64,
    pub residual_parent_deficiency_claim_million_yuan: f64,
    pub implied_collateral_recovery_per_100_claim: f64,
}

/// Apply the available-share cure before checking liquidation. Disposal and
/// recovery values are hypothetical even when liquidation is not triggered;
/// full collateral recovery is distinct from the immediate 90-day proceeds.
pub fn evaluate_cb_exchangeable_bond_trust_pledge_maintenance_and_forced_liquidation(
    spec: &CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationSpec,
) -> Result<
    CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB exchangeable bond trust pledge maintenance and forced liquidation input is invalid"
                .into(),
        )
    };
    if [
        spec.eb_claim_principal_and_interest_million_yuan,
        spec.pledged_trust_shares_million,
        spec.unencumbered_shareholder_shares_million,
        spec.total_company_shares_million,
        spec.current_stock_spot_price_yuan,
        spec.maintenance_top_up_coverage_ratio,
        spec.forced_liquidation_coverage_ratio,
        spec.disposal_fire_sale_discount_rate,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.eb_claim_principal_and_interest_million_yuan <= 0.0
        || spec.eb_claim_principal_and_interest_million_yuan > 50_000.0
        || spec.pledged_trust_shares_million <= 0.0
        || spec.pledged_trust_shares_million > 50_000.0
        || !(0.0..=50_000.0).contains(&spec.unencumbered_shareholder_shares_million)
        || spec.total_company_shares_million
            < spec.pledged_trust_shares_million + spec.unencumbered_shareholder_shares_million
        || spec.current_stock_spot_price_yuan <= 0.0
        || spec.current_stock_spot_price_yuan > 2_000.0
        || !(1.05..=2.00).contains(&spec.maintenance_top_up_coverage_ratio)
        || !(0.90..spec.maintenance_top_up_coverage_ratio)
            .contains(&spec.forced_liquidation_coverage_ratio)
        || !(0.0..=0.35).contains(&spec.disposal_fire_sale_discount_rate)
    {
        return Err(invalid());
    }
    let current_trust_collateral_value_million_yuan =
        spec.pledged_trust_shares_million * spec.current_stock_spot_price_yuan;
    let pre_cure_collateral_coverage_ratio = current_trust_collateral_value_million_yuan
        / spec.eb_claim_principal_and_interest_million_yuan;
    let target_collateral_value =
        spec.eb_claim_principal_and_interest_million_yuan * spec.maintenance_top_up_coverage_ratio;
    let required_top_up_shares_million =
        (target_collateral_value - current_trust_collateral_value_million_yuan).max(0.0)
            / spec.current_stock_spot_price_yuan;
    let actual_top_up_shares =
        required_top_up_shares_million.min(spec.unencumbered_shareholder_shares_million);
    let total_post_cure_shares = spec.pledged_trust_shares_million + actual_top_up_shares;
    let post_cure_collateral_value = total_post_cure_shares * spec.current_stock_spot_price_yuan;
    let post_cure_collateral_coverage_ratio =
        post_cure_collateral_value / spec.eb_claim_principal_and_interest_million_yuan;
    let triggers_trustee_forced_liquidation =
        post_cure_collateral_coverage_ratio < spec.forced_liquidation_coverage_ratio - 1e-12;
    let immediate_90day_disposable_shares_million =
        if spec.subject_to_csrc_90day_three_pct_disposal_cap {
            total_post_cure_shares.min(0.03 * spec.total_company_shares_million)
        } else {
            total_post_cure_shares
        };
    let net_liquidation_price =
        spec.current_stock_spot_price_yuan * (1.0 - spec.disposal_fire_sale_discount_rate);
    let immediate_90day_disposal_proceeds_million_yuan =
        immediate_90day_disposable_shares_million * net_liquidation_price;
    let total_collateral_liquidation_value_million_yuan =
        total_post_cure_shares * net_liquidation_price;
    let residual_parent_deficiency_claim_million_yuan = (spec
        .eb_claim_principal_and_interest_million_yuan
        - total_collateral_liquidation_value_million_yuan)
        .max(0.0);
    let implied_collateral_recovery_per_100_claim = (100.0
        * total_collateral_liquidation_value_million_yuan
        / spec.eb_claim_principal_and_interest_million_yuan)
        .clamp(0.0, 100.0);
    let report = CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationReport {
        current_trust_collateral_value_million_yuan,
        pre_cure_collateral_coverage_ratio,
        required_top_up_shares_million,
        post_cure_collateral_coverage_ratio,
        triggers_trustee_forced_liquidation,
        immediate_90day_disposable_shares_million,
        immediate_90day_disposal_proceeds_million_yuan,
        total_collateral_liquidation_value_million_yuan,
        residual_parent_deficiency_claim_million_yuan,
        implied_collateral_recovery_per_100_claim,
    };
    if [
        report.current_trust_collateral_value_million_yuan,
        report.pre_cure_collateral_coverage_ratio,
        report.required_top_up_shares_million,
        report.post_cure_collateral_coverage_ratio,
        report.immediate_90day_disposable_shares_million,
        report.immediate_90day_disposal_proceeds_million_yuan,
        report.total_collateral_liquidation_value_million_yuan,
        report.residual_parent_deficiency_claim_million_yuan,
        report.implied_collateral_recovery_per_100_claim,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied judicial-auction scenarios and option decay during a control freeze.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderJudicialFreezeAuctionAndResetParalysisSpec {
    pub controller_frozen_share_of_holdings: f64,
    pub auction_reserve_discount_to_ma20: f64,
    pub freeze_resolution_horizon_years: f64,
    pub judicial_auction_clearing_probability: f64,
    pub distressed_bond_floor_per_100: f64,
    pub white_knight_rerated_bond_floor_per_100: f64,
    pub unparalyzed_reset_and_call_option_per_100: f64,
    pub failed_auction_secondary_haircut_rate: f64,
    pub current_cb_market_price_per_100: f64,
    pub option_time_decay_rate_during_freeze: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderJudicialFreezeAuctionAndResetParalysisReport {
    pub triggers_mandatory_control_instability_alert: bool,
    pub board_reset_paralysis_survival_factor: f64,
    pub post_auction_success_cb_value_per_100: f64,
    pub post_auction_failure_cb_value_per_100: f64,
    pub white_knight_credit_floor_uplift_per_100: f64,
    pub reset_paralysis_option_value_loss_per_100: f64,
    pub probability_weighted_expected_cb_value_per_100: f64,
    pub distressed_control_change_expected_return_pct: f64,
}

pub fn evaluate_cb_controlling_shareholder_judicial_freeze_auction_and_reset_paralysis(
    spec: &CbControllingShareholderJudicialFreezeAuctionAndResetParalysisSpec,
) -> Result<
    CbControllingShareholderJudicialFreezeAuctionAndResetParalysisReport,
    crate::errors::CcbError,
> {
    if [
        spec.controller_frozen_share_of_holdings,
        spec.auction_reserve_discount_to_ma20,
        spec.freeze_resolution_horizon_years,
        spec.judicial_auction_clearing_probability,
        spec.distressed_bond_floor_per_100,
        spec.white_knight_rerated_bond_floor_per_100,
        spec.unparalyzed_reset_and_call_option_per_100,
        spec.failed_auction_secondary_haircut_rate,
        spec.current_cb_market_price_per_100,
        spec.option_time_decay_rate_during_freeze,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(0.10..=1.0).contains(&spec.controller_frozen_share_of_holdings)
        || !(0.10..=0.44).contains(&spec.auction_reserve_discount_to_ma20)
        || !(0.10..=3.0).contains(&spec.freeze_resolution_horizon_years)
        || !(0.05..=0.95).contains(&spec.judicial_auction_clearing_probability)
        || !(40.0..=105.0).contains(&spec.distressed_bond_floor_per_100)
        || !(spec.distressed_bond_floor_per_100..=125.0)
            .contains(&spec.white_knight_rerated_bond_floor_per_100)
        || !(2.0..=60.0).contains(&spec.unparalyzed_reset_and_call_option_per_100)
        || !(0.05..=0.40).contains(&spec.failed_auction_secondary_haircut_rate)
        || !(40.0..=200.0).contains(&spec.current_cb_market_price_per_100)
        || !(0.05..=0.80).contains(&spec.option_time_decay_rate_during_freeze)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid controlling-shareholder judicial freeze and auction inputs".into(),
        ));
    }
    let triggers_mandatory_control_instability_alert = spec.controller_frozen_share_of_holdings
        >= 0.50
        || spec.auction_reserve_discount_to_ma20 >= 0.20;
    let board_reset_paralysis_survival_factor = (-spec.option_time_decay_rate_during_freeze
        * spec.freeze_resolution_horizon_years
        * spec.controller_frozen_share_of_holdings)
        .exp();
    let reset_paralysis_option_value_loss_per_100 = spec.unparalyzed_reset_and_call_option_per_100
        * (1.0 - board_reset_paralysis_survival_factor);
    let white_knight_credit_floor_uplift_per_100 =
        spec.white_knight_rerated_bond_floor_per_100 - spec.distressed_bond_floor_per_100;
    let post_auction_success_cb_value_per_100 = spec.white_knight_rerated_bond_floor_per_100
        + spec.unparalyzed_reset_and_call_option_per_100 * board_reset_paralysis_survival_factor;
    let post_auction_failure_cb_value_per_100 = spec.distressed_bond_floor_per_100
        * (1.0 - spec.failed_auction_secondary_haircut_rate)
        + 0.25
            * spec.unparalyzed_reset_and_call_option_per_100
            * board_reset_paralysis_survival_factor;
    let probability_weighted_expected_cb_value_per_100 = spec.judicial_auction_clearing_probability
        * post_auction_success_cb_value_per_100
        + (1.0 - spec.judicial_auction_clearing_probability)
            * post_auction_failure_cb_value_per_100;
    let distressed_control_change_expected_return_pct =
        probability_weighted_expected_cb_value_per_100 / spec.current_cb_market_price_per_100 - 1.0;
    Ok(
        CbControllingShareholderJudicialFreezeAuctionAndResetParalysisReport {
            triggers_mandatory_control_instability_alert,
            board_reset_paralysis_survival_factor,
            post_auction_success_cb_value_per_100,
            post_auction_failure_cb_value_per_100,
            white_knight_credit_floor_uplift_per_100,
            reset_paralysis_option_value_loss_per_100,
            probability_weighted_expected_cb_value_per_100,
            distressed_control_change_expected_return_pct,
        },
    )
}
