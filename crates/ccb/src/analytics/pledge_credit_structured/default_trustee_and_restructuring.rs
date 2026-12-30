//! Sub-par credit distress triage, default restructuring and bankruptcy waterfalls, SPC collective claims, and bondholder trustee enforcement analytics.

use super::super::common::all_finite;
use super::super::{
    CbAnalyticsContext, accrued_interest_per_100, evaluate_cb_unified_contract_analytics_bridge,
};
use ql_ad::ScaledJetCoeff;
use ql_math::scaled_math::{log_ratio, mul_ratio, scaled_exp, scaled_exp_m1, scaled_ln_1p};
use serde::{Deserialize, Serialize};

/// Resolution routes observed in distressed Chinese convertible-bond cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChineseCbDefaultResolutionPath {
    SmallInvestorPriorityPayoff,
    MaturityExtensionInstallments,
    CourtReorganizationCashStockTrust,
    DelistedOtcLiquidation,
}

/// Inputs for the substantive default and restructuring waterfall.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChineseCbDefaultRestructuringSpec {
    pub holding_par_amount: f64,
    pub unpaid_accrued_per_100: f64,
    pub distressed_discount_rate: f64,
    pub small_holder_cap_par: f64,
    pub extension_years: Vec<f64>,
    pub extension_principal_weights: Vec<f64>,
    pub extension_coupon_rate: f64,
    pub reorg_immediate_cash_cap_par: f64,
    pub reorg_stock_allocation_fraction: f64,
    pub reorg_administrative_transfer_price: f64,
    pub current_stock_price: f64,
    pub reorg_trust_recovery_rate: f64,
    pub enterprise_liquidation_value: f64,
    pub priority_and_secured_claims: f64,
    pub total_unsecured_pari_passu_claims: f64,
    pub path_probabilities: [f64; 4],
}

/// Present-value and recovery outputs for all four resolution routes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChineseCbDefaultRestructuringReport {
    pub total_claim_amount: f64,
    pub small_investor_priority_pv: f64,
    pub small_investor_recovery_rate: f64,
    pub maturity_extension_pv: f64,
    pub maturity_extension_recovery_rate: f64,
    pub court_reorganization_pv: f64,
    pub court_reorganization_recovery_rate: f64,
    pub delisted_liquidation_pv: f64,
    pub delisted_liquidation_recovery_rate: f64,
    pub expected_recovery_pv: f64,
    pub expected_recovery_per_100_par: f64,
    /// Hypothetical gain if each split receives a fresh positive cap.
    /// A plan can instead aggregate the creditor's accounts.
    pub small_account_split_arbitrage_gain: f64,
    pub dominant_resolution_path: ChineseCbDefaultResolutionPath,
}

/// Evaluate priority payoff, extension, court reorganisation, and delisted
/// OTC liquidation recoveries for a distressed Chinese convertible bond.
pub fn evaluate_chinese_cb_default_and_restructuring(
    spec: &ChineseCbDefaultRestructuringSpec,
) -> Result<ChineseCbDefaultRestructuringReport, crate::errors::CcbError> {
    let scalar_inputs = [
        spec.holding_par_amount,
        spec.unpaid_accrued_per_100,
        spec.distressed_discount_rate,
        spec.small_holder_cap_par,
        spec.extension_coupon_rate,
        spec.reorg_immediate_cash_cap_par,
        spec.reorg_stock_allocation_fraction,
        spec.reorg_administrative_transfer_price,
        spec.current_stock_price,
        spec.reorg_trust_recovery_rate,
        spec.enterprise_liquidation_value,
        spec.priority_and_secured_claims,
        spec.total_unsecured_pari_passu_claims,
    ];
    if !all_finite(&scalar_inputs)
        || !all_finite(&spec.extension_years)
        || spec
            .extension_principal_weights
            .iter()
            .any(|value| !value.is_finite())
        || spec
            .path_probabilities
            .iter()
            .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "Chinese CB restructuring inputs must be finite".into(),
        ));
    }
    if spec.holding_par_amount <= 0.0
        || spec.unpaid_accrued_per_100 < 0.0
        || spec.distressed_discount_rate <= 0.0
        || spec.small_holder_cap_par < 0.0
        || spec.extension_years.is_empty()
        || spec.extension_years.len() != spec.extension_principal_weights.len()
        || spec.extension_years.iter().any(|value| *value <= 0.0)
        || spec
            .extension_years
            .windows(2)
            .any(|window| window[1] <= window[0])
        || spec
            .extension_principal_weights
            .iter()
            .any(|value| *value < 0.0)
        || (spec.extension_principal_weights.iter().sum::<f64>() - 1.0).abs() > 1e-9
        || spec.extension_coupon_rate < 0.0
        || spec.reorg_immediate_cash_cap_par < 0.0
        || !(0.0..=1.0).contains(&spec.reorg_stock_allocation_fraction)
        || spec.reorg_administrative_transfer_price <= 0.0
        || spec.current_stock_price <= 0.0
        || !(0.0..=1.0).contains(&spec.reorg_trust_recovery_rate)
        || spec.enterprise_liquidation_value < 0.0
        || spec.priority_and_secured_claims < 0.0
        || spec.total_unsecured_pari_passu_claims <= 0.0
        || spec
            .path_probabilities
            .iter()
            .any(|probability| !(0.0..=1.0).contains(probability))
        || (spec.path_probabilities.iter().sum::<f64>() - 1.0).abs() > 1e-9
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "Chinese CB restructuring inputs are outside their domain".into(),
        ));
    }

    let claim_multiplier = 1.0 + spec.unpaid_accrued_per_100 / 100.0;
    let total_claim_amount = spec.holding_par_amount * claim_multiplier;
    let wide = ScaledJetCoeff::from_f64;
    let mut previous_time = 0.;
    let mut paid = 0.0_f64;
    let mut extension = ScaledJetCoeff::ZERO;
    let mut shortfall = ScaledJetCoeff::ZERO;
    for (&time, &weight) in spec
        .extension_years
        .iter()
        .zip(&spec.extension_principal_weights)
    {
        let remaining = (1. - paid).max(0.);
        let principal = weight.min(remaining);
        let coupon = wide(remaining) * spec.extension_coupon_rate * (time - previous_time);
        let exponent = -wide(spec.distressed_discount_rate) * time;
        let df = scaled_exp(exponent);
        extension = extension + (wide(principal) + coupon) * df;
        // Keep the discount even when the reported value rounds to par.
        shortfall = shortfall - scaled_exp_m1(exponent) * principal - coupon * df;
        previous_time = time;
        paid += principal;
    }
    let ext_unit_recovery = extension.to_f64();
    let maturity_extension_pv = (extension * total_claim_amount).to_f64();

    let priority_par = spec.holding_par_amount.min(spec.small_holder_cap_par);
    let excess_claim = (spec.holding_par_amount - priority_par) * claim_multiplier;
    let small_investor_priority_pv =
        priority_par * claim_multiplier + (extension * excess_claim).to_f64();
    let small_investor_recovery_rate = small_investor_priority_pv / total_claim_amount;
    let small_account_split_arbitrage_gain = if priority_par == 0. {
        0.
    } else {
        ((shortfall + wide((1. - paid).max(0.))) * excess_claim)
            .to_f64()
            .max(0.)
    };

    let cash_par = spec
        .holding_par_amount
        .min(spec.reorg_immediate_cash_cap_par);
    let immediate_cash_claim = cash_par * claim_multiplier;
    let residual_claim = wide(spec.holding_par_amount - cash_par) * claim_multiplier;
    let stock_pv =
        (residual_claim * spec.reorg_stock_allocation_fraction * spec.current_stock_price
            / spec.reorg_administrative_transfer_price)
            .to_f64();
    let year_df = scaled_exp(-wide(spec.distressed_discount_rate));
    let trust_pv = (residual_claim
        * (1. - spec.reorg_stock_allocation_fraction)
        * spec.reorg_trust_recovery_rate
        * year_df)
        .to_f64();
    let court_reorganization_pv = immediate_cash_claim + stock_pv + trust_pv;
    let court_reorganization_recovery_rate = court_reorganization_pv / total_claim_amount;

    let unsecured_pool =
        (spec.enterprise_liquidation_value - spec.priority_and_secured_claims).max(0.0);
    let liquidation = year_df * unsecured_pool.min(spec.total_unsecured_pari_passu_claims)
        / spec.total_unsecured_pari_passu_claims;
    let liquidation_rate = liquidation.to_f64();
    let delisted_liquidation_pv = (liquidation * total_claim_amount).to_f64();

    let path_pvs = [
        small_investor_priority_pv,
        maturity_extension_pv,
        court_reorganization_pv,
        delisted_liquidation_pv,
    ];
    let path_contributions: [f64; 4] =
        std::array::from_fn(|index| spec.path_probabilities[index] * path_pvs[index]);
    let expected_recovery_pv = path_contributions.iter().sum::<f64>();
    let expected_recovery_per_100_par = expected_recovery_pv / spec.holding_par_amount * 100.0;
    let dominant_index = path_contributions
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
        .unwrap_or(0);
    let dominant_resolution_path = match dominant_index {
        0 => ChineseCbDefaultResolutionPath::SmallInvestorPriorityPayoff,
        1 => ChineseCbDefaultResolutionPath::MaturityExtensionInstallments,
        2 => ChineseCbDefaultResolutionPath::CourtReorganizationCashStockTrust,
        _ => ChineseCbDefaultResolutionPath::DelistedOtcLiquidation,
    };
    let report = ChineseCbDefaultRestructuringReport {
        total_claim_amount,
        small_investor_priority_pv,
        small_investor_recovery_rate,
        maturity_extension_pv,
        maturity_extension_recovery_rate: ext_unit_recovery,
        court_reorganization_pv,
        court_reorganization_recovery_rate,
        delisted_liquidation_pv,
        delisted_liquidation_recovery_rate: liquidation_rate,
        expected_recovery_pv,
        expected_recovery_per_100_par,
        small_account_split_arbitrage_gain,
        dominant_resolution_path,
    };
    let outputs = [
        report.total_claim_amount,
        report.small_investor_priority_pv,
        report.small_investor_recovery_rate,
        report.maturity_extension_pv,
        report.maturity_extension_recovery_rate,
        report.court_reorganization_pv,
        report.court_reorganization_recovery_rate,
        report.delisted_liquidation_pv,
        report.delisted_liquidation_recovery_rate,
        report.expected_recovery_pv,
        report.expected_recovery_per_100_par,
        report.small_account_split_arbitrage_gain,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubParCreditDistressTriageSpec {
    pub market_cb_price_yuan: f64,
    pub stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub maturity_redemption_price_yuan: f64,
    pub remaining_years_to_maturity: f64,
    pub unrestricted_cash_and_operating_cf_billion_yuan: f64,
    pub short_term_debt_ex_cb_billion_yuan: f64,
    pub outstanding_cb_par_billion_yuan: f64,
    pub estimated_senior_unsecured_recovery_rate: f64,
    pub post_reset_target_cb_valuation_yuan: f64,
    pub implied_cumulative_default_probability: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubParCreditDistressTriageReport {
    pub conversion_value_yuan: f64,
    pub unencumbered_cash_to_short_term_debt_coverage: f64,
    pub pull_to_maturity_yield_annualized: f64,
    pub distressed_recovery_floor_yuan: f64,
    pub downside_loss_to_recovery_floor_fraction: f64,
    pub reset_revaluation_upside_return_fraction: f64,
    pub risk_adjusted_expected_payoff_ratio: f64,
    pub credit_triage_regime_code: u8,
}

pub fn evaluate_cb_sub_par_credit_distress_triage_and_recovery_payoff(
    spec: &CbSubParCreditDistressTriageSpec,
) -> Result<CbSubParCreditDistressTriageReport, crate::errors::CcbError> {
    let valid = [
        spec.market_cb_price_yuan,
        spec.stock_price_yuan,
        spec.conversion_price_yuan,
        spec.maturity_redemption_price_yuan,
        spec.remaining_years_to_maturity,
        spec.unrestricted_cash_and_operating_cf_billion_yuan,
        spec.short_term_debt_ex_cb_billion_yuan,
        spec.outstanding_cb_par_billion_yuan,
        spec.estimated_senior_unsecured_recovery_rate,
        spec.post_reset_target_cb_valuation_yuan,
        spec.implied_cumulative_default_probability,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (30.0..=100.0).contains(&spec.market_cb_price_yuan)
        && (0.50..=200.0).contains(&spec.stock_price_yuan)
        && (1.0..=300.0).contains(&spec.conversion_price_yuan)
        && (100.0..=130.0).contains(&spec.maturity_redemption_price_yuan)
        && (0.20..=6.0).contains(&spec.remaining_years_to_maturity)
        && (0.0..=500.0).contains(&spec.unrestricted_cash_and_operating_cf_billion_yuan)
        && (0.0..=500.0).contains(&spec.short_term_debt_ex_cb_billion_yuan)
        && (0.05..=50.0).contains(&spec.outstanding_cb_par_billion_yuan)
        && (0.05..=0.85).contains(&spec.estimated_senior_unsecured_recovery_rate)
        && spec.market_cb_price_yuan <= spec.post_reset_target_cb_valuation_yuan
        && spec.post_reset_target_cb_valuation_yuan <= 140.0
        && (0.01..=0.95).contains(&spec.implied_cumulative_default_probability);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-par credit distress triage input is invalid".into(),
        ));
    }

    let conversion_value_yuan = (100.0 / spec.conversion_price_yuan) * spec.stock_price_yuan;
    let unencumbered_cash_to_short_term_debt_coverage = spec
        .unrestricted_cash_and_operating_cf_billion_yuan
        / (spec.short_term_debt_ex_cb_billion_yuan + spec.outstanding_cb_par_billion_yuan);
    let pull_to_maturity_yield_annualized = (spec.maturity_redemption_price_yuan
        / spec.market_cb_price_yuan)
        .powf(1.0 / spec.remaining_years_to_maturity)
        - 1.0;
    let distressed_recovery_floor_yuan = 100.0 * spec.estimated_senior_unsecured_recovery_rate;
    let downside_loss_to_recovery_floor_fraction =
        ((spec.market_cb_price_yuan - distressed_recovery_floor_yuan) / spec.market_cb_price_yuan)
            .max(0.0);
    let reset_revaluation_upside_return_fraction = ((spec.post_reset_target_cb_valuation_yuan
        - spec.market_cb_price_yuan)
        / spec.market_cb_price_yuan)
        .max(0.0);
    let risk_adjusted_expected_payoff_ratio = (1.0 - spec.implied_cumulative_default_probability)
        * reset_revaluation_upside_return_fraction
        - spec.implied_cumulative_default_probability * downside_loss_to_recovery_floor_fraction;
    let credit_triage_regime_code = if spec.stock_price_yuan < 1.20
        || unencumbered_cash_to_short_term_debt_coverage < 0.50
        || risk_adjusted_expected_payoff_ratio < 0.0
    {
        3
    } else if unencumbered_cash_to_short_term_debt_coverage >= 1.0
        && risk_adjusted_expected_payoff_ratio >= 0.10
    {
        1
    } else {
        2
    };
    let report = CbSubParCreditDistressTriageReport {
        conversion_value_yuan,
        unencumbered_cash_to_short_term_debt_coverage,
        pull_to_maturity_yield_annualized,
        distressed_recovery_floor_yuan,
        downside_loss_to_recovery_floor_fraction,
        reset_revaluation_upside_return_fraction,
        risk_adjusted_expected_payoff_ratio,
        credit_triage_regime_code,
    };
    let numeric_fields = [
        report.conversion_value_yuan,
        report.unencumbered_cash_to_short_term_debt_coverage,
        report.pull_to_maturity_yield_annualized,
        report.distressed_recovery_floor_yuan,
        report.downside_loss_to_recovery_floor_fraction,
        report.reset_revaluation_upside_return_fraction,
        report.risk_adjusted_expected_payoff_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-par credit distress triage result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a Chinese convertible-bond collective claim under the Supreme
/// People's Court misrepresentation-loss framework.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpcBondDisputeCollectiveClaimSpec {
    pub holder_cb_par_principal_yuan: f64,
    pub acquisition_dirty_price_per_100: f64,
    pub post_disclosure_benchmark_price_per_100: f64,
    pub insolvent_issuer_direct_recovery_rate_of_par: f64,
    pub spc_systemic_market_risk_deduction_ratio: f64,
    pub lead_underwriter_joint_liability_cap_ratio: f64,
    pub auditor_and_rating_joint_liability_cap_ratio: f64,
    pub trustee_collective_litigation_fee_rate: f64,
    pub expected_litigation_collection_years: f64,
    pub annual_litigation_discount_rate: f64,
}

impl CbSpcBondDisputeCollectiveClaimSpec {
    /// Build a collective-claim specification from the resolved CB analytics
    /// bridge, using its effective dirty price as the post-disclosure market
    /// benchmark.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        holder_cb_par_principal_yuan: f64,
        acquisition_dirty_price_per_100: f64,
        insolvent_issuer_direct_recovery_rate_of_par: f64,
        spc_systemic_market_risk_deduction_ratio: f64,
        lead_underwriter_joint_liability_cap_ratio: f64,
        auditor_and_rating_joint_liability_cap_ratio: f64,
        trustee_collective_litigation_fee_rate: f64,
        expected_litigation_collection_years: f64,
        annual_litigation_discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            holder_cb_par_principal_yuan,
            acquisition_dirty_price_per_100,
            post_disclosure_benchmark_price_per_100: bridge
                .effective_dirty_price_per_100
                .min(acquisition_dirty_price_per_100),
            insolvent_issuer_direct_recovery_rate_of_par,
            spc_systemic_market_risk_deduction_ratio,
            lead_underwriter_joint_liability_cap_ratio,
            auditor_and_rating_joint_liability_cap_ratio,
            trustee_collective_litigation_fee_rate,
            expected_litigation_collection_years,
            annual_litigation_discount_rate,
        };
        validate_cb_spc_bond_dispute_collective_claim_spec(&candidate)?;
        Ok(candidate)
    }
}

/// Recovery and intermediary-liability outputs for a Chinese CB collective
/// misrepresentation claim.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpcBondDisputeCollectiveClaimReport {
    pub gross_price_drop_claim_yuan: f64,
    pub issuer_direct_payout_yuan: f64,
    pub unrecovered_principal_shortfall_yuan: f64,
    pub compensable_misrepresentation_loss_base_yuan: f64,
    pub combined_intermediary_joint_liability_cap_ratio: f64,
    pub third_party_intermediary_compensation_yuan: f64,
    pub net_discounted_total_recovery_per_100_par_yuan: f64,
    pub litigation_incremental_uplift_per_100_par_yuan: f64,
    pub is_collective_litigation_net_accretive: bool,
}

fn validate_cb_spc_bond_dispute_collective_claim_spec(
    spec: &CbSpcBondDisputeCollectiveClaimSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.holder_cb_par_principal_yuan,
        spec.acquisition_dirty_price_per_100,
        spec.post_disclosure_benchmark_price_per_100,
        spec.insolvent_issuer_direct_recovery_rate_of_par,
        spec.spc_systemic_market_risk_deduction_ratio,
        spec.lead_underwriter_joint_liability_cap_ratio,
        spec.auditor_and_rating_joint_liability_cap_ratio,
        spec.trustee_collective_litigation_fee_rate,
        spec.expected_litigation_collection_years,
        spec.annual_litigation_discount_rate,
    ];
    let valid = all_finite(&finite)
        && spec.holder_cb_par_principal_yuan > 0.0
        && spec.acquisition_dirty_price_per_100 > 0.0
        && spec.acquisition_dirty_price_per_100 <= 300.0
        && spec.post_disclosure_benchmark_price_per_100 > 0.0
        && spec.post_disclosure_benchmark_price_per_100 <= spec.acquisition_dirty_price_per_100
        && (0.0..=1.0).contains(&spec.insolvent_issuer_direct_recovery_rate_of_par)
        && (0.0..=0.90).contains(&spec.spc_systemic_market_risk_deduction_ratio)
        && (0.0..=1.0).contains(&spec.lead_underwriter_joint_liability_cap_ratio)
        && (0.0..=1.0).contains(&spec.auditor_and_rating_joint_liability_cap_ratio)
        && (0.0..0.30).contains(&spec.trustee_collective_litigation_fee_rate)
        && spec.expected_litigation_collection_years > 0.0
        && spec.expected_litigation_collection_years <= 10.0
        && (0.0..=0.30).contains(&spec.annual_litigation_discount_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid SPC collective claim input".into(),
        ));
    }
    Ok(())
}

/// Evaluate gross price-drop loss, issuer recovery, and capped intermediary
/// compensation for a Chinese CB collective representative action. This
/// scenario uses supplied prices, deductions and liability caps. Actual
/// awards depend on the holding history and adjudication of each claim.
pub fn evaluate_cb_spc_bond_dispute_collective_claim(
    spec: &CbSpcBondDisputeCollectiveClaimSpec,
) -> Result<CbSpcBondDisputeCollectiveClaimReport, crate::errors::CcbError> {
    validate_cb_spc_bond_dispute_collective_claim_spec(spec)?;
    // Price the incremental award per 100 before scaling to the holding.
    // The issuer's separate payment is neither delayed nor charged a fee.
    let amount = |per_100| mul_ratio(spec.holder_cb_par_principal_yuan, per_100, 100.);
    let drop = spec.acquisition_dirty_price_per_100 - spec.post_disclosure_benchmark_price_per_100;
    let issuer = 100. * spec.insolvent_issuer_direct_recovery_rate_of_par;
    let shortfall = (spec.acquisition_dirty_price_per_100 - issuer).max(0.);
    let compensable = drop.min(shortfall) * (1. - spec.spc_systemic_market_risk_deduction_ratio);
    let combined_intermediary_joint_liability_cap_ratio = (spec
        .lead_underwriter_joint_liability_cap_ratio
        + spec.auditor_and_rating_joint_liability_cap_ratio)
        .min(1.);
    let award = compensable * combined_intermediary_joint_liability_cap_ratio;
    let litigation_incremental_uplift_per_100_par_yuan = award
        * (1. - spec.trustee_collective_litigation_fee_rate)
        * (-spec.annual_litigation_discount_rate * spec.expected_litigation_collection_years).exp();
    let net_discounted_total_recovery_per_100_par_yuan =
        issuer + litigation_incremental_uplift_per_100_par_yuan;
    let report = CbSpcBondDisputeCollectiveClaimReport {
        gross_price_drop_claim_yuan: amount(drop),
        issuer_direct_payout_yuan: amount(issuer),
        unrecovered_principal_shortfall_yuan: amount(shortfall),
        compensable_misrepresentation_loss_base_yuan: amount(compensable),
        combined_intermediary_joint_liability_cap_ratio,
        third_party_intermediary_compensation_yuan: amount(award),
        net_discounted_total_recovery_per_100_par_yuan,
        litigation_incremental_uplift_per_100_par_yuan,
        is_collective_litigation_net_accretive: litigation_incremental_uplift_per_100_par_yuan
            > 0.0,
    };
    let values = [
        report.gross_price_drop_claim_yuan,
        report.issuer_direct_payout_yuan,
        report.unrecovered_principal_shortfall_yuan,
        report.compensable_misrepresentation_loss_base_yuan,
        report.combined_intermediary_joint_liability_cap_ratio,
        report.third_party_intermediary_compensation_yuan,
        report.net_discounted_total_recovery_per_100_par_yuan,
        report.litigation_incremental_uplift_per_100_par_yuan,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "SPC collective claim result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a court-supervised Chinese convertible-bond bankruptcy
/// reorganization recovery waterfall.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankruptcyReorganizationWaterfallSpec {
    pub investor_claim_principal_and_interest_yuan: f64,
    pub small_claim_full_cash_cap_yuan: f64,
    pub excess_claim_retained_debt_weight: f64,
    pub retained_debt_coupon_rate: f64,
    pub retained_debt_extension_years: f64,
    pub post_reorg_credit_discount_yield: f64,
    pub judicial_debt_to_equity_offset_price_yuan: f64,
    pub expected_post_reorg_stock_price_yuan: f64,
}

impl CbBankruptcyReorganizationWaterfallSpec {
    /// Construct a recovery specification from the resolved CB context and
    /// accrued interest bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        held_cb_par_yuan: f64,
        small_claim_full_cash_cap_yuan: f64,
        excess_claim_retained_debt_weight: f64,
        retained_debt_coupon_rate: f64,
        retained_debt_extension_years: f64,
        post_reorg_credit_discount_yield: f64,
        judicial_debt_to_equity_offset_price_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            investor_claim_principal_and_interest_yuan: held_cb_par_yuan
                * ((100.0 + bridge.accrued_interest_per_100) / 100.0),
            small_claim_full_cash_cap_yuan,
            excess_claim_retained_debt_weight,
            retained_debt_coupon_rate,
            retained_debt_extension_years,
            post_reorg_credit_discount_yield,
            judicial_debt_to_equity_offset_price_yuan,
            expected_post_reorg_stock_price_yuan: ctx.market.spot,
        };
        if !cb_bankruptcy_reorganization_waterfall_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB bankruptcy reorganization waterfall input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Present-value and mark-to-market recovery outputs for the reorganization
/// settlement waterfall.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankruptcyReorganizationWaterfallReport {
    pub immediate_cash_tranche_recovery_yuan: f64,
    pub excess_claim_subject_to_haircut_yuan: f64,
    pub retained_debt_present_value_yuan: f64,
    pub allotted_debt_swap_shares: f64,
    pub debt_swap_equity_market_value_yuan: f64,
    pub total_economic_recovery_value_yuan: f64,
    pub blended_economic_recovery_rate: f64,
    pub implied_fair_cb_price_per_100: f64,
}

fn cb_bankruptcy_reorganization_waterfall_inputs_valid(
    spec: &CbBankruptcyReorganizationWaterfallSpec,
) -> bool {
    let finite_fields = [
        spec.investor_claim_principal_and_interest_yuan,
        spec.small_claim_full_cash_cap_yuan,
        spec.excess_claim_retained_debt_weight,
        spec.retained_debt_coupon_rate,
        spec.retained_debt_extension_years,
        spec.post_reorg_credit_discount_yield,
        spec.judicial_debt_to_equity_offset_price_yuan,
        spec.expected_post_reorg_stock_price_yuan,
    ];
    all_finite(&finite_fields)
        && spec.investor_claim_principal_and_interest_yuan > 0.0
        && spec.small_claim_full_cash_cap_yuan >= 0.0
        && (0.0..=1.0).contains(&spec.excess_claim_retained_debt_weight)
        && (0.0..=0.15).contains(&spec.retained_debt_coupon_rate)
        && spec.retained_debt_extension_years > 0.0
        && spec.retained_debt_extension_years <= 15.0
        && spec.post_reorg_credit_discount_yield > 0.0
        && spec.post_reorg_credit_discount_yield <= 0.35
        && spec.judicial_debt_to_equity_offset_price_yuan > 0.0
        && spec.expected_post_reorg_stock_price_yuan > 0.0
}

/// Evaluate the cash, retained-debt, and debt-for-equity recovery waterfall.
pub fn evaluate_cb_bankruptcy_reorganization_debt_equity_waterfall(
    spec: &CbBankruptcyReorganizationWaterfallSpec,
) -> Result<CbBankruptcyReorganizationWaterfallReport, crate::errors::CcbError> {
    if !cb_bankruptcy_reorganization_waterfall_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bankruptcy reorganization waterfall input is invalid".into(),
        ));
    }

    let immediate_cash_tranche_recovery_yuan = spec
        .investor_claim_principal_and_interest_yuan
        .min(spec.small_claim_full_cash_cap_yuan);
    let excess_claim_subject_to_haircut_yuan = (spec.investor_claim_principal_and_interest_yuan
        - immediate_cash_tranche_recovery_yuan)
        .max(0.0);
    let retained_debt_par_yuan =
        excess_claim_subject_to_haircut_yuan * spec.excess_claim_retained_debt_weight;
    let y = spec.post_reorg_credit_discount_yield;
    let t = spec.retained_debt_extension_years;
    let df_retained = (-y * t).exp();
    let annuity_factor = (-scaled_exp_m1(-ScaledJetCoeff::from_f64(y) * t) / y).to_f64();
    let retained_debt_present_value_yuan =
        retained_debt_par_yuan * (spec.retained_debt_coupon_rate * annuity_factor + df_retained);
    let equity_swap_claim_yuan =
        excess_claim_subject_to_haircut_yuan * (1.0 - spec.excess_claim_retained_debt_weight);
    let allotted_debt_swap_shares =
        equity_swap_claim_yuan / spec.judicial_debt_to_equity_offset_price_yuan;
    let debt_swap_equity_market_value_yuan =
        allotted_debt_swap_shares * spec.expected_post_reorg_stock_price_yuan;
    let total_economic_recovery_value_yuan = immediate_cash_tranche_recovery_yuan
        + retained_debt_present_value_yuan
        + debt_swap_equity_market_value_yuan;
    let blended_economic_recovery_rate =
        total_economic_recovery_value_yuan / spec.investor_claim_principal_and_interest_yuan;
    let implied_fair_cb_price_per_100 = 100.0 * blended_economic_recovery_rate;
    let report = CbBankruptcyReorganizationWaterfallReport {
        immediate_cash_tranche_recovery_yuan,
        excess_claim_subject_to_haircut_yuan,
        retained_debt_present_value_yuan,
        allotted_debt_swap_shares,
        debt_swap_equity_market_value_yuan,
        total_economic_recovery_value_yuan,
        blended_economic_recovery_rate,
        implied_fair_cb_price_per_100,
    };
    let outputs = [
        report.immediate_cash_tranche_recovery_yuan,
        report.excess_claim_subject_to_haircut_yuan,
        report.retained_debt_present_value_yuan,
        report.allotted_debt_swap_shares,
        report.debt_swap_equity_market_value_yuan,
        report.total_economic_recovery_value_yuan,
        report.blended_economic_recovery_rate,
        report.implied_fair_cb_price_per_100,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bankruptcy reorganization waterfall result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for separating a Chinese convertible-bond sub-risk-free discount
/// into balance-sheet credit stress and liquidity/forced-selling overshoot.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubParCreditVsLiquidityDecompositionSpec {
    pub market_clean_price: f64,
    pub risk_free_bond_floor: f64,
    pub maturity_redemption_price: f64,
    pub remaining_years: f64,
    pub modified_duration_years: f64,
    pub base_credit_spread_bps: f64,
    pub short_term_debt_to_cash_ratio: f64,
    pub major_shareholder_pledge_ratio: f64,
    pub audit_opinion_penalty_bps: f64,
    pub annual_default_hazard_rate: f64,
    pub distressed_recovery_rate_of_par: f64,
    pub target_hurdle_yield: f64,
}

/// Credit, liquidity, survival, and default-adjusted yield decomposition for
/// a sub-par Chinese convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubParCreditVsLiquidityDecompositionReport {
    pub total_sub_rf_discount: f64,
    pub fundamental_credit_spread_bps: f64,
    pub fundamental_credit_bond_floor: f64,
    pub fundamental_credit_discount_component: f64,
    pub residual_liquidity_overshoot_discount: f64,
    pub liquidity_share_of_total_discount: f64,
    pub cumulative_survival_probability: f64,
    pub expected_terminal_payoff: f64,
    pub unadjusted_continuous_ytm: f64,
    pub default_adjusted_expected_ytm: f64,
    pub breakeven_recovery_rate_at_hurdle: f64,
    pub is_golden_pit_liquidity_mispricing: bool,
}

fn validate_cb_sub_par_credit_vs_liquidity_spec(
    spec: &CbSubParCreditVsLiquidityDecompositionSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.market_clean_price,
        spec.risk_free_bond_floor,
        spec.maturity_redemption_price,
        spec.remaining_years,
        spec.modified_duration_years,
        spec.base_credit_spread_bps,
        spec.short_term_debt_to_cash_ratio,
        spec.major_shareholder_pledge_ratio,
        spec.audit_opinion_penalty_bps,
        spec.annual_default_hazard_rate,
        spec.distressed_recovery_rate_of_par,
        spec.target_hurdle_yield,
    ];
    let valid = all_finite(&finite)
        && spec.market_clean_price > 0.0
        && spec.market_clean_price < 200.0
        && spec.risk_free_bond_floor > 0.0
        && spec.risk_free_bond_floor <= 200.0
        && (100.0..=200.0).contains(&spec.maturity_redemption_price)
        && spec.remaining_years > 0.0
        && spec.remaining_years <= 10.0
        && spec.modified_duration_years > 0.0
        && spec.modified_duration_years <= spec.remaining_years
        && (0.0..=5000.0).contains(&spec.base_credit_spread_bps)
        && (0.0..=50.0).contains(&spec.short_term_debt_to_cash_ratio)
        && (0.0..=1.0).contains(&spec.major_shareholder_pledge_ratio)
        && (0.0..=3000.0).contains(&spec.audit_opinion_penalty_bps)
        && (0.0..=1.0).contains(&spec.annual_default_hazard_rate)
        && (0.0..=1.0).contains(&spec.distressed_recovery_rate_of_par)
        && (-0.50..=1.0).contains(&spec.target_hurdle_yield);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB sub-par credit-versus-liquidity decomposition inputs".into(),
        ));
    }
    Ok(())
}

impl CbSubParCreditVsLiquidityDecompositionSpec {
    /// Build the decomposition inputs from a resolved contract and market
    /// context while preserving the existing bridge field layout.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        risk_free_bond_floor: f64,
        modified_duration_years: f64,
        base_credit_spread_bps: f64,
        short_term_debt_to_cash_ratio: f64,
        major_shareholder_pledge_ratio: f64,
        audit_opinion_penalty_bps: f64,
        annual_default_hazard_rate: f64,
        distressed_recovery_rate_of_par: f64,
        target_hurdle_yield: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let face_per_unit = ctx.contract.spec.spec.face_per_unit;
        if !face_per_unit.is_finite() || face_per_unit <= 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "contract face_per_unit must be finite and positive".into(),
            ));
        }
        let accrued = accrued_interest_per_100(ctx.contract);
        let market_clean_price = if let Some(dirty) = ctx.market_dirty_price_per_100 {
            dirty - accrued
        } else if let Some(report) = ctx.valuation_report {
            report.model_price * 100.0 / face_per_unit - accrued
        } else {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "market clean price is unavailable in analytics context".into(),
            ));
        };
        let remaining_years = ((i64::from(ctx.contract.spec.spec.maturity_date.days())
            - i64::from(ctx.contract.valuation_date.days())) as f64
            / 365.0)
            .max(1e-4);
        let spec = Self {
            market_clean_price,
            risk_free_bond_floor,
            maturity_redemption_price: ctx.contract.spec.spec.maturity_redemption_pct,
            remaining_years,
            modified_duration_years,
            base_credit_spread_bps,
            short_term_debt_to_cash_ratio,
            major_shareholder_pledge_ratio,
            audit_opinion_penalty_bps,
            annual_default_hazard_rate,
            distressed_recovery_rate_of_par,
            target_hurdle_yield,
        };
        validate_cb_sub_par_credit_vs_liquidity_spec(&spec)?;
        Ok(spec)
    }
}

/// Evaluate the credit-stress versus liquidity-discount and default-adjusted
/// yield decomposition for a Chinese convertible bond. The recovery
/// hurdle is clipped to [0, 1] and reported as zero at zero hazard,
/// when the payoff is independent of recovery.
pub fn evaluate_cb_sub_par_credit_vs_liquidity_decomposition(
    spec: &CbSubParCreditVsLiquidityDecompositionSpec,
) -> Result<CbSubParCreditVsLiquidityDecompositionReport, crate::errors::CcbError> {
    validate_cb_sub_par_credit_vs_liquidity_spec(spec)?;
    let total_sub_rf_discount = (spec.risk_free_bond_floor - spec.market_clean_price).max(0.0);
    let fundamental_credit_spread_bps = spec.base_credit_spread_bps
        + 50.0 * (spec.short_term_debt_to_cash_ratio - 1.0).max(0.0)
        + 200.0 * (spec.major_shareholder_pledge_ratio - 0.50).max(0.0)
        + spec.audit_opinion_penalty_bps;
    let wide = ScaledJetCoeff::from_f64;
    let spread_time = wide(fundamental_credit_spread_bps) * spec.modified_duration_years / 10_000.;
    let credit_discount = (-scaled_exp_m1(-spread_time) * spec.risk_free_bond_floor).to_f64();
    let fundamental_credit_bond_floor = spec.risk_free_bond_floor - credit_discount;
    let fundamental_credit_discount_component = credit_discount.min(total_sub_rf_discount);
    let residual_liquidity_overshoot_discount =
        total_sub_rf_discount - fundamental_credit_discount_component;
    let liquidity_share_of_total_discount = if total_sub_rf_discount > 0. {
        residual_liquidity_overshoot_discount / total_sub_rf_discount
    } else {
        0.
    };

    let t = spec.remaining_years;
    let redemption = spec.maturity_redemption_price;
    let price = spec.market_clean_price;
    let default_probability = -scaled_exp_m1(-wide(spec.annual_default_hazard_rate) * t);
    let cumulative_survival_probability = (-spec.annual_default_hazard_rate * t).exp();
    let loss = default_probability * (redemption - 100. * spec.distressed_recovery_rate_of_par);
    let expected_terminal_payoff = (wide(redemption) - loss).to_f64();
    let unadjusted_continuous_ytm = log_ratio(redemption, price) / t;
    let gain = wide(redemption) - wide(price) - loss;
    let default_adjusted_expected_ytm = (scaled_ln_1p(gain / price) / t).to_f64();
    let breakeven_recovery_rate_at_hurdle = if default_probability.is_zero() {
        0.
    } else {
        let required_gain = scaled_exp_m1(wide(spec.target_hurdle_yield) * t) * price;
        let required_recovery =
            wide(price) - wide(redemption) + required_gain + default_probability * redemption;
        (required_recovery / default_probability / 100.)
            .to_f64()
            .clamp(0., 1.)
    };
    let is_golden_pit_liquidity_mispricing = spec.market_clean_price
        < fundamental_credit_bond_floor
        && liquidity_share_of_total_discount >= 0.35
        && default_adjusted_expected_ytm >= spec.target_hurdle_yield
        && spec.major_shareholder_pledge_ratio <= 0.70
        && spec.audit_opinion_penalty_bps == 0.0;
    let report = CbSubParCreditVsLiquidityDecompositionReport {
        total_sub_rf_discount,
        fundamental_credit_spread_bps,
        fundamental_credit_bond_floor,
        fundamental_credit_discount_component,
        residual_liquidity_overshoot_discount,
        liquidity_share_of_total_discount,
        cumulative_survival_probability,
        expected_terminal_payoff,
        unadjusted_continuous_ytm,
        default_adjusted_expected_ytm,
        breakeven_recovery_rate_at_hurdle,
        is_golden_pit_liquidity_mispricing,
    };
    let values = [
        report.total_sub_rf_discount,
        report.fundamental_credit_spread_bps,
        report.fundamental_credit_bond_floor,
        report.fundamental_credit_discount_component,
        report.residual_liquidity_overshoot_discount,
        report.liquidity_share_of_total_discount,
        report.cumulative_survival_probability,
        report.expected_terminal_payoff,
        report.unadjusted_continuous_ytm,
        report.default_adjusted_expected_ytm,
        report.breakeven_recovery_rate_at_hurdle,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-par credit-versus-liquidity result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Contractual cross-default terms and a simplified unsecured enforcement
/// scenario, with trustee/court expenses paid before pari-passu claims.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderTrusteeEnforcementWaterfallSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub unpaid_accrued_interest_million_yuan: f64,
    pub audited_net_assets_million_yuan: f64,
    pub external_defaulted_debt_million_yuan: f64,
    pub cross_default_monetary_floor_million_yuan: f64,
    pub cross_default_net_asset_ratio_threshold: f64,
    pub acceleration_vote_support_ratio_of_outstanding: f64,
    pub attachable_asset_pool_million_yuan: f64,
    pub pari_passu_other_unsecured_claims_million_yuan: f64,
    pub asset_dissipation_rate_during_grace_window: f64,
    pub trustee_and_court_enforcement_cost_rate: f64,
}

impl CbBondholderTrusteeEnforcementWaterfallSpec {
    /// Bridge accrued interest and the resolved-principal proxy. The core state
    /// is per-unit principal; replace the proxy with issue-level million-yuan
    /// exposure when applying the waterfall to an actual enforcement scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        audited_net_assets_million_yuan: f64,
        external_defaulted_debt_million_yuan: f64,
        cross_default_monetary_floor_million_yuan: f64,
        cross_default_net_asset_ratio_threshold: f64,
        acceleration_vote_support_ratio_of_outstanding: f64,
        attachable_asset_pool_million_yuan: f64,
        pari_passu_other_unsecured_claims_million_yuan: f64,
        asset_dissipation_rate_during_grace_window: f64,
        trustee_and_court_enforcement_cost_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let outstanding_cb_par_million_yuan = ctx.contract.state.outstanding_principal.max(10.0);
        let unpaid_accrued_interest_million_yuan =
            outstanding_cb_par_million_yuan * (bridge.accrued_interest_per_100.max(0.0) / 100.0);
        let spec = Self {
            outstanding_cb_par_million_yuan,
            unpaid_accrued_interest_million_yuan,
            audited_net_assets_million_yuan,
            external_defaulted_debt_million_yuan,
            cross_default_monetary_floor_million_yuan,
            cross_default_net_asset_ratio_threshold,
            acceleration_vote_support_ratio_of_outstanding,
            attachable_asset_pool_million_yuan,
            pari_passu_other_unsecured_claims_million_yuan,
            asset_dissipation_rate_during_grace_window,
            trustee_and_court_enforcement_cost_rate,
        };
        let _ = evaluate_cb_bondholder_trustee_enforcement_waterfall(&spec)?;
        Ok(spec)
    }
}

/// Acceleration, preserved assets, priority fees, and capped CB recovery.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderTrusteeEnforcementWaterfallReport {
    pub effective_cross_default_trigger_threshold_million_yuan: f64,
    pub is_cross_default_clause_breached: bool,
    pub is_acceleration_declaration_effective: bool,
    pub post_dissipation_preserved_asset_pool_million_yuan: f64,
    pub first_priority_trustee_and_court_fee_million_yuan: f64,
    pub net_distributable_pool_for_unsecured_claims_million_yuan: f64,
    pub cb_pari_passu_claim_share: f64,
    pub cb_net_enforcement_recovery_million_yuan: f64,
    pub cb_implied_recovery_per_100_par_yuan: f64,
}

/// Evaluate the supplied cross-default/vote rules and preservation waterfall.
/// Acceleration halves assumed dissipation; this is a scenario assumption,
/// not a prediction of court timing or a universal statutory recovery rule.
pub fn evaluate_cb_bondholder_trustee_enforcement_waterfall(
    spec: &CbBondholderTrusteeEnforcementWaterfallSpec,
) -> Result<CbBondholderTrusteeEnforcementWaterfallReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_cb_par_million_yuan,
        spec.unpaid_accrued_interest_million_yuan,
        spec.audited_net_assets_million_yuan,
        spec.external_defaulted_debt_million_yuan,
        spec.cross_default_monetary_floor_million_yuan,
        spec.cross_default_net_asset_ratio_threshold,
        spec.acceleration_vote_support_ratio_of_outstanding,
        spec.attachable_asset_pool_million_yuan,
        spec.pari_passu_other_unsecured_claims_million_yuan,
        spec.asset_dissipation_rate_during_grace_window,
        spec.trustee_and_court_enforcement_cost_rate,
    ];
    let valid = all_finite(&finite_fields)
        && spec.outstanding_cb_par_million_yuan > 0.0
        && spec.unpaid_accrued_interest_million_yuan >= 0.0
        && spec.audited_net_assets_million_yuan > 0.0
        && spec.external_defaulted_debt_million_yuan >= 0.0
        && spec.cross_default_monetary_floor_million_yuan > 0.0
        && (0.0..=0.50).contains(&spec.cross_default_net_asset_ratio_threshold)
        && spec.cross_default_net_asset_ratio_threshold > 0.0
        && (0.0..=1.0).contains(&spec.acceleration_vote_support_ratio_of_outstanding)
        && spec.attachable_asset_pool_million_yuan >= 0.0
        && spec.pari_passu_other_unsecured_claims_million_yuan >= 0.0
        && (0.0..1.0).contains(&spec.asset_dissipation_rate_during_grace_window)
        && (0.0..=0.25).contains(&spec.trustee_and_court_enforcement_cost_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB trustee enforcement waterfall input is invalid".into(),
        ));
    }
    let effective_cross_default_trigger_threshold_million_yuan = spec
        .cross_default_monetary_floor_million_yuan
        .max(spec.cross_default_net_asset_ratio_threshold * spec.audited_net_assets_million_yuan);
    let is_cross_default_clause_breached = spec.external_defaulted_debt_million_yuan
        >= effective_cross_default_trigger_threshold_million_yuan;
    let is_acceleration_declaration_effective = is_cross_default_clause_breached
        && spec.acceleration_vote_support_ratio_of_outstanding >= 0.50;
    let effective_dissipation = if is_acceleration_declaration_effective {
        0.50 * spec.asset_dissipation_rate_during_grace_window
    } else {
        spec.asset_dissipation_rate_during_grace_window
    };
    let post_dissipation_preserved_asset_pool_million_yuan =
        spec.attachable_asset_pool_million_yuan * (1.0 - effective_dissipation);
    let first_priority_trustee_and_court_fee_million_yuan =
        post_dissipation_preserved_asset_pool_million_yuan
            * spec.trustee_and_court_enforcement_cost_rate;
    let net_distributable_pool_for_unsecured_claims_million_yuan =
        (post_dissipation_preserved_asset_pool_million_yuan
            - first_priority_trustee_and_court_fee_million_yuan)
            .max(0.0);
    let cb_claim = spec.outstanding_cb_par_million_yuan + spec.unpaid_accrued_interest_million_yuan;
    let total_claim = cb_claim + spec.pari_passu_other_unsecured_claims_million_yuan;
    let cb_pari_passu_claim_share = cb_claim / total_claim;
    let cb_net_enforcement_recovery_million_yuan = cb_claim
        .min(net_distributable_pool_for_unsecured_claims_million_yuan * cb_pari_passu_claim_share);
    let cb_implied_recovery_per_100_par_yuan =
        100.0 * (cb_net_enforcement_recovery_million_yuan / spec.outstanding_cb_par_million_yuan);
    let report = CbBondholderTrusteeEnforcementWaterfallReport {
        effective_cross_default_trigger_threshold_million_yuan,
        is_cross_default_clause_breached,
        is_acceleration_declaration_effective,
        post_dissipation_preserved_asset_pool_million_yuan,
        first_priority_trustee_and_court_fee_million_yuan,
        net_distributable_pool_for_unsecured_claims_million_yuan,
        cb_pari_passu_claim_share,
        cb_net_enforcement_recovery_million_yuan,
        cb_implied_recovery_per_100_par_yuan,
    };
    if [
        report.effective_cross_default_trigger_threshold_million_yuan,
        report.post_dissipation_preserved_asset_pool_million_yuan,
        report.first_priority_trustee_and_court_fee_million_yuan,
        report.net_distributable_pool_for_unsecured_claims_million_yuan,
        report.cb_pari_passu_claim_share,
        report.cb_net_enforcement_recovery_million_yuan,
        report.cb_implied_recovery_per_100_par_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB trustee enforcement waterfall result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Creditor-account waterfall under a supplied judicial restructuring plan.
/// The small-claim cash tier is a scenario assumption, not a statutory guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionSpec {
    /// Total positive face-plus-accrued confirmed claim in one securities account.
    pub creditor_total_confirmed_claim_yuan: f64,
    /// Positive distressed dirty entry price per 100 face value.
    pub distressed_cb_entry_price_per_100_yuan: f64,
    /// Confirmed claim per 100 face value, at least 100 yuan.
    pub confirmed_claim_per_100_face_yuan: f64,
    /// Non-negative full-cash protection threshold per creditor account.
    pub small_claim_full_cash_threshold_yuan: f64,
    /// Immediate cash fraction of the excess claim, in [0, 1].
    pub excess_claim_immediate_cash_ratio: f64,
    /// Retained debt fraction of the excess claim, in [0, 1].
    pub excess_claim_retained_debt_ratio: f64,
    /// Present-value factor on retained debt, in (0, 1].
    pub retained_debt_pv_recovery_factor: f64,
    /// Positive judicial debt-to-equity conversion price in yuan per share.
    pub court_plan_debt_to_equity_price_yuan: f64,
    /// Positive expected stock price upon receipt of the restructuring shares.
    pub expected_post_reorg_stock_price_yuan: f64,
}

impl CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionSpec {
    /// Use the effective dirty quote and a par-plus-nonnegative-accrued claim
    /// per 100. Account claims and court-plan assumptions remain explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        creditor_total_confirmed_claim_yuan: f64,
        small_claim_full_cash_threshold_yuan: f64,
        excess_claim_immediate_cash_ratio: f64,
        excess_claim_retained_debt_ratio: f64,
        retained_debt_pv_recovery_factor: f64,
        court_plan_debt_to_equity_price_yuan: f64,
        expected_post_reorg_stock_price_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            creditor_total_confirmed_claim_yuan,
            distressed_cb_entry_price_per_100_yuan: bridge.effective_dirty_price_per_100,
            confirmed_claim_per_100_face_yuan: 100.0 + bridge.accrued_interest_per_100.max(0.0),
            small_claim_full_cash_threshold_yuan,
            excess_claim_immediate_cash_ratio,
            excess_claim_retained_debt_ratio,
            retained_debt_pv_recovery_factor,
            court_plan_debt_to_equity_price_yuan,
            expected_post_reorg_stock_price_yuan,
        };
        evaluate_cb_judicial_restructuring_debt_to_equity_and_small_holder_cash_protection(
            &candidate,
        )?;
        Ok(candidate)
    }
}

/// Cash, retained-debt PV, and marked-to-market equity recoveries by claim tier.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionReport {
    pub small_tier_protected_cash_yuan: f64,
    pub excess_tier_claim_amount_yuan: f64,
    pub excess_tier_immediate_cash_yuan: f64,
    pub excess_tier_retained_debt_pv_yuan: f64,
    pub excess_tier_debt_to_equity_shares: f64,
    pub excess_tier_equity_market_value_yuan: f64,
    pub excess_tier_economic_recovery_rate: f64,
    pub total_creditor_economic_recovery_yuan: f64,
    pub effective_recovery_per_100_face_yuan: f64,
    pub small_holder_vs_institutional_recovery_spread_per_100_yuan: f64,
    pub distressed_entry_net_return_ratio: f64,
}

/// Value excess-tier equity at its expected market price. Cash takes
/// priority over retained debt within the allocation rounding tolerance.
pub fn evaluate_cb_judicial_restructuring_debt_to_equity_and_small_holder_cash_protection(
    spec: &CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionSpec,
) -> Result<
    CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
        "invalid cb judicial restructuring debt to equity and small holder cash protection spec".to_string(),
    )
    };
    if [
        spec.creditor_total_confirmed_claim_yuan,
        spec.distressed_cb_entry_price_per_100_yuan,
        spec.confirmed_claim_per_100_face_yuan,
        spec.small_claim_full_cash_threshold_yuan,
        spec.excess_claim_immediate_cash_ratio,
        spec.excess_claim_retained_debt_ratio,
        spec.retained_debt_pv_recovery_factor,
        spec.court_plan_debt_to_equity_price_yuan,
        spec.expected_post_reorg_stock_price_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.creditor_total_confirmed_claim_yuan <= 0.0
        || spec.distressed_cb_entry_price_per_100_yuan <= 0.0
        || spec.confirmed_claim_per_100_face_yuan < 100.0
        || spec.small_claim_full_cash_threshold_yuan < 0.0
        || !(0.0..=1.0).contains(&spec.excess_claim_immediate_cash_ratio)
        || !(0.0..=1.0).contains(&spec.excess_claim_retained_debt_ratio)
        || spec.excess_claim_immediate_cash_ratio + spec.excess_claim_retained_debt_ratio
            > 1.0 + 1e-12
        || spec.retained_debt_pv_recovery_factor <= 0.0
        || spec.retained_debt_pv_recovery_factor > 1.0
        || spec.court_plan_debt_to_equity_price_yuan <= 0.0
        || spec.expected_post_reorg_stock_price_yuan <= 0.0
    {
        return Err(invalid());
    }
    let small_tier_protected_cash_yuan = spec
        .creditor_total_confirmed_claim_yuan
        .min(spec.small_claim_full_cash_threshold_yuan);
    let excess_tier_claim_amount_yuan = (spec.creditor_total_confirmed_claim_yuan
        - spec.small_claim_full_cash_threshold_yuan)
        .max(0.0);
    let cash = spec.excess_claim_immediate_cash_ratio;
    let debt = spec.excess_claim_retained_debt_ratio.min(1. - cash);
    let equity = (1. - (cash + debt)).max(0.);
    let excess_tier_immediate_cash_yuan = excess_tier_claim_amount_yuan * cash;
    let excess_tier_retained_debt_pv_yuan =
        excess_tier_claim_amount_yuan * debt * spec.retained_debt_pv_recovery_factor;
    let excess_tier_debt_to_equity_shares = mul_ratio(
        excess_tier_claim_amount_yuan,
        equity,
        spec.court_plan_debt_to_equity_price_yuan,
    );
    let excess_tier_equity_market_value_yuan =
        excess_tier_debt_to_equity_shares * spec.expected_post_reorg_stock_price_yuan;
    let excess_tier_economic_recovery_rate = cash
        + debt * spec.retained_debt_pv_recovery_factor
        + mul_ratio(
            equity,
            spec.expected_post_reorg_stock_price_yuan,
            spec.court_plan_debt_to_equity_price_yuan,
        );
    let total_creditor_economic_recovery_yuan = small_tier_protected_cash_yuan
        + excess_tier_immediate_cash_yuan
        + excess_tier_retained_debt_pv_yuan
        + excess_tier_equity_market_value_yuan;
    let blended_recovery_rate =
        total_creditor_economic_recovery_yuan / spec.creditor_total_confirmed_claim_yuan;
    let effective_recovery_per_100_face_yuan =
        blended_recovery_rate * spec.confirmed_claim_per_100_face_yuan;
    let small_holder_vs_institutional_recovery_spread_per_100_yuan =
        (1.0 - excess_tier_economic_recovery_rate) * spec.confirmed_claim_per_100_face_yuan;
    let distressed_entry_net_return_ratio = (effective_recovery_per_100_face_yuan
        - spec.distressed_cb_entry_price_per_100_yuan)
        / spec.distressed_cb_entry_price_per_100_yuan;
    let report = CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionReport {
        small_tier_protected_cash_yuan,
        excess_tier_claim_amount_yuan,
        excess_tier_immediate_cash_yuan,
        excess_tier_retained_debt_pv_yuan,
        excess_tier_debt_to_equity_shares,
        excess_tier_equity_market_value_yuan,
        excess_tier_economic_recovery_rate,
        total_creditor_economic_recovery_yuan,
        effective_recovery_per_100_face_yuan,
        small_holder_vs_institutional_recovery_spread_per_100_yuan,
        distressed_entry_net_return_ratio,
    };
    if [
        report.small_tier_protected_cash_yuan,
        report.excess_tier_claim_amount_yuan,
        report.excess_tier_immediate_cash_yuan,
        report.excess_tier_retained_debt_pv_yuan,
        report.excess_tier_debt_to_equity_shares,
        report.excess_tier_equity_market_value_yuan,
        report.excess_tier_economic_recovery_rate,
        report.total_creditor_economic_recovery_yuan,
        report.effective_recovery_per_100_face_yuan,
        report.small_holder_vs_institutional_recovery_spread_per_100_yuan,
        report.distressed_entry_net_return_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied covenant thresholds and recovery scenarios, not a determination
/// of enforceability, meeting quorum or the terms of any particular indenture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossDefaultAccelerationCovenantAndCureWaiverGameSpec {
    pub overdue_external_debt_million_yuan: f64,
    pub issuer_audited_net_assets_million_yuan: f64,
    pub cross_default_monetary_threshold_million_yuan: f64,
    pub cross_default_net_asset_ratio_threshold: f64,
    pub grace_period_cure_probability: f64,
    pub current_distressed_cb_dirty_price_per_100: f64,
    pub immediate_acceleration_pari_passu_recovery_per_100: f64,
    pub acceleration_enforcement_legal_discount_factor: f64,
    pub issuer_waiver_collateral_uplift_per_100: f64,
    pub issuer_waiver_reset_option_sweetener_per_100: f64,
    pub post_waiver_survival_probability: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossDefaultAccelerationCovenantAndCureWaiverGameReport {
    pub effective_cross_default_trigger_threshold_million_yuan: f64,
    pub overdue_to_threshold_multiple: f64,
    pub breaches_cross_default_covenant: bool,
    pub uncured_event_of_default_probability: f64,
    pub net_acceleration_present_value_per_100: f64,
    pub conditional_waiver_package_expected_value_per_100: f64,
    pub waiver_vs_acceleration_surplus_per_100: f64,
    pub equilibrium_expected_cb_recovery_value_per_100: f64,
    pub recommends_conditional_waiver_over_acceleration: bool,
}

/// Compare acceleration with a conditional waiver and probability-weight the
/// selected default branch against cure only when the supplied covenant is breached.
pub fn evaluate_cb_cross_default_acceleration_covenant_and_cure_waiver_game(
    spec: &CbCrossDefaultAccelerationCovenantAndCureWaiverGameSpec,
) -> Result<CbCrossDefaultAccelerationCovenantAndCureWaiverGameReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB cross-default acceleration covenant and cure waiver game input is invalid".into(),
        )
    };
    let valid = [
        spec.overdue_external_debt_million_yuan,
        spec.issuer_audited_net_assets_million_yuan,
        spec.cross_default_monetary_threshold_million_yuan,
        spec.cross_default_net_asset_ratio_threshold,
        spec.grace_period_cure_probability,
        spec.current_distressed_cb_dirty_price_per_100,
        spec.immediate_acceleration_pari_passu_recovery_per_100,
        spec.acceleration_enforcement_legal_discount_factor,
        spec.issuer_waiver_collateral_uplift_per_100,
        spec.issuer_waiver_reset_option_sweetener_per_100,
        spec.post_waiver_survival_probability,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.0..=50_000.0).contains(&spec.overdue_external_debt_million_yuan)
        && (50.0..=500_000.0).contains(&spec.issuer_audited_net_assets_million_yuan)
        && (5.0..=5_000.0).contains(&spec.cross_default_monetary_threshold_million_yuan)
        && (0.01..=0.25).contains(&spec.cross_default_net_asset_ratio_threshold)
        && (0.0..=1.0).contains(&spec.grace_period_cure_probability)
        && (20.0..=130.0).contains(&spec.current_distressed_cb_dirty_price_per_100)
        && (5.0..=100.0).contains(&spec.immediate_acceleration_pari_passu_recovery_per_100)
        && (0.30..=1.0).contains(&spec.acceleration_enforcement_legal_discount_factor)
        && (0.0..=40.0).contains(&spec.issuer_waiver_collateral_uplift_per_100)
        && (0.0..=40.0).contains(&spec.issuer_waiver_reset_option_sweetener_per_100)
        && (0.05..=1.0).contains(&spec.post_waiver_survival_probability);
    if !valid {
        return Err(invalid());
    }
    let effective_cross_default_trigger_threshold_million_yuan =
        spec.cross_default_monetary_threshold_million_yuan.min(
            spec.issuer_audited_net_assets_million_yuan
                * spec.cross_default_net_asset_ratio_threshold,
        );
    let overdue_to_threshold_multiple = spec.overdue_external_debt_million_yuan
        / effective_cross_default_trigger_threshold_million_yuan;
    let breaches_cross_default_covenant = spec.overdue_external_debt_million_yuan
        >= effective_cross_default_trigger_threshold_million_yuan;
    let uncured_event_of_default_probability = if breaches_cross_default_covenant {
        1.0 - spec.grace_period_cure_probability
    } else {
        0.0
    };
    let net_acceleration_present_value_per_100 = spec
        .immediate_acceleration_pari_passu_recovery_per_100
        * spec.acceleration_enforcement_legal_discount_factor;
    let waiver_surviving_value = spec.current_distressed_cb_dirty_price_per_100
        + spec.issuer_waiver_collateral_uplift_per_100
        + spec.issuer_waiver_reset_option_sweetener_per_100;
    let conditional_waiver_package_expected_value_per_100 = spec.post_waiver_survival_probability
        * waiver_surviving_value
        + (1.0 - spec.post_waiver_survival_probability)
            * (net_acceleration_present_value_per_100
                + 0.5 * spec.issuer_waiver_collateral_uplift_per_100);
    let waiver_vs_acceleration_surplus_per_100 =
        conditional_waiver_package_expected_value_per_100 - net_acceleration_present_value_per_100;
    let optimal_default_branch_value = conditional_waiver_package_expected_value_per_100
        .max(net_acceleration_present_value_per_100);
    let cured_branch_value = (spec.current_distressed_cb_dirty_price_per_100 + 8.0).min(105.0);
    let equilibrium_expected_cb_recovery_value_per_100 = if breaches_cross_default_covenant {
        (1.0 - uncured_event_of_default_probability) * cured_branch_value
            + uncured_event_of_default_probability * optimal_default_branch_value
    } else {
        spec.current_distressed_cb_dirty_price_per_100
    };
    let recommends_conditional_waiver_over_acceleration =
        breaches_cross_default_covenant && waiver_vs_acceleration_surplus_per_100 > 0.0;
    let report = CbCrossDefaultAccelerationCovenantAndCureWaiverGameReport {
        effective_cross_default_trigger_threshold_million_yuan,
        overdue_to_threshold_multiple,
        breaches_cross_default_covenant,
        uncured_event_of_default_probability,
        net_acceleration_present_value_per_100,
        conditional_waiver_package_expected_value_per_100,
        waiver_vs_acceleration_surplus_per_100,
        equilibrium_expected_cb_recovery_value_per_100,
        recommends_conditional_waiver_over_acceleration,
    };
    if ![
        report.effective_cross_default_trigger_threshold_million_yuan,
        report.overdue_to_threshold_multiple,
        report.uncured_event_of_default_probability,
        report.net_acceleration_present_value_per_100,
        report.conditional_waiver_package_expected_value_per_100,
        report.waiver_vs_acceleration_surplus_per_100,
        report.equilibrium_expected_cb_recovery_value_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied cross-default, meeting and pari-passu asset-preservation scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub accrued_coupon_and_overdue_penalty_per_100: f64,
    pub issuer_cross_default_debt_amount_million_yuan: f64,
    pub prospectus_cross_default_threshold_million_yuan: f64,
    pub bondholder_meeting_attendance_par_ratio: f64,
    pub affirmative_acceleration_vote_ratio_of_present: f64,
    pub issuer_total_unencumbered_realizable_assets_million_yuan: f64,
    pub competing_pari_passu_unsecured_debt_million_yuan: f64,
    pub trustee_property_preservation_freeze_capture_ratio: f64,
    pub passive_unpreserved_asset_dissipation_ratio: f64,
    pub trustee_litigation_and_preservation_cost_ratio: f64,
    pub discount_rate_over_resolution_horizon: f64,
    pub expected_resolution_horizon_years: f64,
}

impl CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        overdue_penalty_per_100: f64,
        issuer_cross_default_debt_amount_million_yuan: f64,
        prospectus_cross_default_threshold_million_yuan: f64,
        bondholder_meeting_attendance_par_ratio: f64,
        affirmative_acceleration_vote_ratio_of_present: f64,
        issuer_total_unencumbered_realizable_assets_million_yuan: f64,
        competing_pari_passu_unsecured_debt_million_yuan: f64,
        trustee_property_preservation_freeze_capture_ratio: f64,
        passive_unpreserved_asset_dissipation_ratio: f64,
        trustee_litigation_and_preservation_cost_ratio: f64,
        discount_rate_over_resolution_horizon: f64,
        expected_resolution_horizon_years: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let outstanding_cb_par_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(10.0, 50_000.0);
        let accrued_coupon_and_overdue_penalty_per_100 = (bridge.accrued_interest_per_100.max(0.0)
            + overdue_penalty_per_100.max(0.0))
        .clamp(0.0, 30.0);
        Ok(Self {
            outstanding_cb_par_million_yuan,
            accrued_coupon_and_overdue_penalty_per_100,
            issuer_cross_default_debt_amount_million_yuan,
            prospectus_cross_default_threshold_million_yuan,
            bondholder_meeting_attendance_par_ratio,
            affirmative_acceleration_vote_ratio_of_present,
            issuer_total_unencumbered_realizable_assets_million_yuan,
            competing_pari_passu_unsecured_debt_million_yuan,
            trustee_property_preservation_freeze_capture_ratio,
            passive_unpreserved_asset_dissipation_ratio,
            trustee_litigation_and_preservation_cost_ratio,
            discount_rate_over_resolution_horizon,
            expected_resolution_horizon_years,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimReport {
    pub total_accelerated_cb_claim_million_yuan: f64,
    pub total_pari_passu_unsecured_claim_pool_million_yuan: f64,
    pub cb_share_of_unsecured_claim_pool_ratio: f64,
    pub preserved_distributable_asset_pool_million_yuan: f64,
    pub unpreserved_dissipated_asset_pool_million_yuan: f64,
    pub active_preservation_gross_recovery_per_100: f64,
    pub active_preservation_discounted_net_recovery_per_100: f64,
    pub passive_unpreserved_discounted_recovery_per_100: f64,
    pub trustee_preservation_recovery_uplift_per_100: f64,
    pub triggers_prospectus_cross_default_clause: bool,
    pub passes_bondholder_meeting_acceleration_resolution: bool,
}

/// Compare capped pari-passu recoveries; the uplift may be negative after costs.
/// Trigger flags do not gate the scenario valuations. Grace periods, court orders
/// and enforceable creditor priority are not determined by this numerical model.
pub fn evaluate_cb_trustee_default_cross_acceleration_and_solvency_preservation_claim(
    spec: &CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimSpec,
) -> Result<
    CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimReport,
    crate::errors::CcbError,
> {
    let domains = [
        (spec.outstanding_cb_par_million_yuan, 10.0, 50_000.0),
        (spec.accrued_coupon_and_overdue_penalty_per_100, 0.0, 30.0),
        (
            spec.issuer_cross_default_debt_amount_million_yuan,
            0.0,
            100_000.0,
        ),
        (
            spec.prospectus_cross_default_threshold_million_yuan,
            5.0,
            10_000.0,
        ),
        (spec.bondholder_meeting_attendance_par_ratio, 0.0, 1.0),
        (
            spec.affirmative_acceleration_vote_ratio_of_present,
            0.0,
            1.0,
        ),
        (
            spec.issuer_total_unencumbered_realizable_assets_million_yuan,
            0.0,
            100_000.0,
        ),
        (
            spec.competing_pari_passu_unsecured_debt_million_yuan,
            0.0,
            200_000.0,
        ),
        (
            spec.trustee_property_preservation_freeze_capture_ratio,
            0.10,
            1.0,
        ),
        (spec.passive_unpreserved_asset_dissipation_ratio, 0.0, 0.90),
        (
            spec.trustee_litigation_and_preservation_cost_ratio,
            0.0,
            0.15,
        ),
        (spec.discount_rate_over_resolution_horizon, 0.01, 0.30),
        (spec.expected_resolution_horizon_years, 0.25, 5.0),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB trustee cross-acceleration and preservation claim specification".into(),
        ));
    }
    let claim_per_100 = 100.0 + spec.accrued_coupon_and_overdue_penalty_per_100;
    let total_accelerated_cb_claim_million_yuan =
        spec.outstanding_cb_par_million_yuan * (claim_per_100 / 100.0);
    let total_pari_passu_unsecured_claim_pool_million_yuan = total_accelerated_cb_claim_million_yuan
        + spec.competing_pari_passu_unsecured_debt_million_yuan;
    let cb_share_of_unsecured_claim_pool_ratio = total_accelerated_cb_claim_million_yuan
        / total_pari_passu_unsecured_claim_pool_million_yuan;
    let preserved_distributable_asset_pool_million_yuan = spec
        .issuer_total_unencumbered_realizable_assets_million_yuan
        * spec.trustee_property_preservation_freeze_capture_ratio;
    let unpreserved_dissipated_asset_pool_million_yuan = spec
        .issuer_total_unencumbered_realizable_assets_million_yuan
        * (1.0 - spec.passive_unpreserved_asset_dissipation_ratio);
    let active_cb_gross_recovery_million = (preserved_distributable_asset_pool_million_yuan
        * cb_share_of_unsecured_claim_pool_ratio)
        .min(total_accelerated_cb_claim_million_yuan);
    let active_preservation_gross_recovery_per_100 =
        100.0 * active_cb_gross_recovery_million / spec.outstanding_cb_par_million_yuan;
    let df = (-spec.discount_rate_over_resolution_horizon * spec.expected_resolution_horizon_years)
        .exp();
    let active_preservation_discounted_net_recovery_per_100 =
        active_preservation_gross_recovery_per_100
            * (1.0 - spec.trustee_litigation_and_preservation_cost_ratio)
            * df;
    let passive_cb_recovery_million = (unpreserved_dissipated_asset_pool_million_yuan
        * cb_share_of_unsecured_claim_pool_ratio)
        .min(total_accelerated_cb_claim_million_yuan);
    let passive_unpreserved_discounted_recovery_per_100 =
        (100.0 * passive_cb_recovery_million / spec.outstanding_cb_par_million_yuan) * df;
    let trustee_preservation_recovery_uplift_per_100 =
        active_preservation_discounted_net_recovery_per_100
            - passive_unpreserved_discounted_recovery_per_100;
    let triggers_prospectus_cross_default_clause = spec
        .issuer_cross_default_debt_amount_million_yuan
        >= spec.prospectus_cross_default_threshold_million_yuan;
    let passes_bondholder_meeting_acceleration_resolution = triggers_prospectus_cross_default_clause
        && spec.bondholder_meeting_attendance_par_ratio >= 0.50
        && spec.affirmative_acceleration_vote_ratio_of_present > 0.50;
    let report = CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimReport {
        total_accelerated_cb_claim_million_yuan,
        total_pari_passu_unsecured_claim_pool_million_yuan,
        cb_share_of_unsecured_claim_pool_ratio,
        preserved_distributable_asset_pool_million_yuan,
        unpreserved_dissipated_asset_pool_million_yuan,
        active_preservation_gross_recovery_per_100,
        active_preservation_discounted_net_recovery_per_100,
        passive_unpreserved_discounted_recovery_per_100,
        trustee_preservation_recovery_uplift_per_100,
        triggers_prospectus_cross_default_clause,
        passes_bondholder_meeting_acceleration_resolution,
    };
    if [
        report.total_accelerated_cb_claim_million_yuan,
        report.total_pari_passu_unsecured_claim_pool_million_yuan,
        report.cb_share_of_unsecured_claim_pool_ratio,
        report.preserved_distributable_asset_pool_million_yuan,
        report.unpreserved_dissipated_asset_pool_million_yuan,
        report.active_preservation_gross_recovery_per_100,
        report.active_preservation_discounted_net_recovery_per_100,
        report.passive_unpreserved_discounted_recovery_per_100,
        report.trustee_preservation_recovery_uplift_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB trustee cross-acceleration and preservation claim result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Trustee risk and early-sweep scenario. Cash and enforceable support must be
/// non-overlapping amounts supplied by the caller, not inferred legal rights.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementSpec {
    pub maturing_or_puttable_cb_par_million_yuan: f64,
    pub scheduled_coupon_and_redemption_premium_per_100: f64,
    pub solvency_special_account_swept_balance_million_yuan: f64,
    pub issuer_unrestricted_liquid_cash_million_yuan: f64,
    pub days_until_next_coupon_or_redemption_payment: usize,
    pub contractual_early_sweep_lead_days: usize,
    pub issuer_interest_coverage_ebitda_multiple: f64,
    pub controlling_shareholder_pledge_and_freeze_ratio: f64,
    pub guarantor_enforceable_liquidity_support_million_yuan: f64,
    pub has_missed_prior_coupon_or_put_settlement: bool,
}

impl CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementSpec {
    /// Map core principal into the existing cash-sweep schema. Assume a 5-per-100
    /// premium and 45% funding of the resulting obligation, without inferring
    /// collateral enforceability, shareholder freezes or a missed settlement.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let upcoming_cb_repayment_obligation_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(10.0, 50_000.0);
        let scheduled_coupon_and_redemption_premium_per_100 = 5.0;
        let spec = Self {
            maturing_or_puttable_cb_par_million_yuan: upcoming_cb_repayment_obligation_million_yuan,
            scheduled_coupon_and_redemption_premium_per_100,
            solvency_special_account_swept_balance_million_yuan:
                upcoming_cb_repayment_obligation_million_yuan
                    * (1.0 + scheduled_coupon_and_redemption_premium_per_100 / 100.0)
                    * 0.45,
            issuer_unrestricted_liquid_cash_million_yuan:
                (upcoming_cb_repayment_obligation_million_yuan * 0.55).clamp(5.0, 50_000.0),
            days_until_next_coupon_or_redemption_payment: 12,
            contractual_early_sweep_lead_days: 15,
            issuer_interest_coverage_ebitda_multiple: 1.25,
            controlling_shareholder_pledge_and_freeze_ratio: 0.0,
            guarantor_enforceable_liquidity_support_million_yuan: 0.0,
            has_missed_prior_coupon_or_put_settlement: false,
        };
        let _ =
            evaluate_cb_bondholder_trustee_early_intervention_and_credit_risk_management(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementReport {
    pub total_upcoming_solvency_obligation_million_yuan: f64,
    pub solvency_account_sweep_completion_ratio: f64,
    pub solvency_account_funding_shortfall_million_yuan: f64,
    pub all_in_issuer_and_guarantor_liquidity_coverage_ratio: f64,
    pub uncovered_default_exposure_million_yuan: f64,
    pub implied_shortfall_credit_spread_penalty_bps: f64,
    pub regulatory_credit_risk_tier_code: u8,
    pub breaches_early_solvency_sweep_covenant: bool,
    pub requires_trustee_adhoc_report_and_onsite_inspection: bool,
}

/// Apply the supplied four-tier waterfall and liquidity-penalty proxy; this is
/// not a regulatory determination, reporting workflow or cash-sweep instruction.
pub fn evaluate_cb_bondholder_trustee_early_intervention_and_credit_risk_management(
    spec: &CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementSpec,
) -> Result<
    CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementReport,
    crate::errors::CcbError,
> {
    let domains = [
        (
            spec.maturing_or_puttable_cb_par_million_yuan,
            10.0,
            50_000.0,
        ),
        (
            spec.scheduled_coupon_and_redemption_premium_per_100,
            0.5,
            30.0,
        ),
        (
            spec.solvency_special_account_swept_balance_million_yuan,
            0.0,
            100_000.0,
        ),
        (
            spec.issuer_unrestricted_liquid_cash_million_yuan,
            0.0,
            100_000.0,
        ),
        (spec.issuer_interest_coverage_ebitda_multiple, -20.0, 50.0),
        (
            spec.controlling_shareholder_pledge_and_freeze_ratio,
            0.0,
            1.0,
        ),
        (
            spec.guarantor_enforceable_liquidity_support_million_yuan,
            0.0,
            100_000.0,
        ),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
        || !(1..=180).contains(&spec.days_until_next_coupon_or_redemption_payment)
        || !(3..=30).contains(&spec.contractual_early_sweep_lead_days)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB trustee early intervention and credit risk management specification".into(),
        ));
    }
    let total_upcoming_solvency_obligation_million_yuan = spec
        .maturing_or_puttable_cb_par_million_yuan
        * (1.0 + spec.scheduled_coupon_and_redemption_premium_per_100 / 100.0);
    let solvency_account_sweep_completion_ratio = (spec
        .solvency_special_account_swept_balance_million_yuan
        / total_upcoming_solvency_obligation_million_yuan)
        .min(1.0);
    let solvency_account_funding_shortfall_million_yuan =
        (total_upcoming_solvency_obligation_million_yuan
            - spec.solvency_special_account_swept_balance_million_yuan)
            .max(0.0);
    let total_available_liquidity_million = spec
        .solvency_special_account_swept_balance_million_yuan
        + spec.issuer_unrestricted_liquid_cash_million_yuan
        + spec.guarantor_enforceable_liquidity_support_million_yuan;
    let all_in_issuer_and_guarantor_liquidity_coverage_ratio =
        total_available_liquidity_million / total_upcoming_solvency_obligation_million_yuan;
    let uncovered_default_exposure_million_yuan = (total_upcoming_solvency_obligation_million_yuan
        - total_available_liquidity_million)
        .max(0.0);
    let breaches_early_solvency_sweep_covenant = spec.days_until_next_coupon_or_redemption_payment
        <= spec.contractual_early_sweep_lead_days
        && solvency_account_sweep_completion_ratio < 1.0 - 1e-9;
    let regulatory_credit_risk_tier_code = if spec.has_missed_prior_coupon_or_put_settlement {
        4
    } else if all_in_issuer_and_guarantor_liquidity_coverage_ratio < 1.0
        || breaches_early_solvency_sweep_covenant
        || (spec.issuer_interest_coverage_ebitda_multiple < 0.0
            && spec.controlling_shareholder_pledge_and_freeze_ratio >= 0.80)
    {
        3
    } else if spec.issuer_interest_coverage_ebitda_multiple < 1.5
        || spec.controlling_shareholder_pledge_and_freeze_ratio >= 0.50
        || solvency_account_sweep_completion_ratio < 0.50
    {
        2
    } else {
        1
    };
    let requires_trustee_adhoc_report_and_onsite_inspection =
        regulatory_credit_risk_tier_code >= 3 || breaches_early_solvency_sweep_covenant;
    let shortfall_ratio = 1.0 - all_in_issuer_and_guarantor_liquidity_coverage_ratio.min(1.0);
    let implied_shortfall_credit_spread_penalty_bps = 2_000.0 * shortfall_ratio
        + if breaches_early_solvency_sweep_covenant {
            250.0
        } else {
            0.0
        }
        + if spec.has_missed_prior_coupon_or_put_settlement {
            1_500.0
        } else {
            0.0
        };
    let report = CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementReport {
        total_upcoming_solvency_obligation_million_yuan,
        solvency_account_sweep_completion_ratio,
        solvency_account_funding_shortfall_million_yuan,
        all_in_issuer_and_guarantor_liquidity_coverage_ratio,
        uncovered_default_exposure_million_yuan,
        implied_shortfall_credit_spread_penalty_bps,
        regulatory_credit_risk_tier_code,
        breaches_early_solvency_sweep_covenant,
        requires_trustee_adhoc_report_and_onsite_inspection,
    };
    if [
        report.total_upcoming_solvency_obligation_million_yuan,
        report.solvency_account_sweep_completion_ratio,
        report.solvency_account_funding_shortfall_million_yuan,
        report.all_in_issuer_and_guarantor_liquidity_coverage_ratio,
        report.uncovered_default_exposure_million_yuan,
        report.implied_shortfall_credit_spread_penalty_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB trustee early intervention and credit risk management result is non-finite".into(),
        ));
    }
    Ok(report)
}
