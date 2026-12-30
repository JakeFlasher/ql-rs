//! Guarantee and collateral credit enhancement, NAFMII CRMW synthetic asset swaps, and special-purpose trust CBO tranche waterfall analytics.

use super::super::common::all_finite;
use super::super::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditEnhancementGuaranteeSpec {
    pub issue_par_million_cny: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub annual_coupon_rate: f64,
    pub maturity_redemption_price_100: f64,
    pub issuer_standalone_annual_default_prob: f64,
    pub guarantor_annual_default_prob: f64,
    pub issuer_guarantor_asset_correlation: f64,
    pub standalone_unsecured_recovery_rate: f64,
    pub pledged_collateral_market_value_million_cny: f64,
    pub collateral_liquidation_haircut_fraction: f64,
}

impl CbCreditEnhancementGuaranteeSpec {
    /// Build an illustrative guarantee scenario, not inferred guarantor terms.
    /// Outstanding principal is used as the million-CNY issue-size proxy; tenor
    /// and redemption come from the contract. Assumptions are 2.5% risk-free,
    /// 1% coupon, 2%/1% issuer/guarantor default probabilities, 40% correlation
    /// and unsecured recovery, and 120% collateral coverage with a 30% haircut.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let issue_par_million_cny = ctx.contract.state.outstanding_principal;
        let spec = Self {
            issue_par_million_cny,
            maturity_years: bridge.remaining_maturity_years,
            risk_free_rate: 0.025,
            annual_coupon_rate: 0.01,
            maturity_redemption_price_100: ctx.contract.spec.spec.maturity_redemption_pct,
            issuer_standalone_annual_default_prob: 0.02,
            guarantor_annual_default_prob: 0.01,
            issuer_guarantor_asset_correlation: 0.40,
            standalone_unsecured_recovery_rate: 0.40,
            pledged_collateral_market_value_million_cny: 1.20 * issue_par_million_cny,
            collateral_liquidation_haircut_fraction: 0.30,
        };
        evaluate_cb_credit_enhancement_and_double_default_recovery(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditEnhancementGuaranteeReport {
    pub gross_collateral_coverage_ratio: f64,
    pub stressed_collateral_recovery_rate: f64,
    pub effective_combined_recovery_rate: f64,
    pub joint_double_default_annual_prob: f64,
    pub standalone_credit_spread_bps: f64,
    pub enhanced_credit_spread_bps: f64,
    pub credit_spread_compression_bps: f64,
    pub pure_bond_floor_standalone_100: f64,
    pub pure_bond_floor_enhanced_100: f64,
    pub bond_floor_uplift_100: f64,
}

// Fréchet bounds apply to a Gaussian copula as well as a proposed
// correlation between Bernoulli default indicators.
fn joint_default(p: f64, q: f64, joint: f64) -> f64 {
    joint.clamp((p + q - 1.).max(0.), p.min(q))
}

// Collateral secures up to par. Unsecured recovery applies to the deficiency.
fn secured_lgd(collateral: f64, recovery: f64) -> f64 {
    (1. - collateral.min(1.)) * (1. - recovery)
}

/// Annual Gaussian asset copula and constant risky yield. The final
/// coupon is included in the supplied maturity redemption price.
pub fn evaluate_cb_credit_enhancement_and_double_default_recovery(
    spec: &CbCreditEnhancementGuaranteeSpec,
) -> Result<CbCreditEnhancementGuaranteeReport, crate::errors::CcbError> {
    let numeric_inputs = [
        spec.issue_par_million_cny,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.annual_coupon_rate,
        spec.maturity_redemption_price_100,
        spec.issuer_standalone_annual_default_prob,
        spec.guarantor_annual_default_prob,
        spec.issuer_guarantor_asset_correlation,
        spec.standalone_unsecured_recovery_rate,
        spec.pledged_collateral_market_value_million_cny,
        spec.collateral_liquidation_haircut_fraction,
    ];
    if !all_finite(&numeric_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "credit-enhancement inputs must be finite".into(),
        ));
    }
    if spec.issue_par_million_cny <= 0.0
        || !(0.0 < spec.maturity_years && spec.maturity_years <= 10.0)
        || !(-0.02..=0.15).contains(&spec.risk_free_rate)
        || !(0.0..=0.15).contains(&spec.annual_coupon_rate)
        || !(100.0..=150.0).contains(&spec.maturity_redemption_price_100)
        || !(0.0 < spec.issuer_standalone_annual_default_prob
            && spec.issuer_standalone_annual_default_prob < 0.50)
        || !(0.0 < spec.guarantor_annual_default_prob && spec.guarantor_annual_default_prob < 0.50)
        || !(0.0..=0.95).contains(&spec.issuer_guarantor_asset_correlation)
        || !(0.0..=0.90).contains(&spec.standalone_unsecured_recovery_rate)
        || spec.pledged_collateral_market_value_million_cny < 0.0
        || !(0.0..=0.90).contains(&spec.collateral_liquidation_haircut_fraction)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "credit-enhancement inputs are outside their domains".into(),
        ));
    }

    let gross_collateral_coverage_ratio =
        spec.pledged_collateral_market_value_million_cny / spec.issue_par_million_cny;
    let stressed_collateral_recovery_rate = (gross_collateral_coverage_ratio
        * (1.0 - spec.collateral_liquidation_haircut_fraction))
        .clamp(0.0, 1.0);
    let lgd = secured_lgd(
        stressed_collateral_recovery_rate,
        spec.standalone_unsecured_recovery_rate,
    );
    let effective_combined_recovery_rate = stressed_collateral_recovery_rate
        + (1. - stressed_collateral_recovery_rate) * spec.standalone_unsecured_recovery_rate;
    let p = spec.issuer_standalone_annual_default_prob;
    let q = spec.guarantor_annual_default_prob;
    let rho = spec.issuer_guarantor_asset_correlation;
    // A surviving guarantor can be far rarer than issuer default. Price
    // that event directly when its conditional probability at the issuer
    // threshold is below one half. Only one bivariate CDF is needed.
    let (joint_double_default_annual_prob, protected) = if rho == 0. {
        (p * q, p * (1. - q))
    } else {
        let a = ql_math::inv_norm_cdf(p);
        let b = ql_math::inv_norm_cdf(q);
        if b > rho * a {
            let paid = ql_math::bivariate_normal_cdf(a, -b, -rho).clamp(0., p);
            (joint_default(p, q, p - paid), paid)
        } else {
            let joint = joint_default(p, q, ql_math::bivariate_normal_cdf(a, b, rho));
            (joint, p - joint)
        }
    };
    let standalone_hazard = -(-p).ln_1p();
    let enhanced_hazard = -(-joint_double_default_annual_prob).ln_1p();
    let standalone_credit_spread =
        standalone_hazard * (1.0 - spec.standalone_unsecured_recovery_rate);
    let enhanced_credit_spread = enhanced_hazard * lgd;
    let standalone_credit_spread_bps = 10_000.0 * standalone_credit_spread;
    let enhanced_credit_spread_bps = 10_000.0 * enhanced_credit_spread;
    let hazard_reduction = (protected / (1. - p)).ln_1p();
    let compression = (hazard_reduction + enhanced_hazard * stressed_collateral_recovery_rate)
        * (1. - spec.standalone_unsecured_recovery_rate);
    let credit_spread_compression_bps = compression * 10_000.;
    let mut pure_bond_floor_standalone_100 = 0.;
    let mut pure_bond_floor_enhanced_100 = 0.;
    let mut bond_floor_uplift_100 = 0.;
    let periods = spec.maturity_years.ceil() as usize;
    for left in (0..periods).rev() {
        let t = spec.maturity_years - left as f64;
        let cash = if left == 0 {
            spec.maturity_redemption_price_100
        } else {
            100. * spec.annual_coupon_rate
        };
        let pv = cash * (-(spec.risk_free_rate + standalone_credit_spread) * t).exp();
        pure_bond_floor_standalone_100 += pv;
        pure_bond_floor_enhanced_100 +=
            cash * (-(spec.risk_free_rate + enhanced_credit_spread) * t).exp();
        bond_floor_uplift_100 += pv * (compression * t).exp_m1();
    }
    let report = CbCreditEnhancementGuaranteeReport {
        gross_collateral_coverage_ratio,
        stressed_collateral_recovery_rate,
        effective_combined_recovery_rate,
        joint_double_default_annual_prob,
        standalone_credit_spread_bps,
        enhanced_credit_spread_bps,
        credit_spread_compression_bps,
        pure_bond_floor_standalone_100,
        pure_bond_floor_enhanced_100,
        bond_floor_uplift_100,
    };
    if [
        report.gross_collateral_coverage_ratio,
        report.stressed_collateral_recovery_rate,
        report.effective_combined_recovery_rate,
        report.joint_double_default_annual_prob,
        report.standalone_credit_spread_bps,
        report.enhanced_credit_spread_bps,
        report.credit_spread_compression_bps,
        report.pure_bond_floor_standalone_100,
        report.pure_bond_floor_enhanced_100,
        report.bond_floor_uplift_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "credit-enhancement result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGuaranteeAndPledgeCreditEnhancementSpec {
    pub outstanding_cb_principal_and_interest_billion_yuan: f64,
    pub pledged_asset_market_value_billion_yuan: f64,
    pub contractual_maintenance_coverage_ratio: f64,
    pub standalone_issuer_credit_spread_bps: f64,
    pub guarantor_credit_spread_bps: f64,
    pub guarantor_credit_substitution_weight: f64,
    pub guarantor_default_correlation: f64,
    pub unenhanced_pure_bond_floor_yuan: f64,
    pub effective_bond_floor_duration_years: f64,
}

impl CbGuaranteeAndPledgeCreditEnhancementSpec {
    /// Bridge principal, floor and duration; explicit enhancement assumptions
    /// remain subject to evaluator validation.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pledged_asset_market_value_billion_yuan: f64,
        contractual_maintenance_coverage_ratio: f64,
        standalone_issuer_credit_spread_bps: f64,
        guarantor_credit_spread_bps: f64,
        guarantor_credit_substitution_weight: f64,
        guarantor_default_correlation: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let outstanding_cb_principal_and_interest_billion_yuan =
            (ctx.contract.state.outstanding_principal / 1_000.0).clamp(0.05, 50.0);
        let unenhanced_pure_bond_floor_yuan = bridge.engine_bond_floor_per_100.clamp(60.0, 115.0);
        let effective_bond_floor_duration_years = bridge.remaining_maturity_years.clamp(0.20, 6.0);
        Ok(Self {
            outstanding_cb_principal_and_interest_billion_yuan,
            pledged_asset_market_value_billion_yuan,
            contractual_maintenance_coverage_ratio,
            standalone_issuer_credit_spread_bps,
            guarantor_credit_spread_bps,
            guarantor_credit_substitution_weight,
            guarantor_default_correlation,
            unenhanced_pure_bond_floor_yuan,
            effective_bond_floor_duration_years,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGuaranteeAndPledgeCreditEnhancementReport {
    pub pledged_collateral_coverage_ratio: f64,
    pub collateral_top_up_shortfall_billion_yuan: f64,
    pub is_collateral_top_up_triggered: bool,
    pub effective_enhanced_credit_spread_bps: f64,
    pub credit_enhancement_spread_compression_bps: f64,
    pub pure_bond_floor_uplift_yuan: f64,
    pub enhanced_pure_bond_floor_yuan: f64,
}

pub fn evaluate_cb_guarantee_and_pledge_credit_enhancement(
    spec: &CbGuaranteeAndPledgeCreditEnhancementSpec,
) -> Result<CbGuaranteeAndPledgeCreditEnhancementReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_cb_principal_and_interest_billion_yuan,
        spec.pledged_asset_market_value_billion_yuan,
        spec.contractual_maintenance_coverage_ratio,
        spec.standalone_issuer_credit_spread_bps,
        spec.guarantor_credit_spread_bps,
        spec.guarantor_credit_substitution_weight,
        spec.guarantor_default_correlation,
        spec.unenhanced_pure_bond_floor_yuan,
        spec.effective_bond_floor_duration_years,
    ];
    let valid = all_finite(&finite_fields)
        && (0.05..=50.0).contains(&spec.outstanding_cb_principal_and_interest_billion_yuan)
        && (0.0..=100.0).contains(&spec.pledged_asset_market_value_billion_yuan)
        && (1.0..=3.0).contains(&spec.contractual_maintenance_coverage_ratio)
        && (50.0..=1_500.0).contains(&spec.standalone_issuer_credit_spread_bps)
        && (10.0..=spec.standalone_issuer_credit_spread_bps)
            .contains(&spec.guarantor_credit_spread_bps)
        && (0.0..=1.0).contains(&spec.guarantor_credit_substitution_weight)
        && (0.0..=0.90).contains(&spec.guarantor_default_correlation)
        && (60.0..=115.0).contains(&spec.unenhanced_pure_bond_floor_yuan)
        && (0.20..=6.0).contains(&spec.effective_bond_floor_duration_years);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB guarantee and pledge credit enhancement input is invalid".into(),
        ));
    }

    let pledged_collateral_coverage_ratio = spec.pledged_asset_market_value_billion_yuan
        / spec.outstanding_cb_principal_and_interest_billion_yuan;
    let collateral_top_up_shortfall_billion_yuan = (spec.contractual_maintenance_coverage_ratio
        * spec.outstanding_cb_principal_and_interest_billion_yuan
        - spec.pledged_asset_market_value_billion_yuan)
        .max(0.0);
    let is_collateral_top_up_triggered =
        pledged_collateral_coverage_ratio < spec.contractual_maintenance_coverage_ratio;
    let standalone = spec.standalone_issuer_credit_spread_bps;
    let credit_enhancement_spread_compression_bps = (standalone
        * spec.guarantor_credit_substitution_weight
        * (1. - spec.guarantor_default_correlation))
        .min(standalone - spec.guarantor_credit_spread_bps);
    let effective_enhanced_credit_spread_bps =
        standalone - credit_enhancement_spread_compression_bps;
    let pure_bond_floor_uplift_yuan = spec.unenhanced_pure_bond_floor_yuan
        * (credit_enhancement_spread_compression_bps / 10_000.0)
        * spec.effective_bond_floor_duration_years;
    let enhanced_pure_bond_floor_yuan =
        spec.unenhanced_pure_bond_floor_yuan + pure_bond_floor_uplift_yuan;
    let report = CbGuaranteeAndPledgeCreditEnhancementReport {
        pledged_collateral_coverage_ratio,
        collateral_top_up_shortfall_billion_yuan,
        is_collateral_top_up_triggered,
        effective_enhanced_credit_spread_bps,
        credit_enhancement_spread_compression_bps,
        pure_bond_floor_uplift_yuan,
        enhanced_pure_bond_floor_yuan,
    };
    let numeric_fields = [
        report.pledged_collateral_coverage_ratio,
        report.collateral_top_up_shortfall_billion_yuan,
        report.effective_enhanced_credit_spread_bps,
        report.credit_enhancement_spread_compression_bps,
        report.pure_bond_floor_uplift_yuan,
        report.enhanced_pure_bond_floor_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB guarantee and pledge credit enhancement result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a CRMW-protected, repo-financed synthetic convertible-bond
/// asset swap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrmwSyntheticAssetSwapSpec {
    pub cb_dirty_price_per_100: f64,
    pub cb_promised_ytm_annual: f64,
    pub remaining_maturity_years: f64,
    pub crmw_protection_notional_ratio: f64,
    pub crmw_upfront_fee_bps: f64,
    pub crmw_running_spread_bps: f64,
    pub repo_funding_rate_annual: f64,
    pub csdc_repo_pledge_haircut_ratio: f64,
    pub embedded_equity_call_value_per_100: f64,
    pub unhedged_default_recovery_rate: f64,
}

impl CbCrmwSyntheticAssetSwapSpec {
    /// Construct the synthetic asset-swap inputs from the resolved CB
    /// contract/market bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_promised_ytm_annual: f64,
        crmw_protection_notional_ratio: f64,
        crmw_upfront_fee_bps: f64,
        crmw_running_spread_bps: f64,
        repo_funding_rate_annual: f64,
        csdc_repo_pledge_haircut_ratio: f64,
        unhedged_default_recovery_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            cb_promised_ytm_annual,
            remaining_maturity_years: bridge.remaining_maturity_years.clamp(0.05, 10.0),
            crmw_protection_notional_ratio,
            crmw_upfront_fee_bps,
            crmw_running_spread_bps,
            repo_funding_rate_annual,
            csdc_repo_pledge_haircut_ratio,
            embedded_equity_call_value_per_100: (bridge.effective_dirty_price_per_100
                - bridge.engine_bond_floor_per_100)
                .clamp(0.0, 200.0),
            unhedged_default_recovery_rate,
        };
        if !cb_crmw_synthetic_asset_swap_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CRMW synthetic asset-swap input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Results for a CRMW-protected, repo-financed synthetic asset swap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrmwSyntheticAssetSwapReport {
    pub annualized_crmw_protection_cost_rate: f64,
    pub unlevered_credit_hedged_net_carry_rate: f64,
    pub self_funded_equity_margin_per_100: f64,
    pub levered_credit_hedged_carry_roe: f64,
    pub default_event_net_payout_per_100: f64,
    pub default_jump_to_par_windfall_per_100: f64,
    pub synthetic_package_economic_surplus_per_100: f64,
    pub is_negative_basis_arbitrage_locked: bool,
}

fn cb_crmw_synthetic_asset_swap_inputs_valid(spec: &CbCrmwSyntheticAssetSwapSpec) -> bool {
    let finite_fields = [
        spec.cb_dirty_price_per_100,
        spec.cb_promised_ytm_annual,
        spec.remaining_maturity_years,
        spec.crmw_protection_notional_ratio,
        spec.crmw_upfront_fee_bps,
        spec.crmw_running_spread_bps,
        spec.repo_funding_rate_annual,
        spec.csdc_repo_pledge_haircut_ratio,
        spec.embedded_equity_call_value_per_100,
        spec.unhedged_default_recovery_rate,
    ];
    all_finite(&finite_fields)
        && spec.cb_dirty_price_per_100 > 0.0
        && spec.cb_dirty_price_per_100 <= 300.0
        && (-0.20..=1.0).contains(&spec.cb_promised_ytm_annual)
        && spec.remaining_maturity_years > 0.0
        && spec.remaining_maturity_years <= 10.0
        && spec.crmw_protection_notional_ratio > 0.0
        && spec.crmw_protection_notional_ratio <= 1.0
        && (0.0..=2_000.0).contains(&spec.crmw_upfront_fee_bps)
        && (0.0..=2_000.0).contains(&spec.crmw_running_spread_bps)
        && (0.0..=0.25).contains(&spec.repo_funding_rate_annual)
        && spec.csdc_repo_pledge_haircut_ratio > 0.0
        && spec.csdc_repo_pledge_haircut_ratio < 1.0
        && (0.0..=200.0).contains(&spec.embedded_equity_call_value_per_100)
        && (0.0..=1.0).contains(&spec.unhedged_default_recovery_rate)
}

/// Fees in basis points apply to the insured share of 100 par. Supply
/// the total upfront fee after any contractual day-count adjustment and
/// an annual running spread. The cost rate amortizes the upfront fee
/// linearly and expresses total annual fees per unit of dirty price.
///
/// Only the bond is financed in repo. Equity funds the haircut and upfront
/// fee. Surplus uses simple funded carry over the term plus the supplied
/// option value. The basis indicator requires positive funded carry and
/// nonnegative immediate default P&L after upfront. This screen assumes
/// timely protection and ignores execution and counterparty risk.
pub fn evaluate_cb_crmw_synthetic_asset_swap(
    spec: &CbCrmwSyntheticAssetSwapSpec,
) -> Result<CbCrmwSyntheticAssetSwapReport, crate::errors::CcbError> {
    if !cb_crmw_synthetic_asset_swap_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CRMW synthetic asset-swap input is invalid".into(),
        ));
    }
    // Keep cash and term separate until annualization. A short term can
    // overflow a raw bps-per-year intermediate even for a tiny hedge.
    let wide = ql_ad::ScaledJetCoeff::from_f64;
    let insured_per_bp = wide(spec.crmw_protection_notional_ratio) / 100.;
    let upfront = insured_per_bp * spec.crmw_upfront_fee_bps;
    let t = spec.remaining_maturity_years;
    let annual_fees = upfront / t + insured_per_bp * spec.crmw_running_spread_bps;
    let price = wide(spec.cb_dirty_price_per_100);
    let margin = price * spec.csdc_repo_pledge_haircut_ratio;
    let repo_interest = (price - margin) * spec.repo_funding_rate_annual;
    let net = price * spec.cb_promised_ytm_annual - annual_fees;
    let funded = net - repo_interest;
    let equity = margin + upfront;
    let annualized_crmw_protection_cost_rate = (annual_fees / price).to_f64();
    let unlevered_credit_hedged_net_carry_rate = (net / price).to_f64();
    let self_funded_equity_margin_per_100 = equity.to_f64();
    let levered_credit_hedged_carry_roe = (funded / equity).to_f64();
    let covered = wide(100.) * spec.crmw_protection_notional_ratio;
    let payout = covered + (wide(100.) - covered) * spec.unhedged_default_recovery_rate;
    let default_event_net_payout_per_100 = payout.to_f64();
    let default_jump_to_par_windfall_per_100 = (payout - price - upfront).to_f64();
    let synthetic_package_economic_surplus_per_100 =
        (wide(spec.embedded_equity_call_value_per_100) + funded * t).to_f64();
    let report = CbCrmwSyntheticAssetSwapReport {
        annualized_crmw_protection_cost_rate,
        unlevered_credit_hedged_net_carry_rate,
        self_funded_equity_margin_per_100,
        levered_credit_hedged_carry_roe,
        default_event_net_payout_per_100,
        default_jump_to_par_windfall_per_100,
        synthetic_package_economic_surplus_per_100,
        is_negative_basis_arbitrage_locked: levered_credit_hedged_carry_roe > 0.0
            && default_jump_to_par_windfall_per_100 >= 0.0,
    };
    let numeric_fields = [
        report.annualized_crmw_protection_cost_rate,
        report.unlevered_credit_hedged_net_carry_rate,
        report.self_funded_equity_margin_per_100,
        report.levered_credit_hedged_carry_roe,
        report.default_event_net_payout_per_100,
        report.default_jump_to_par_windfall_per_100,
        report.synthetic_package_economic_surplus_per_100,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CRMW synthetic asset-swap result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Joint-and-several guarantee and first-priority collateral recovery inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditEnhancementGuaranteeValuationSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub issuer_standalone_default_prob_annual: f64,
    pub guarantor_default_prob_annual: f64,
    pub issuer_guarantor_default_correlation: f64,
    pub issuer_unsecured_recovery_rate: f64,
    pub pledged_collateral_market_value_million_yuan: f64,
    pub collateral_distressed_liquidation_haircut: f64,
    pub unenhanced_pure_bond_floor_per_100: f64,
    pub remaining_maturity_years: f64,
}

impl CbCreditEnhancementGuaranteeValuationSpec {
    /// Bridge the floor and maturity, retaining the existing resolved-principal
    /// proxy convention. The core state is per unit, not issue-level million-yuan
    /// par; callers with issue data should replace the explicit outstanding par.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        issuer_standalone_default_prob_annual: f64,
        guarantor_default_prob_annual: f64,
        issuer_guarantor_default_correlation: f64,
        issuer_unsecured_recovery_rate: f64,
        pledged_collateral_market_value_million_yuan: f64,
        collateral_distressed_liquidation_haircut: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 50_000.0),
            issuer_standalone_default_prob_annual,
            guarantor_default_prob_annual,
            issuer_guarantor_default_correlation,
            issuer_unsecured_recovery_rate,
            pledged_collateral_market_value_million_yuan,
            collateral_distressed_liquidation_haircut,
            unenhanced_pure_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 104.0),
            remaining_maturity_years: bridge.remaining_maturity_years.clamp(0.10, 6.0),
        };
        evaluate_cb_credit_enhancement_guarantee_and_pledge_uplift(&spec)?;
        Ok(spec)
    }
}

/// Correlated-default loss reduction, secured recovery, and bond-floor uplift.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditEnhancementGuaranteeValuationReport {
    pub joint_issuer_guarantor_default_prob_annual: f64,
    pub default_probability_reduction_factor: f64,
    pub distressed_collateral_coverage_ratio: f64,
    pub enhanced_loss_given_default_rate: f64,
    pub annual_credit_spread_compression_bps: f64,
    pub guarantee_bond_floor_uplift_per_100: f64,
    pub enhanced_pure_bond_floor_per_100: f64,
    pub qualifies_for_rating_notch_upgrade: bool,
}

/// Apply the specified clipped Lucas Bernoulli joint-default approximation and
/// collateral-first recovery waterfall. The rating flag is a scenario screen,
/// not a rating-agency decision or a guarantee-enforceability determination.
pub fn evaluate_cb_credit_enhancement_guarantee_and_pledge_uplift(
    spec: &CbCreditEnhancementGuaranteeValuationSpec,
) -> Result<CbCreditEnhancementGuaranteeValuationReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_cb_par_million_yuan,
        spec.issuer_standalone_default_prob_annual,
        spec.guarantor_default_prob_annual,
        spec.issuer_guarantor_default_correlation,
        spec.issuer_unsecured_recovery_rate,
        spec.pledged_collateral_market_value_million_yuan,
        spec.collateral_distressed_liquidation_haircut,
        spec.unenhanced_pure_bond_floor_per_100,
        spec.remaining_maturity_years,
    ];
    let valid = all_finite(&finite_fields)
        && (10.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (0.0005..=0.50).contains(&spec.issuer_standalone_default_prob_annual)
        && (0.0..=spec.issuer_standalone_default_prob_annual)
            .contains(&spec.guarantor_default_prob_annual)
        && (-0.20..=0.95).contains(&spec.issuer_guarantor_default_correlation)
        && (0.0..=0.90).contains(&spec.issuer_unsecured_recovery_rate)
        && (0.0..=100_000.0).contains(&spec.pledged_collateral_market_value_million_yuan)
        && (0.0..=0.90).contains(&spec.collateral_distressed_liquidation_haircut)
        && (40.0..=105.0).contains(&spec.unenhanced_pure_bond_floor_per_100)
        && (0.05..=6.0).contains(&spec.remaining_maturity_years);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb credit enhancement guarantee valuation spec".to_string(),
        ));
    }

    let p_i = spec.issuer_standalone_default_prob_annual;
    let p_g = spec.guarantor_default_prob_annual;
    let rho = spec.issuer_guarantor_default_correlation;
    let covariance = rho * (p_i * (1. - p_i)).sqrt() * (p_g * (1. - p_g)).sqrt();
    let joint_issuer_guarantor_default_prob_annual =
        joint_default(p_i, p_g, p_i * p_g + covariance);
    let default_probability_reduction_factor =
        (p_i - joint_issuer_guarantor_default_prob_annual) / p_i;
    let distressed_collateral_coverage_ratio = (spec.pledged_collateral_market_value_million_yuan
        * (1.0 - spec.collateral_distressed_liquidation_haircut))
        / spec.outstanding_cb_par_million_yuan;
    let unenhanced_lgd = 1.0 - spec.issuer_unsecured_recovery_rate;
    let enhanced_loss_given_default_rate = secured_lgd(
        distressed_collateral_coverage_ratio,
        spec.issuer_unsecured_recovery_rate,
    );
    let annual_credit_spread_compression_bps = (p_i * unenhanced_lgd
        - joint_issuer_guarantor_default_prob_annual * enhanced_loss_given_default_rate)
        * 10_000.0;
    let enhanced_pure_bond_floor_per_100 = (spec.unenhanced_pure_bond_floor_per_100
        * (annual_credit_spread_compression_bps * 1e-4 * spec.remaining_maturity_years).exp())
    .min(105.0);
    let guarantee_bond_floor_uplift_per_100 =
        enhanced_pure_bond_floor_per_100 - spec.unenhanced_pure_bond_floor_per_100;
    let qualifies_for_rating_notch_upgrade = annual_credit_spread_compression_bps >= 50.0
        || distressed_collateral_coverage_ratio >= 1.20;
    let report = CbCreditEnhancementGuaranteeValuationReport {
        joint_issuer_guarantor_default_prob_annual,
        default_probability_reduction_factor,
        distressed_collateral_coverage_ratio,
        enhanced_loss_given_default_rate,
        annual_credit_spread_compression_bps,
        guarantee_bond_floor_uplift_per_100,
        enhanced_pure_bond_floor_per_100,
        qualifies_for_rating_notch_upgrade,
    };
    if [
        report.joint_issuer_guarantor_default_prob_annual,
        report.default_probability_reduction_factor,
        report.distressed_collateral_coverage_ratio,
        report.enhanced_loss_given_default_rate,
        report.annual_credit_spread_compression_bps,
        report.guarantee_bond_floor_uplift_per_100,
        report.enhanced_pure_bond_floor_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb credit enhancement guarantee valuation spec".to_string(),
        ));
    }
    Ok(report)
}

/// Stylized credit-protection basis scenario. AAA floor and mismatch haircut
/// are supplied valuations, not a guarantee that CRMW eliminates every risk.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageSpec {
    pub cb_dirty_price_per_100: f64,
    pub unprotected_risky_bond_floor_per_100: f64,
    pub aaa_protected_bond_floor_per_100: f64,
    pub crmw_notional_coverage_ratio: f64,
    pub crmw_protection_pv_cost_per_100_notional: f64,
    pub tenor_and_put_mismatch_basis_haircut: f64,
    pub embedded_equity_option_fair_value_per_100: f64,
    pub holding_horizon_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageReport {
    pub effective_protected_floor_uplift_per_100: f64,
    pub synthetic_protected_bond_floor_per_100: f64,
    pub total_cb_plus_crmw_package_cost_per_100: f64,
    pub max_downside_to_synthetic_floor_per_100: f64,
    pub implied_synthetic_call_option_cost_per_100: f64,
    pub net_synthetic_arbitrage_edge_per_100: f64,
    pub annualized_arbitrage_edge_bps: f64,
    pub is_crmw_cb_basis_arbitrage_attractive: bool,
}

/// Compare the protected floor plus supplied equity-option fair value with
/// package cost. The annualized edge is simple, not compounded or executable
/// net profit after funding, trading costs and protection-provider risk.
pub fn evaluate_cb_nafmii_crmw_credit_protection_and_synthetic_convertible_floor_arbitrage(
    spec: &CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageSpec,
) -> Result<
    CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB NAFMII CRMW credit protection and synthetic convertible floor arbitrage input is invalid"
                .into(),
        )
    };
    if [
        spec.cb_dirty_price_per_100,
        spec.unprotected_risky_bond_floor_per_100,
        spec.aaa_protected_bond_floor_per_100,
        spec.crmw_notional_coverage_ratio,
        spec.crmw_protection_pv_cost_per_100_notional,
        spec.tenor_and_put_mismatch_basis_haircut,
        spec.embedded_equity_option_fair_value_per_100,
        spec.holding_horizon_years,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.cb_dirty_price_per_100 <= 30.0
        || spec.cb_dirty_price_per_100 > 130.0
        || spec.unprotected_risky_bond_floor_per_100 <= 20.0
        || spec.unprotected_risky_bond_floor_per_100 > spec.cb_dirty_price_per_100
        || !(spec.unprotected_risky_bond_floor_per_100..=130.0)
            .contains(&spec.aaa_protected_bond_floor_per_100)
        || spec.crmw_notional_coverage_ratio <= 0.0
        || spec.crmw_notional_coverage_ratio > 1.0
        || spec.crmw_protection_pv_cost_per_100_notional <= 0.0
        || spec.crmw_protection_pv_cost_per_100_notional > 40.0
        || !(0.0..=0.50).contains(&spec.tenor_and_put_mismatch_basis_haircut)
        || !(0.0..=100.0).contains(&spec.embedded_equity_option_fair_value_per_100)
        || spec.holding_horizon_years <= 0.10
        || spec.holding_horizon_years > 6.0
    {
        return Err(invalid());
    }
    let raw_floor_spread =
        spec.aaa_protected_bond_floor_per_100 - spec.unprotected_risky_bond_floor_per_100;
    let effective_protected_floor_uplift_per_100 = raw_floor_spread
        * spec.crmw_notional_coverage_ratio
        * (1.0 - spec.tenor_and_put_mismatch_basis_haircut);
    let synthetic_protected_bond_floor_per_100 =
        spec.unprotected_risky_bond_floor_per_100 + effective_protected_floor_uplift_per_100;
    let crmw_cost_per_100 =
        spec.crmw_notional_coverage_ratio * spec.crmw_protection_pv_cost_per_100_notional;
    let total_cb_plus_crmw_package_cost_per_100 = spec.cb_dirty_price_per_100 + crmw_cost_per_100;
    let max_downside_to_synthetic_floor_per_100 =
        (total_cb_plus_crmw_package_cost_per_100 - synthetic_protected_bond_floor_per_100).max(0.0);
    let implied_synthetic_call_option_cost_per_100 =
        total_cb_plus_crmw_package_cost_per_100 - synthetic_protected_bond_floor_per_100;
    let net_synthetic_arbitrage_edge_per_100 = (synthetic_protected_bond_floor_per_100
        + spec.embedded_equity_option_fair_value_per_100)
        - total_cb_plus_crmw_package_cost_per_100;
    let annualized_arbitrage_edge_bps = 10_000.0
        * (net_synthetic_arbitrage_edge_per_100 / total_cb_plus_crmw_package_cost_per_100)
        / spec.holding_horizon_years;
    let is_crmw_cb_basis_arbitrage_attractive = net_synthetic_arbitrage_edge_per_100 > 0.0;
    let report = CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageReport {
        effective_protected_floor_uplift_per_100,
        synthetic_protected_bond_floor_per_100,
        total_cb_plus_crmw_package_cost_per_100,
        max_downside_to_synthetic_floor_per_100,
        implied_synthetic_call_option_cost_per_100,
        net_synthetic_arbitrage_edge_per_100,
        annualized_arbitrage_edge_bps,
        is_crmw_cb_basis_arbitrage_attractive,
    };
    if [
        report.effective_protected_floor_uplift_per_100,
        report.synthetic_protected_bond_floor_per_100,
        report.total_cb_plus_crmw_package_cost_per_100,
        report.max_downside_to_synthetic_floor_per_100,
        report.implied_synthetic_call_option_cost_per_100,
        report.net_synthetic_arbitrage_edge_per_100,
        report.annualized_arbitrage_edge_bps,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Senior/junior trust coverage diagnostics. The gross income proxy
/// includes projected gains. Diversion is the paydown required to restore
/// OC at current NAV, before checking cash availability. IC alone flags a
/// breach. Junior ROE measures signed portfolio P&L on initial capital.
/// The leverage denominator has a floor of one yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerSpec {
    pub cb_portfolio_par_million_cny: f64,
    pub cb_portfolio_market_price_100: f64,
    pub portfolio_weighted_coupon_and_carry_rate: f64,
    pub senior_tranche_principal_million_cny: f64,
    pub junior_tranche_initial_principal_million_cny: f64,
    pub senior_tranche_promised_coupon_rate: f64,
    pub trust_management_and_custody_fee_rate: f64,
    pub min_overcollateralization_trigger_ratio: f64,
    pub min_interest_coverage_trigger_ratio: f64,
    pub expected_annual_portfolio_price_return: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerReport {
    pub portfolio_market_nav_million_cny: f64,
    pub current_overcollateralization_ratio: f64,
    pub annual_gross_portfolio_income_million_cny: f64,
    pub senior_interest_and_trust_fee_hurdle_million_cny: f64,
    pub current_interest_coverage_ratio: f64,
    pub oc_or_ic_diversion_triggered: bool,
    pub senior_principal_diversion_paydown_million_cny: f64,
    pub junior_tranche_current_nav_million_cny: f64,
    pub effective_leverage_ratio: f64,
    pub junior_tranche_expected_roe: f64,
}

pub fn evaluate_cb_special_purpose_trust_cbo_senior_junior_tranche_waterfall_and_default_trigger(
    spec: &CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerSpec,
) -> Result<
    CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "CB trust tranche waterfall inputs or results are invalid".into(),
        )
    };
    if [
        spec.cb_portfolio_par_million_cny,
        spec.cb_portfolio_market_price_100,
        spec.portfolio_weighted_coupon_and_carry_rate,
        spec.senior_tranche_principal_million_cny,
        spec.junior_tranche_initial_principal_million_cny,
        spec.senior_tranche_promised_coupon_rate,
        spec.trust_management_and_custody_fee_rate,
        spec.min_overcollateralization_trigger_ratio,
        spec.min_interest_coverage_trigger_ratio,
        spec.expected_annual_portfolio_price_return,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.cb_portfolio_par_million_cny <= 0.0
        || spec.cb_portfolio_market_price_100 <= 0.0
        || !(0.0..0.30).contains(&spec.portfolio_weighted_coupon_and_carry_rate)
        || spec.senior_tranche_principal_million_cny <= 0.0
        || spec.senior_tranche_principal_million_cny
            >= spec.cb_portfolio_par_million_cny
                * (spec.cb_portfolio_market_price_100 / 100.0)
                * 1.5
        || spec.junior_tranche_initial_principal_million_cny <= 0.0
        || !(0.0..0.20).contains(&spec.senior_tranche_promised_coupon_rate)
        || spec.senior_tranche_promised_coupon_rate <= 0.0
        || !(0.0..0.05).contains(&spec.trust_management_and_custody_fee_rate)
        || !(1.0..=3.0).contains(&spec.min_overcollateralization_trigger_ratio)
        || spec.min_overcollateralization_trigger_ratio <= 1.0
        || !(0.5..=3.0).contains(&spec.min_interest_coverage_trigger_ratio)
        || !(-1.0..2.0).contains(&spec.expected_annual_portfolio_price_return)
    {
        return Err(invalid());
    }

    let portfolio_market_nav_million_cny =
        spec.cb_portfolio_par_million_cny * (spec.cb_portfolio_market_price_100 / 100.0);
    let current_overcollateralization_ratio =
        portfolio_market_nav_million_cny / spec.senior_tranche_principal_million_cny;
    let annual_gross_portfolio_income_million_cny = spec.cb_portfolio_par_million_cny
        * spec.portfolio_weighted_coupon_and_carry_rate
        + portfolio_market_nav_million_cny * spec.expected_annual_portfolio_price_return.max(0.0);
    let senior_interest_and_trust_fee_hurdle_million_cny =
        spec.senior_tranche_principal_million_cny * spec.senior_tranche_promised_coupon_rate
            + portfolio_market_nav_million_cny * spec.trust_management_and_custody_fee_rate;
    let current_interest_coverage_ratio = annual_gross_portfolio_income_million_cny
        / senior_interest_and_trust_fee_hurdle_million_cny;
    let oc_or_ic_diversion_triggered = current_overcollateralization_ratio
        < spec.min_overcollateralization_trigger_ratio
        || current_interest_coverage_ratio < spec.min_interest_coverage_trigger_ratio;
    let senior_principal_diversion_paydown_million_cny =
        if current_overcollateralization_ratio < spec.min_overcollateralization_trigger_ratio {
            (spec.senior_tranche_principal_million_cny
                - portfolio_market_nav_million_cny / spec.min_overcollateralization_trigger_ratio)
                .max(0.0)
        } else {
            0.0
        };
    let junior_tranche_current_nav_million_cny =
        (portfolio_market_nav_million_cny - spec.senior_tranche_principal_million_cny).max(0.0);
    let effective_leverage_ratio = spec.senior_tranche_principal_million_cny
        / junior_tranche_current_nav_million_cny.max(1e-6);
    let net_jun_profit = portfolio_market_nav_million_cny
        * spec.expected_annual_portfolio_price_return
        + spec.cb_portfolio_par_million_cny * spec.portfolio_weighted_coupon_and_carry_rate
        - senior_interest_and_trust_fee_hurdle_million_cny;
    let junior_tranche_expected_roe =
        net_jun_profit / spec.junior_tranche_initial_principal_million_cny;
    let report = CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerReport {
        portfolio_market_nav_million_cny,
        current_overcollateralization_ratio,
        annual_gross_portfolio_income_million_cny,
        senior_interest_and_trust_fee_hurdle_million_cny,
        current_interest_coverage_ratio,
        oc_or_ic_diversion_triggered,
        senior_principal_diversion_paydown_million_cny,
        junior_tranche_current_nav_million_cny,
        effective_leverage_ratio,
        junior_tranche_expected_roe,
    };
    if [
        report.portfolio_market_nav_million_cny,
        report.current_overcollateralization_ratio,
        report.annual_gross_portfolio_income_million_cny,
        report.senior_interest_and_trust_fee_hurdle_million_cny,
        report.current_interest_coverage_ratio,
        report.senior_principal_diversion_paydown_million_cny,
        report.junior_tranche_current_nav_million_cny,
        report.effective_leverage_ratio,
        report.junior_tranche_expected_roe,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
