//! Compound-instrument accounting bifurcation (CAS 22/37), FVTPL volatility, deferred tax, corporate tax shields, SOE NAV impairment unlocks, and EPS/ROE dilution analytics.

use super::{cash_products, decimal_product, price_difference};
use crate::analytics::CbAnalyticsContext;
use crate::analytics::common::{all_finite, solve_yield, validated_bridge};
use ql_curves::YieldTermStructure;
use serde::{Deserialize, Serialize};

// The outstanding-time weight multiplies both extra earnings and new shares.
// Compare annual amounts before weighting so an EPS tie stays anti-dilutive.
fn conversion_eps(income: f64, shares: f64, extra_income: f64, par: f64, price: f64) -> (f64, f64) {
    let per_share_numerator = decimal_product(extra_income, price);
    let margin = cash_products([[extra_income, price, shares], [-income, par, 1.0]]);
    let relative_change = margin / (income * (shares * price + par));
    (per_share_numerator / par, relative_change)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCapexProjectRoeDilutionSpec {
    pub pre_issue_shares_million: f64,
    pub pre_issue_book_equity_million_cny: f64,
    pub pre_issue_baseline_net_income_million_cny: f64,
    pub cb_issue_par_million_cny: f64,
    pub initial_conversion_price: f64,
    pub active_conversion_price: f64,
    pub converted_par_fraction: f64,
    pub project_ramp_up_utilization_rate: f64,
    pub project_steady_state_after_tax_roic: f64,
    pub cb_effective_accounting_interest_rate: f64,
    pub corporate_income_tax_rate: f64,
}

impl CbCapexProjectRoeDilutionSpec {
    /// Build a hypothetical capex scenario using resolved conversion terms and
    /// outstanding principal as the million-CNY issue-size proxy. Assume 1,000
    /// million existing shares, book equity twice issue size, baseline ROE 10%,
    /// 50% conversion, 60% utilization, 12% project ROIC, 4% accounting interest
    /// and 25% tax. These are scenario defaults, not observed issuer financials.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let cb_issue_par_million_cny = ctx.contract.state.outstanding_principal;
        let pre_issue_book_equity_million_cny = 2.0 * cb_issue_par_million_cny;
        let spec = Self {
            pre_issue_shares_million: 1_000.0,
            pre_issue_book_equity_million_cny,
            pre_issue_baseline_net_income_million_cny: 0.10 * pre_issue_book_equity_million_cny,
            cb_issue_par_million_cny,
            initial_conversion_price: ctx.contract.spec.spec.conversion.initial_price,
            active_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            converted_par_fraction: 0.50,
            project_ramp_up_utilization_rate: 0.60,
            project_steady_state_after_tax_roic: 0.12,
            cb_effective_accounting_interest_rate: 0.04,
            corporate_income_tax_rate: 0.25,
        };
        evaluate_cb_capex_project_eps_and_roe_dilution(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCapexProjectRoeDilutionReport {
    pub baseline_pre_issue_eps: f64,
    pub baseline_pre_issue_roe: f64,
    pub converted_new_shares_million: f64,
    pub full_conversion_reset_extra_shares_million: f64,
    pub post_conversion_total_shares_million: f64,
    pub incremental_project_after_tax_profit_million_cny: f64,
    pub remaining_cb_after_tax_interest_expense_million_cny: f64,
    pub pro_forma_net_income_million_cny: f64,
    pub pro_forma_diluted_eps: f64,
    pub pro_forma_book_equity_million_cny: f64,
    pub pro_forma_roe: f64,
    pub eps_accretion_or_dilution_bps: f64,
    pub breakeven_project_roic_for_full_conversion_eps: f64,
}

pub fn evaluate_cb_capex_project_eps_and_roe_dilution(
    spec: &CbCapexProjectRoeDilutionSpec,
) -> Result<CbCapexProjectRoeDilutionReport, crate::errors::CcbError> {
    let inputs = [
        spec.pre_issue_shares_million,
        spec.pre_issue_book_equity_million_cny,
        spec.pre_issue_baseline_net_income_million_cny,
        spec.cb_issue_par_million_cny,
        spec.initial_conversion_price,
        spec.active_conversion_price,
        spec.converted_par_fraction,
        spec.project_ramp_up_utilization_rate,
        spec.project_steady_state_after_tax_roic,
        spec.cb_effective_accounting_interest_rate,
        spec.corporate_income_tax_rate,
    ];
    if !all_finite(&inputs)
        || spec.pre_issue_shares_million <= 0.0
        || spec.pre_issue_book_equity_million_cny <= 0.0
        || spec.pre_issue_baseline_net_income_million_cny <= 0.0
        || !(spec.cb_issue_par_million_cny > 0.0
            && spec.cb_issue_par_million_cny <= spec.pre_issue_book_equity_million_cny)
        || spec.initial_conversion_price <= 0.0
        || !(spec.active_conversion_price > 0.0
            && spec.active_conversion_price <= spec.initial_conversion_price)
        || !(0.0..=1.0).contains(&spec.converted_par_fraction)
        || !(0.0..=1.5).contains(&spec.project_ramp_up_utilization_rate)
        || !(-0.10..=0.50).contains(&spec.project_steady_state_after_tax_roic)
        || !(spec.cb_effective_accounting_interest_rate > 0.0
            && spec.cb_effective_accounting_interest_rate <= 0.15)
        || !(0.0..=0.35).contains(&spec.corporate_income_tax_rate)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "capex project ROE/EPS inputs are outside their domains".into(),
        ));
    }

    let baseline_pre_issue_eps =
        spec.pre_issue_baseline_net_income_million_cny / spec.pre_issue_shares_million;
    let baseline_pre_issue_roe =
        spec.pre_issue_baseline_net_income_million_cny / spec.pre_issue_book_equity_million_cny;
    let converted_par_million_cny = spec.cb_issue_par_million_cny * spec.converted_par_fraction;
    let unconverted_par_million_cny =
        spec.cb_issue_par_million_cny * (1.0 - spec.converted_par_fraction);
    let converted_new_shares_million = converted_par_million_cny / spec.active_conversion_price;
    let full_conversion_reset_extra_shares_million =
        (ql_ad::ScaledJetCoeff::from_f64(spec.cb_issue_par_million_cny)
            * (spec.initial_conversion_price - spec.active_conversion_price)
            / spec.active_conversion_price
            / spec.initial_conversion_price)
            .to_f64();
    let post_conversion_total_shares_million =
        spec.pre_issue_shares_million + converted_new_shares_million;
    let incremental_project_after_tax_profit_million_cny = spec.cb_issue_par_million_cny
        * spec.project_ramp_up_utilization_rate
        * spec.project_steady_state_after_tax_roic;
    let remaining_cb_after_tax_interest_expense_million_cny = unconverted_par_million_cny
        * spec.cb_effective_accounting_interest_rate
        * (1.0 - spec.corporate_income_tax_rate);
    let pro_forma_net_income_million_cny = spec.pre_issue_baseline_net_income_million_cny
        + incremental_project_after_tax_profit_million_cny
        - remaining_cb_after_tax_interest_expense_million_cny;
    let pro_forma_diluted_eps =
        pro_forma_net_income_million_cny / post_conversion_total_shares_million;
    let pro_forma_book_equity_million_cny = spec.pre_issue_book_equity_million_cny
        + converted_par_million_cny
        + pro_forma_net_income_million_cny;
    let pro_forma_roe = pro_forma_net_income_million_cny
        / (spec.pre_issue_book_equity_million_cny + converted_par_million_cny);
    let eps_accretion_or_dilution_bps =
        10_000.0 * (pro_forma_diluted_eps - baseline_pre_issue_eps) / baseline_pre_issue_eps;
    let breakeven_project_roic_for_full_conversion_eps =
        baseline_pre_issue_eps / spec.active_conversion_price;
    let report = CbCapexProjectRoeDilutionReport {
        baseline_pre_issue_eps,
        baseline_pre_issue_roe,
        converted_new_shares_million,
        full_conversion_reset_extra_shares_million,
        post_conversion_total_shares_million,
        incremental_project_after_tax_profit_million_cny,
        remaining_cb_after_tax_interest_expense_million_cny,
        pro_forma_net_income_million_cny,
        pro_forma_diluted_eps,
        pro_forma_book_equity_million_cny,
        pro_forma_roe,
        eps_accretion_or_dilution_bps,
        breakeven_project_roic_for_full_conversion_eps,
    };
    if [
        report.baseline_pre_issue_eps,
        report.baseline_pre_issue_roe,
        report.converted_new_shares_million,
        report.full_conversion_reset_extra_shares_million,
        report.post_conversion_total_shares_million,
        report.incremental_project_after_tax_profit_million_cny,
        report.remaining_cb_after_tax_interest_expense_million_cny,
        report.pro_forma_net_income_million_cny,
        report.pro_forma_diluted_eps,
        report.pro_forma_book_equity_million_cny,
        report.pro_forma_roe,
        report.eps_accretion_or_dilution_bps,
        report.breakeven_project_roic_for_full_conversion_eps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "capex project ROE/EPS result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFundraisingProjectEpsDilutionSpec {
    pub cb_issuance_proceeds_million_yuan: f64,
    pub conversion_price_rmb: f64,
    pub baseline_total_shares_million: f64,
    pub baseline_annual_net_profit_million_yuan: f64,
    pub projected_project_annual_net_profit_million_yuan: f64,
    pub annual_after_tax_coupon_interest_million_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFundraisingProjectEpsDilutionReport {
    pub baseline_eps_yuan: f64,
    pub conversion_new_shares_million: f64,
    pub post_conversion_total_shares_million: f64,
    pub share_dilution_ratio: f64,
    pub pre_conversion_eps_with_project_and_interest_yuan: f64,
    pub post_conversion_fully_diluted_eps_yuan: f64,
    pub eps_accretion_or_dilution_ratio: f64,
    pub projected_project_roic_rate: f64,
    pub breakeven_project_roic_for_non_dilutive_conversion_rate: f64,
    pub is_full_conversion_eps_accretive: bool,
}

pub fn evaluate_cb_fundraising_project_roic_and_eps_dilution_breakeven(
    spec: &CbFundraisingProjectEpsDilutionSpec,
) -> Result<CbFundraisingProjectEpsDilutionReport, crate::errors::CcbError> {
    let valid = spec.cb_issuance_proceeds_million_yuan.is_finite()
        && spec.cb_issuance_proceeds_million_yuan > 10.0
        && spec.cb_issuance_proceeds_million_yuan <= 50_000.0
        && spec.conversion_price_rmb.is_finite()
        && spec.conversion_price_rmb > 0.5
        && spec.conversion_price_rmb <= 2_000.0
        && spec.baseline_total_shares_million.is_finite()
        && spec.baseline_total_shares_million > 10.0
        && spec.baseline_total_shares_million <= 100_000.0
        && spec.baseline_annual_net_profit_million_yuan.is_finite()
        && spec.baseline_annual_net_profit_million_yuan > 1.0
        && spec.baseline_annual_net_profit_million_yuan <= 100_000.0
        && spec
            .projected_project_annual_net_profit_million_yuan
            .is_finite()
        && spec.projected_project_annual_net_profit_million_yuan >= 0.0
        && spec.projected_project_annual_net_profit_million_yuan <= 50_000.0
        && spec
            .annual_after_tax_coupon_interest_million_yuan
            .is_finite()
        && spec.annual_after_tax_coupon_interest_million_yuan >= 0.0
        && spec.annual_after_tax_coupon_interest_million_yuan <= 5_000.0;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "fundraising project ROIC and EPS fields are outside their finite domains".into(),
        ));
    }

    let baseline_eps_yuan =
        spec.baseline_annual_net_profit_million_yuan / spec.baseline_total_shares_million;
    let conversion_new_shares_million =
        spec.cb_issuance_proceeds_million_yuan / spec.conversion_price_rmb;
    let post_conversion_total_shares_million =
        spec.baseline_total_shares_million + conversion_new_shares_million;
    let share_dilution_ratio = conversion_new_shares_million / post_conversion_total_shares_million;
    let pre_conversion_eps_with_project_and_interest_yuan = (spec
        .baseline_annual_net_profit_million_yuan
        + spec.projected_project_annual_net_profit_million_yuan
        - spec.annual_after_tax_coupon_interest_million_yuan)
        / spec.baseline_total_shares_million;
    let post_conversion_fully_diluted_eps_yuan = (spec.baseline_annual_net_profit_million_yuan
        + spec.projected_project_annual_net_profit_million_yuan)
        / post_conversion_total_shares_million;
    let (_, eps_accretion_or_dilution_ratio) = conversion_eps(
        spec.baseline_annual_net_profit_million_yuan,
        spec.baseline_total_shares_million,
        spec.projected_project_annual_net_profit_million_yuan,
        spec.cb_issuance_proceeds_million_yuan,
        spec.conversion_price_rmb,
    );
    let projected_project_roic_rate = spec.projected_project_annual_net_profit_million_yuan
        / spec.cb_issuance_proceeds_million_yuan;
    let breakeven_project_roic_for_non_dilutive_conversion_rate =
        baseline_eps_yuan / spec.conversion_price_rmb;
    let is_full_conversion_eps_accretive = eps_accretion_or_dilution_ratio >= 0.0;
    let report = CbFundraisingProjectEpsDilutionReport {
        baseline_eps_yuan,
        conversion_new_shares_million,
        post_conversion_total_shares_million,
        share_dilution_ratio,
        pre_conversion_eps_with_project_and_interest_yuan,
        post_conversion_fully_diluted_eps_yuan,
        eps_accretion_or_dilution_ratio,
        projected_project_roic_rate,
        breakeven_project_roic_for_non_dilutive_conversion_rate,
        is_full_conversion_eps_accretive,
    };
    if [
        report.baseline_eps_yuan,
        report.conversion_new_shares_million,
        report.post_conversion_total_shares_million,
        report.share_dilution_ratio,
        report.pre_conversion_eps_with_project_and_interest_yuan,
        report.post_conversion_fully_diluted_eps_yuan,
        report.eps_accretion_or_dilution_ratio,
        report.projected_project_roic_rate,
        report.breakeven_project_roic_for_non_dilutive_conversion_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "fundraising project ROIC and EPS result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCompoundInstrumentAccountingBifurcationSpec {
    pub par_value_yuan: f64,
    pub underwriting_and_issuance_fee_rate: f64,
    pub step_up_annual_coupons_yuan: [f64; 6],
    pub maturity_redemption_price_incl_final_coupon_yuan: f64,
    pub comparable_straight_bond_discount_rate_annual: f64,
    pub conversion_price_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCompoundInstrumentAccountingBifurcationReport {
    pub net_issue_proceeds_yuan: f64,
    pub gross_liability_present_value_yuan: f64,
    pub initial_allocated_liability_component_yuan: f64,
    pub initial_allocated_other_equity_instrument_yuan: f64,
    pub first_year_effective_interest_expense_yuan: f64,
    pub first_year_non_cash_amortization_drag_yuan: f64,
    pub year_one_ending_carrying_liability_yuan: f64,
    pub conversion_at_year_one_capital_reserve_accretion_yuan: f64,
}

/// Six annual payments with the final coupon included in redemption. The
/// comparable yield values the gross debt. The effective rate discounts the
/// same payments to debt net of allocated issuance fees (CAS 22 and 37).
pub fn evaluate_cb_compound_instrument_accounting_bifurcation_and_amortization(
    spec: &CbCompoundInstrumentAccountingBifurcationSpec,
) -> Result<CbCompoundInstrumentAccountingBifurcationReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.par_value_yuan,
        spec.underwriting_and_issuance_fee_rate,
        spec.maturity_redemption_price_incl_final_coupon_yuan,
        spec.comparable_straight_bond_discount_rate_annual,
        spec.conversion_price_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && spec
            .step_up_annual_coupons_yuan
            .iter()
            .all(|coupon| coupon.is_finite())
        && (95.0..=105.0).contains(&spec.par_value_yuan)
        && (0.0..=0.05).contains(&spec.underwriting_and_issuance_fee_rate)
        && spec
            .step_up_annual_coupons_yuan
            .iter()
            .all(|coupon| (0.05..=5.0).contains(coupon))
        && (103.0..=130.0).contains(&spec.maturity_redemption_price_incl_final_coupon_yuan)
        && (0.02..=0.15).contains(&spec.comparable_straight_bond_discount_rate_annual)
        && (1.0..=300.0).contains(&spec.conversion_price_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB compound instrument accounting bifurcation input is invalid".into(),
        ));
    }

    let net_share = 1.0 - spec.underwriting_and_issuance_fee_rate;
    let net_issue_proceeds_yuan = spec.par_value_yuan * net_share;
    let r = spec.comparable_straight_bond_discount_rate_annual;
    let mut payments = spec.step_up_annual_coupons_yuan;
    payments[5] = spec.maturity_redemption_price_incl_final_coupon_yuan;
    let flows: [_; 6] = std::array::from_fn(|i| ((i + 1) as f64, payments[i]));
    let gross_liability_present_value_yuan = flows
        .iter()
        .map(|&(time, cash)| cash / (1.0 + r).powi(time as i32))
        .sum::<f64>();
    if gross_liability_present_value_yuan >= spec.par_value_yuan {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB compound instrument liability PV must be below par".into(),
        ));
    }

    let initial_allocated_liability_component_yuan = gross_liability_present_value_yuan * net_share;
    let initial_allocated_other_equity_instrument_yuan =
        (net_issue_proceeds_yuan - initial_allocated_liability_component_yuan).max(0.0);
    let effective_rate = if net_share == 1. {
        r
    } else {
        solve_yield(initial_allocated_liability_component_yuan, &flows)
            .ok_or_else(|| crate::errors::CcbError::Solver("CB net liability yield".into()))?
    };
    let first_year_effective_interest_expense_yuan =
        initial_allocated_liability_component_yuan * effective_rate;
    let first_year_non_cash_amortization_drag_yuan =
        (first_year_effective_interest_expense_yuan - spec.step_up_annual_coupons_yuan[0]).max(0.0);
    let year_one_ending_carrying_liability_yuan = initial_allocated_liability_component_yuan
        + first_year_effective_interest_expense_yuan
        - spec.step_up_annual_coupons_yuan[0];
    let converted_share_capital_par_yuan = spec.par_value_yuan / spec.conversion_price_yuan;
    let conversion_at_year_one_capital_reserve_accretion_yuan =
        (year_one_ending_carrying_liability_yuan + initial_allocated_other_equity_instrument_yuan
            - converted_share_capital_par_yuan)
            .max(0.0);
    let report = CbCompoundInstrumentAccountingBifurcationReport {
        net_issue_proceeds_yuan,
        gross_liability_present_value_yuan,
        initial_allocated_liability_component_yuan,
        initial_allocated_other_equity_instrument_yuan,
        first_year_effective_interest_expense_yuan,
        first_year_non_cash_amortization_drag_yuan,
        year_one_ending_carrying_liability_yuan,
        conversion_at_year_one_capital_reserve_accretion_yuan,
    };
    let numeric_fields = [
        report.net_issue_proceeds_yuan,
        report.gross_liability_present_value_yuan,
        report.initial_allocated_liability_component_yuan,
        report.initial_allocated_other_equity_instrument_yuan,
        report.first_year_effective_interest_expense_yuan,
        report.first_year_non_cash_amortization_drag_yuan,
        report.year_one_ending_carrying_liability_yuan,
        report.conversion_at_year_one_capital_reserve_accretion_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB compound instrument accounting bifurcation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIfConvertedDilutedEpsAccountingSpec {
    pub net_profit_attributable_to_common_billion_yuan: f64,
    pub weighted_average_common_shares_billion: f64,
    pub outstanding_cb_par_billion_yuan: f64,
    pub conversion_price_yuan: f64,
    pub cb_effective_interest_expense_billion_yuan: f64,
    pub corporate_income_tax_rate: f64,
    pub period_outstanding_time_weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIfConvertedDilutedEpsAccountingReport {
    pub basic_eps_yuan: f64,
    pub after_tax_interest_saved_billion_yuan: f64,
    pub incremental_if_converted_shares_billion: f64,
    pub incremental_cb_eps_yuan: f64,
    pub raw_if_converted_eps_yuan: f64,
    pub is_cb_dilutive: bool,
    pub reported_diluted_eps_yuan: f64,
    pub eps_dilution_drag_fraction: f64,
}

impl CbIfConvertedDilutedEpsAccountingSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let outstanding_cb_par_billion_yuan =
            (ctx.contract.state.outstanding_principal / 1_000.0).clamp(0.08, 50.0);
        let spec = Self {
            outstanding_cb_par_billion_yuan,
            conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date)
                .clamp(2.0, 250.0),
            weighted_average_common_shares_billion: 0.80,
            net_profit_attributable_to_common_billion_yuan: 0.55,
            cb_effective_interest_expense_billion_yuan: (outstanding_cb_par_billion_yuan
                * (ctx.market.discount_curve.zero_rate(1.0) + 0.018))
                .clamp(0.002, 5.0),
            corporate_income_tax_rate: 0.25,
            period_outstanding_time_weight: 1.0,
        };
        let _ = evaluate_cb_if_converted_diluted_eps_and_antidilution_test(&spec)?;
        Ok(spec)
    }
}

pub fn evaluate_cb_if_converted_diluted_eps_and_antidilution_test(
    spec: &CbIfConvertedDilutedEpsAccountingSpec,
) -> Result<CbIfConvertedDilutedEpsAccountingReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.net_profit_attributable_to_common_billion_yuan,
        spec.weighted_average_common_shares_billion,
        spec.outstanding_cb_par_billion_yuan,
        spec.conversion_price_yuan,
        spec.cb_effective_interest_expense_billion_yuan,
        spec.corporate_income_tax_rate,
        spec.period_outstanding_time_weight,
    ];
    let valid = all_finite(&finite_fields)
        && (0.01..=500.0).contains(&spec.net_profit_attributable_to_common_billion_yuan)
        && (0.05..=200.0).contains(&spec.weighted_average_common_shares_billion)
        && (0.05..=100.0).contains(&spec.outstanding_cb_par_billion_yuan)
        && (1.0..=300.0).contains(&spec.conversion_price_yuan)
        && (0.001..=10.0).contains(&spec.cb_effective_interest_expense_billion_yuan)
        && (0.0..=0.35).contains(&spec.corporate_income_tax_rate)
        && (0.05..=1.0).contains(&spec.period_outstanding_time_weight);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB if-converted diluted EPS accounting input is invalid".into(),
        ));
    }

    let basic_eps_yuan = spec.net_profit_attributable_to_common_billion_yuan
        / spec.weighted_average_common_shares_billion;
    let annual_addback = decimal_product(
        spec.cb_effective_interest_expense_billion_yuan,
        price_difference(1.0, spec.corporate_income_tax_rate),
    );
    let after_tax_interest_saved_billion_yuan =
        decimal_product(annual_addback, spec.period_outstanding_time_weight);
    let incremental_if_converted_shares_billion = decimal_product(
        spec.outstanding_cb_par_billion_yuan,
        spec.period_outstanding_time_weight,
    ) / spec.conversion_price_yuan;
    let (incremental_cb_eps_yuan, change) = conversion_eps(
        spec.net_profit_attributable_to_common_billion_yuan,
        spec.weighted_average_common_shares_billion,
        annual_addback,
        spec.outstanding_cb_par_billion_yuan,
        spec.conversion_price_yuan,
    );
    let raw_if_converted_eps_yuan = (spec.net_profit_attributable_to_common_billion_yuan
        + after_tax_interest_saved_billion_yuan)
        / (spec.weighted_average_common_shares_billion + incremental_if_converted_shares_billion);
    let is_cb_dilutive = change < 0.0;
    let reported_diluted_eps_yuan = if is_cb_dilutive {
        raw_if_converted_eps_yuan
    } else {
        basic_eps_yuan
    };
    let eps_dilution_drag_fraction =
        ((basic_eps_yuan - reported_diluted_eps_yuan) / basic_eps_yuan).max(0.0);
    let report = CbIfConvertedDilutedEpsAccountingReport {
        basic_eps_yuan,
        after_tax_interest_saved_billion_yuan,
        incremental_if_converted_shares_billion,
        incremental_cb_eps_yuan,
        raw_if_converted_eps_yuan,
        is_cb_dilutive,
        reported_diluted_eps_yuan,
        eps_dilution_drag_fraction,
    };
    let numeric_fields = [
        report.basic_eps_yuan,
        report.after_tax_interest_saved_billion_yuan,
        report.incremental_if_converted_shares_billion,
        report.incremental_cb_eps_yuan,
        report.raw_if_converted_eps_yuan,
        report.reported_diluted_eps_yuan,
        report.eps_dilution_drag_fraction,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB if-converted diluted EPS accounting result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionDeleveragingImpactSpec {
    pub total_assets_billion_yuan: f64,
    pub total_liabilities_billion_yuan: f64,
    pub cb_liability_carrying_value_billion_yuan: f64,
    pub annual_ebit_billion_yuan: f64,
    pub total_annual_interest_expense_billion_yuan: f64,
    pub cb_annual_interest_expense_billion_yuan: f64,
    pub pre_conversion_net_profit_billion_yuan: f64,
    pub corporate_income_tax_rate: f64,
    pub target_conversion_fraction: f64,
}

impl CbConversionDeleveragingImpactSpec {
    /// Seed the conversion fraction from bounded parity relative to dirty price.
    /// This is a scenario weight, not a conversion forecast. Balance-sheet,
    /// earnings and tax inputs are illustrative issuer-wide defaults; the
    /// contract's per-unit principal is not an aggregate liability balance.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            total_assets_billion_yuan: 100.0,
            total_liabilities_billion_yuan: 60.0,
            cb_liability_carrying_value_billion_yuan: 5.0,
            annual_ebit_billion_yuan: 8.0,
            total_annual_interest_expense_billion_yuan: 2.0,
            cb_annual_interest_expense_billion_yuan: 0.10,
            pre_conversion_net_profit_billion_yuan: 4.0,
            corporate_income_tax_rate: 0.25,
            target_conversion_fraction: (bridge.parity_per_100
                / bridge.effective_dirty_price_per_100)
                .clamp(0.05, 1.0),
        };
        let _ = evaluate_cb_conversion_deleveraging_and_roe_impact(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionDeleveragingImpactReport {
    pub converted_debt_extinguished_billion_yuan: f64,
    pub pre_conversion_debt_to_asset_ratio: f64,
    pub post_conversion_debt_to_asset_ratio: f64,
    pub debt_to_asset_ratio_reduction_pct_pts: f64,
    pub pre_conversion_interest_coverage_multiple: f64,
    pub post_conversion_interest_coverage_multiple: f64,
    pub pre_conversion_roe: f64,
    pub post_conversion_roe: f64,
}

pub fn evaluate_cb_conversion_deleveraging_and_roe_impact(
    spec: &CbConversionDeleveragingImpactSpec,
) -> Result<CbConversionDeleveragingImpactReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.total_assets_billion_yuan,
        spec.total_liabilities_billion_yuan,
        spec.cb_liability_carrying_value_billion_yuan,
        spec.annual_ebit_billion_yuan,
        spec.total_annual_interest_expense_billion_yuan,
        spec.cb_annual_interest_expense_billion_yuan,
        spec.pre_conversion_net_profit_billion_yuan,
        spec.corporate_income_tax_rate,
        spec.target_conversion_fraction,
    ];
    let valid = all_finite(&finite_fields)
        && (1.0..=2000.0).contains(&spec.total_assets_billion_yuan)
        && (0.2..=1800.0).contains(&spec.total_liabilities_billion_yuan)
        && spec.total_liabilities_billion_yuan < spec.total_assets_billion_yuan * 0.95
        && (0.05..=100.0).contains(&spec.cb_liability_carrying_value_billion_yuan)
        && spec.cb_liability_carrying_value_billion_yuan
            <= spec.total_liabilities_billion_yuan * 0.80
        && (0.05..=300.0).contains(&spec.annual_ebit_billion_yuan)
        && (0.01..=100.0).contains(&spec.total_annual_interest_expense_billion_yuan)
        && (0.001..=20.0).contains(&spec.cb_annual_interest_expense_billion_yuan)
        && spec.cb_annual_interest_expense_billion_yuan
            <= spec.total_annual_interest_expense_billion_yuan * 0.90
        && (0.01..=200.0).contains(&spec.pre_conversion_net_profit_billion_yuan)
        && (0.0..=0.35).contains(&spec.corporate_income_tax_rate)
        && (0.05..=1.0).contains(&spec.target_conversion_fraction);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conversion deleveraging and ROE input is invalid".into(),
        ));
    }

    let pre_conversion_equity_billion_yuan =
        spec.total_assets_billion_yuan - spec.total_liabilities_billion_yuan;
    let converted_debt_extinguished_billion_yuan =
        spec.target_conversion_fraction * spec.cb_liability_carrying_value_billion_yuan;
    let post_conversion_liabilities_billion_yuan =
        spec.total_liabilities_billion_yuan - converted_debt_extinguished_billion_yuan;
    let post_conversion_equity_billion_yuan =
        pre_conversion_equity_billion_yuan + converted_debt_extinguished_billion_yuan;
    let pre_conversion_debt_to_asset_ratio =
        spec.total_liabilities_billion_yuan / spec.total_assets_billion_yuan;
    let post_conversion_debt_to_asset_ratio =
        post_conversion_liabilities_billion_yuan / spec.total_assets_billion_yuan;
    let debt_to_asset_ratio_reduction_pct_pts =
        100.0 * (pre_conversion_debt_to_asset_ratio - post_conversion_debt_to_asset_ratio);
    let pre_conversion_interest_coverage_multiple =
        spec.annual_ebit_billion_yuan / spec.total_annual_interest_expense_billion_yuan;
    let post_conversion_interest_coverage_multiple = spec.annual_ebit_billion_yuan
        / (spec.total_annual_interest_expense_billion_yuan
            - spec.target_conversion_fraction * spec.cb_annual_interest_expense_billion_yuan);
    let pre_conversion_roe =
        spec.pre_conversion_net_profit_billion_yuan / pre_conversion_equity_billion_yuan;
    let post_conversion_net_profit_billion_yuan = spec.pre_conversion_net_profit_billion_yuan
        + spec.target_conversion_fraction
            * spec.cb_annual_interest_expense_billion_yuan
            * (1.0 - spec.corporate_income_tax_rate);
    let post_conversion_roe =
        post_conversion_net_profit_billion_yuan / post_conversion_equity_billion_yuan;
    let report = CbConversionDeleveragingImpactReport {
        converted_debt_extinguished_billion_yuan,
        pre_conversion_debt_to_asset_ratio,
        post_conversion_debt_to_asset_ratio,
        debt_to_asset_ratio_reduction_pct_pts,
        pre_conversion_interest_coverage_multiple,
        post_conversion_interest_coverage_multiple,
        pre_conversion_roe,
        post_conversion_roe,
    };
    let numeric_fields = [
        report.converted_debt_extinguished_billion_yuan,
        report.pre_conversion_debt_to_asset_ratio,
        report.post_conversion_debt_to_asset_ratio,
        report.debt_to_asset_ratio_reduction_pct_pts,
        report.pre_conversion_interest_coverage_multiple,
        report.post_conversion_interest_coverage_multiple,
        report.pre_conversion_roe,
        report.post_conversion_roe,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conversion deleveraging and ROE result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Issuer-side coupon tax shield and conversion accounting assumptions.
/// Cash coupons, rather than effective-interest accretion, determine the
/// modeled deduction. Share capital assumes one yuan nominal value per share.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCorporateTaxShieldAndCapitalReserveSpec {
    pub issue_par_million_yuan: f64,
    pub initial_liability_component_per_100: f64,
    pub carrying_liability_component_per_100: f64,
    pub underwriting_fee_rate: f64,
    pub cumulative_cash_coupon_rate_paid: f64,
    pub cumulative_effective_interest_amortized_per_100: f64,
    pub corporate_income_tax_rate: f64,
    pub conversion_price_yuan: f64,
    pub converted_par_fraction: f64,
    pub maturity_redemption_price_per_100: f64,
}

impl CbCorporateTaxShieldAndCapitalReserveSpec {
    /// Use the bounded engine floor as a carrying-liability proxy and retain
    /// the contract's initial conversion price, not a market-implied price.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        issue_par_million_yuan: f64,
        initial_liability_component_per_100: f64,
        underwriting_fee_rate: f64,
        cumulative_cash_coupon_rate_paid: f64,
        cumulative_effective_interest_amortized_per_100: f64,
        corporate_income_tax_rate: f64,
        converted_par_fraction: f64,
        maturity_redemption_price_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        // Reject an invalid lower bound before calling the panicking clamp API.
        if !(50.0..=100.0).contains(&initial_liability_component_per_100) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "invalid initial CB liability component".into(),
            ));
        }
        let candidate = Self {
            issue_par_million_yuan,
            initial_liability_component_per_100,
            carrying_liability_component_per_100: bridge
                .engine_bond_floor_per_100
                .clamp(initial_liability_component_per_100, 150.0),
            underwriting_fee_rate,
            cumulative_cash_coupon_rate_paid,
            cumulative_effective_interest_amortized_per_100,
            corporate_income_tax_rate,
            conversion_price_yuan: ctx.contract.spec.spec.conversion.initial_price,
            converted_par_fraction,
            maturity_redemption_price_per_100,
        };
        validate_cb_corporate_tax_shield_and_capital_reserve_spec(&candidate)?;
        Ok(candidate)
    }
}

/// Cash tax savings, non-deductible accretion, and equity transfers on conversion.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCorporateTaxShieldAndCapitalReserveReport {
    pub initial_other_equity_reserve_million_yuan: f64,
    pub tax_deductible_cash_interest_shield_million_yuan: f64,
    pub non_deductible_amortization_tax_gap_million_yuan: f64,
    pub newly_issued_share_capital_million_yuan: f64,
    pub capital_reserve_share_premium_accretion_million_yuan: f64,
    pub avoided_maturity_cash_outflow_million_yuan: f64,
    pub net_equity_book_value_uplift_million_yuan: f64,
    pub effective_after_tax_debt_cost_saving_ratio: f64,
}

fn validate_cb_corporate_tax_shield_and_capital_reserve_spec(
    spec: &CbCorporateTaxShieldAndCapitalReserveSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite_fields = [
        spec.issue_par_million_yuan,
        spec.initial_liability_component_per_100,
        spec.carrying_liability_component_per_100,
        spec.underwriting_fee_rate,
        spec.cumulative_cash_coupon_rate_paid,
        spec.cumulative_effective_interest_amortized_per_100,
        spec.corporate_income_tax_rate,
        spec.conversion_price_yuan,
        spec.converted_par_fraction,
        spec.maturity_redemption_price_per_100,
    ];
    let valid = all_finite(&finite_fields)
        && spec.issue_par_million_yuan > 0.0
        && (50.0..=100.0).contains(&spec.initial_liability_component_per_100)
        && spec.carrying_liability_component_per_100 >= spec.initial_liability_component_per_100
        && spec.carrying_liability_component_per_100 <= 150.0
        && (0.0..=0.05).contains(&spec.underwriting_fee_rate)
        && (0.0..=0.20).contains(&spec.cumulative_cash_coupon_rate_paid)
        && spec.cumulative_effective_interest_amortized_per_100
            >= spec.cumulative_cash_coupon_rate_paid * 100.0
        && spec.cumulative_effective_interest_amortized_per_100 <= 50.0
        && (0.0..=0.35).contains(&spec.corporate_income_tax_rate)
        && spec.conversion_price_yuan > 1.0
        && spec.conversion_price_yuan <= 2_000.0
        && spec.converted_par_fraction > 0.0
        && spec.converted_par_fraction <= 1.0
        && (100.0..=130.0).contains(&spec.maturity_redemption_price_per_100);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB corporate tax shield and capital reserve input".into(),
        ));
    }
    Ok(())
}

/// Evaluate the specified issuer tax/accounting model, with no tax on the
/// conversion transfer and no double counting of the initial equity reserve.
pub fn evaluate_cb_corporate_tax_shield_and_capital_reserve(
    spec: &CbCorporateTaxShieldAndCapitalReserveSpec,
) -> Result<CbCorporateTaxShieldAndCapitalReserveReport, crate::errors::CcbError> {
    validate_cb_corporate_tax_shield_and_capital_reserve_spec(spec)?;
    let initial_equity_per_100 = (100.0 * (1.0 - spec.underwriting_fee_rate)
        - spec.initial_liability_component_per_100)
        .max(0.0);
    let initial_other_equity_reserve_million_yuan =
        spec.issue_par_million_yuan * (initial_equity_per_100 / 100.0);
    let cash_interest_million_yuan =
        spec.issue_par_million_yuan * spec.cumulative_cash_coupon_rate_paid;
    let effective_interest_million_yuan = spec.issue_par_million_yuan
        * (spec.cumulative_effective_interest_amortized_per_100 / 100.0);
    let tax_deductible_cash_interest_shield_million_yuan =
        cash_interest_million_yuan * spec.corporate_income_tax_rate;
    let non_deductible_amortization_tax_gap_million_yuan =
        (effective_interest_million_yuan - cash_interest_million_yuan).max(0.0)
            * spec.corporate_income_tax_rate;
    let newly_issued_share_capital_million_yuan =
        spec.converted_par_fraction * (spec.issue_par_million_yuan / spec.conversion_price_yuan);
    let converted_carrying_liability_million_yuan = spec.converted_par_fraction
        * spec.issue_par_million_yuan
        * (spec.carrying_liability_component_per_100 / 100.0);
    let converted_equity_reserve_million_yuan =
        spec.converted_par_fraction * initial_other_equity_reserve_million_yuan;
    let capital_reserve_share_premium_accretion_million_yuan =
        converted_carrying_liability_million_yuan + converted_equity_reserve_million_yuan
            - newly_issued_share_capital_million_yuan;
    let avoided_maturity_cash_outflow_million_yuan = spec.converted_par_fraction
        * spec.issue_par_million_yuan
        * (spec.maturity_redemption_price_per_100 / 100.0);
    let net_equity_book_value_uplift_million_yuan = converted_carrying_liability_million_yuan;
    let effective_after_tax_debt_cost_saving_ratio = (avoided_maturity_cash_outflow_million_yuan
        + tax_deductible_cash_interest_shield_million_yuan)
        / spec.issue_par_million_yuan;
    let report = CbCorporateTaxShieldAndCapitalReserveReport {
        initial_other_equity_reserve_million_yuan,
        tax_deductible_cash_interest_shield_million_yuan,
        non_deductible_amortization_tax_gap_million_yuan,
        newly_issued_share_capital_million_yuan,
        capital_reserve_share_premium_accretion_million_yuan,
        avoided_maturity_cash_outflow_million_yuan,
        net_equity_book_value_uplift_million_yuan,
        effective_after_tax_debt_cost_saving_ratio,
    };
    if [
        report.initial_other_equity_reserve_million_yuan,
        report.tax_deductible_cash_interest_shield_million_yuan,
        report.non_deductible_amortization_tax_gap_million_yuan,
        report.newly_issued_share_capital_million_yuan,
        report.capital_reserve_share_premium_accretion_million_yuan,
        report.avoided_maturity_cash_outflow_million_yuan,
        report.net_equity_book_value_uplift_million_yuan,
        report.effective_after_tax_debt_cost_saving_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB corporate tax shield and capital reserve result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSoeNavFloorAndImpairmentResetUnlockSpec {
    pub current_conversion_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub pre_report_audited_bps_yuan: f64,
    pub common_shares_outstanding_billion: f64,
    pub annual_operating_retained_profit_billion_yuan: f64,
    pub goodwill_and_asset_impairment_writeoff_billion_yuan: f64,
    pub sasac_minimum_pb_safety_multiplier: f64,
}

impl CbSoeNavFloorAndImpairmentResetUnlockSpec {
    /// Resolve the current conversion price and spot from a validated context.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_report_audited_bps_yuan: f64,
        common_shares_outstanding_billion: f64,
        annual_operating_retained_profit_billion_yuan: f64,
        goodwill_and_asset_impairment_writeoff_billion_yuan: f64,
        sasac_minimum_pb_safety_multiplier: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let candidate = Self {
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            current_stock_price_yuan: ctx.market.spot,
            pre_report_audited_bps_yuan,
            common_shares_outstanding_billion,
            annual_operating_retained_profit_billion_yuan,
            goodwill_and_asset_impairment_writeoff_billion_yuan,
            sasac_minimum_pb_safety_multiplier,
        };
        let _ = evaluate_cb_soe_nav_floor_and_impairment_reset_unlock(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSoeNavFloorAndImpairmentResetUnlockReport {
    pub pre_report_sasac_effective_floor_yuan: f64,
    pub post_report_audited_bps_yuan: f64,
    pub post_report_sasac_effective_floor_yuan: f64,
    pub impairment_unlocked_reset_space_per_share_yuan: f64,
    pub pre_report_max_achievable_parity_yuan: f64,
    pub post_report_max_achievable_parity_yuan: f64,
    pub parity_uplift_from_impairment_unlock_yuan: f64,
    pub is_reset_unlocked_by_annual_report: bool,
}

pub fn evaluate_cb_soe_nav_floor_and_impairment_reset_unlock(
    spec: &CbSoeNavFloorAndImpairmentResetUnlockSpec,
) -> Result<CbSoeNavFloorAndImpairmentResetUnlockReport, crate::errors::CcbError> {
    let fields_valid = spec.current_conversion_price_yuan.is_finite()
        && (2.0..=300.0).contains(&spec.current_conversion_price_yuan)
        && spec.current_stock_price_yuan.is_finite()
        && (1.0..=300.0).contains(&spec.current_stock_price_yuan)
        && spec.pre_report_audited_bps_yuan.is_finite()
        && (1.0..=200.0).contains(&spec.pre_report_audited_bps_yuan)
        && spec.common_shares_outstanding_billion.is_finite()
        && (0.05..=100.0).contains(&spec.common_shares_outstanding_billion)
        && spec
            .annual_operating_retained_profit_billion_yuan
            .is_finite()
        && (-50.0..=100.0).contains(&spec.annual_operating_retained_profit_billion_yuan)
        && spec
            .goodwill_and_asset_impairment_writeoff_billion_yuan
            .is_finite()
        && (0.0..=100.0).contains(&spec.goodwill_and_asset_impairment_writeoff_billion_yuan)
        && spec.sasac_minimum_pb_safety_multiplier.is_finite()
        && (1.0..=1.20).contains(&spec.sasac_minimum_pb_safety_multiplier);
    if !fields_valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid SOE SASAC NAV floor market data".into(),
        ));
    }
    let post_report_audited_bps_yuan = spec.pre_report_audited_bps_yuan
        + (spec.annual_operating_retained_profit_billion_yuan
            - spec.goodwill_and_asset_impairment_writeoff_billion_yuan)
            / spec.common_shares_outstanding_billion;
    if !post_report_audited_bps_yuan.is_finite() || post_report_audited_bps_yuan <= 0.50 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "post-report audited BPS must be finite and greater than 0.50".into(),
        ));
    }

    let pre_report_sasac_effective_floor_yuan = (spec.pre_report_audited_bps_yuan
        * spec.sasac_minimum_pb_safety_multiplier)
        .max(spec.current_stock_price_yuan);
    let post_report_sasac_effective_floor_yuan = (post_report_audited_bps_yuan
        * spec.sasac_minimum_pb_safety_multiplier)
        .max(spec.current_stock_price_yuan);
    let impairment_unlocked_reset_space_per_share_yuan =
        (pre_report_sasac_effective_floor_yuan - post_report_sasac_effective_floor_yuan).max(0.0);
    let pre_report_executable_conversion_price = spec
        .current_conversion_price_yuan
        .min(pre_report_sasac_effective_floor_yuan);
    let post_report_executable_conversion_price = spec
        .current_conversion_price_yuan
        .min(post_report_sasac_effective_floor_yuan);
    let pre_report_max_achievable_parity_yuan =
        (100.0 / pre_report_executable_conversion_price) * spec.current_stock_price_yuan;
    let post_report_max_achievable_parity_yuan =
        (100.0 / post_report_executable_conversion_price) * spec.current_stock_price_yuan;
    let parity_uplift_from_impairment_unlock_yuan =
        (post_report_max_achievable_parity_yuan - pre_report_max_achievable_parity_yuan).max(0.0);
    let is_reset_unlocked_by_annual_report = pre_report_sasac_effective_floor_yuan
        >= spec.current_conversion_price_yuan
        && post_report_sasac_effective_floor_yuan < spec.current_conversion_price_yuan;
    let report = CbSoeNavFloorAndImpairmentResetUnlockReport {
        pre_report_sasac_effective_floor_yuan,
        post_report_audited_bps_yuan,
        post_report_sasac_effective_floor_yuan,
        impairment_unlocked_reset_space_per_share_yuan,
        pre_report_max_achievable_parity_yuan,
        post_report_max_achievable_parity_yuan,
        parity_uplift_from_impairment_unlock_yuan,
        is_reset_unlocked_by_annual_report,
    };
    let numeric_fields = [
        report.pre_report_sasac_effective_floor_yuan,
        report.post_report_audited_bps_yuan,
        report.post_report_sasac_effective_floor_yuan,
        report.impairment_unlocked_reset_space_per_share_yuan,
        report.pre_report_max_achievable_parity_yuan,
        report.post_report_max_achievable_parity_yuan,
        report.parity_uplift_from_impairment_unlock_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "SOE SASAC NAV floor result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCas37FixedForFixedTestSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub has_variable_share_or_fx_derivative_clause: bool,
    pub initial_embedded_option_value_per_100: f64,
    pub period_end_embedded_option_value_per_100: f64,
    pub option_equity_delta_per_100: f64,
    pub option_equity_gamma_per_100: f64,
    pub underlying_stock_return_pct: f64,
    pub issuer_operating_net_profit_million_yuan: f64,
}

impl CbCas37FixedForFixedTestSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        outstanding_cb_par_million_yuan: f64,
        has_variable_share_or_fx_derivative_clause: bool,
        initial_embedded_option_value_per_100: f64,
        option_equity_delta_per_100: f64,
        option_equity_gamma_per_100: f64,
        underlying_stock_return_pct: f64,
        issuer_operating_net_profit_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let candidate = Self {
            outstanding_cb_par_million_yuan,
            has_variable_share_or_fx_derivative_clause,
            initial_embedded_option_value_per_100,
            period_end_embedded_option_value_per_100: (bridge.effective_dirty_price_per_100
                - bridge.engine_bond_floor_per_100)
                .clamp(0.0, 250.0),
            option_equity_delta_per_100,
            option_equity_gamma_per_100,
            underlying_stock_return_pct,
            issuer_operating_net_profit_million_yuan,
        };
        let _ = evaluate_cb_cas37_fixed_for_fixed_and_fvtpl_volatility(&candidate)?;
        Ok(candidate)
    }
}

fn validate_cb_cas37_fixed_for_fixed_test_spec(
    spec: &CbCas37FixedForFixedTestSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.outstanding_cb_par_million_yuan,
        spec.initial_embedded_option_value_per_100,
        spec.period_end_embedded_option_value_per_100,
        spec.option_equity_delta_per_100,
        spec.option_equity_gamma_per_100,
        spec.underlying_stock_return_pct,
        spec.issuer_operating_net_profit_million_yuan,
    ];
    if !all_finite(&finite)
        || spec.outstanding_cb_par_million_yuan <= 0.0
        || !(0.0..=150.0).contains(&spec.initial_embedded_option_value_per_100)
        || !(0.0..=250.0).contains(&spec.period_end_embedded_option_value_per_100)
        || !(0.0..=200.0).contains(&spec.option_equity_delta_per_100)
        || !(0.0..=200.0).contains(&spec.option_equity_gamma_per_100)
        || !(-0.90..=3.0).contains(&spec.underlying_stock_return_pct)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CAS 37 fixed-for-fixed test inputs".into(),
        ));
    }
    Ok(())
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCas37FixedForFixedTestReport {
    pub passes_cas37_fixed_for_fixed_equity_test: bool,
    pub initial_other_equity_instrument_million_yuan: f64,
    pub initial_derivative_liability_million_yuan: f64,
    pub period_fvtpl_fair_value_change_pnl_million_yuan: f64,
    pub delta_gamma_predicted_fvtpl_drag_million_yuan: f64,
    pub reported_net_profit_after_fvtpl_million_yuan: f64,
    pub earnings_distortion_ratio: f64,
}

pub fn evaluate_cb_cas37_fixed_for_fixed_and_fvtpl_volatility(
    spec: &CbCas37FixedForFixedTestSpec,
) -> Result<CbCas37FixedForFixedTestReport, crate::errors::CcbError> {
    validate_cb_cas37_fixed_for_fixed_test_spec(spec)?;
    let passes_cas37_fixed_for_fixed_equity_test = !spec.has_variable_share_or_fx_derivative_clause;
    let (
        initial_other_equity_instrument_million_yuan,
        initial_derivative_liability_million_yuan,
        period_fvtpl_fair_value_change_pnl_million_yuan,
        delta_gamma_predicted_fvtpl_drag_million_yuan,
    ) = if passes_cas37_fixed_for_fixed_equity_test {
        (
            spec.outstanding_cb_par_million_yuan
                * (spec.initial_embedded_option_value_per_100 / 100.0),
            0.0,
            0.0,
            0.0,
        )
    } else {
        (
            0.0,
            spec.outstanding_cb_par_million_yuan
                * (spec.initial_embedded_option_value_per_100 / 100.0),
            -spec.outstanding_cb_par_million_yuan
                * ((spec.period_end_embedded_option_value_per_100
                    - spec.initial_embedded_option_value_per_100)
                    / 100.0),
            -spec.outstanding_cb_par_million_yuan
                * ((spec.option_equity_delta_per_100 * spec.underlying_stock_return_pct
                    + 0.5
                        * spec.option_equity_gamma_per_100
                        * spec.underlying_stock_return_pct.powi(2))
                    / 100.0),
        )
    };
    let reported_net_profit_after_fvtpl_million_yuan = spec
        .issuer_operating_net_profit_million_yuan
        + period_fvtpl_fair_value_change_pnl_million_yuan;
    let earnings_distortion_ratio = period_fvtpl_fair_value_change_pnl_million_yuan.abs()
        / spec.issuer_operating_net_profit_million_yuan.abs().max(1.0);
    let report = CbCas37FixedForFixedTestReport {
        passes_cas37_fixed_for_fixed_equity_test,
        initial_other_equity_instrument_million_yuan,
        initial_derivative_liability_million_yuan,
        period_fvtpl_fair_value_change_pnl_million_yuan,
        delta_gamma_predicted_fvtpl_drag_million_yuan,
        reported_net_profit_after_fvtpl_million_yuan,
        earnings_distortion_ratio,
    };
    let numeric_fields = [
        report.initial_other_equity_instrument_million_yuan,
        report.initial_derivative_liability_million_yuan,
        report.period_fvtpl_fair_value_change_pnl_million_yuan,
        report.delta_gamma_predicted_fvtpl_drag_million_yuan,
        report.reported_net_profit_after_fvtpl_million_yuan,
        report.earnings_distortion_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CAS 37 fixed-for-fixed result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// CAS 34 if-converted EPS inputs and a full-conversion weighted-ROE scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDilutedEpsAndRoeThresholdSpec {
    pub net_profit_attributable_to_common_million_yuan: f64,
    pub weighted_average_common_shares_million: f64,
    pub beginning_net_assets_equity_million_yuan: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub cb_liability_carrying_amount_million_yuan: f64,
    pub cb_effective_interest_rate_annual: f64,
    pub corporate_income_tax_rate: f64,
    pub current_conversion_price_yuan: f64,
}

impl CbDilutedEpsAndRoeThresholdSpec {
    /// Bridge remaining par and the conversion price effective at valuation.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        net_profit_attributable_to_common_million_yuan: f64,
        weighted_average_common_shares_million: f64,
        beginning_net_assets_equity_million_yuan: f64,
        cb_liability_carrying_amount_million_yuan: f64,
        cb_effective_interest_rate_annual: f64,
        corporate_income_tax_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let current_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            net_profit_attributable_to_common_million_yuan,
            weighted_average_common_shares_million,
            beginning_net_assets_equity_million_yuan,
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 50_000.0),
            cb_liability_carrying_amount_million_yuan,
            cb_effective_interest_rate_annual,
            corporate_income_tax_rate,
            current_conversion_price_yuan,
        };
        evaluate_cb_if_converted_diluted_eps_and_roe_threshold(&spec)?;
        Ok(spec)
    }
}

/// Anti-dilution exclusion and the specified six-percent refinancing ROE screen.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDilutedEpsAndRoeThresholdReport {
    pub basic_eps_yuan: f64,
    pub after_tax_cb_interest_addback_million_yuan: f64,
    pub potential_converted_shares_million: f64,
    pub incremental_cb_eps_yuan: f64,
    pub is_cb_anti_dilutive_under_cas34: bool,
    pub reported_diluted_eps_yuan: f64,
    pub eps_dilution_drag_pct: f64,
    pub pre_conversion_weighted_roe: f64,
    pub post_full_conversion_weighted_roe: f64,
    pub preserves_csrc_six_pct_refinancing_roe_floor: bool,
}

/// Add back after-tax effective interest, excluding anti-dilutive shares from EPS.
/// ROE always uses the full-conversion scenario, independently of that exclusion.
pub fn evaluate_cb_if_converted_diluted_eps_and_roe_threshold(
    spec: &CbDilutedEpsAndRoeThresholdSpec,
) -> Result<CbDilutedEpsAndRoeThresholdReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.net_profit_attributable_to_common_million_yuan,
        spec.weighted_average_common_shares_million,
        spec.beginning_net_assets_equity_million_yuan,
        spec.outstanding_cb_par_million_yuan,
        spec.cb_liability_carrying_amount_million_yuan,
        spec.cb_effective_interest_rate_annual,
        spec.corporate_income_tax_rate,
        spec.current_conversion_price_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (1.0..=500_000.0).contains(&spec.net_profit_attributable_to_common_million_yuan)
        && (10.0..=500_000.0).contains(&spec.weighted_average_common_shares_million)
        && (10.0..=5_000_000.0).contains(&spec.beginning_net_assets_equity_million_yuan)
        && (10.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (5.0..=60_000.0).contains(&spec.cb_liability_carrying_amount_million_yuan)
        && (0.005..=0.20).contains(&spec.cb_effective_interest_rate_annual)
        && (0.0..=0.35).contains(&spec.corporate_income_tax_rate)
        && (0.5..=500.0).contains(&spec.current_conversion_price_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb diluted eps and roe threshold spec".to_string(),
        ));
    }

    let basic_eps_yuan = spec.net_profit_attributable_to_common_million_yuan
        / spec.weighted_average_common_shares_million;
    let after_tax_cb_interest_addback_million_yuan = decimal_product(
        decimal_product(
            spec.cb_liability_carrying_amount_million_yuan,
            spec.cb_effective_interest_rate_annual,
        ),
        price_difference(1.0, spec.corporate_income_tax_rate),
    );
    let potential_converted_shares_million =
        spec.outstanding_cb_par_million_yuan / spec.current_conversion_price_yuan;
    let (incremental_cb_eps_yuan, change) = conversion_eps(
        spec.net_profit_attributable_to_common_million_yuan,
        spec.weighted_average_common_shares_million,
        after_tax_cb_interest_addback_million_yuan,
        spec.outstanding_cb_par_million_yuan,
        spec.current_conversion_price_yuan,
    );
    let is_cb_anti_dilutive_under_cas34 = change >= 0.0;
    let if_converted_eps = (spec.net_profit_attributable_to_common_million_yuan
        + after_tax_cb_interest_addback_million_yuan)
        / (spec.weighted_average_common_shares_million + potential_converted_shares_million);
    let reported_diluted_eps_yuan = if is_cb_anti_dilutive_under_cas34 {
        basic_eps_yuan
    } else {
        if_converted_eps
    };
    let eps_dilution_drag_pct = (basic_eps_yuan - reported_diluted_eps_yuan) / basic_eps_yuan;
    let pre_conversion_weighted_roe = spec.net_profit_attributable_to_common_million_yuan
        / (spec.beginning_net_assets_equity_million_yuan
            + 0.5 * spec.net_profit_attributable_to_common_million_yuan);
    let post_full_conversion_weighted_roe = (spec.net_profit_attributable_to_common_million_yuan
        + after_tax_cb_interest_addback_million_yuan)
        / (spec.beginning_net_assets_equity_million_yuan
            + spec.outstanding_cb_par_million_yuan
            + 0.5
                * (spec.net_profit_attributable_to_common_million_yuan
                    + after_tax_cb_interest_addback_million_yuan));
    let preserves_csrc_six_pct_refinancing_roe_floor = post_full_conversion_weighted_roe >= 0.06;
    let report = CbDilutedEpsAndRoeThresholdReport {
        basic_eps_yuan,
        after_tax_cb_interest_addback_million_yuan,
        potential_converted_shares_million,
        incremental_cb_eps_yuan,
        is_cb_anti_dilutive_under_cas34,
        reported_diluted_eps_yuan,
        eps_dilution_drag_pct,
        pre_conversion_weighted_roe,
        post_full_conversion_weighted_roe,
        preserves_csrc_six_pct_refinancing_roe_floor,
    };
    if [
        report.basic_eps_yuan,
        report.after_tax_cb_interest_addback_million_yuan,
        report.potential_converted_shares_million,
        report.incremental_cb_eps_yuan,
        report.reported_diluted_eps_yuan,
        report.eps_dilution_drag_pct,
        report.pre_conversion_weighted_roe,
        report.post_full_conversion_weighted_roe,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb diluted eps and roe threshold spec".to_string(),
        ));
    }
    Ok(report)
}

/// Supplied CAS 22/37 bifurcation versus full FVTPL scenario, with CAS 18 tax
/// assumptions. Designation eligibility and tax deductibility are not inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCas22And37BifurcationFvtplDesignationAndDeferredTaxMismatchSpec {
    pub issue_par_million_yuan: f64,
    pub initial_liability_fair_value_per_100: f64,
    pub issuance_transaction_fee_rate: f64,
    pub corporate_income_tax_rate: f64,
    pub effective_interest_rate_annual: f64,
    pub stated_cash_coupon_rate_annual: f64,
    pub year_end_cb_dirty_price_per_100: f64,
    pub pre_cb_operating_net_profit_million_yuan: f64,
    pub pre_cb_book_equity_million_yuan: f64,
}

impl CbCas22And37BifurcationFvtplDesignationAndDeferredTaxMismatchSpec {
    /// Use bounded principal, floor and dirty-price scenario proxies. Outstanding
    /// principal is not converted into an observed aggregate issue size; the
    /// current dirty quote proxies the year-end mark, not a price forecast.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        issuance_transaction_fee_rate: f64,
        corporate_income_tax_rate: f64,
        effective_interest_rate_annual: f64,
        stated_cash_coupon_rate_annual: f64,
        pre_cb_operating_net_profit_million_yuan: f64,
        pre_cb_book_equity_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            issue_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 100_000.0),
            initial_liability_fair_value_per_100: bridge
                .engine_bond_floor_per_100
                .clamp(65.0, 99.5),
            issuance_transaction_fee_rate,
            corporate_income_tax_rate,
            effective_interest_rate_annual,
            stated_cash_coupon_rate_annual,
            year_end_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(70.0, 250.0),
            pre_cb_operating_net_profit_million_yuan,
            pre_cb_book_equity_million_yuan,
        };
        evaluate_cb_cas22_and_37_bifurcation_fvtpl_designation_and_deferred_tax_mismatch(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCas22And37BifurcationFvtplDesignationAndDeferredTaxMismatchReport {
    pub bifurcated_initial_liability_million_yuan: f64,
    pub bifurcated_pre_tax_other_equity_million_yuan: f64,
    pub initial_deferred_tax_liability_million_yuan: f64,
    pub bifurcated_net_other_equity_million_yuan: f64,
    pub bifurcated_year1_net_profit_million_yuan: f64,
    pub fvtpl_year1_net_profit_million_yuan: f64,
    pub fvtpl_vs_bifurcation_net_profit_drag_million_yuan: f64,
    pub bifurcated_year1_roe: f64,
    pub fvtpl_year1_roe: f64,
}

/// Allocate issuance fees proportionally, charge initial deferred tax to other
/// equity, and compare the supplied first-year profit/ROE conventions. The tax
/// base is par, net other equity is floored at zero, and positive amortization
/// alone reverses deferred tax; this is not a complete accounting roll-forward.
pub fn evaluate_cb_cas22_and_37_bifurcation_fvtpl_designation_and_deferred_tax_mismatch(
    spec: &CbCas22And37BifurcationFvtplDesignationAndDeferredTaxMismatchSpec,
) -> Result<
    CbCas22And37BifurcationFvtplDesignationAndDeferredTaxMismatchReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB CAS 22/37 bifurcation vs FVTPL designation and deferred tax mismatch input is invalid".into(),
        )
    };
    let valid = [
        spec.issue_par_million_yuan,
        spec.initial_liability_fair_value_per_100,
        spec.issuance_transaction_fee_rate,
        spec.corporate_income_tax_rate,
        spec.effective_interest_rate_annual,
        spec.stated_cash_coupon_rate_annual,
        spec.year_end_cb_dirty_price_per_100,
        spec.pre_cb_operating_net_profit_million_yuan,
        spec.pre_cb_book_equity_million_yuan,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (10.0..=100_000.0).contains(&spec.issue_par_million_yuan)
        && (65.0..100.0).contains(&spec.initial_liability_fair_value_per_100)
        && (0.0..=0.05).contains(&spec.issuance_transaction_fee_rate)
        && (0.0..=0.35).contains(&spec.corporate_income_tax_rate)
        && spec.effective_interest_rate_annual > 0.0
        && spec.effective_interest_rate_annual <= 0.15
        && (0.0..=0.06).contains(&spec.stated_cash_coupon_rate_annual)
        && (70.0..=250.0).contains(&spec.year_end_cb_dirty_price_per_100)
        && (-50_000.0..=100_000.0).contains(&spec.pre_cb_operating_net_profit_million_yuan)
        && (10.0..=500_000.0).contains(&spec.pre_cb_book_equity_million_yuan);
    if !valid {
        return Err(invalid());
    }

    let liab_share = spec.initial_liability_fair_value_per_100 / 100.0;
    let net_proceeds = spec.issue_par_million_yuan * (1.0 - spec.issuance_transaction_fee_rate);
    let bifurcated_initial_liability_million_yuan = net_proceeds * liab_share;
    let bifurcated_pre_tax_other_equity_million_yuan = net_proceeds * (1.0 - liab_share);
    let initial_tax_temporary_difference =
        (spec.issue_par_million_yuan - bifurcated_initial_liability_million_yuan).max(0.0);
    let initial_deferred_tax_liability_million_yuan =
        initial_tax_temporary_difference * spec.corporate_income_tax_rate;
    let bifurcated_net_other_equity_million_yuan = (bifurcated_pre_tax_other_equity_million_yuan
        - initial_deferred_tax_liability_million_yuan)
        .max(0.0);
    let year1_effective_interest =
        bifurcated_initial_liability_million_yuan * spec.effective_interest_rate_annual;
    let year1_cash_coupon = spec.issue_par_million_yuan * spec.stated_cash_coupon_rate_annual;
    let year1_amortization = (year1_effective_interest - year1_cash_coupon).max(0.0);
    let year1_dtl_reversal_benefit = year1_amortization * spec.corporate_income_tax_rate;
    let bifurcated_year1_net_profit_million_yuan = spec.pre_cb_operating_net_profit_million_yuan
        - year1_effective_interest
        + year1_cash_coupon * spec.corporate_income_tax_rate
        + year1_dtl_reversal_benefit;
    let upfront_fvtpl_fee = spec.issue_par_million_yuan * spec.issuance_transaction_fee_rate;
    let fvtpl_mtm_loss =
        spec.issue_par_million_yuan * ((spec.year_end_cb_dirty_price_per_100 - 100.0) / 100.0);
    let fvtpl_year1_net_profit_million_yuan = spec.pre_cb_operating_net_profit_million_yuan
        - (upfront_fvtpl_fee + year1_cash_coupon + fvtpl_mtm_loss)
            * (1.0 - spec.corporate_income_tax_rate);
    let fvtpl_vs_bifurcation_net_profit_drag_million_yuan =
        bifurcated_year1_net_profit_million_yuan - fvtpl_year1_net_profit_million_yuan;
    let bifurcated_year1_roe = bifurcated_year1_net_profit_million_yuan
        / (spec.pre_cb_book_equity_million_yuan + bifurcated_net_other_equity_million_yuan);
    let fvtpl_year1_roe =
        fvtpl_year1_net_profit_million_yuan / spec.pre_cb_book_equity_million_yuan;
    let report = CbCas22And37BifurcationFvtplDesignationAndDeferredTaxMismatchReport {
        bifurcated_initial_liability_million_yuan,
        bifurcated_pre_tax_other_equity_million_yuan,
        initial_deferred_tax_liability_million_yuan,
        bifurcated_net_other_equity_million_yuan,
        bifurcated_year1_net_profit_million_yuan,
        fvtpl_year1_net_profit_million_yuan,
        fvtpl_vs_bifurcation_net_profit_drag_million_yuan,
        bifurcated_year1_roe,
        fvtpl_year1_roe,
    };
    if ![
        report.bifurcated_initial_liability_million_yuan,
        report.bifurcated_pre_tax_other_equity_million_yuan,
        report.initial_deferred_tax_liability_million_yuan,
        report.bifurcated_net_other_equity_million_yuan,
        report.bifurcated_year1_net_profit_million_yuan,
        report.fvtpl_year1_net_profit_million_yuan,
        report.fvtpl_vs_bifurcation_net_profit_drag_million_yuan,
        report.bifurcated_year1_roe,
        report.fvtpl_year1_roe,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
