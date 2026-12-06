//! Bond-floor and credit-spread decomposition, pure-debt-substitute after-tax carry, SZSE ex-coupon reference pricing, record-date tax avoidance, coupon forfeiture conversion timing, ex-coupon tax shields, step-up coupon back-end loading, and floating LPR-linked coupon settlement.

use super::{
    CbAnalyticsContext, CbInvestorTaxRegime, evaluate_cb_unified_contract_analytics_bridge,
};
use crate::analytics::common::all_finite;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct SzseExCouponPriceReport {
    pub cum_coupon_closing_price: f64,
    pub pre_tax_coupon_per_unit: f64,
    pub post_tax_coupon_per_unit: f64,
    pub exchange_ex_coupon_reference_price: f64,
    pub economic_post_tax_fair_ex_price: f64,
    pub tax_drag_per_unit: f64,
}

pub fn evaluate_szse_ex_coupon_reference_price(
    cum_coupon_closing_price: f64,
    pre_tax_coupon_per_unit: f64,
    tax_regime: CbInvestorTaxRegime,
) -> Result<SzseExCouponPriceReport, crate::errors::CbPricingError> {
    if !cum_coupon_closing_price.is_finite()
        || cum_coupon_closing_price <= 0.0
        || !pre_tax_coupon_per_unit.is_finite()
        || pre_tax_coupon_per_unit < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "SZSE ex-coupon inputs must be finite with positive price and non-negative coupon"
                .into(),
        ));
    }
    let post_tax_coupon_per_unit = pre_tax_coupon_per_unit * (1.0 - tax_regime.coupon_tax_rate());
    let exchange_ex_coupon_reference_price = cum_coupon_closing_price - pre_tax_coupon_per_unit;
    let economic_post_tax_fair_ex_price = cum_coupon_closing_price - post_tax_coupon_per_unit;
    let tax_drag_per_unit = pre_tax_coupon_per_unit - post_tax_coupon_per_unit;
    if [
        cum_coupon_closing_price,
        pre_tax_coupon_per_unit,
        post_tax_coupon_per_unit,
        exchange_ex_coupon_reference_price,
        economic_post_tax_fair_ex_price,
        tax_drag_per_unit,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(SzseExCouponPriceReport {
        cum_coupon_closing_price,
        pre_tax_coupon_per_unit,
        post_tax_coupon_per_unit,
        exchange_ex_coupon_reference_price,
        economic_post_tax_fair_ex_price,
        tax_drag_per_unit,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondFloorScheduleRow {
    pub payment_time_years: f64,
    pub cashflow_per_100: f64,
    pub benchmark_risk_free_zero_rate: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbBondFloorCreditSpreadDecompositionSpec {
    pub cb_market_dirty_price_100: f64,
    pub rating_credit_spread_bps: f64,
    pub liquidity_illiquidity_discount_spread_bps: f64,
    pub schedule: Vec<CbBondFloorScheduleRow>,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondFloorCreditSpreadDecompositionReport {
    pub risk_free_treasury_floor_100: f64,
    pub rating_adjusted_pure_bond_floor_100: f64,
    pub liquidity_adjusted_conservative_bond_floor_100: f64,
    pub credit_spread_valuation_haircut_100: f64,
    pub pure_bond_premium_100: f64,
    pub pure_bond_premium_ratio: f64,
    pub max_downside_to_pure_bond_floor_ratio: f64,
    pub bond_floor_modified_duration: f64,
    pub bond_floor_50bps_spread_widening_loss_100: f64,
}

pub fn evaluate_cb_bond_floor_and_credit_spread_cushion(
    spec: &CbBondFloorCreditSpreadDecompositionSpec,
) -> Result<CbBondFloorCreditSpreadDecompositionReport, crate::errors::CcbError> {
    if !spec.cb_market_dirty_price_100.is_finite() || spec.cb_market_dirty_price_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond market dirty price must be finite and positive".into(),
        ));
    }
    if !spec.rating_credit_spread_bps.is_finite()
        || !(0.0..=3000.0).contains(&spec.rating_credit_spread_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "rating credit spread must be finite and in [0, 3000] bps".into(),
        ));
    }
    if !spec.liquidity_illiquidity_discount_spread_bps.is_finite()
        || !(0.0..=1000.0).contains(&spec.liquidity_illiquidity_discount_spread_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "liquidity discount spread must be finite and in [0, 1000] bps".into(),
        ));
    }
    if spec.schedule.is_empty() {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bond-floor cashflow schedule must not be empty".into(),
        ));
    }
    if spec.schedule.iter().any(|row| {
        !row.payment_time_years.is_finite()
            || row.payment_time_years <= 0.0
            || row.payment_time_years > 10.0
            || !row.cashflow_per_100.is_finite()
            || row.cashflow_per_100 <= 0.0
            || row.cashflow_per_100 > 150.0
            || !row.benchmark_risk_free_zero_rate.is_finite()
            || !(-0.02..=0.15).contains(&row.benchmark_risk_free_zero_rate)
    }) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bond-floor schedule rows are outside their domains".into(),
        ));
    }
    if !spec
        .schedule
        .windows(2)
        .all(|window| window[1].payment_time_years > window[0].payment_time_years)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bond-floor schedule payment times must be strictly increasing".into(),
        ));
    }

    let s_credit = spec.rating_credit_spread_bps * 1e-4;
    let s_liq = spec.liquidity_illiquidity_discount_spread_bps * 1e-4;
    let risk_free_treasury_floor_100 = spec
        .schedule
        .iter()
        .map(|row| {
            row.cashflow_per_100
                * (-row.benchmark_risk_free_zero_rate * row.payment_time_years).exp()
        })
        .sum::<f64>();
    let rating_adjusted_pure_bond_floor_100 = spec
        .schedule
        .iter()
        .map(|row| {
            row.cashflow_per_100
                * (-(row.benchmark_risk_free_zero_rate + s_credit) * row.payment_time_years).exp()
        })
        .sum::<f64>();
    let liquidity_adjusted_conservative_bond_floor_100 = spec
        .schedule
        .iter()
        .map(|row| {
            row.cashflow_per_100
                * (-(row.benchmark_risk_free_zero_rate + s_credit + s_liq) * row.payment_time_years)
                    .exp()
        })
        .sum::<f64>();
    let credit_spread_valuation_haircut_100 =
        risk_free_treasury_floor_100 - rating_adjusted_pure_bond_floor_100;
    let pure_bond_premium_100 =
        spec.cb_market_dirty_price_100 - rating_adjusted_pure_bond_floor_100;
    let pure_bond_premium_ratio =
        spec.cb_market_dirty_price_100 / rating_adjusted_pure_bond_floor_100 - 1.0;
    let max_downside_to_pure_bond_floor_ratio = ((spec.cb_market_dirty_price_100
        - rating_adjusted_pure_bond_floor_100)
        / spec.cb_market_dirty_price_100)
        .max(0.0);
    let bond_floor_modified_duration = spec
        .schedule
        .iter()
        .map(|row| {
            row.payment_time_years
                * row.cashflow_per_100
                * (-(row.benchmark_risk_free_zero_rate + s_credit) * row.payment_time_years).exp()
        })
        .sum::<f64>()
        / rating_adjusted_pure_bond_floor_100;
    let floor_plus_50bps = spec
        .schedule
        .iter()
        .map(|row| {
            row.cashflow_per_100
                * (-(row.benchmark_risk_free_zero_rate + s_credit + 0.0050)
                    * row.payment_time_years)
                    .exp()
        })
        .sum::<f64>();
    let bond_floor_50bps_spread_widening_loss_100 =
        rating_adjusted_pure_bond_floor_100 - floor_plus_50bps;

    let report = CbBondFloorCreditSpreadDecompositionReport {
        risk_free_treasury_floor_100,
        rating_adjusted_pure_bond_floor_100,
        liquidity_adjusted_conservative_bond_floor_100,
        credit_spread_valuation_haircut_100,
        pure_bond_premium_100,
        pure_bond_premium_ratio,
        max_downside_to_pure_bond_floor_ratio,
        bond_floor_modified_duration,
        bond_floor_50bps_spread_widening_loss_100,
    };
    if [
        report.risk_free_treasury_floor_100,
        report.rating_adjusted_pure_bond_floor_100,
        report.liquidity_adjusted_conservative_bond_floor_100,
        report.credit_spread_valuation_haircut_100,
        report.pure_bond_premium_100,
        report.pure_bond_premium_ratio,
        report.max_downside_to_pure_bond_floor_ratio,
        report.bond_floor_modified_duration,
        report.bond_floor_50bps_spread_widening_loss_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bond-floor credit-spread result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbPureDebtSubstituteAllocationSpec {
    pub cb_dirty_price_100: f64,
    pub remaining_coupon_cashflows_100: Vec<(f64, f64)>,
    pub maturity_principal_redemption_ex_last_coupon_100: f64,
    pub coupon_income_tax_rate: f64,
    pub redemption_premium_tax_rate: f64,
    pub annualized_hazard_rate: f64,
    pub recovery_rate_on_par: f64,
    pub comparable_corporate_bond_after_tax_ytm: f64,
    pub embedded_out_of_the_money_call_value_100: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbPureDebtSubstituteAllocationReport {
    pub pre_tax_ytm: f64,
    pub after_tax_ytm: f64,
    pub tax_drag_bps: f64,
    pub annualized_expected_credit_loss: f64,
    pub credit_adjusted_after_tax_ytm: f64,
    pub pure_debt_pick_up_over_corporate_bond_bps: f64,
    pub after_tax_pure_bond_floor_100: f64,
    pub effective_cost_paid_for_embedded_call_100: f64,
    pub free_option_surplus_value_100: f64,
    pub qualifies_as_positive_carry_pure_debt_substitute: bool,
}

pub fn evaluate_cb_pure_debt_substitute_after_tax_carry_and_floor_value(
    spec: &CbPureDebtSubstituteAllocationSpec,
) -> Result<CbPureDebtSubstituteAllocationReport, crate::errors::CcbError> {
    if !spec.cb_dirty_price_100.is_finite()
        || !(60.0..=130.0).contains(&spec.cb_dirty_price_100)
        || !(1..=10).contains(&spec.remaining_coupon_cashflows_100.len())
        || !spec
            .remaining_coupon_cashflows_100
            .iter()
            .enumerate()
            .all(|(index, (time, coupon))| {
                time.is_finite()
                    && coupon.is_finite()
                    && (0.0..=10.0).contains(time)
                    && *time > 0.0
                    && (0.0..=10.0).contains(coupon)
                    && *coupon > 0.0
                    && (index == 0 || *time > spec.remaining_coupon_cashflows_100[index - 1].0)
            })
        || !spec
            .maturity_principal_redemption_ex_last_coupon_100
            .is_finite()
        || !(100.0..=130.0).contains(&spec.maturity_principal_redemption_ex_last_coupon_100)
        || !spec.coupon_income_tax_rate.is_finite()
        || !(0.0..=0.25).contains(&spec.coupon_income_tax_rate)
        || !spec.redemption_premium_tax_rate.is_finite()
        || !(0.0..=0.25).contains(&spec.redemption_premium_tax_rate)
        || !spec.annualized_hazard_rate.is_finite()
        || !(0.0..=0.20).contains(&spec.annualized_hazard_rate)
        || !spec.recovery_rate_on_par.is_finite()
        || !(0.0..=0.90).contains(&spec.recovery_rate_on_par)
        || !spec.comparable_corporate_bond_after_tax_ytm.is_finite()
        || !(-0.02..=0.20).contains(&spec.comparable_corporate_bond_after_tax_ytm)
        || !spec.embedded_out_of_the_money_call_value_100.is_finite()
        || !(0.0..=30.0).contains(&spec.embedded_out_of_the_money_call_value_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pure-debt substitute inputs violate their domains".into(),
        ));
    }

    let n = spec.remaining_coupon_cashflows_100.len();
    let pre_tax_cashflows = spec
        .remaining_coupon_cashflows_100
        .iter()
        .enumerate()
        .map(|(index, (time, coupon))| {
            if index + 1 == n {
                (
                    *time,
                    *coupon + spec.maturity_principal_redemption_ex_last_coupon_100,
                )
            } else {
                (*time, *coupon)
            }
        })
        .collect::<Vec<_>>();
    let after_tax_cashflows = spec
        .remaining_coupon_cashflows_100
        .iter()
        .enumerate()
        .map(|(index, (time, coupon))| {
            if index + 1 == n {
                (
                    *time,
                    *coupon * (1.0 - spec.coupon_income_tax_rate)
                        + 100.0
                        + (spec.maturity_principal_redemption_ex_last_coupon_100 - 100.0)
                            * (1.0 - spec.redemption_premium_tax_rate),
                )
            } else {
                (*time, *coupon * (1.0 - spec.coupon_income_tax_rate))
            }
        })
        .collect::<Vec<_>>();
    let solve_ytm = |cashflows: &[(f64, f64)]| {
        let present_value = |yield_rate: f64| {
            cashflows
                .iter()
                .map(|(time, cashflow)| *cashflow * (1.0 + yield_rate).powf(-*time))
                .sum::<f64>()
        };
        let lower = -0.50;
        let upper = 1.00;
        let lower_pv = present_value(lower);
        let upper_pv = present_value(upper);
        if !lower_pv.is_finite()
            || !upper_pv.is_finite()
            || spec.cb_dirty_price_100 < upper_pv
            || spec.cb_dirty_price_100 > lower_pv
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "dirty price is outside the deterministic YTM bisection bracket".into(),
            ));
        }
        let mut low = lower;
        let mut high = upper;
        for _ in 0..96 {
            let mid = 0.5 * (low + high);
            let mid_pv = present_value(mid);
            if !mid_pv.is_finite() {
                return Err(crate::errors::CcbError::InvalidMarketData(
                    "YTM bisection valuation is non-finite".into(),
                ));
            }
            if mid_pv > spec.cb_dirty_price_100 {
                low = mid;
            } else {
                high = mid;
            }
        }
        Ok(0.5 * (low + high))
    };
    let pre_tax_ytm = solve_ytm(&pre_tax_cashflows)?;
    let after_tax_ytm = solve_ytm(&after_tax_cashflows)?;
    let tax_drag_bps = 10_000.0 * (pre_tax_ytm - after_tax_ytm);
    let annualized_expected_credit_loss =
        spec.annualized_hazard_rate * (1.0 - spec.recovery_rate_on_par);
    let credit_adjusted_after_tax_ytm = after_tax_ytm - annualized_expected_credit_loss;
    let pure_debt_pick_up_over_corporate_bond_bps =
        10_000.0 * (credit_adjusted_after_tax_ytm - spec.comparable_corporate_bond_after_tax_ytm);
    let discount_yield =
        spec.comparable_corporate_bond_after_tax_ytm + annualized_expected_credit_loss;
    if !discount_yield.is_finite() || 1.0 + discount_yield <= 0.05 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "corporate-bond discount yield is outside the floor domain".into(),
        ));
    }
    let after_tax_pure_bond_floor_100 = after_tax_cashflows
        .iter()
        .map(|(time, cashflow)| *cashflow * (1.0 + discount_yield).powf(-*time))
        .sum::<f64>();
    let effective_cost_paid_for_embedded_call_100 =
        (spec.cb_dirty_price_100 - after_tax_pure_bond_floor_100).max(0.0);
    let free_option_surplus_value_100 = spec.embedded_out_of_the_money_call_value_100
        - (spec.cb_dirty_price_100 - after_tax_pure_bond_floor_100);
    let report = CbPureDebtSubstituteAllocationReport {
        pre_tax_ytm,
        after_tax_ytm,
        tax_drag_bps,
        annualized_expected_credit_loss,
        credit_adjusted_after_tax_ytm,
        pure_debt_pick_up_over_corporate_bond_bps,
        after_tax_pure_bond_floor_100,
        effective_cost_paid_for_embedded_call_100,
        free_option_surplus_value_100,
        qualifies_as_positive_carry_pure_debt_substitute: credit_adjusted_after_tax_ytm
            >= spec.comparable_corporate_bond_after_tax_ytm
            && spec.cb_dirty_price_100
                <= after_tax_pure_bond_floor_100 + spec.embedded_out_of_the_money_call_value_100,
    };
    if [
        report.pre_tax_ytm,
        report.after_tax_ytm,
        report.tax_drag_bps,
        report.annualized_expected_credit_loss,
        report.credit_adjusted_after_tax_ytm,
        report.pure_debt_pick_up_over_corporate_bond_bps,
        report.after_tax_pure_bond_floor_100,
        report.effective_cost_paid_for_embedded_call_100,
        report.free_option_surplus_value_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pure-debt substitute result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCouponRecordDateTaxAvoidanceArbitrageSpec {
    pub pre_record_dirty_market_price_100: f64,
    pub current_year_annual_coupon_per_100_par: f64,
    pub retail_withholding_tax_rate: f64,
    pub institutional_effective_coupon_tax_rate: f64,
    pub retail_holder_selling_pressure_price_concession_100: f64,
    pub round_trip_transaction_cost_100: f64,
    pub holding_days_before_record_date: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCouponRecordDateTaxAvoidanceArbitrageReport {
    pub retail_after_tax_coupon_cash_100: f64,
    pub retail_full_year_withholding_tax_100: f64,
    pub institutional_after_tax_coupon_cash_100: f64,
    pub theoretical_ex_interest_open_price_100: f64,
    pub retail_hold_through_record_total_proceeds_100: f64,
    pub retail_sell_before_record_net_proceeds_100: f64,
    pub retail_tax_avoidance_sell_then_rebuy_net_gain_100: f64,
    pub retail_annualized_tax_penalty_rate_if_short_held: f64,
    pub institutional_capture_entry_price_100: f64,
    pub institutional_hold_through_record_net_pnl_100: f64,
    pub is_retail_tax_avoidance_exit_optimal: bool,
    pub is_institutional_record_date_capture_profitable: bool,
}

pub fn evaluate_cb_coupon_record_date_tax_avoidance_and_ex_interest_gap(
    spec: &CbCouponRecordDateTaxAvoidanceArbitrageSpec,
) -> Result<CbCouponRecordDateTaxAvoidanceArbitrageReport, crate::errors::CcbError> {
    if !spec.pre_record_dirty_market_price_100.is_finite()
        || !(70.0..=300.0).contains(&spec.pre_record_dirty_market_price_100)
        || !spec.current_year_annual_coupon_per_100_par.is_finite()
        || !(0.0..=10.0).contains(&spec.current_year_annual_coupon_per_100_par)
        || spec.current_year_annual_coupon_per_100_par <= 0.0
        || !spec.retail_withholding_tax_rate.is_finite()
        || !(0.0..=0.30).contains(&spec.retail_withholding_tax_rate)
        || !spec.institutional_effective_coupon_tax_rate.is_finite()
        || !(0.0..=spec.retail_withholding_tax_rate)
            .contains(&spec.institutional_effective_coupon_tax_rate)
        || !spec
            .retail_holder_selling_pressure_price_concession_100
            .is_finite()
        || !(0.0..=5.0).contains(&spec.retail_holder_selling_pressure_price_concession_100)
        || !spec.round_trip_transaction_cost_100.is_finite()
        || !(0.0..=2.0).contains(&spec.round_trip_transaction_cost_100)
        || !(1..=365).contains(&spec.holding_days_before_record_date)
        || spec.pre_record_dirty_market_price_100
            <= spec.current_year_annual_coupon_per_100_par + 10.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "coupon record-date tax-arbitrage inputs violate their finite domains".into(),
        ));
    }

    let retail_after_tax_coupon_cash_100 =
        spec.current_year_annual_coupon_per_100_par * (1.0 - spec.retail_withholding_tax_rate);
    let retail_full_year_withholding_tax_100 =
        spec.current_year_annual_coupon_per_100_par * spec.retail_withholding_tax_rate;
    let institutional_after_tax_coupon_cash_100 = spec.current_year_annual_coupon_per_100_par
        * (1.0 - spec.institutional_effective_coupon_tax_rate);
    let theoretical_ex_interest_open_price_100 =
        spec.pre_record_dirty_market_price_100 - spec.current_year_annual_coupon_per_100_par;
    let retail_hold_through_record_total_proceeds_100 =
        theoretical_ex_interest_open_price_100 + retail_after_tax_coupon_cash_100;
    let retail_sell_before_record_net_proceeds_100 =
        spec.pre_record_dirty_market_price_100 - 0.5 * spec.round_trip_transaction_cost_100;
    let retail_tax_avoidance_sell_then_rebuy_net_gain_100 =
        retail_full_year_withholding_tax_100 - spec.round_trip_transaction_cost_100;
    let retail_annualized_tax_penalty_rate_if_short_held = (retail_full_year_withholding_tax_100
        / spec.pre_record_dirty_market_price_100)
        * (365.0 / spec.holding_days_before_record_date as f64);
    let institutional_capture_entry_price_100 = spec.pre_record_dirty_market_price_100
        - spec.retail_holder_selling_pressure_price_concession_100;
    let institutional_hold_through_record_net_pnl_100 = (theoretical_ex_interest_open_price_100
        + institutional_after_tax_coupon_cash_100)
        - institutional_capture_entry_price_100
        - spec.round_trip_transaction_cost_100;
    let is_retail_tax_avoidance_exit_optimal =
        retail_tax_avoidance_sell_then_rebuy_net_gain_100 > 0.0;
    let is_institutional_record_date_capture_profitable =
        institutional_hold_through_record_net_pnl_100 > 0.0;

    let report = CbCouponRecordDateTaxAvoidanceArbitrageReport {
        retail_after_tax_coupon_cash_100,
        retail_full_year_withholding_tax_100,
        institutional_after_tax_coupon_cash_100,
        theoretical_ex_interest_open_price_100,
        retail_hold_through_record_total_proceeds_100,
        retail_sell_before_record_net_proceeds_100,
        retail_tax_avoidance_sell_then_rebuy_net_gain_100,
        retail_annualized_tax_penalty_rate_if_short_held,
        institutional_capture_entry_price_100,
        institutional_hold_through_record_net_pnl_100,
        is_retail_tax_avoidance_exit_optimal,
        is_institutional_record_date_capture_profitable,
    };
    if [
        report.retail_after_tax_coupon_cash_100,
        report.retail_full_year_withholding_tax_100,
        report.institutional_after_tax_coupon_cash_100,
        report.theoretical_ex_interest_open_price_100,
        report.retail_hold_through_record_total_proceeds_100,
        report.retail_sell_before_record_net_proceeds_100,
        report.retail_tax_avoidance_sell_then_rebuy_net_gain_100,
        report.retail_annualized_tax_penalty_rate_if_short_held,
        report.institutional_capture_entry_price_100,
        report.institutional_hold_through_record_net_pnl_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "coupon record-date tax-arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditSpreadFactorDecompositionSpec {
    pub risk_free_treasury_yield_rate: f64,
    pub effective_duration_years: f64,
    pub straight_bond_cash_flows_pv_at_rf_per_100: f64,
    pub base_rating_corporate_spread_bps: f64,
    pub credit_enhancement_spread_reduction_bps: f64,
    pub leverage_and_liquidity_coverage_penalty_bps: f64,
    pub convertible_subordination_addon_bps: f64,
    pub equity_cure_reset_willingness_credit_discount_bps: f64,
    pub assumed_recovery_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditSpreadFactorDecompositionReport {
    pub unadjusted_corporate_credit_spread_bps: f64,
    pub equity_cure_adjusted_cb_credit_spread_bps: f64,
    pub effective_cb_pure_bond_discount_yield_rate: f64,
    pub implied_annual_hazard_rate: f64,
    pub cumulative_survival_probability_to_maturity: f64,
    pub unadjusted_pure_bond_floor_per_100: f64,
    pub equity_cure_adjusted_pure_bond_floor_per_100: f64,
    pub equity_cure_bond_floor_uplift_per_100: f64,
}

pub fn evaluate_cb_credit_spread_factor_decomposition_and_bond_floor_uplift(
    spec: &CbCreditSpreadFactorDecompositionSpec,
) -> Result<CbCreditSpreadFactorDecompositionReport, crate::errors::CcbError> {
    let valid = spec.risk_free_treasury_yield_rate.is_finite()
        && (0.005..=0.10).contains(&spec.risk_free_treasury_yield_rate)
        && spec.effective_duration_years.is_finite()
        && spec.effective_duration_years > 0.1
        && spec.effective_duration_years <= 6.0
        && spec.straight_bond_cash_flows_pv_at_rf_per_100.is_finite()
        && spec.straight_bond_cash_flows_pv_at_rf_per_100 > 80.0
        && spec.straight_bond_cash_flows_pv_at_rf_per_100 <= 140.0
        && spec.base_rating_corporate_spread_bps.is_finite()
        && (10.0..=1_500.0).contains(&spec.base_rating_corporate_spread_bps)
        && spec.credit_enhancement_spread_reduction_bps.is_finite()
        && (0.0..=500.0).contains(&spec.credit_enhancement_spread_reduction_bps)
        && spec.leverage_and_liquidity_coverage_penalty_bps.is_finite()
        && (0.0..=1_000.0).contains(&spec.leverage_and_liquidity_coverage_penalty_bps)
        && spec.convertible_subordination_addon_bps.is_finite()
        && (0.0..=300.0).contains(&spec.convertible_subordination_addon_bps)
        && spec
            .equity_cure_reset_willingness_credit_discount_bps
            .is_finite()
        && (0.0..=600.0).contains(&spec.equity_cure_reset_willingness_credit_discount_bps)
        && spec.assumed_recovery_rate.is_finite()
        && (0.0..0.90).contains(&spec.assumed_recovery_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond credit-spread factor fields are outside their finite domains".into(),
        ));
    }

    let unadjusted_corporate_credit_spread_bps = (spec.base_rating_corporate_spread_bps
        - spec.credit_enhancement_spread_reduction_bps
        + spec.leverage_and_liquidity_coverage_penalty_bps
        + spec.convertible_subordination_addon_bps)
        .max(5.0);
    let equity_cure_adjusted_cb_credit_spread_bps = (unadjusted_corporate_credit_spread_bps
        - spec.equity_cure_reset_willingness_credit_discount_bps)
        .max(5.0);
    let effective_cb_pure_bond_discount_yield_rate =
        spec.risk_free_treasury_yield_rate + equity_cure_adjusted_cb_credit_spread_bps * 1e-4;
    let implied_annual_hazard_rate =
        (equity_cure_adjusted_cb_credit_spread_bps * 1e-4) / (1.0 - spec.assumed_recovery_rate);
    let cumulative_survival_probability_to_maturity =
        (-implied_annual_hazard_rate * spec.effective_duration_years).exp();
    let unadjusted_pure_bond_floor_per_100 = spec.straight_bond_cash_flows_pv_at_rf_per_100
        * (-(unadjusted_corporate_credit_spread_bps * 1e-4) * spec.effective_duration_years).exp();
    let equity_cure_adjusted_pure_bond_floor_per_100 = spec
        .straight_bond_cash_flows_pv_at_rf_per_100
        * (-(equity_cure_adjusted_cb_credit_spread_bps * 1e-4) * spec.effective_duration_years)
            .exp();
    let equity_cure_bond_floor_uplift_per_100 =
        equity_cure_adjusted_pure_bond_floor_per_100 - unadjusted_pure_bond_floor_per_100;
    let report = CbCreditSpreadFactorDecompositionReport {
        unadjusted_corporate_credit_spread_bps,
        equity_cure_adjusted_cb_credit_spread_bps,
        effective_cb_pure_bond_discount_yield_rate,
        implied_annual_hazard_rate,
        cumulative_survival_probability_to_maturity,
        unadjusted_pure_bond_floor_per_100,
        equity_cure_adjusted_pure_bond_floor_per_100,
        equity_cure_bond_floor_uplift_per_100,
    };
    if [
        report.unadjusted_corporate_credit_spread_bps,
        report.equity_cure_adjusted_cb_credit_spread_bps,
        report.effective_cb_pure_bond_discount_yield_rate,
        report.implied_annual_hazard_rate,
        report.cumulative_survival_probability_to_maturity,
        report.unadjusted_pure_bond_floor_per_100,
        report.equity_cure_adjusted_pure_bond_floor_per_100,
        report.equity_cure_bond_floor_uplift_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond credit-spread factor result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Conversion timing under full current-coupon forfeiture and an optional call halt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCouponForfeitureConversionTimingSpec {
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub upcoming_annual_coupon_per_100_yuan: f64,
    pub coupon_withholding_tax_rate: f64,
    pub trading_days_until_coupon_record_date: usize,
    pub trading_days_until_call_redemption_halt: Option<usize>,
    pub underlying_stock_annual_volatility: f64,
    pub funding_and_hedge_carry_rate_annual: f64,
}

impl CbCouponForfeitureConversionTimingSpec {
    /// Source spot and the valuation-date conversion price after checking the bridge.
    /// Explicit scenario arguments are validated by the evaluator, not this constructor.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        upcoming_annual_coupon_per_100_yuan: f64,
        coupon_withholding_tax_rate: f64,
        trading_days_until_coupon_record_date: usize,
        trading_days_until_call_redemption_halt: Option<usize>,
        funding_and_hedge_carry_rate_annual: f64,
        underlying_stock_annual_volatility: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            current_stock_price_yuan: ctx.market.spot,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            upcoming_annual_coupon_per_100_yuan,
            coupon_withholding_tax_rate,
            trading_days_until_coupon_record_date,
            trading_days_until_call_redemption_halt,
            underlying_stock_annual_volatility,
            funding_and_hedge_carry_rate_annual,
        };
        Ok(spec)
    }
}

/// Coupon capture versus carry, with unhedged stock risk reported separately.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCouponForfeitureConversionTimingReport {
    pub immediate_conversion_parity_per_100: f64,
    pub forfeited_gross_coupon_if_converted_today_per_100: f64,
    pub net_after_tax_coupon_captured_if_delayed_per_100: f64,
    pub is_call_halt_preempting_coupon_record_date: bool,
    pub waiting_period_carry_and_hedge_cost_per_100: f64,
    pub unhedged_waiting_period_one_sigma_stock_risk_per_100: f64,
    pub net_economic_advantage_of_post_record_conversion_per_100: f64,
    pub recommends_delaying_conversion_past_record_date: bool,
}

/// Compare immediate conversion with post-record conversion using a 242-day
/// year. Coupon capture is hypothetical if the call halt preempts the record
/// date; the recommendation is a carry screen, not a risk-adjusted trade signal.
pub fn evaluate_cb_coupon_forfeiture_and_ex_interest_conversion_timing(
    spec: &CbCouponForfeitureConversionTimingSpec,
) -> Result<CbCouponForfeitureConversionTimingReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.upcoming_annual_coupon_per_100_yuan,
        spec.coupon_withholding_tax_rate,
        spec.underlying_stock_annual_volatility,
        spec.funding_and_hedge_carry_rate_annual,
    ];
    let valid = all_finite(&finite_fields)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (0.5..=500.0).contains(&spec.current_conversion_price_yuan)
        && (0.1..=10.0).contains(&spec.upcoming_annual_coupon_per_100_yuan)
        && (0.0..=0.30).contains(&spec.coupon_withholding_tax_rate)
        && (1..=242).contains(&spec.trading_days_until_coupon_record_date)
        && spec
            .trading_days_until_call_redemption_halt
            .is_none_or(|d| (1..=242).contains(&d))
        && (0.05..=1.50).contains(&spec.underlying_stock_annual_volatility)
        && (0.0..=0.25).contains(&spec.funding_and_hedge_carry_rate_annual);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb coupon forfeiture conversion timing spec".to_string(),
        ));
    }

    let immediate_conversion_parity_per_100 =
        (100.0 / spec.current_conversion_price_yuan) * spec.current_stock_price_yuan;
    let forfeited_gross_coupon_if_converted_today_per_100 =
        spec.upcoming_annual_coupon_per_100_yuan;
    let net_after_tax_coupon_captured_if_delayed_per_100 =
        spec.upcoming_annual_coupon_per_100_yuan * (1.0 - spec.coupon_withholding_tax_rate);
    let is_call_halt_preempting_coupon_record_date = matches!(
        spec.trading_days_until_call_redemption_halt,
        Some(d) if d <= spec.trading_days_until_coupon_record_date
    );
    let tau_wait = spec.trading_days_until_coupon_record_date as f64 / 242.0;
    let waiting_period_carry_and_hedge_cost_per_100 =
        immediate_conversion_parity_per_100 * spec.funding_and_hedge_carry_rate_annual * tau_wait;
    let unhedged_waiting_period_one_sigma_stock_risk_per_100 = immediate_conversion_parity_per_100
        * spec.underlying_stock_annual_volatility
        * tau_wait.sqrt();
    let net_economic_advantage_of_post_record_conversion_per_100 =
        if is_call_halt_preempting_coupon_record_date {
            -net_after_tax_coupon_captured_if_delayed_per_100
        } else {
            net_after_tax_coupon_captured_if_delayed_per_100
                - waiting_period_carry_and_hedge_cost_per_100
        };
    let recommends_delaying_conversion_past_record_date =
        !is_call_halt_preempting_coupon_record_date
            && net_economic_advantage_of_post_record_conversion_per_100 > 0.0;
    if [
        immediate_conversion_parity_per_100,
        forfeited_gross_coupon_if_converted_today_per_100,
        net_after_tax_coupon_captured_if_delayed_per_100,
        waiting_period_carry_and_hedge_cost_per_100,
        unhedged_waiting_period_one_sigma_stock_risk_per_100,
        net_economic_advantage_of_post_record_conversion_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb coupon forfeiture conversion timing spec".to_string(),
        ));
    }
    Ok(CbCouponForfeitureConversionTimingReport {
        immediate_conversion_parity_per_100,
        forfeited_gross_coupon_if_converted_today_per_100,
        net_after_tax_coupon_captured_if_delayed_per_100,
        is_call_halt_preempting_coupon_record_date,
        waiting_period_carry_and_hedge_cost_per_100,
        unhedged_waiting_period_one_sigma_stock_risk_per_100,
        net_economic_advantage_of_post_record_conversion_per_100,
        recommends_delaying_conversion_past_record_date,
    })
}

/// Coupon-record-date selling and overnight capture scenario inputs.
/// Tax rates and mean reversion are assumptions, not guaranteed trading gains.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExCouponTaxShieldAndCleanPriceGapSpec {
    pub holder_cb_par_yuan: f64,
    pub pre_record_dirty_price_per_100: f64,
    pub annual_gross_coupon_per_100: f64,
    pub individual_coupon_withholding_tax_rate: f64,
    pub institutional_effective_coupon_tax_rate: f64,
    pub expected_record_date_tax_dump_discount_fraction: f64,
    pub expected_ex_date_mean_reversion_capture_ratio: f64,
    pub round_trip_trading_cost_rate: f64,
}

impl CbExCouponTaxShieldAndCleanPriceGapSpec {
    /// Use the bridge's dirty quote and capped accrued-interest coupon proxy,
    /// falling back to the supplied annual coupon when accrual is at most 0.05.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        holder_cb_par_yuan: f64,
        fallback_annual_gross_coupon_per_100: f64,
        individual_coupon_withholding_tax_rate: f64,
        institutional_effective_coupon_tax_rate: f64,
        expected_record_date_tax_dump_discount_fraction: f64,
        expected_ex_date_mean_reversion_capture_ratio: f64,
        round_trip_trading_cost_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            holder_cb_par_yuan,
            pre_record_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            annual_gross_coupon_per_100: if bridge.accrued_interest_per_100 > 0.05 {
                bridge.accrued_interest_per_100.clamp(0.05, 10.0)
            } else {
                fallback_annual_gross_coupon_per_100
            },
            individual_coupon_withholding_tax_rate,
            institutional_effective_coupon_tax_rate,
            expected_record_date_tax_dump_discount_fraction,
            expected_ex_date_mean_reversion_capture_ratio,
            round_trip_trading_cost_rate,
        };
        let _ = evaluate_cb_ex_coupon_tax_shield_and_clean_price_gap(&candidate)?;
        Ok(candidate)
    }
}

/// Retail coupon tax drag and cost-net institutional overnight capture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExCouponTaxShieldAndCleanPriceGapReport {
    pub individual_coupon_tax_drag_per_100_yuan: f64,
    pub individual_net_after_tax_coupon_per_100_yuan: f64,
    pub record_date_depressed_dirty_price_per_100: f64,
    pub theoretical_ex_coupon_reference_price_per_100: f64,
    pub individual_sell_before_record_net_advantage_yuan: f64,
    pub institutional_overnight_tax_arbitrage_pnl_yuan: f64,
    pub breakeven_tax_dump_discount_fraction: f64,
    pub should_individual_sell_before_record_date: bool,
    pub is_institutional_overnight_capture_profitable: bool,
}

fn validate_cb_ex_coupon_tax_shield_and_clean_price_gap_spec(
    spec: &CbExCouponTaxShieldAndCleanPriceGapSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite_fields = [
        spec.holder_cb_par_yuan,
        spec.pre_record_dirty_price_per_100,
        spec.annual_gross_coupon_per_100,
        spec.individual_coupon_withholding_tax_rate,
        spec.institutional_effective_coupon_tax_rate,
        spec.expected_record_date_tax_dump_discount_fraction,
        spec.expected_ex_date_mean_reversion_capture_ratio,
        spec.round_trip_trading_cost_rate,
    ];
    let valid = all_finite(&finite_fields)
        && spec.holder_cb_par_yuan > 0.0
        && (10.0..=500.0).contains(&spec.pre_record_dirty_price_per_100)
        && spec.annual_gross_coupon_per_100 > 0.0
        && spec.annual_gross_coupon_per_100 <= 10.0
        && (0.0..=0.50).contains(&spec.individual_coupon_withholding_tax_rate)
        && (0.0..=0.50).contains(&spec.institutional_effective_coupon_tax_rate)
        && (0.0..=0.50).contains(&spec.expected_record_date_tax_dump_discount_fraction)
        && (0.0..=1.0).contains(&spec.expected_ex_date_mean_reversion_capture_ratio)
        && (0.0..=0.01).contains(&spec.round_trip_trading_cost_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB ex-coupon tax-shield inputs".into(),
        ));
    }
    Ok(())
}

/// Evaluate the specified ex-coupon price gap and tax/cost trade-off.
pub fn evaluate_cb_ex_coupon_tax_shield_and_clean_price_gap(
    spec: &CbExCouponTaxShieldAndCleanPriceGapSpec,
) -> Result<CbExCouponTaxShieldAndCleanPriceGapReport, crate::errors::CcbError> {
    validate_cb_ex_coupon_tax_shield_and_clean_price_gap_spec(spec)?;
    let individual_coupon_tax_drag_per_100_yuan =
        spec.annual_gross_coupon_per_100 * spec.individual_coupon_withholding_tax_rate;
    let individual_net_after_tax_coupon_per_100_yuan =
        spec.annual_gross_coupon_per_100 * (1.0 - spec.individual_coupon_withholding_tax_rate);
    let record_date_depressed_dirty_price_per_100 = (spec.pre_record_dirty_price_per_100
        - spec.expected_record_date_tax_dump_discount_fraction * spec.annual_gross_coupon_per_100)
        .max(1.0);
    let theoretical_ex_coupon_reference_price_per_100 =
        (record_date_depressed_dirty_price_per_100 - spec.annual_gross_coupon_per_100).max(0.01);
    let lots_100 = spec.holder_cb_par_yuan / 100.0;
    let individual_avoid_per_100 = spec.annual_gross_coupon_per_100
        * (spec.individual_coupon_withholding_tax_rate
            - spec.expected_record_date_tax_dump_discount_fraction
                * spec.expected_ex_date_mean_reversion_capture_ratio)
        - record_date_depressed_dirty_price_per_100 * spec.round_trip_trading_cost_rate;
    let individual_sell_before_record_net_advantage_yuan = lots_100 * individual_avoid_per_100;
    let inst_capture_per_100 = spec.annual_gross_coupon_per_100
        * (spec.expected_record_date_tax_dump_discount_fraction
            * spec.expected_ex_date_mean_reversion_capture_ratio
            - spec.institutional_effective_coupon_tax_rate)
        - record_date_depressed_dirty_price_per_100 * spec.round_trip_trading_cost_rate;
    let institutional_overnight_tax_arbitrage_pnl_yuan = lots_100 * inst_capture_per_100;
    let breakeven_tax_dump_discount_fraction = ((spec.individual_coupon_withholding_tax_rate
        - (spec.pre_record_dirty_price_per_100 * spec.round_trip_trading_cost_rate)
            / spec.annual_gross_coupon_per_100)
        .max(0.0)
        / (spec.expected_ex_date_mean_reversion_capture_ratio - spec.round_trip_trading_cost_rate)
            .max(1.0e-6))
    .clamp(0.0, 1.0);
    let report = CbExCouponTaxShieldAndCleanPriceGapReport {
        individual_coupon_tax_drag_per_100_yuan,
        individual_net_after_tax_coupon_per_100_yuan,
        record_date_depressed_dirty_price_per_100,
        theoretical_ex_coupon_reference_price_per_100,
        individual_sell_before_record_net_advantage_yuan,
        institutional_overnight_tax_arbitrage_pnl_yuan,
        breakeven_tax_dump_discount_fraction,
        should_individual_sell_before_record_date: individual_sell_before_record_net_advantage_yuan
            > 0.0,
        is_institutional_overnight_capture_profitable:
            institutional_overnight_tax_arbitrage_pnl_yuan > 0.0,
    };
    if [
        report.individual_coupon_tax_drag_per_100_yuan,
        report.individual_net_after_tax_coupon_per_100_yuan,
        report.record_date_depressed_dirty_price_per_100,
        report.theoretical_ex_coupon_reference_price_per_100,
        report.individual_sell_before_record_net_advantage_yuan,
        report.institutional_overnight_tax_arbitrage_pnl_yuan,
        report.breakeven_tax_dump_discount_fraction,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB ex-coupon tax-shield result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Local carry/theta scenario for step-up coupons and back-loaded redemption.
/// Inputs are per 100; the option-decay weight is a supplied proxy, not a calibrated Greek.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStepUpCouponBackEndLoadingAndOptionThetaDecaySpec {
    pub current_pure_bond_floor_per_100: f64,
    pub current_embedded_option_value_per_100: f64,
    pub current_year_cash_coupon_per_100: f64,
    pub terminal_maturity_redemption_payout_per_100: f64,
    pub remaining_maturity_years: f64,
    pub straight_bond_credit_discount_yield: f64,
    pub cas22_liability_effective_interest_rate: f64,
    pub equity_option_implied_volatility: f64,
    pub option_time_decay_sensitivity_weight: f64,
}

impl CbStepUpCouponBackEndLoadingAndOptionThetaDecaySpec {
    /// Bridge the existing carry/theta model without changing its per-100 units.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        current_annual_coupon_per_100: f64,
        straight_bond_discount_yield_annual: f64,
        cas22_effective_interest_rate_annual: f64,
        option_theta_moneyness_weight: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            current_pure_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 130.0),
            current_embedded_option_value_per_100: bridge
                .engine_equity_option_value_per_100
                .clamp(0.0, 250.0),
            current_year_cash_coupon_per_100: current_annual_coupon_per_100,
            terminal_maturity_redemption_payout_per_100: ctx
                .contract
                .spec
                .spec
                .maturity_redemption_pct
                .clamp(100.0, 130.0),
            remaining_maturity_years: bridge.remaining_maturity_years.clamp(0.10, 6.0),
            straight_bond_credit_discount_yield: straight_bond_discount_yield_annual,
            cas22_liability_effective_interest_rate: cas22_effective_interest_rate_annual,
            equity_option_implied_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |s| s.flat_volatility.clamp(0.05, 1.50)),
            option_time_decay_sensitivity_weight: option_theta_moneyness_weight,
        };
        evaluate_cb_step_up_coupon_back_end_loading_and_option_theta_decay(&candidate)?;
        Ok(candidate)
    }
}

/// Annual carry and option-decay scissors, using a 242-trading-day convention.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStepUpCouponBackEndLoadingAndOptionThetaDecayReport {
    pub terminal_payout_present_value_per_100: f64,
    pub terminal_back_end_pv_concentration_ratio: f64,
    pub annual_bond_floor_pull_to_par_price_ramp_per_100: f64,
    pub total_annual_bond_floor_carry_theta_per_100: f64,
    pub annual_embedded_option_theta_decay_per_100: f64,
    pub net_cb_holding_theta_per_100_per_year: f64,
    pub net_cb_daily_holding_theta_bps_of_cb_price: f64,
    pub cas22_annual_non_cash_interest_accrual_per_100: f64,
    pub is_positive_net_theta_pull_to_par_regime: bool,
}

/// Evaluate the prescribed local bond carry and embedded-option decay approximation.
/// The non-cash accrual diagnostic is not an issuer-specific accounting schedule.
pub fn evaluate_cb_step_up_coupon_back_end_loading_and_option_theta_decay(
    spec: &CbStepUpCouponBackEndLoadingAndOptionThetaDecaySpec,
) -> Result<CbStepUpCouponBackEndLoadingAndOptionThetaDecayReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.current_pure_bond_floor_per_100,
        spec.current_embedded_option_value_per_100,
        spec.current_year_cash_coupon_per_100,
        spec.terminal_maturity_redemption_payout_per_100,
        spec.remaining_maturity_years,
        spec.straight_bond_credit_discount_yield,
        spec.cas22_liability_effective_interest_rate,
        spec.equity_option_implied_volatility,
        spec.option_time_decay_sensitivity_weight,
    ];
    let valid = all_finite(&finite_fields)
        && (50.0..=130.0).contains(&spec.current_pure_bond_floor_per_100)
        && (0.0..=250.0).contains(&spec.current_embedded_option_value_per_100)
        && (0.05..=6.0).contains(&spec.current_year_cash_coupon_per_100)
        && (100.0..=130.0).contains(&spec.terminal_maturity_redemption_payout_per_100)
        && (0.10..=6.0).contains(&spec.remaining_maturity_years)
        && (0.01..=0.25).contains(&spec.straight_bond_credit_discount_yield)
        && (0.01..=0.25).contains(&spec.cas22_liability_effective_interest_rate)
        && (0.05..=1.50).contains(&spec.equity_option_implied_volatility)
        && (0.10..=2.0).contains(&spec.option_time_decay_sensitivity_weight);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB step-up coupon back-end loading and theta input is invalid".into(),
        ));
    }
    let terminal_payout_present_value_per_100 = spec.terminal_maturity_redemption_payout_per_100
        * (-spec.straight_bond_credit_discount_yield * spec.remaining_maturity_years).exp();
    let terminal_back_end_pv_concentration_ratio = (terminal_payout_present_value_per_100
        / spec.current_pure_bond_floor_per_100)
        .clamp(0.0, 1.0);
    let total_annual_bond_floor_carry_theta_per_100 =
        spec.straight_bond_credit_discount_yield * spec.current_pure_bond_floor_per_100;
    let annual_bond_floor_pull_to_par_price_ramp_per_100 =
        total_annual_bond_floor_carry_theta_per_100 - spec.current_year_cash_coupon_per_100;
    let annual_embedded_option_theta_decay_per_100 = (0.5
        * spec.option_time_decay_sensitivity_weight
        * spec.equity_option_implied_volatility
        * spec.current_embedded_option_value_per_100)
        / spec.remaining_maturity_years.sqrt();
    let net_cb_holding_theta_per_100_per_year =
        total_annual_bond_floor_carry_theta_per_100 - annual_embedded_option_theta_decay_per_100;
    let total_cb_price =
        spec.current_pure_bond_floor_per_100 + spec.current_embedded_option_value_per_100;
    let net_cb_daily_holding_theta_bps_of_cb_price =
        10_000.0 * net_cb_holding_theta_per_100_per_year / (242.0 * total_cb_price);
    let cas22_annual_non_cash_interest_accrual_per_100 =
        (spec.cas22_liability_effective_interest_rate * spec.current_pure_bond_floor_per_100
            - spec.current_year_cash_coupon_per_100)
            .max(0.0);
    let is_positive_net_theta_pull_to_par_regime = net_cb_holding_theta_per_100_per_year > 0.0
        && annual_bond_floor_pull_to_par_price_ramp_per_100 > 0.0;
    let report = CbStepUpCouponBackEndLoadingAndOptionThetaDecayReport {
        terminal_payout_present_value_per_100,
        terminal_back_end_pv_concentration_ratio,
        annual_bond_floor_pull_to_par_price_ramp_per_100,
        total_annual_bond_floor_carry_theta_per_100,
        annual_embedded_option_theta_decay_per_100,
        net_cb_holding_theta_per_100_per_year,
        net_cb_daily_holding_theta_bps_of_cb_price,
        cas22_annual_non_cash_interest_accrual_per_100,
        is_positive_net_theta_pull_to_par_regime,
    };
    if [
        report.terminal_payout_present_value_per_100,
        report.terminal_back_end_pv_concentration_ratio,
        report.annual_bond_floor_pull_to_par_price_ramp_per_100,
        report.total_annual_bond_floor_carry_theta_per_100,
        report.annual_embedded_option_theta_decay_per_100,
        report.net_cb_holding_theta_per_100_per_year,
        report.net_cb_daily_holding_theta_bps_of_cb_price,
        report.cas22_annual_non_cash_interest_accrual_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB step-up coupon back-end loading and theta result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Floating coupon fixing and per-100 ex-coupon settlement under supplied tax assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementSpec {
    pub pre_ex_cb_dirty_price_100: f64,
    pub benchmark_lpr_rate: f64,
    pub contractual_credit_spread_rate: f64,
    pub step_up_seniority_addon_rate: f64,
    pub coupon_floor_rate: f64,
    pub coupon_cap_rate: f64,
    pub accrued_days_since_last_coupon: f64,
    pub withholding_tax_rate_on_coupon: f64,
    pub pre_ex_conversion_parity_100: f64,
    pub round_trip_tax_arbitrage_cost_100: f64,
}

impl CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        benchmark_lpr_rate: f64,
        contractual_credit_spread_rate: f64,
        step_up_seniority_addon_rate: f64,
        coupon_floor_rate: f64,
        coupon_cap_rate: f64,
        accrued_days_since_last_coupon: f64,
        withholding_tax_rate_on_coupon: f64,
        round_trip_tax_arbitrage_cost_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            pre_ex_cb_dirty_price_100: bridge.effective_dirty_price_per_100,
            benchmark_lpr_rate,
            contractual_credit_spread_rate,
            step_up_seniority_addon_rate,
            coupon_floor_rate,
            coupon_cap_rate,
            accrued_days_since_last_coupon,
            withholding_tax_rate_on_coupon,
            pre_ex_conversion_parity_100: bridge.parity_per_100,
            round_trip_tax_arbitrage_cost_100,
        };
        evaluate_cb_floating_lpr_linked_coupon_reset_and_ex_coupon_dirty_settlement(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementReport {
    pub uncapped_reset_coupon_rate: f64,
    pub effective_reset_coupon_100: f64,
    pub accrued_interest_100: f64,
    pub pre_ex_clean_price_100: f64,
    pub theoretical_ex_coupon_dirty_price_100: f64,
    pub after_tax_net_coupon_cash_100: f64,
    pub coupon_withholding_tax_drag_100: f64,
    pub taxable_holder_ex_coupon_breakeven_price_100: f64,
    pub tax_induced_sell_before_buy_after_edge_100: f64,
    pub should_convert_or_sell_before_record_date: bool,
}

pub fn evaluate_cb_floating_lpr_linked_coupon_reset_and_ex_coupon_dirty_settlement(
    spec: &CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementSpec,
) -> Result<CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "floating LPR coupon reset and ex-coupon settlement inputs or results are invalid"
                .into(),
        )
    };
    if [
        spec.pre_ex_cb_dirty_price_100,
        spec.benchmark_lpr_rate,
        spec.contractual_credit_spread_rate,
        spec.step_up_seniority_addon_rate,
        spec.coupon_floor_rate,
        spec.coupon_cap_rate,
        spec.accrued_days_since_last_coupon,
        spec.withholding_tax_rate_on_coupon,
        spec.pre_ex_conversion_parity_100,
        spec.round_trip_tax_arbitrage_cost_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.pre_ex_cb_dirty_price_100 <= 30.0
        || !(0.0..0.25).contains(&spec.benchmark_lpr_rate)
        || !(-0.05..0.25).contains(&spec.contractual_credit_spread_rate)
        || !(0.0..0.15).contains(&spec.step_up_seniority_addon_rate)
        || !(0.0..0.25).contains(&spec.coupon_floor_rate)
        || spec.coupon_cap_rate < spec.coupon_floor_rate
        || spec.coupon_cap_rate > 0.30
        || !(0.0..=365.0).contains(&spec.accrued_days_since_last_coupon)
        || !(0.0..=0.50).contains(&spec.withholding_tax_rate_on_coupon)
        || spec.pre_ex_conversion_parity_100 <= 0.0
        || spec.round_trip_tax_arbitrage_cost_100 < 0.0
    {
        return Err(invalid());
    }

    let uncapped_reset_coupon_rate = spec.benchmark_lpr_rate
        + spec.contractual_credit_spread_rate
        + spec.step_up_seniority_addon_rate;
    let effective_coupon_rate =
        uncapped_reset_coupon_rate.clamp(spec.coupon_floor_rate, spec.coupon_cap_rate);
    let effective_reset_coupon_100 = 100.0 * effective_coupon_rate;
    let accrued_interest_100 =
        effective_reset_coupon_100 * (spec.accrued_days_since_last_coupon / 365.0);
    let pre_ex_clean_price_100 = spec.pre_ex_cb_dirty_price_100 - accrued_interest_100;
    let theoretical_ex_coupon_dirty_price_100 =
        spec.pre_ex_cb_dirty_price_100 - effective_reset_coupon_100;
    let after_tax_net_coupon_cash_100 =
        effective_reset_coupon_100 * (1.0 - spec.withholding_tax_rate_on_coupon);
    let coupon_withholding_tax_drag_100 =
        effective_reset_coupon_100 * spec.withholding_tax_rate_on_coupon;
    let taxable_holder_ex_coupon_breakeven_price_100 =
        spec.pre_ex_cb_dirty_price_100 - after_tax_net_coupon_cash_100;
    let tax_induced_sell_before_buy_after_edge_100 =
        coupon_withholding_tax_drag_100 - spec.round_trip_tax_arbitrage_cost_100;
    let should_convert_or_sell_before_record_date = tax_induced_sell_before_buy_after_edge_100
        > 0.0
        || spec.pre_ex_conversion_parity_100
            > theoretical_ex_coupon_dirty_price_100 + after_tax_net_coupon_cash_100;
    let report = CbFloatingLprLinkedCouponResetAndExCouponDirtySettlementReport {
        uncapped_reset_coupon_rate,
        effective_reset_coupon_100,
        accrued_interest_100,
        pre_ex_clean_price_100,
        theoretical_ex_coupon_dirty_price_100,
        after_tax_net_coupon_cash_100,
        coupon_withholding_tax_drag_100,
        taxable_holder_ex_coupon_breakeven_price_100,
        tax_induced_sell_before_buy_after_edge_100,
        should_convert_or_sell_before_record_date,
    };
    if [
        report.uncapped_reset_coupon_rate,
        report.effective_reset_coupon_100,
        report.accrued_interest_100,
        report.pre_ex_clean_price_100,
        report.theoretical_ex_coupon_dirty_price_100,
        report.after_tax_net_coupon_cash_100,
        report.coupon_withholding_tax_drag_100,
        report.taxable_holder_ex_coupon_breakeven_price_100,
        report.tax_induced_sell_before_buy_after_edge_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
