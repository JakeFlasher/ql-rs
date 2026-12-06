//! Regulatory capital and RAROC, insurance C-ROSS solvency charges, broker proprietary FICC/OCI risk capital, and NSSF/annuity/pension long-horizon mandate allocation analytics.

use crate::analytics::common::all_finite;
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use ql_curves::YieldTermStructure;
use serde::{Deserialize, Serialize};

/// Supplied C-ROSS and bank risk-weight capital assumptions, not a regulatory
/// classification engine. Returns and funding costs are annual fractions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRegulatoryCapitalAndRarocSpec {
    pub allocation_market_value_million_yuan: f64,
    pub expected_cb_annual_return: f64,
    pub liability_funding_cost_annual: f64,
    pub c_ross_rating_base_factor: f64,
    pub c_ross_equity_characteristic_k: f64,
    pub is_non_look_through_product: bool,
    pub non_look_through_penalty_surcharge: f64,
    pub bank_cb_rwa_weight: f64,
    pub bank_target_capital_adequacy_ratio: f64,
    pub institutional_roe_hurdle_rate: f64,
}

impl CbRegulatoryCapitalAndRarocSpec {
    /// Use the context principal proxy and normalized prices for capital inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        expected_cb_annual_return: f64,
        liability_funding_cost_annual: f64,
        c_ross_rating_base_factor: f64,
        is_non_look_through_product: bool,
        non_look_through_penalty_surcharge: f64,
        bank_cb_rwa_weight: f64,
        bank_target_capital_adequacy_ratio: f64,
        institutional_roe_hurdle_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            allocation_market_value_million_yuan: (ctx.contract.state.outstanding_principal
                * (bridge.effective_dirty_price_per_100 / 100.0))
                .clamp(1.0, 50_000.0),
            expected_cb_annual_return,
            liability_funding_cost_annual,
            c_ross_rating_base_factor,
            c_ross_equity_characteristic_k: ((bridge.parity_per_100
                - bridge.engine_bond_floor_per_100)
                / bridge.effective_dirty_price_per_100)
                .clamp(-0.20, 0.60),
            is_non_look_through_product,
            non_look_through_penalty_surcharge,
            bank_cb_rwa_weight,
            bank_target_capital_adequacy_ratio,
            institutional_roe_hurdle_rate,
        };
        let _ = evaluate_cb_regulatory_capital_and_raroc(&candidate)?;
        Ok(candidate)
    }
}

/// Standalone capital consumption and net-spread returns on that capital.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRegulatoryCapitalAndRarocReport {
    pub net_annual_investment_spread: f64,
    pub net_annual_spread_income_million_yuan: f64,
    pub insurer_c_ross_effective_capital_factor: f64,
    pub insurer_minimum_capital_charge_million_yuan: f64,
    pub insurer_raroc_annual: f64,
    pub bank_rwa_equivalent_million_yuan: f64,
    pub bank_regulatory_capital_charge_million_yuan: f64,
    pub bank_raroc_annual: f64,
    pub passes_insurer_roe_hurdle: bool,
    pub passes_bank_roe_hurdle: bool,
}

/// Evaluate the specified multiplicative capital charges and inclusive hurdles.
pub fn evaluate_cb_regulatory_capital_and_raroc(
    spec: &CbRegulatoryCapitalAndRarocSpec,
) -> Result<CbRegulatoryCapitalAndRarocReport, crate::errors::CcbError> {
    let valid = [
        spec.allocation_market_value_million_yuan,
        spec.expected_cb_annual_return,
        spec.liability_funding_cost_annual,
        spec.c_ross_rating_base_factor,
        spec.c_ross_equity_characteristic_k,
        spec.non_look_through_penalty_surcharge,
        spec.bank_cb_rwa_weight,
        spec.bank_target_capital_adequacy_ratio,
        spec.institutional_roe_hurdle_rate,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=50_000.0).contains(&spec.allocation_market_value_million_yuan)
        && (-0.20..=0.50).contains(&spec.expected_cb_annual_return)
        && (0.005..=0.10).contains(&spec.liability_funding_cost_annual)
        && (0.08..=0.60).contains(&spec.c_ross_rating_base_factor)
        && (-0.20..=0.60).contains(&spec.c_ross_equity_characteristic_k)
        && (0.0..=0.50).contains(&spec.non_look_through_penalty_surcharge)
        && (0.20..=4.00).contains(&spec.bank_cb_rwa_weight)
        && (0.08..=0.20).contains(&spec.bank_target_capital_adequacy_ratio)
        && (0.03..=0.30).contains(&spec.institutional_roe_hurdle_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb regulatory capital and raroc spec".into(),
        ));
    }
    let net_annual_investment_spread =
        spec.expected_cb_annual_return - spec.liability_funding_cost_annual;
    let net_annual_spread_income_million_yuan =
        spec.allocation_market_value_million_yuan * net_annual_investment_spread;
    let look_through_multiplier = if spec.is_non_look_through_product {
        1.0 + spec.non_look_through_penalty_surcharge
    } else {
        1.0
    };
    let insurer_c_ross_effective_capital_factor = spec.c_ross_rating_base_factor
        * (1.0 + spec.c_ross_equity_characteristic_k)
        * look_through_multiplier;
    let insurer_minimum_capital_charge_million_yuan =
        spec.allocation_market_value_million_yuan * insurer_c_ross_effective_capital_factor;
    let insurer_raroc_annual =
        net_annual_investment_spread / insurer_c_ross_effective_capital_factor;
    let bank_rwa_equivalent_million_yuan =
        spec.allocation_market_value_million_yuan * spec.bank_cb_rwa_weight;
    let bank_effective_capital_factor =
        spec.bank_cb_rwa_weight * spec.bank_target_capital_adequacy_ratio;
    let bank_regulatory_capital_charge_million_yuan =
        spec.allocation_market_value_million_yuan * bank_effective_capital_factor;
    let bank_raroc_annual = net_annual_investment_spread / bank_effective_capital_factor;
    let passes_insurer_roe_hurdle = insurer_raroc_annual >= spec.institutional_roe_hurdle_rate;
    let passes_bank_roe_hurdle = bank_raroc_annual >= spec.institutional_roe_hurdle_rate;
    let report = CbRegulatoryCapitalAndRarocReport {
        net_annual_investment_spread,
        net_annual_spread_income_million_yuan,
        insurer_c_ross_effective_capital_factor,
        insurer_minimum_capital_charge_million_yuan,
        insurer_raroc_annual,
        bank_rwa_equivalent_million_yuan,
        bank_regulatory_capital_charge_million_yuan,
        bank_raroc_annual,
        passes_insurer_roe_hurdle,
        passes_bank_roe_hurdle,
    };
    if [
        report.net_annual_investment_spread,
        report.net_annual_spread_income_million_yuan,
        report.insurer_c_ross_effective_capital_factor,
        report.insurer_minimum_capital_charge_million_yuan,
        report.insurer_raroc_annual,
        report.bank_rwa_equivalent_million_yuan,
        report.bank_regulatory_capital_charge_million_yuan,
        report.bank_raroc_annual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb regulatory capital and raroc spec".into(),
        ));
    }
    Ok(report)
}

/// Stylized absolute-return mandate with asymmetric accumulation and profit
/// taking. Prices are per 100 face; mandate AUM and market turnover are yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceSpec {
    pub cb_dirty_price: f64,
    pub pure_bond_value: f64,
    pub parity_value: f64,
    pub cb_effective_delta: f64,
    pub mandate_aum_cny: f64,
    pub current_cb_allocation_weight: f64,
    pub mandate_annual_max_drawdown_budget: f64,
    pub ytd_realized_portfolio_drawdown: f64,
    pub left_tail_value_entry_price_threshold: f64,
    pub right_tail_profit_taking_price_threshold: f64,
    pub max_equity_equivalent_delta_weight_cap: f64,
    pub secondary_market_daily_turnover_cny: f64,
}

impl CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceSpec {
    /// Bridge per-100 dirty price, bond floor and parity; mandate limits and
    /// effective delta remain explicit rather than inferred investment rules.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_effective_delta: f64,
        mandate_aum_cny: f64,
        current_cb_allocation_weight: f64,
        mandate_annual_max_drawdown_budget: f64,
        ytd_realized_portfolio_drawdown: f64,
        left_tail_value_entry_price_threshold: f64,
        right_tail_profit_taking_price_threshold: f64,
        max_equity_equivalent_delta_weight_cap: f64,
        secondary_market_daily_turnover_cny: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            cb_dirty_price: bridge.effective_dirty_price_per_100,
            pure_bond_value: bridge.engine_bond_floor_per_100,
            parity_value: bridge.parity_per_100,
            cb_effective_delta,
            mandate_aum_cny,
            current_cb_allocation_weight,
            mandate_annual_max_drawdown_budget,
            ytd_realized_portfolio_drawdown,
            left_tail_value_entry_price_threshold,
            right_tail_profit_taking_price_threshold,
            max_equity_equivalent_delta_weight_cap,
            secondary_market_daily_turnover_cny,
        };
        let _ = evaluate_cb_nssf_and_annuity_mandate_asymmetric_drawdown_floor_and_rebalance(
            &candidate,
        )?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceReport {
    pub remaining_drawdown_cushion_pct: f64,
    pub downside_to_bond_floor_pct: f64,
    pub max_drawdown_permitted_cb_weight: f64,
    pub equity_cap_permitted_cb_weight: f64,
    pub counter_cyclical_target_cb_weight: f64,
    pub net_rebalance_order_flow_cny: f64,
    pub stabilizing_price_impact_bps: f64,
    pub regime_classification_score: f64,
    pub acting_as_left_tail_stabilizer: bool,
}

/// Apply the supplied drawdown and equity ceilings to contrarian target weights.
/// This is a scenario proxy, not a guarantee that realized losses meet a mandate.
pub fn evaluate_cb_nssf_and_annuity_mandate_asymmetric_drawdown_floor_and_rebalance(
    spec: &CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceSpec,
) -> Result<CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB NSSF and annuity mandate asymmetric drawdown floor input is invalid".into(),
        )
    };
    let valid = [
        spec.cb_dirty_price,
        spec.pure_bond_value,
        spec.parity_value,
        spec.cb_effective_delta,
        spec.mandate_aum_cny,
        spec.current_cb_allocation_weight,
        spec.mandate_annual_max_drawdown_budget,
        spec.ytd_realized_portfolio_drawdown,
        spec.left_tail_value_entry_price_threshold,
        spec.right_tail_profit_taking_price_threshold,
        spec.max_equity_equivalent_delta_weight_cap,
        spec.secondary_market_daily_turnover_cny,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.cb_dirty_price > 0.0
        && spec.pure_bond_value > 0.0
        && spec.parity_value > 0.0
        && (0.0..=1.0).contains(&spec.cb_effective_delta)
        && spec.mandate_aum_cny > 0.0
        && (0.0..=0.50).contains(&spec.current_cb_allocation_weight)
        && spec.mandate_annual_max_drawdown_budget > 0.0
        && spec.mandate_annual_max_drawdown_budget <= 0.15
        && (0.0..=0.15).contains(&spec.ytd_realized_portfolio_drawdown)
        && spec.ytd_realized_portfolio_drawdown <= spec.mandate_annual_max_drawdown_budget * 1.5
        && spec.left_tail_value_entry_price_threshold > 0.0
        && spec.right_tail_profit_taking_price_threshold
            > spec.left_tail_value_entry_price_threshold
        && spec.max_equity_equivalent_delta_weight_cap > 0.0
        && spec.max_equity_equivalent_delta_weight_cap <= 0.40
        && spec.secondary_market_daily_turnover_cny > 0.0;
    if !valid {
        return Err(invalid());
    }
    let remaining_drawdown_cushion_pct =
        (spec.mandate_annual_max_drawdown_budget - spec.ytd_realized_portfolio_drawdown).max(0.001);
    let downside_to_bond_floor_pct =
        ((spec.cb_dirty_price - spec.pure_bond_value) / spec.cb_dirty_price).max(0.01);
    let max_drawdown_permitted_cb_weight =
        (remaining_drawdown_cushion_pct / downside_to_bond_floor_pct).min(0.40);
    let equity_cap_permitted_cb_weight =
        (spec.max_equity_equivalent_delta_weight_cap / spec.cb_effective_delta.max(0.05)).min(0.40);
    let feasible_weight_ceiling =
        max_drawdown_permitted_cb_weight.min(equity_cap_permitted_cb_weight);
    let left_tail_signal = ((spec.left_tail_value_entry_price_threshold - spec.cb_dirty_price)
        / spec.left_tail_value_entry_price_threshold)
        .max(0.0);
    let right_tail_signal = ((spec.cb_dirty_price - spec.right_tail_profit_taking_price_threshold)
        / spec.right_tail_profit_taking_price_threshold)
        .max(0.0);
    let regime_classification_score = left_tail_signal - right_tail_signal;
    let raw_target_weight = spec.current_cb_allocation_weight
        * (1.0 + 1.8 * left_tail_signal - 2.2 * right_tail_signal).max(0.0);
    let counter_cyclical_target_cb_weight = raw_target_weight.min(feasible_weight_ceiling);
    let net_rebalance_order_flow_cny = (counter_cyclical_target_cb_weight
        - spec.current_cb_allocation_weight)
        * spec.mandate_aum_cny;
    let stabilizing_price_impact_bps =
        (net_rebalance_order_flow_cny / spec.secondary_market_daily_turnover_cny) * 35.0;
    let acting_as_left_tail_stabilizer = spec.cb_dirty_price
        <= spec.left_tail_value_entry_price_threshold
        && net_rebalance_order_flow_cny > 0.0;
    let report = CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceReport {
        remaining_drawdown_cushion_pct,
        downside_to_bond_floor_pct,
        max_drawdown_permitted_cb_weight,
        equity_cap_permitted_cb_weight,
        counter_cyclical_target_cb_weight,
        net_rebalance_order_flow_cny,
        stabilizing_price_impact_bps,
        regime_classification_score,
        acting_as_left_tail_stabilizer,
    };
    if ![
        report.remaining_drawdown_cushion_pct,
        report.downside_to_bond_floor_pct,
        report.max_drawdown_permitted_cb_weight,
        report.equity_cap_permitted_cb_weight,
        report.counter_cyclical_target_cb_weight,
        report.net_rebalance_order_flow_cny,
        report.stabilizing_price_impact_bps,
        report.regime_classification_score,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied desk KPI, hard-stop and market-absorption scenario assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub prop_desk_cb_book_notional_million_yuan: f64,
    pub ytd_realized_and_mtm_return_rate: f64,
    pub annual_absolute_return_kpi_hurdle_rate: f64,
    pub current_drawdown_from_ytd_peak_rate: f64,
    pub risk_control_hard_stop_loss_limit_rate: f64,
    pub remaining_trading_days_in_calendar_year: usize,
    pub profit_lock_trim_sensitivity: f64,
    pub cb_market_daily_absorption_turnover_million_yuan: f64,
    pub seasonal_premium_compression_elasticity_bps: f64,
}

impl CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        prop_desk_cb_book_notional_million_yuan: f64,
        ytd_realized_and_mtm_return_rate: f64,
        annual_absolute_return_kpi_hurdle_rate: f64,
        current_drawdown_from_ytd_peak_rate: f64,
        risk_control_hard_stop_loss_limit_rate: f64,
        remaining_trading_days_in_calendar_year: usize,
        profit_lock_trim_sensitivity: f64,
        cb_market_daily_absorption_turnover_million_yuan: f64,
        seasonal_premium_compression_elasticity_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_conversion_parity_per_100: bridge.parity_per_100,
            prop_desk_cb_book_notional_million_yuan,
            ytd_realized_and_mtm_return_rate,
            annual_absolute_return_kpi_hurdle_rate,
            current_drawdown_from_ytd_peak_rate,
            risk_control_hard_stop_loss_limit_rate,
            remaining_trading_days_in_calendar_year,
            profit_lock_trim_sensitivity,
            cb_market_daily_absorption_turnover_million_yuan,
            seasonal_premium_compression_elasticity_bps,
        };
        let _ = evaluate_cb_broker_proprietary_ficc_year_end_profit_lock_and_stop_loss_derisking(
            &candidate,
        )?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingReport {
    pub year_end_seasonality_urgency_weight: f64,
    pub profit_locking_reduction_fraction: f64,
    pub stop_loss_mandatory_cut_fraction: f64,
    pub total_prop_desk_de_risking_fraction: f64,
    pub prop_desk_net_selling_flow_million_yuan: f64,
    pub daily_selling_to_market_turnover_ratio: f64,
    pub induced_conversion_premium_compression_bps: f64,
    pub post_derisking_equilibrium_cb_price_per_100: f64,
    pub is_stop_loss_risk_officer_override_active: bool,
}

/// Apply the supplied seasonal trim, hard-stop override and square-root impact.
pub fn evaluate_cb_broker_proprietary_ficc_year_end_profit_lock_and_stop_loss_derisking(
    spec: &CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingSpec,
) -> Result<
    CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB broker proprietary FICC year-end profit lock and stop-loss de-risking input is invalid".into(),
        )
    };
    let valid = [
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.prop_desk_cb_book_notional_million_yuan,
        spec.ytd_realized_and_mtm_return_rate,
        spec.annual_absolute_return_kpi_hurdle_rate,
        spec.current_drawdown_from_ytd_peak_rate,
        spec.risk_control_hard_stop_loss_limit_rate,
        spec.profit_lock_trim_sensitivity,
        spec.cb_market_daily_absorption_turnover_million_yuan,
        spec.seasonal_premium_compression_elasticity_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (60.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (30.0..=400.0).contains(&spec.current_conversion_parity_per_100)
        && (10.0..=50_000.0).contains(&spec.prop_desk_cb_book_notional_million_yuan)
        && (-0.25..=0.60).contains(&spec.ytd_realized_and_mtm_return_rate)
        && (0.02..=0.25).contains(&spec.annual_absolute_return_kpi_hurdle_rate)
        && (0.0..=0.25).contains(&spec.current_drawdown_from_ytd_peak_rate)
        && (0.01..=0.15).contains(&spec.risk_control_hard_stop_loss_limit_rate)
        && (1..=242).contains(&spec.remaining_trading_days_in_calendar_year)
        && (0.10..=1.00).contains(&spec.profit_lock_trim_sensitivity)
        && (5.0..=50_000.0).contains(&spec.cb_market_daily_absorption_turnover_million_yuan)
        && (5.0..=300.0).contains(&spec.seasonal_premium_compression_elasticity_bps);
    if !valid {
        return Err(invalid());
    }
    let year_end_seasonality_urgency_weight =
        (-((spec.remaining_trading_days_in_calendar_year as f64) / 45.0))
            .exp()
            .clamp(0.0, 1.0);
    let kpi_surplus_ratio = ((spec.ytd_realized_and_mtm_return_rate
        - spec.annual_absolute_return_kpi_hurdle_rate)
        / spec.annual_absolute_return_kpi_hurdle_rate)
        .max(0.0);
    let profit_locking_reduction_fraction = (year_end_seasonality_urgency_weight
        * spec.profit_lock_trim_sensitivity
        * (1.0 - (-1.5 * kpi_surplus_ratio).exp()))
    .clamp(0.0, 0.85);
    let is_stop_loss_risk_officer_override_active =
        spec.current_drawdown_from_ytd_peak_rate >= spec.risk_control_hard_stop_loss_limit_rate;
    let drawdown_utilization = (spec.current_drawdown_from_ytd_peak_rate
        / spec.risk_control_hard_stop_loss_limit_rate)
        .clamp(0.0, 1.5);
    let stop_loss_mandatory_cut_fraction = if is_stop_loss_risk_officer_override_active {
        1.0
    } else if drawdown_utilization >= 0.75 {
        ((drawdown_utilization - 0.75) / 0.25)
            .powi(2)
            .clamp(0.0, 0.90)
    } else {
        0.0
    };
    let total_prop_desk_de_risking_fraction =
        profit_locking_reduction_fraction.max(stop_loss_mandatory_cut_fraction);
    let prop_desk_net_selling_flow_million_yuan =
        spec.prop_desk_cb_book_notional_million_yuan * total_prop_desk_de_risking_fraction;
    let exec_window_days = spec.remaining_trading_days_in_calendar_year.clamp(1, 15) as f64;
    let daily_selling_to_market_turnover_ratio = (prop_desk_net_selling_flow_million_yuan
        / exec_window_days)
        / spec.cb_market_daily_absorption_turnover_million_yuan;
    let induced_conversion_premium_compression_bps = spec
        .seasonal_premium_compression_elasticity_bps
        * daily_selling_to_market_turnover_ratio.sqrt();
    let post_derisking_equilibrium_cb_price_per_100 = (spec.current_cb_dirty_price_per_100
        - spec.current_conversion_parity_per_100
            * (induced_conversion_premium_compression_bps * 1e-4))
        .max(spec.current_cb_dirty_price_per_100 * 0.75);
    let report = CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingReport {
        year_end_seasonality_urgency_weight,
        profit_locking_reduction_fraction,
        stop_loss_mandatory_cut_fraction,
        total_prop_desk_de_risking_fraction,
        prop_desk_net_selling_flow_million_yuan,
        daily_selling_to_market_turnover_ratio,
        induced_conversion_premium_compression_bps,
        post_derisking_equilibrium_cb_price_per_100,
        is_stop_loss_risk_officer_override_active,
    };
    if ![
        report.year_end_seasonality_urgency_weight,
        report.profit_locking_reduction_fraction,
        report.stop_loss_mandatory_cut_fraction,
        report.total_prop_desk_de_risking_fraction,
        report.prop_desk_net_selling_flow_million_yuan,
        report.daily_selling_to_market_turnover_ratio,
        report.induced_conversion_premium_compression_bps,
        report.post_derisking_equilibrium_cb_price_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// C-ROSS II-style interest-rate, equity and credit minimum-capital scenario.
/// Factors and correlations are caller assumptions, not a regulatory filing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookSpec {
    pub cb_dirty_price_per_100: f64,
    pub pure_bond_floor_per_100: f64,
    pub modified_bond_duration_years: f64,
    pub cb_equity_delta: f64,
    pub cross_ii_interest_rate_shock_factor: f64,
    pub cross_ii_base_equity_risk_factor: f64,
    pub cross_ii_characteristic_k_factor: f64,
    pub cross_ii_credit_spread_factor: f64,
    pub cross_ii_credit_default_factor: f64,
    pub correlation_ir_to_equity: f64,
    pub correlation_market_to_credit: f64,
    pub portfolio_diversification_benefit_ratio: f64,
    pub target_comprehensive_solvency_adequacy_ratio: f64,
    pub expected_annual_return_per_100_par: f64,
    pub insurer_cost_of_solvency_capital_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookReport {
    pub interest_rate_risk_mcr_per_100: f64,
    pub equity_price_risk_mcr_per_100: f64,
    pub aggregated_market_risk_mcr_per_100: f64,
    pub credit_risk_mcr_per_100: f64,
    pub undiversified_sum_mcr_per_100: f64,
    pub diversified_total_mcr_per_100: f64,
    pub correlation_and_diversification_capital_saving_per_100: f64,
    pub required_actual_solvency_capital_per_100: f64,
    pub solvency_capital_charge_to_price_ratio: f64,
    pub solvency_adjusted_raroc: f64,
    pub solvency_economic_surplus_per_100: f64,
    pub is_solvency_accretive_allocation: bool,
}

impl CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        modified_bond_duration_years: f64,
        cb_equity_delta: f64,
        cross_ii_interest_rate_shock_factor: f64,
        cross_ii_base_equity_risk_factor: f64,
        cross_ii_characteristic_k_factor: f64,
        cross_ii_credit_spread_factor: f64,
        cross_ii_credit_default_factor: f64,
        correlation_ir_to_equity: f64,
        correlation_market_to_credit: f64,
        portfolio_diversification_benefit_ratio: f64,
        target_comprehensive_solvency_adequacy_ratio: f64,
        expected_annual_return_per_100_par: f64,
        insurer_cost_of_solvency_capital_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_dirty_price_per_100 = bridge.effective_dirty_price_per_100.clamp(70.0, 250.0);
        let pure_bond_floor_per_100 = bridge
            .engine_bond_floor_per_100
            .clamp(50.0, cb_dirty_price_per_100);
        Ok(Self {
            cb_dirty_price_per_100,
            pure_bond_floor_per_100,
            modified_bond_duration_years,
            cb_equity_delta,
            cross_ii_interest_rate_shock_factor,
            cross_ii_base_equity_risk_factor,
            cross_ii_characteristic_k_factor,
            cross_ii_credit_spread_factor,
            cross_ii_credit_default_factor,
            correlation_ir_to_equity,
            correlation_market_to_credit,
            portfolio_diversification_benefit_ratio,
            target_comprehensive_solvency_adequacy_ratio,
            expected_annual_return_per_100_par,
            insurer_cost_of_solvency_capital_rate,
        })
    }
}

pub fn evaluate_cb_insurance_solvency_look_through_capital_charge_and_voice_book(
    spec: &CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookSpec,
) -> Result<CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookReport, crate::errors::CcbError>
{
    let domains = [
        (spec.cb_dirty_price_per_100, 70.0, 250.0),
        (
            spec.pure_bond_floor_per_100,
            50.0,
            spec.cb_dirty_price_per_100,
        ),
        (spec.modified_bond_duration_years, 0.10, 6.0),
        (spec.cb_equity_delta, 0.0, 1.0),
        (spec.cross_ii_interest_rate_shock_factor, 0.005, 0.05),
        (spec.cross_ii_base_equity_risk_factor, 0.10, 0.50),
        (spec.cross_ii_characteristic_k_factor, -0.20, 0.30),
        (spec.cross_ii_credit_spread_factor, 0.002, 0.05),
        (spec.cross_ii_credit_default_factor, 0.001, 0.15),
        (spec.correlation_ir_to_equity, -0.50, 0.50),
        (spec.correlation_market_to_credit, 0.0, 0.80),
        (spec.portfolio_diversification_benefit_ratio, 0.0, 0.35),
        (
            spec.target_comprehensive_solvency_adequacy_ratio,
            1.00,
            3.00,
        ),
        (spec.expected_annual_return_per_100_par, -10.0, 50.0),
        (spec.insurer_cost_of_solvency_capital_rate, 0.03, 0.25),
    ];
    if domains
        .iter()
        .any(|&(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "insurance solvency capital inputs are outside their finite domains".into(),
        ));
    }
    let interest_rate_risk_mcr_per_100 = spec.pure_bond_floor_per_100
        * spec.modified_bond_duration_years
        * spec.cross_ii_interest_rate_shock_factor;
    let equity_price_risk_mcr_per_100 = spec.cb_dirty_price_per_100
        * spec.cb_equity_delta
        * spec.cross_ii_base_equity_risk_factor
        * (1.0 + spec.cross_ii_characteristic_k_factor);
    let aggregated_market_risk_mcr_per_100 = (interest_rate_risk_mcr_per_100
        * interest_rate_risk_mcr_per_100
        + equity_price_risk_mcr_per_100 * equity_price_risk_mcr_per_100
        + 2.0
            * spec.correlation_ir_to_equity
            * interest_rate_risk_mcr_per_100
            * equity_price_risk_mcr_per_100)
        .max(0.0)
        .sqrt();
    let credit_risk_mcr_per_100 = spec.pure_bond_floor_per_100
        * (spec.modified_bond_duration_years * spec.cross_ii_credit_spread_factor
            + spec.cross_ii_credit_default_factor);
    let undiversified_sum_mcr_per_100 =
        interest_rate_risk_mcr_per_100 + equity_price_risk_mcr_per_100 + credit_risk_mcr_per_100;
    let raw_combined_mcr = (aggregated_market_risk_mcr_per_100
        * aggregated_market_risk_mcr_per_100
        + credit_risk_mcr_per_100 * credit_risk_mcr_per_100
        + 2.0
            * spec.correlation_market_to_credit
            * aggregated_market_risk_mcr_per_100
            * credit_risk_mcr_per_100)
        .max(0.0)
        .sqrt();
    let diversified_total_mcr_per_100 =
        raw_combined_mcr * (1.0 - spec.portfolio_diversification_benefit_ratio);
    let correlation_and_diversification_capital_saving_per_100 =
        (undiversified_sum_mcr_per_100 - diversified_total_mcr_per_100).max(0.0);
    let required_actual_solvency_capital_per_100 =
        diversified_total_mcr_per_100 * spec.target_comprehensive_solvency_adequacy_ratio;
    let solvency_capital_charge_to_price_ratio =
        required_actual_solvency_capital_per_100 / spec.cb_dirty_price_per_100;
    let solvency_adjusted_raroc =
        spec.expected_annual_return_per_100_par / required_actual_solvency_capital_per_100;
    let solvency_economic_surplus_per_100 = spec.expected_annual_return_per_100_par
        - required_actual_solvency_capital_per_100 * spec.insurer_cost_of_solvency_capital_rate;
    let is_solvency_accretive_allocation =
        solvency_adjusted_raroc >= spec.insurer_cost_of_solvency_capital_rate;
    let report = CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookReport {
        interest_rate_risk_mcr_per_100,
        equity_price_risk_mcr_per_100,
        aggregated_market_risk_mcr_per_100,
        credit_risk_mcr_per_100,
        undiversified_sum_mcr_per_100,
        diversified_total_mcr_per_100,
        correlation_and_diversification_capital_saving_per_100,
        required_actual_solvency_capital_per_100,
        solvency_capital_charge_to_price_ratio,
        solvency_adjusted_raroc,
        solvency_economic_surplus_per_100,
        is_solvency_accretive_allocation,
    };
    if [
        report.interest_rate_risk_mcr_per_100,
        report.equity_price_risk_mcr_per_100,
        report.aggregated_market_risk_mcr_per_100,
        report.credit_risk_mcr_per_100,
        report.undiversified_sum_mcr_per_100,
        report.diversified_total_mcr_per_100,
        report.correlation_and_diversification_capital_saving_per_100,
        report.required_actual_solvency_capital_per_100,
        report.solvency_capital_charge_to_price_ratio,
        report.solvency_adjusted_raroc,
        report.solvency_economic_surplus_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "insurance solvency capital result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Supplied proprietary-desk accounting and risk-capital scenario. Coefficients
/// and hedge relief are caller assumptions, not regulatory eligibility decisions.
#[allow(non_snake_case)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalSpec {
    pub proprietary_cb_holding_market_value_million_yuan: f64,
    pub securities_firm_net_capital_million_yuan: f64,
    pub existing_non_equity_proprietary_exposure_million_yuan: f64,
    pub cb_quarterly_clean_price_return_fraction: f64,
    pub cb_quarterly_coupon_accrual_yield_fraction: f64,
    pub comparable_fvoci_straight_bond_price_return_fraction: f64,
    pub comparable_fvoci_straight_bond_coupon_yield_fraction: f64,
    pub regulatory_market_and_credit_risk_capital_coeff: f64,
    pub delta_hedge_short_stock_Or_futures_relief_ratio: f64,
    pub internal_funding_transfer_price_quarterly_rate: f64,
}

impl CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalSpec {
    /// Bridge issue principal and dirty quote; accounting scenarios stay explicit.
    #[allow(clippy::too_many_arguments, non_snake_case)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        holding_fraction_of_issue: f64,
        securities_firm_net_capital_million_yuan: f64,
        existing_non_equity_proprietary_exposure_million_yuan: f64,
        cb_quarterly_clean_price_return_fraction: f64,
        cb_quarterly_coupon_accrual_yield_fraction: f64,
        comparable_fvoci_straight_bond_price_return_fraction: f64,
        comparable_fvoci_straight_bond_coupon_yield_fraction: f64,
        regulatory_market_and_credit_risk_capital_coeff: f64,
        delta_hedge_short_stock_Or_futures_relief_ratio: f64,
        internal_funding_transfer_price_quarterly_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let issue_par_million = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(50.0, 50_000.0);
        let dirty_per_100 = bridge.effective_dirty_price_per_100.clamp(70.0, 300.0);
        let proprietary_cb_holding_market_value_million_yuan = (issue_par_million
            * holding_fraction_of_issue.clamp(0.01, 0.50)
            * (dirty_per_100 / 100.0))
            .clamp(10.0, 50_000.0);
        Ok(Self {
            proprietary_cb_holding_market_value_million_yuan,
            securities_firm_net_capital_million_yuan,
            existing_non_equity_proprietary_exposure_million_yuan,
            cb_quarterly_clean_price_return_fraction,
            cb_quarterly_coupon_accrual_yield_fraction,
            comparable_fvoci_straight_bond_price_return_fraction,
            comparable_fvoci_straight_bond_coupon_yield_fraction,
            regulatory_market_and_credit_risk_capital_coeff,
            delta_hedge_short_stock_Or_futures_relief_ratio,
            internal_funding_transfer_price_quarterly_rate,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalReport {
    pub fvtpl_cb_quarterly_income_statement_pnl_million_yuan: f64,
    pub fvoci_straight_bond_quarterly_income_statement_pnl_million_yuan: f64,
    pub fvoci_straight_bond_oci_equity_reserve_change_million_yuan: f64,
    pub fvtpl_vs_fvoci_income_statement_volatility_amplification_million_yuan: f64,
    pub gross_risk_capital_reserve_consumed_million_yuan: f64,
    pub net_hedged_risk_capital_reserve_consumed_million_yuan: f64,
    pub post_trade_non_equity_to_net_capital_ratio: f64,
    pub annualized_proprietary_cb_raroc: f64,
    pub breaches_400pct_csrc_early_warning_line: bool,
    pub breaches_500pct_csrc_regulatory_ceiling: bool,
}

/// Full FVTPL mark-to-market versus a straight-bond FVOCI comparator, with
/// strict 400%/500% exposure flags. Hedge relief reduces reserves, not exposure.
pub fn evaluate_cb_securities_firm_proprietary_oci_vs_fvtpl_accounting_and_risk_capital(
    spec: &CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalSpec,
) -> Result<
    CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalReport,
    crate::errors::CcbError,
> {
    let domains = [
        (
            spec.proprietary_cb_holding_market_value_million_yuan,
            10.0,
            50_000.0,
        ),
        (
            spec.securities_firm_net_capital_million_yuan,
            1_000.0,
            500_000.0,
        ),
        (
            spec.existing_non_equity_proprietary_exposure_million_yuan,
            0.0,
            2_500_000.0,
        ),
        (spec.cb_quarterly_clean_price_return_fraction, -0.40, 0.60),
        (spec.cb_quarterly_coupon_accrual_yield_fraction, 0.0, 0.03),
        (
            spec.comparable_fvoci_straight_bond_price_return_fraction,
            -0.15,
            0.15,
        ),
        (
            spec.comparable_fvoci_straight_bond_coupon_yield_fraction,
            0.001,
            0.03,
        ),
        (
            spec.regulatory_market_and_credit_risk_capital_coeff,
            0.05,
            0.50,
        ),
        (
            spec.delta_hedge_short_stock_Or_futures_relief_ratio,
            0.0,
            0.60,
        ),
        (
            spec.internal_funding_transfer_price_quarterly_rate,
            0.002,
            0.025,
        ),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB proprietary FVTPL accounting and risk capital specification".into(),
        ));
    }
    let mv = spec.proprietary_cb_holding_market_value_million_yuan;
    let fvtpl_cb_quarterly_income_statement_pnl_million_yuan = mv
        * (spec.cb_quarterly_clean_price_return_fraction
            + spec.cb_quarterly_coupon_accrual_yield_fraction
            - spec.internal_funding_transfer_price_quarterly_rate);
    let fvoci_straight_bond_quarterly_income_statement_pnl_million_yuan = mv
        * (spec.comparable_fvoci_straight_bond_coupon_yield_fraction
            - spec.internal_funding_transfer_price_quarterly_rate);
    let fvoci_straight_bond_oci_equity_reserve_change_million_yuan =
        mv * spec.comparable_fvoci_straight_bond_price_return_fraction;
    let fvtpl_vs_fvoci_income_statement_volatility_amplification_million_yuan =
        (mv * spec.cb_quarterly_clean_price_return_fraction).abs();
    let gross_risk_capital_reserve_consumed_million_yuan =
        mv * spec.regulatory_market_and_credit_risk_capital_coeff;
    let net_hedged_risk_capital_reserve_consumed_million_yuan =
        gross_risk_capital_reserve_consumed_million_yuan
            * (1.0 - spec.delta_hedge_short_stock_Or_futures_relief_ratio);
    let post_trade_non_equity_to_net_capital_ratio =
        (spec.existing_non_equity_proprietary_exposure_million_yuan + mv)
            / spec.securities_firm_net_capital_million_yuan;
    let annualized_proprietary_cb_raroc = (4.0
        * fvtpl_cb_quarterly_income_statement_pnl_million_yuan)
        / net_hedged_risk_capital_reserve_consumed_million_yuan;
    let breaches_400pct_csrc_early_warning_line = post_trade_non_equity_to_net_capital_ratio > 4.0;
    let breaches_500pct_csrc_regulatory_ceiling = post_trade_non_equity_to_net_capital_ratio > 5.0;
    let report = CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalReport {
        fvtpl_cb_quarterly_income_statement_pnl_million_yuan,
        fvoci_straight_bond_quarterly_income_statement_pnl_million_yuan,
        fvoci_straight_bond_oci_equity_reserve_change_million_yuan,
        fvtpl_vs_fvoci_income_statement_volatility_amplification_million_yuan,
        gross_risk_capital_reserve_consumed_million_yuan,
        net_hedged_risk_capital_reserve_consumed_million_yuan,
        post_trade_non_equity_to_net_capital_ratio,
        annualized_proprietary_cb_raroc,
        breaches_400pct_csrc_early_warning_line,
        breaches_500pct_csrc_regulatory_ceiling,
    };
    if [
        report.fvtpl_cb_quarterly_income_statement_pnl_million_yuan,
        report.fvoci_straight_bond_quarterly_income_statement_pnl_million_yuan,
        report.fvoci_straight_bond_oci_equity_reserve_change_million_yuan,
        report.fvtpl_vs_fvoci_income_statement_volatility_amplification_million_yuan,
        report.gross_risk_capital_reserve_consumed_million_yuan,
        report.net_hedged_risk_capital_reserve_consumed_million_yuan,
        report.post_trade_non_equity_to_net_capital_ratio,
        report.annualized_proprietary_cb_raroc,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB proprietary FVTPL accounting and risk capital result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Social-security and annuity absolute-return allocation scenario. The cap and
/// return assumptions are supplied mandate conventions, not eligibility rulings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationSpec {
    pub mandate_total_aum_billion_yuan: f64,
    pub fixed_income_base_portfolio_yield_annual: f64,
    pub fixed_income_base_weight: f64,
    pub high_dividend_equity_weight: f64,
    pub current_cb_allocation_weight: f64,
    pub regulatory_max_equity_plus_cb_cap_weight: f64,
    pub candidate_cb_price_yuan: f64,
    pub candidate_cb_pure_bond_floor_yuan: f64,
    pub candidate_cb_conversion_premium_rate: f64,
    pub candidate_cb_effective_delta: f64,
    pub candidate_cb_ytm_annual: f64,
    pub mandate_annual_minimum_target_return: f64,
    pub three_year_expected_equity_annualized_return: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationReport {
    pub portfolio_fixed_income_safety_cushion_return: f64,
    pub candidate_cb_double_low_score: f64,
    pub candidate_cb_max_floor_drawdown_rate: f64,
    pub safety_cushion_constrained_max_cb_weight: f64,
    pub regulatory_cap_constrained_max_cb_weight: f64,
    pub optimal_annuity_cb_allocation_weight: f64,
    pub expected_three_year_annualized_mandate_return: f64,
    pub worst_case_one_year_mandate_return: f64,
    pub absolute_return_floor_and_double_low_mandate_satisfied: bool,
}

impl CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate_cb_price_yuan = bridge.effective_dirty_price_per_100.clamp(92.0, 155.0);
        let candidate_cb_pure_bond_floor_yuan = bridge
            .engine_bond_floor_per_100
            .clamp(78.0, (candidate_cb_price_yuan - 2.0).min(122.0));
        let parity = bridge.parity_per_100.max(40.0);
        let candidate_cb_conversion_premium_rate =
            ((candidate_cb_price_yuan / parity) - 1.0).clamp(0.02, 0.85);
        let risk_free_rate = ctx.market.discount_curve.zero_rate(1.0);
        let spec = Self {
            mandate_total_aum_billion_yuan: 30.0,
            fixed_income_base_portfolio_yield_annual: (risk_free_rate + 0.012).clamp(0.025, 0.06),
            fixed_income_base_weight: 0.82,
            high_dividend_equity_weight: 0.08,
            current_cb_allocation_weight: 0.06,
            regulatory_max_equity_plus_cb_cap_weight: 0.30,
            candidate_cb_price_yuan,
            candidate_cb_pure_bond_floor_yuan,
            candidate_cb_conversion_premium_rate,
            candidate_cb_effective_delta: (parity / candidate_cb_price_yuan * 0.48)
                .clamp(0.15, 0.75),
            candidate_cb_ytm_annual: (risk_free_rate * 0.65).clamp(-0.01, 0.045),
            mandate_annual_minimum_target_return: 0.005,
            three_year_expected_equity_annualized_return: 0.085,
        };
        let _ =
            evaluate_cb_social_security_and_annuity_long_horizon_absolute_return_mandate_allocation(
                &spec,
            )?;
        Ok(spec)
    }
}

/// Evaluate the prescribed cushion, double-low scaling and constant annualized
/// three-year return proxy; AUM and the current weight do not change target weights.
pub fn evaluate_cb_social_security_and_annuity_long_horizon_absolute_return_mandate_allocation(
    spec: &CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationSpec,
) -> Result<
    CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.mandate_total_aum_billion_yuan,
        spec.fixed_income_base_portfolio_yield_annual,
        spec.fixed_income_base_weight,
        spec.high_dividend_equity_weight,
        spec.current_cb_allocation_weight,
        spec.regulatory_max_equity_plus_cb_cap_weight,
        spec.candidate_cb_price_yuan,
        spec.candidate_cb_pure_bond_floor_yuan,
        spec.candidate_cb_conversion_premium_rate,
        spec.candidate_cb_effective_delta,
        spec.candidate_cb_ytm_annual,
        spec.mandate_annual_minimum_target_return,
        spec.three_year_expected_equity_annualized_return,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "all social security and annuity absolute return mandate inputs must be finite".into(),
        ));
    }
    if !(0.5..=2_000.0).contains(&spec.mandate_total_aum_billion_yuan)
        || !(0.015..=0.08).contains(&spec.fixed_income_base_portfolio_yield_annual)
        || !(0.50..=0.98).contains(&spec.fixed_income_base_weight)
        || !(0.0..=0.30).contains(&spec.high_dividend_equity_weight)
        || !(0.0..=0.30).contains(&spec.current_cb_allocation_weight)
        || !(0.10..=0.40).contains(&spec.regulatory_max_equity_plus_cb_cap_weight)
        || !(80.0..=165.0).contains(&spec.candidate_cb_price_yuan)
        || !(70.0..=125.0).contains(&spec.candidate_cb_pure_bond_floor_yuan)
        || spec.candidate_cb_pure_bond_floor_yuan > spec.candidate_cb_price_yuan + 5.0
        || !(-0.05..=1.20).contains(&spec.candidate_cb_conversion_premium_rate)
        || !(0.05..=0.85).contains(&spec.candidate_cb_effective_delta)
        || !(-0.03..=0.08).contains(&spec.candidate_cb_ytm_annual)
        || !(-0.02..=0.05).contains(&spec.mandate_annual_minimum_target_return)
        || !(-0.10..=0.30).contains(&spec.three_year_expected_equity_annualized_return)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "social security and annuity absolute return mandate inputs failed domain validation"
                .into(),
        ));
    }

    let equity_stress_loss = spec.high_dividend_equity_weight * 0.15;
    let portfolio_fixed_income_safety_cushion_return = (spec.fixed_income_base_weight
        * spec.fixed_income_base_portfolio_yield_annual
        - equity_stress_loss
        - spec.mandate_annual_minimum_target_return)
        .max(0.0);
    let candidate_cb_double_low_score =
        spec.candidate_cb_price_yuan + spec.candidate_cb_conversion_premium_rate * 100.0;
    let candidate_cb_max_floor_drawdown_rate = ((spec.candidate_cb_price_yuan
        - spec.candidate_cb_pure_bond_floor_yuan)
        / spec.candidate_cb_price_yuan)
        .clamp(0.005, 0.60);
    let safety_cushion_constrained_max_cb_weight = (portfolio_fixed_income_safety_cushion_return
        / candidate_cb_max_floor_drawdown_rate)
        .clamp(0.0, 0.35);
    let regulatory_cap_constrained_max_cb_weight = (spec.regulatory_max_equity_plus_cb_cap_weight
        - spec.high_dividend_equity_weight)
        .clamp(0.0, 0.35);
    let double_low_scaling = ((165.0 - candidate_cb_double_low_score) / 50.0).clamp(0.25, 1.0);
    let optimal_annuity_cb_allocation_weight = safety_cushion_constrained_max_cb_weight
        .min(regulatory_cap_constrained_max_cb_weight)
        * double_low_scaling;

    let cb_expected_annual_return = spec.candidate_cb_ytm_annual.max(0.005)
        + spec.candidate_cb_effective_delta * spec.three_year_expected_equity_annualized_return;
    let residual_fi_weight =
        (1.0 - spec.high_dividend_equity_weight - optimal_annuity_cb_allocation_weight).max(0.0);
    let expected_three_year_annualized_mandate_return = residual_fi_weight
        * spec.fixed_income_base_portfolio_yield_annual
        + spec.high_dividend_equity_weight
            * (spec.three_year_expected_equity_annualized_return + 0.02)
        + optimal_annuity_cb_allocation_weight * cb_expected_annual_return;
    let worst_case_one_year_mandate_return = residual_fi_weight
        * spec.fixed_income_base_portfolio_yield_annual
        - equity_stress_loss
        - optimal_annuity_cb_allocation_weight * candidate_cb_max_floor_drawdown_rate;
    let absolute_return_floor_and_double_low_mandate_satisfied = worst_case_one_year_mandate_return
        >= spec.mandate_annual_minimum_target_return - 1e-6
        && candidate_cb_double_low_score <= 135.0
        && optimal_annuity_cb_allocation_weight >= 0.03;

    let report = CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationReport {
        portfolio_fixed_income_safety_cushion_return,
        candidate_cb_double_low_score,
        candidate_cb_max_floor_drawdown_rate,
        safety_cushion_constrained_max_cb_weight,
        regulatory_cap_constrained_max_cb_weight,
        optimal_annuity_cb_allocation_weight,
        expected_three_year_annualized_mandate_return,
        worst_case_one_year_mandate_return,
        absolute_return_floor_and_double_low_mandate_satisfied,
    };
    if [
        report.portfolio_fixed_income_safety_cushion_return,
        report.candidate_cb_double_low_score,
        report.candidate_cb_max_floor_drawdown_rate,
        report.safety_cushion_constrained_max_cb_weight,
        report.regulatory_cap_constrained_max_cb_weight,
        report.optimal_annuity_cb_allocation_weight,
        report.expected_three_year_annualized_mandate_return,
        report.worst_case_one_year_mandate_return,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite output in evaluate_cb_social_security_and_annuity_long_horizon_absolute_return_mandate_allocation".into(),
        ));
    }
    Ok(report)
}

/// C-ROSS market-risk scenario inputs. Risk factors, coefficient and cross-module
/// correlation are supplied assumptions, not a regulatory eligibility decision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec {
    pub cb_position_market_value_million_yuan: f64,
    pub bond_floor_to_market_value_ratio: f64,
    pub effective_equity_delta: f64,
    pub fixed_income_modified_duration_years: f64,
    pub cross_interest_rate_shock_bps_rate: f64,
    pub cross_credit_spread_risk_factor: f64,
    pub cross_equity_base_risk_factor: f64,
    pub cross_characteristic_coefficient_k: f64,
    pub fixed_income_equity_correlation_rho: f64,
    pub expected_annual_cb_return_rate: f64,
    pub target_solvency_adequacy_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalReport {
    pub fixed_income_module_minimum_capital_million_yuan: f64,
    pub equity_module_minimum_capital_million_yuan: f64,
    pub cross_module_diversification_benefit_million_yuan: f64,
    pub diversified_minimum_capital_million_yuan: f64,
    pub effective_minimum_capital_charge_ratio: f64,
    pub target_adequacy_solvency_capital_consumed_million_yuan: f64,
    pub solvency_adjusted_return_on_minimum_capital: f64,
    pub solvency_adjusted_return_on_target_capital: f64,
}

/// Aggregate interest-rate and spread capital with prescribed 0.50 correlation,
/// then diversify against equity capital. The rate shock is a decimal rate
/// (0.01 means 100 bp); target capital scales minimum capital by adequacy.
pub fn evaluate_cb_insurance_cross_phase_two_solvency_capital_charge_and_return_on_capital(
    spec: &CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec,
) -> Result<
    CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB insurance C-ROSS solvency capital charge and SAROC input is invalid".into(),
        )
    };
    let valid = [
        spec.cb_position_market_value_million_yuan,
        spec.bond_floor_to_market_value_ratio,
        spec.effective_equity_delta,
        spec.fixed_income_modified_duration_years,
        spec.cross_interest_rate_shock_bps_rate,
        spec.cross_credit_spread_risk_factor,
        spec.cross_equity_base_risk_factor,
        spec.cross_characteristic_coefficient_k,
        spec.fixed_income_equity_correlation_rho,
        spec.expected_annual_cb_return_rate,
        spec.target_solvency_adequacy_ratio,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (1.0..=50_000.0).contains(&spec.cb_position_market_value_million_yuan)
        && (0.30..=1.00).contains(&spec.bond_floor_to_market_value_ratio)
        && (0.0..=1.0).contains(&spec.effective_equity_delta)
        && spec.fixed_income_modified_duration_years > 0.0
        && spec.fixed_income_modified_duration_years <= 10.0
        && (0.005..=0.05).contains(&spec.cross_interest_rate_shock_bps_rate)
        && (0.002..=0.15).contains(&spec.cross_credit_spread_risk_factor)
        && (0.20..=0.55).contains(&spec.cross_equity_base_risk_factor)
        && (-0.20..=0.50).contains(&spec.cross_characteristic_coefficient_k)
        && (0.0..=1.0).contains(&spec.fixed_income_equity_correlation_rho)
        && (-0.20..=0.50).contains(&spec.expected_annual_cb_return_rate)
        && (1.00..=3.00).contains(&spec.target_solvency_adequacy_ratio);
    if !valid {
        return Err(invalid());
    }

    let fi_exposure =
        spec.cb_position_market_value_million_yuan * spec.bond_floor_to_market_value_ratio;
    let ir_capital = fi_exposure
        * spec.fixed_income_modified_duration_years
        * spec.cross_interest_rate_shock_bps_rate;
    let cs_capital = fi_exposure
        * spec.fixed_income_modified_duration_years
        * spec.cross_credit_spread_risk_factor;
    let fixed_income_module_minimum_capital_million_yuan =
        (ir_capital.powi(2) + cs_capital.powi(2) + 2.0 * 0.50 * ir_capital * cs_capital).sqrt();
    let equity_module_minimum_capital_million_yuan = spec.cb_position_market_value_million_yuan
        * spec.effective_equity_delta
        * spec.cross_equity_base_risk_factor
        * (1.0 + spec.cross_characteristic_coefficient_k);
    let undiversified_mc = fixed_income_module_minimum_capital_million_yuan
        + equity_module_minimum_capital_million_yuan;
    let diversified_minimum_capital_million_yuan =
        (fixed_income_module_minimum_capital_million_yuan.powi(2)
            + equity_module_minimum_capital_million_yuan.powi(2)
            + 2.0
                * spec.fixed_income_equity_correlation_rho
                * fixed_income_module_minimum_capital_million_yuan
                * equity_module_minimum_capital_million_yuan)
            .sqrt();
    let cross_module_diversification_benefit_million_yuan =
        (undiversified_mc - diversified_minimum_capital_million_yuan).max(0.0);
    let effective_minimum_capital_charge_ratio =
        diversified_minimum_capital_million_yuan / spec.cb_position_market_value_million_yuan;
    let target_adequacy_solvency_capital_consumed_million_yuan =
        diversified_minimum_capital_million_yuan * spec.target_solvency_adequacy_ratio;
    let expected_profit =
        spec.cb_position_market_value_million_yuan * spec.expected_annual_cb_return_rate;
    let solvency_adjusted_return_on_minimum_capital =
        expected_profit / diversified_minimum_capital_million_yuan;
    let solvency_adjusted_return_on_target_capital =
        expected_profit / target_adequacy_solvency_capital_consumed_million_yuan;
    let report = CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalReport {
        fixed_income_module_minimum_capital_million_yuan,
        equity_module_minimum_capital_million_yuan,
        cross_module_diversification_benefit_million_yuan,
        diversified_minimum_capital_million_yuan,
        effective_minimum_capital_charge_ratio,
        target_adequacy_solvency_capital_consumed_million_yuan,
        solvency_adjusted_return_on_minimum_capital,
        solvency_adjusted_return_on_target_capital,
    };
    if ![
        report.fixed_income_module_minimum_capital_million_yuan,
        report.equity_module_minimum_capital_million_yuan,
        report.cross_module_diversification_benefit_million_yuan,
        report.diversified_minimum_capital_million_yuan,
        report.effective_minimum_capital_charge_ratio,
        report.target_adequacy_solvency_capital_consumed_million_yuan,
        report.solvency_adjusted_return_on_minimum_capital,
        report.solvency_adjusted_return_on_target_capital,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Long-horizon sleeve sizing under supplied look-through and drawdown limits.
/// Caps and return assumptions are mandate inputs, not legal eligibility checks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationSpec {
    pub core_bond_portfolio_yield_annual: f64,
    pub cb_basket_dirty_price_per_100: f64,
    pub cb_basket_pure_bond_floor_per_100: f64,
    pub cb_basket_yield_to_floor_annual: f64,
    pub cb_basket_effective_equity_delta: f64,
    pub cb_basket_upside_convexity_bonus: f64,
    pub existing_direct_equity_weight: f64,
    pub max_look_through_equity_exposure_cap: f64,
    pub mandate_max_annual_drawdown_budget: f64,
    pub expected_annual_equity_return: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationReport {
    pub cb_basket_max_floor_drawdown_pct: f64,
    pub equity_cap_implied_max_cb_weight: f64,
    pub drawdown_budget_implied_max_cb_weight: f64,
    pub optimal_pension_cb_allocation_weight: f64,
    pub total_look_through_equity_exposure_ratio: f64,
    pub expected_cb_basket_annual_return: f64,
    pub expected_total_mandate_annual_return: f64,
    pub stressed_floor_mandate_annual_return: f64,
    pub convexity_to_floor_risk_efficiency_ratio: f64,
}

/// Apply the prescribed cap-and-budget sizing rule, not a return optimizer.
/// The sizing denominator credits nonnegative floor yield; the reported stress
/// does not, so it need not satisfy the budget when that credit is positive or
/// the direct-equity sleeve alone already exhausts the mandate's budget.
pub fn evaluate_cb_social_security_and_pension_long_horizon_convexity_drawdown_allocation(
    spec: &CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationSpec,
) -> Result<
    CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB social security and pension long-horizon convexity drawdown allocation input is invalid"
                .into(),
        )
    };
    if [
        spec.core_bond_portfolio_yield_annual,
        spec.cb_basket_dirty_price_per_100,
        spec.cb_basket_pure_bond_floor_per_100,
        spec.cb_basket_yield_to_floor_annual,
        spec.cb_basket_effective_equity_delta,
        spec.cb_basket_upside_convexity_bonus,
        spec.existing_direct_equity_weight,
        spec.max_look_through_equity_exposure_cap,
        spec.mandate_max_annual_drawdown_budget,
        spec.expected_annual_equity_return,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.core_bond_portfolio_yield_annual <= 0.01
        || spec.core_bond_portfolio_yield_annual > 0.10
        || !(85.0..=160.0).contains(&spec.cb_basket_dirty_price_per_100)
        || !(75.0..=spec.cb_basket_dirty_price_per_100)
            .contains(&spec.cb_basket_pure_bond_floor_per_100)
        || !(-0.05..=0.10).contains(&spec.cb_basket_yield_to_floor_annual)
        || spec.cb_basket_effective_equity_delta <= 0.05
        || spec.cb_basket_effective_equity_delta > 0.90
        || !(0.0..=0.15).contains(&spec.cb_basket_upside_convexity_bonus)
        || !(0.0..=0.35).contains(&spec.existing_direct_equity_weight)
        || !(0.10..=0.40).contains(&spec.max_look_through_equity_exposure_cap)
        || spec.existing_direct_equity_weight > spec.max_look_through_equity_exposure_cap
        || spec.mandate_max_annual_drawdown_budget <= 0.005
        || spec.mandate_max_annual_drawdown_budget > 0.15
        || !(-0.20..=0.50).contains(&spec.expected_annual_equity_return)
    {
        return Err(invalid());
    }
    let cb_basket_max_floor_drawdown_pct = ((spec.cb_basket_dirty_price_per_100
        - spec.cb_basket_pure_bond_floor_per_100)
        / spec.cb_basket_dirty_price_per_100)
        .max(0.005);
    let available_equity_headroom =
        (spec.max_look_through_equity_exposure_cap - spec.existing_direct_equity_weight).max(0.0);
    let equity_cap_implied_max_cb_weight =
        available_equity_headroom / spec.cb_basket_effective_equity_delta;
    let direct_equity_stressed_loss = 0.20 * spec.existing_direct_equity_weight;
    let remaining_drawdown_budget = (spec.mandate_max_annual_drawdown_budget
        + (1.0 - spec.existing_direct_equity_weight) * spec.core_bond_portfolio_yield_annual
        - direct_equity_stressed_loss)
        .max(0.0);
    let drawdown_budget_implied_max_cb_weight = remaining_drawdown_budget
        / (cb_basket_max_floor_drawdown_pct + spec.core_bond_portfolio_yield_annual
            - spec.cb_basket_yield_to_floor_annual.max(0.0))
        .max(0.005);
    let optimal_pension_cb_allocation_weight = equity_cap_implied_max_cb_weight
        .min(drawdown_budget_implied_max_cb_weight)
        .clamp(0.0, 1.0 - spec.existing_direct_equity_weight);
    let core_bond_weight =
        1.0 - spec.existing_direct_equity_weight - optimal_pension_cb_allocation_weight;
    let total_look_through_equity_exposure_ratio = spec.existing_direct_equity_weight
        + optimal_pension_cb_allocation_weight * spec.cb_basket_effective_equity_delta;
    let expected_cb_basket_annual_return = spec.cb_basket_yield_to_floor_annual
        + spec.cb_basket_effective_equity_delta * spec.expected_annual_equity_return
        + spec.cb_basket_upside_convexity_bonus;
    let expected_total_mandate_annual_return = core_bond_weight
        * spec.core_bond_portfolio_yield_annual
        + spec.existing_direct_equity_weight * spec.expected_annual_equity_return
        + optimal_pension_cb_allocation_weight * expected_cb_basket_annual_return;
    let stressed_floor_mandate_annual_return = core_bond_weight
        * spec.core_bond_portfolio_yield_annual
        - direct_equity_stressed_loss
        - optimal_pension_cb_allocation_weight * cb_basket_max_floor_drawdown_pct;
    let convexity_to_floor_risk_efficiency_ratio =
        expected_cb_basket_annual_return / cb_basket_max_floor_drawdown_pct;
    let report = CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationReport {
        cb_basket_max_floor_drawdown_pct,
        equity_cap_implied_max_cb_weight,
        drawdown_budget_implied_max_cb_weight,
        optimal_pension_cb_allocation_weight,
        total_look_through_equity_exposure_ratio,
        expected_cb_basket_annual_return,
        expected_total_mandate_annual_return,
        stressed_floor_mandate_annual_return,
        convexity_to_floor_risk_efficiency_ratio,
    };
    if [
        report.cb_basket_max_floor_drawdown_pct,
        report.equity_cap_implied_max_cb_weight,
        report.drawdown_budget_implied_max_cb_weight,
        report.optimal_pension_cb_allocation_weight,
        report.total_look_through_equity_exposure_ratio,
        report.expected_cb_basket_annual_return,
        report.expected_total_mandate_annual_return,
        report.stressed_floor_mandate_annual_return,
        report.convexity_to_floor_risk_efficiency_ratio,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
