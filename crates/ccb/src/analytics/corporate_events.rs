//! M&A restructuring, follow-on offerings, buybacks, equity incentives, make-whole changes, escrow burn, dividend anti-dilution, and accounting analytics.

use super::common::all_finite;
use super::*;
use ql_curves::YieldTermStructure;
use serde::{Deserialize, Serialize};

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
        || spec.changed_proceeds_rmb > spec.total_raised_proceeds_rmb + 1e-9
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

    let changed_proceeds_ratio =
        (spec.changed_proceeds_rmb / spec.total_raised_proceeds_rmb).clamp(0.0, 1.0);
    let pre_tax_put_payout_dirty_100 =
        spec.additional_put_clean_price_100 + spec.accrued_interest_100;
    let post_tax_put_payout_dirty_100 = spec.additional_put_clean_price_100
        + spec.accrued_interest_100 * (1.0 - spec.put_interest_tax_rate);
    let current_dirty_price_100 = spec.current_clean_price_100 + spec.accrued_interest_100;
    let all_in_buy_cost_100 =
        current_dirty_price_100 * (1.0 + 1e-4 * spec.transaction_and_financing_cost_bps);
    let net_put_arbitrage_spread_100 = post_tax_put_payout_dirty_100 - all_in_buy_cost_100;
    let annualized_put_arbitrage_yield = (net_put_arbitrage_spread_100 / all_in_buy_cost_100)
        * (252.0 / spec.settlement_horizon_days as f64);
    let sigma_h = spec.cb_daily_volatility * (spec.settlement_horizon_days as f64).sqrt();
    let z = ((post_tax_put_payout_dirty_100 / current_dirty_price_100).ln()
        + 0.5 * sigma_h * sigma_h)
        / sigma_h;
    let rational_put_exercise_probability = ql_math::norm_cdf(z).clamp(0.0, 1.0);
    let expected_unhedged_put_outflow_rmb = spec.outstanding_par_rmb
        * (pre_tax_put_payout_dirty_100 / 100.0)
        * rational_put_exercise_probability;
    let put_deterrence_target_conversion_price =
        100.0 * spec.current_spot_price * (1.0 + spec.post_reset_valuation_premium_rate)
            / spec.additional_put_clean_price_100;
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
pub struct CbAntiDilutionClauseEventSpec {
    pub cum_rights_spot_price: f64,
    pub initial_conversion_price: f64,
    pub cash_dividend_per_share: f64,
    pub bonus_or_split_share_rate: f64,
    pub new_share_issuance_rate: f64,
    pub new_share_issue_price: f64,
    pub stock_par_floor_price: f64,
}

impl CbAntiDilutionClauseEventSpec {
    /// Validate the complete bridge and map observed spot and conversion price.
    /// A 10% bonus issue, no dividend or paid issuance, and a one-yuan par floor
    /// are illustrative event assumptions, not inferred corporate actions.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            cum_rights_spot_price: ctx.market.spot,
            initial_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            cash_dividend_per_share: 0.0,
            bonus_or_split_share_rate: 0.10,
            new_share_issuance_rate: 0.0,
            new_share_issue_price: 0.0,
            stock_par_floor_price: 1.0,
        };
        evaluate_cb_corporate_action_conversion_price_adjustment(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAntiDilutionClauseEventReport {
    pub cum_rights_parity_100: f64,
    pub theoretical_ex_rights_spot_price: f64,
    pub unrounded_adjusted_conversion_price: f64,
    pub rounded_adjusted_conversion_price: f64,
    pub ex_rights_parity_unrounded_100: f64,
    pub ex_rights_parity_rounded_100: f64,
    pub structural_dividend_parity_jump_100: f64,
    pub two_decimal_rounding_parity_gain_100: f64,
    pub total_ex_rights_parity_gain_100: f64,
    pub total_ex_rights_parity_jump_bps: f64,
}

pub fn evaluate_cb_corporate_action_conversion_price_adjustment(
    spec: &CbAntiDilutionClauseEventSpec,
) -> Result<CbAntiDilutionClauseEventReport, crate::errors::CcbError> {
    let inputs = [
        spec.cum_rights_spot_price,
        spec.initial_conversion_price,
        spec.cash_dividend_per_share,
        spec.bonus_or_split_share_rate,
        spec.new_share_issuance_rate,
        spec.new_share_issue_price,
        spec.stock_par_floor_price,
    ];
    if !all_finite(&inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "anti-dilution inputs must be finite".into(),
        ));
    }
    if spec.cum_rights_spot_price <= 0.0
        || spec.initial_conversion_price <= 0.0
        || spec.cash_dividend_per_share < 0.0
        || spec.cash_dividend_per_share >= spec.cum_rights_spot_price
        || spec.cash_dividend_per_share >= spec.initial_conversion_price
        || !(0.0..=5.0).contains(&spec.bonus_or_split_share_rate)
        || !(0.0..=2.0).contains(&spec.new_share_issuance_rate)
        || (spec.new_share_issuance_rate > 0.0 && spec.new_share_issue_price <= 0.0)
        || (spec.new_share_issuance_rate == 0.0 && spec.new_share_issue_price < 0.0)
        || !(0.10..=5.0).contains(&spec.stock_par_floor_price)
        || (spec.cash_dividend_per_share <= 0.0
            && spec.bonus_or_split_share_rate <= 0.0
            && spec.new_share_issuance_rate <= 0.0)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "anti-dilution inputs are outside their domains".into(),
        ));
    }

    let denominator = 1.0 + spec.bonus_or_split_share_rate + spec.new_share_issuance_rate;
    let cum_rights_parity_100 = 100.0 * spec.cum_rights_spot_price / spec.initial_conversion_price;
    let theoretical_ex_rights_spot_price = (spec.cum_rights_spot_price
        - spec.cash_dividend_per_share
        + spec.new_share_issue_price * spec.new_share_issuance_rate)
        / denominator;
    let raw_adjusted_conversion_price = (spec.initial_conversion_price
        - spec.cash_dividend_per_share
        + spec.new_share_issue_price * spec.new_share_issuance_rate)
        / denominator;
    let unrounded_adjusted_conversion_price =
        raw_adjusted_conversion_price.max(spec.stock_par_floor_price);
    let rounded_adjusted_conversion_price = ((unrounded_adjusted_conversion_price * 100.0).round()
        / 100.0)
        .max(spec.stock_par_floor_price);
    let ex_rights_parity_unrounded_100 =
        100.0 * theoretical_ex_rights_spot_price / unrounded_adjusted_conversion_price;
    let ex_rights_parity_rounded_100 =
        100.0 * theoretical_ex_rights_spot_price / rounded_adjusted_conversion_price;
    let structural_dividend_parity_jump_100 =
        ex_rights_parity_unrounded_100 - cum_rights_parity_100;
    let two_decimal_rounding_parity_gain_100 =
        ex_rights_parity_rounded_100 - ex_rights_parity_unrounded_100;
    let total_ex_rights_parity_gain_100 = ex_rights_parity_rounded_100 - cum_rights_parity_100;
    let total_ex_rights_parity_jump_bps =
        10_000.0 * total_ex_rights_parity_gain_100 / cum_rights_parity_100;

    let report = CbAntiDilutionClauseEventReport {
        cum_rights_parity_100,
        theoretical_ex_rights_spot_price,
        unrounded_adjusted_conversion_price,
        rounded_adjusted_conversion_price,
        ex_rights_parity_unrounded_100,
        ex_rights_parity_rounded_100,
        structural_dividend_parity_jump_100,
        two_decimal_rounding_parity_gain_100,
        total_ex_rights_parity_gain_100,
        total_ex_rights_parity_jump_bps,
    };
    if [
        report.cum_rights_parity_100,
        report.theoretical_ex_rights_spot_price,
        report.unrounded_adjusted_conversion_price,
        report.rounded_adjusted_conversion_price,
        report.ex_rights_parity_unrounded_100,
        report.ex_rights_parity_rounded_100,
        report.structural_dividend_parity_jump_100,
        report.two_decimal_rounding_parity_gain_100,
        report.total_ex_rights_parity_gain_100,
        report.total_ex_rights_parity_jump_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "anti-dilution result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TargetedMergerCbSpec {
    pub spot_price: f64,
    pub benchmark_20d_avg_stock_price: f64,
    pub contracted_conversion_price: f64,
    pub pure_bond_floor_100: f64,
    pub maturity_years: f64,
    pub lockup_years: f64,
    pub stock_volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub committed_cumulative_net_profit_cny: f64,
    pub expected_realized_net_profit_cny: f64,
    pub net_profit_standard_deviation_cny: f64,
    pub earnout_compensation_multiplier: f64,
}

impl TargetedMergerCbSpec {
    /// Bridge prices, floor, maturity and its zero rate, using 30% volatility
    /// when absent. Spot proxies the unobserved 20-day benchmark. A half-year
    /// lockup, zero dividend yield and 100/90/20 million yuan committed/expected/
    /// standard-deviation earnings with unit compensation are scenario inputs.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            spot_price: ctx.market.spot,
            benchmark_20d_avg_stock_price: ctx.market.spot,
            contracted_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            pure_bond_floor_100: bridge.engine_bond_floor_per_100,
            maturity_years: bridge.remaining_maturity_years,
            lockup_years: 0.50,
            stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
            risk_free_rate: ctx
                .market
                .discount_view(crate::market::CurveExtrapolation::FlatForward)
                .zero_rate(bridge.remaining_maturity_years)?,
            dividend_yield: 0.0,
            committed_cumulative_net_profit_cny: 100_000_000.0,
            expected_realized_net_profit_cny: 90_000_000.0,
            net_profit_standard_deviation_cny: 20_000_000.0,
            earnout_compensation_multiplier: 1.0,
        };
        evaluate_targeted_merger_cb_and_earnout_clawback(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TargetedMergerCbReport {
    pub statutory_80pct_conversion_price_floor: f64,
    pub satisfies_statutory_pricing_floor: bool,
    pub unrestricted_embedded_call_value_100: f64,
    pub lockup_illiquidity_discount_fraction: f64,
    pub lockup_adjusted_option_value_100: f64,
    pub pre_clawback_fair_value_100: f64,
    pub earnout_shortfall_probability: f64,
    pub expected_profit_shortfall_cny: f64,
    pub expected_cb_cancellation_clawback_fraction: f64,
    pub earnout_clawback_haircut_100: f64,
    pub net_targeted_cb_fair_value_100: f64,
}

pub fn evaluate_targeted_merger_cb_and_earnout_clawback(
    spec: &TargetedMergerCbSpec,
) -> Result<TargetedMergerCbReport, crate::errors::CcbError> {
    let inputs = [
        spec.spot_price,
        spec.benchmark_20d_avg_stock_price,
        spec.contracted_conversion_price,
        spec.pure_bond_floor_100,
        spec.maturity_years,
        spec.lockup_years,
        spec.stock_volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.committed_cumulative_net_profit_cny,
        spec.expected_realized_net_profit_cny,
        spec.net_profit_standard_deviation_cny,
        spec.earnout_compensation_multiplier,
    ];
    if !all_finite(&inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "targeted merger CB inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.benchmark_20d_avg_stock_price <= 0.0
        || spec.contracted_conversion_price <= 0.0
        || spec.pure_bond_floor_100 <= 0.0
        || spec.maturity_years <= 0.5
        || spec.maturity_years > 6.0
        || spec.lockup_years < 0.5
        || spec.lockup_years > spec.maturity_years
        || spec.stock_volatility <= 0.0
        || spec.stock_volatility >= 3.0
        || spec.dividend_yield < 0.0
        || spec.committed_cumulative_net_profit_cny <= 0.0
        || spec.expected_realized_net_profit_cny <= 0.0
        || spec.net_profit_standard_deviation_cny <= 0.0
        || !(0.0..=5.0).contains(&spec.earnout_compensation_multiplier)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "targeted merger CB inputs are outside their domains".into(),
        ));
    }

    let statutory_80pct_conversion_price_floor = 0.80 * spec.benchmark_20d_avg_stock_price;
    let satisfies_statutory_pricing_floor =
        spec.contracted_conversion_price + 1e-9 >= statutory_80pct_conversion_price_floor;
    let call_per_share = ql_vol::black_scholes_price(
        spec.spot_price,
        spec.contracted_conversion_price,
        spec.stock_volatility,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        true,
    );
    let unrestricted_embedded_call_value_100 =
        (100.0 / spec.contracted_conversion_price) * call_per_share;
    let put_atm_fraction =
        2.0 * ql_math::norm_cdf(0.5 * spec.stock_volatility * spec.lockup_years.sqrt()) - 1.0;
    let lockup_illiquidity_discount_fraction =
        (0.50 * put_atm_fraction * (spec.lockup_years / spec.maturity_years).sqrt())
            .clamp(0.0, 0.50);
    let lockup_adjusted_option_value_100 =
        unrestricted_embedded_call_value_100 * (1.0 - lockup_illiquidity_discount_fraction);
    let pre_clawback_fair_value_100 = spec.pure_bond_floor_100 + lockup_adjusted_option_value_100;

    let z = (spec.committed_cumulative_net_profit_cny - spec.expected_realized_net_profit_cny)
        / spec.net_profit_standard_deviation_cny;
    let normal_cdf = ql_math::norm_cdf(z).clamp(0.0, 1.0);
    let normal_pdf = (-(0.5 * z * z)).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let earnout_shortfall_probability = if spec.earnout_compensation_multiplier == 0.0 {
        0.0
    } else {
        normal_cdf
    };
    let expected_profit_shortfall_cny = if spec.earnout_compensation_multiplier == 0.0 {
        0.0
    } else {
        ((spec.committed_cumulative_net_profit_cny - spec.expected_realized_net_profit_cny)
            * normal_cdf
            + spec.net_profit_standard_deviation_cny * normal_pdf)
            .max(0.0)
    };
    let expected_cb_cancellation_clawback_fraction = ((expected_profit_shortfall_cny
        / spec.committed_cumulative_net_profit_cny)
        * spec.earnout_compensation_multiplier)
        .clamp(0.0, 1.0);
    let earnout_clawback_haircut_100 =
        pre_clawback_fair_value_100 * expected_cb_cancellation_clawback_fraction;
    let net_targeted_cb_fair_value_100 = pre_clawback_fair_value_100 - earnout_clawback_haircut_100;

    let report = TargetedMergerCbReport {
        statutory_80pct_conversion_price_floor,
        satisfies_statutory_pricing_floor,
        unrestricted_embedded_call_value_100,
        lockup_illiquidity_discount_fraction,
        lockup_adjusted_option_value_100,
        pre_clawback_fair_value_100,
        earnout_shortfall_probability,
        expected_profit_shortfall_cny,
        expected_cb_cancellation_clawback_fraction,
        earnout_clawback_haircut_100,
        net_targeted_cb_fair_value_100,
    };
    if [
        report.statutory_80pct_conversion_price_floor,
        report.unrestricted_embedded_call_value_100,
        report.lockup_illiquidity_discount_fraction,
        report.lockup_adjusted_option_value_100,
        report.pre_clawback_fair_value_100,
        report.earnout_shortfall_probability,
        report.expected_profit_shortfall_cny,
        report.expected_cb_cancellation_clawback_fraction,
        report.earnout_clawback_haircut_100,
        report.net_targeted_cb_fair_value_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "targeted merger CB result is non-finite".into(),
        ));
    }
    Ok(report)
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
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
    let full_conversion_reset_extra_shares_million = (spec.cb_issue_par_million_cny
        / spec.active_conversion_price)
        - (spec.cb_issue_par_million_cny / spec.initial_conversion_price);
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
pub struct CbBpsFloorLockAndDividendBypassSpec {
    pub stock_spot_price: f64,
    pub avg_20d_stock_price: f64,
    pub avg_1d_stock_price: f64,
    pub audited_book_value_per_share_bps: f64,
    pub par_value_per_share: f64,
    pub current_conversion_price: f64,
    pub upcoming_cash_dividend_per_share: f64,
    pub requires_strict_bps_floor_on_active_reset: bool,
}

impl CbBpsFloorLockAndDividendBypassSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        avg_20d_stock_price: f64,
        avg_1d_stock_price: f64,
        audited_book_value_per_share_bps: f64,
        par_value_per_share: f64,
        upcoming_cash_dividend_per_share: f64,
        requires_strict_bps_floor_on_active_reset: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            stock_spot_price: ctx.market.spot,
            avg_20d_stock_price,
            avg_1d_stock_price,
            current_conversion_price,
            audited_book_value_per_share_bps,
            par_value_per_share,
            upcoming_cash_dividend_per_share,
            requires_strict_bps_floor_on_active_reset,
        };
        let _ = evaluate_cb_bps_floor_lock_and_dividend_passive_reset_bypass(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBpsFloorLockAndDividendBypassReport {
    pub price_to_book_pb_ratio: f64,
    pub market_average_reset_floor: f64,
    pub active_reset_legal_floor: f64,
    pub is_active_reset_locked_by_bps_floor: bool,
    pub max_active_reset_conversion_price_reduction: f64,
    pub post_active_reset_effective_conversion_price: f64,
    pub post_dividend_passive_reset_conversion_price: f64,
    pub passive_dividend_bps_floor_penetration_amount: f64,
    pub pre_event_conversion_parity_100: f64,
    pub post_active_reset_conversion_parity_100: f64,
    pub post_dividend_passive_reset_conversion_parity_100: f64,
    pub passive_vs_pre_event_parity_change_100: f64,
}

pub fn evaluate_cb_bps_floor_lock_and_dividend_passive_reset_bypass(
    spec: &CbBpsFloorLockAndDividendBypassSpec,
) -> Result<CbBpsFloorLockAndDividendBypassReport, crate::errors::CcbError> {
    if !spec.stock_spot_price.is_finite() || spec.stock_spot_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "stock spot price must be finite and positive".into(),
        ));
    }
    if !spec.avg_20d_stock_price.is_finite() || spec.avg_20d_stock_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "20-day average stock price must be finite and positive".into(),
        ));
    }
    if !spec.avg_1d_stock_price.is_finite() || spec.avg_1d_stock_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "1-day average stock price must be finite and positive".into(),
        ));
    }
    if !spec.audited_book_value_per_share_bps.is_finite()
        || spec.audited_book_value_per_share_bps <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "audited book value per share must be finite and positive".into(),
        ));
    }
    if !spec.par_value_per_share.is_finite()
        || spec.par_value_per_share <= 0.0
        || spec.par_value_per_share > 10.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "par value per share must be finite, positive, and no greater than 10".into(),
        ));
    }
    if !spec.current_conversion_price.is_finite() || spec.current_conversion_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "current conversion price must be finite and positive".into(),
        ));
    }
    if !spec.upcoming_cash_dividend_per_share.is_finite()
        || spec.upcoming_cash_dividend_per_share < 0.0
        || spec.upcoming_cash_dividend_per_share > 0.50 * spec.stock_spot_price
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "upcoming cash dividend must be finite and in the permitted spot range".into(),
        ));
    }

    let price_to_book_pb_ratio = spec.stock_spot_price / spec.audited_book_value_per_share_bps;
    let market_average_reset_floor = spec.avg_20d_stock_price.max(spec.avg_1d_stock_price);
    let active_reset_legal_floor = if spec.requires_strict_bps_floor_on_active_reset {
        market_average_reset_floor
            .max(spec.audited_book_value_per_share_bps)
            .max(spec.par_value_per_share)
    } else {
        market_average_reset_floor.max(spec.par_value_per_share)
    };
    let is_active_reset_locked_by_bps_floor =
        spec.current_conversion_price <= active_reset_legal_floor + 1e-12;
    let max_active_reset_conversion_price_reduction =
        (spec.current_conversion_price - active_reset_legal_floor).max(0.0);
    let post_active_reset_effective_conversion_price =
        spec.current_conversion_price.min(active_reset_legal_floor);
    let post_dividend_passive_reset_conversion_price = (spec.current_conversion_price
        - spec.upcoming_cash_dividend_per_share)
        .max(spec.par_value_per_share);
    let passive_dividend_bps_floor_penetration_amount = (spec.audited_book_value_per_share_bps
        - post_dividend_passive_reset_conversion_price)
        .max(0.0);
    let pre_event_conversion_parity_100 =
        100.0 * spec.stock_spot_price / spec.current_conversion_price;
    let post_active_reset_conversion_parity_100 =
        100.0 * spec.stock_spot_price / post_active_reset_effective_conversion_price;
    let ex_dividend_spot_price =
        (spec.stock_spot_price - spec.upcoming_cash_dividend_per_share).max(1e-6);
    let post_dividend_passive_reset_conversion_parity_100 =
        100.0 * ex_dividend_spot_price / post_dividend_passive_reset_conversion_price;
    let passive_vs_pre_event_parity_change_100 =
        post_dividend_passive_reset_conversion_parity_100 - pre_event_conversion_parity_100;

    let report = CbBpsFloorLockAndDividendBypassReport {
        price_to_book_pb_ratio,
        market_average_reset_floor,
        active_reset_legal_floor,
        is_active_reset_locked_by_bps_floor,
        max_active_reset_conversion_price_reduction,
        post_active_reset_effective_conversion_price,
        post_dividend_passive_reset_conversion_price,
        passive_dividend_bps_floor_penetration_amount,
        pre_event_conversion_parity_100,
        post_active_reset_conversion_parity_100,
        post_dividend_passive_reset_conversion_parity_100,
        passive_vs_pre_event_parity_change_100,
    };
    if [
        report.price_to_book_pb_ratio,
        report.market_average_reset_floor,
        report.active_reset_legal_floor,
        report.max_active_reset_conversion_price_reduction,
        report.post_active_reset_effective_conversion_price,
        report.post_dividend_passive_reset_conversion_price,
        report.passive_dividend_bps_floor_penetration_amount,
        report.pre_event_conversion_parity_100,
        report.post_active_reset_conversion_parity_100,
        report.post_dividend_passive_reset_conversion_parity_100,
        report.passive_vs_pre_event_parity_change_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "BPS-floor and dividend-bypass result is non-finite".into(),
        ));
    }
    Ok(report)
}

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
    let eps_accretion_or_dilution_ratio =
        (post_conversion_fully_diluted_eps_yuan - baseline_eps_yuan) / baseline_eps_yuan;
    let projected_project_roic_rate = spec.projected_project_annual_net_profit_million_yuan
        / spec.cb_issuance_proceeds_million_yuan;
    let breakeven_project_roic_for_non_dilutive_conversion_rate =
        baseline_eps_yuan / spec.conversion_price_rmb;
    let is_full_conversion_eps_accretive =
        post_conversion_fully_diluted_eps_yuan >= baseline_eps_yuan;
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
pub struct CbDividendVsBonusSplitAsymmetrySpec {
    pub pre_ex_stock_price_yuan: f64,
    pub pre_ex_conversion_price_yuan: f64,
    pub pre_ex_audited_bps_yuan: f64,
    pub cash_dividend_per_share_yuan: f64,
    pub bonus_and_transfer_shares_per_share: f64,
    pub soft_call_trigger_ratio: f64,
    pub conditional_put_trigger_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDividendVsBonusSplitAsymmetryReport {
    pub pre_ex_parity_100: f64,
    pub ex_right_stock_price_yuan: f64,
    pub post_adjustment_conversion_price_yuan: f64,
    pub post_ex_parity_100: f64,
    pub parity_passive_shift_100: f64,
    pub post_ex_audited_bps_yuan: f64,
    pub effective_reset_floor_yuan: f64,
    pub pre_ex_max_downward_reset_drop_ratio: f64,
    pub post_ex_max_downward_reset_drop_ratio: f64,
    pub post_ex_soft_call_trigger_price_yuan: f64,
    pub post_ex_conditional_put_trigger_price_yuan: f64,
    pub does_cash_dividend_boost_itm_parity: bool,
}

pub fn evaluate_cb_cash_dividend_vs_bonus_split_parity_and_trigger_asymmetry(
    spec: &CbDividendVsBonusSplitAsymmetrySpec,
) -> Result<CbDividendVsBonusSplitAsymmetryReport, crate::errors::CcbError> {
    let finite_domain = spec.pre_ex_stock_price_yuan.is_finite()
        && spec.pre_ex_conversion_price_yuan.is_finite()
        && spec.pre_ex_audited_bps_yuan.is_finite()
        && spec.cash_dividend_per_share_yuan.is_finite()
        && spec.bonus_and_transfer_shares_per_share.is_finite()
        && spec.soft_call_trigger_ratio.is_finite()
        && spec.conditional_put_trigger_ratio.is_finite()
        && spec.pre_ex_stock_price_yuan > 1.0
        && spec.pre_ex_stock_price_yuan <= 1_000.0
        && spec.pre_ex_conversion_price_yuan > 1.0
        && spec.pre_ex_conversion_price_yuan <= 1_000.0
        && spec.pre_ex_audited_bps_yuan >= 1.0
        && spec.pre_ex_audited_bps_yuan <= 500.0
        && spec.cash_dividend_per_share_yuan >= 0.0
        && spec.cash_dividend_per_share_yuan
            < 0.40
                * spec
                    .pre_ex_stock_price_yuan
                    .min(spec.pre_ex_conversion_price_yuan)
                    .min(spec.pre_ex_audited_bps_yuan)
        && (0.0..=3.0).contains(&spec.bonus_and_transfer_shares_per_share)
        && (spec.cash_dividend_per_share_yuan > 0.0
            || spec.bonus_and_transfer_shares_per_share > 0.0)
        && (1.15..=1.50).contains(&spec.soft_call_trigger_ratio)
        && (0.50..=0.85).contains(&spec.conditional_put_trigger_ratio);
    if !finite_domain {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB cash-dividend versus bonus-share split input is invalid".into(),
        ));
    }

    let pre_ex_parity_100 =
        100.0 * spec.pre_ex_stock_price_yuan / spec.pre_ex_conversion_price_yuan;
    let split_factor = 1.0 + spec.bonus_and_transfer_shares_per_share;
    let ex_right_stock_price_yuan =
        (spec.pre_ex_stock_price_yuan - spec.cash_dividend_per_share_yuan) / split_factor;
    let post_adjustment_conversion_price_yuan =
        (spec.pre_ex_conversion_price_yuan - spec.cash_dividend_per_share_yuan) / split_factor;
    let post_ex_parity_100 =
        100.0 * ex_right_stock_price_yuan / post_adjustment_conversion_price_yuan;
    let parity_passive_shift_100 = post_ex_parity_100 - pre_ex_parity_100;
    let post_ex_audited_bps_yuan =
        (spec.pre_ex_audited_bps_yuan - spec.cash_dividend_per_share_yuan) / split_factor;
    let effective_reset_floor_yuan = post_ex_audited_bps_yuan.max(1.0);
    let pre_floor = spec.pre_ex_audited_bps_yuan.max(1.0);
    let pre_ex_max_downward_reset_drop_ratio = ((spec.pre_ex_conversion_price_yuan - pre_floor)
        / spec.pre_ex_conversion_price_yuan)
        .max(0.0);
    let post_ex_max_downward_reset_drop_ratio = ((post_adjustment_conversion_price_yuan
        - effective_reset_floor_yuan)
        / post_adjustment_conversion_price_yuan)
        .max(0.0);
    let post_ex_soft_call_trigger_price_yuan =
        spec.soft_call_trigger_ratio * post_adjustment_conversion_price_yuan;
    let post_ex_conditional_put_trigger_price_yuan =
        spec.conditional_put_trigger_ratio * post_adjustment_conversion_price_yuan;
    let does_cash_dividend_boost_itm_parity = parity_passive_shift_100 > 1e-9;

    let report = CbDividendVsBonusSplitAsymmetryReport {
        pre_ex_parity_100,
        ex_right_stock_price_yuan,
        post_adjustment_conversion_price_yuan,
        post_ex_parity_100,
        parity_passive_shift_100,
        post_ex_audited_bps_yuan,
        effective_reset_floor_yuan,
        pre_ex_max_downward_reset_drop_ratio,
        post_ex_max_downward_reset_drop_ratio,
        post_ex_soft_call_trigger_price_yuan,
        post_ex_conditional_put_trigger_price_yuan,
        does_cash_dividend_boost_itm_parity,
    };
    let numeric_fields = [
        report.pre_ex_parity_100,
        report.ex_right_stock_price_yuan,
        report.post_adjustment_conversion_price_yuan,
        report.post_ex_parity_100,
        report.parity_passive_shift_100,
        report.post_ex_audited_bps_yuan,
        report.effective_reset_floor_yuan,
        report.pre_ex_max_downward_reset_drop_ratio,
        report.post_ex_max_downward_reset_drop_ratio,
        report.post_ex_soft_call_trigger_price_yuan,
        report.post_ex_conditional_put_trigger_price_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB cash-dividend versus bonus-share split result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMajorAssetRestructuringEventSpec {
    pub pre_event_stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub pre_event_cb_price_yuan: f64,
    pub pre_event_pure_bond_floor_yuan: f64,
    pub bond_effective_duration_years: f64,
    pub pre_event_shares_million: f64,
    pub pre_event_net_income_million_yuan: f64,
    pub target_acquired_net_income_million_yuan: f64,
    pub new_consideration_shares_issued_million: f64,
    pub deal_completion_probability: f64,
    pub success_credit_spread_compression_bps: f64,
    pub failure_stock_drawdown_fraction: f64,
    pub post_deal_conversion_premium_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMajorAssetRestructuringEventReport {
    pub pre_event_eps_yuan: f64,
    pub pro_forma_post_deal_eps_yuan: f64,
    pub eps_accretion_rate: f64,
    pub success_implied_stock_price_yuan: f64,
    pub success_post_deal_parity_100: f64,
    pub success_post_deal_bond_floor_yuan: f64,
    pub success_cb_target_price_yuan: f64,
    pub failure_cb_fallback_price_yuan: f64,
    pub probability_weighted_expected_cb_price_yuan: f64,
    pub expected_event_return_rate: f64,
    pub is_deal_eps_accretive: bool,
}

pub fn evaluate_cb_major_asset_restructuring_event_revaluation(
    spec: &CbMajorAssetRestructuringEventSpec,
) -> Result<CbMajorAssetRestructuringEventReport, crate::errors::CcbError> {
    let valid = spec.pre_event_stock_price_yuan.is_finite()
        && spec.conversion_price_yuan.is_finite()
        && spec.pre_event_cb_price_yuan.is_finite()
        && spec.pre_event_pure_bond_floor_yuan.is_finite()
        && spec.bond_effective_duration_years.is_finite()
        && spec.pre_event_shares_million.is_finite()
        && spec.pre_event_net_income_million_yuan.is_finite()
        && spec.target_acquired_net_income_million_yuan.is_finite()
        && spec.new_consideration_shares_issued_million.is_finite()
        && spec.deal_completion_probability.is_finite()
        && spec.success_credit_spread_compression_bps.is_finite()
        && spec.failure_stock_drawdown_fraction.is_finite()
        && spec.post_deal_conversion_premium_rate.is_finite()
        && spec.pre_event_stock_price_yuan > 1.0
        && spec.pre_event_stock_price_yuan <= 1_000.0
        && spec.conversion_price_yuan > 1.0
        && spec.conversion_price_yuan <= 1_000.0
        && (60.0..=400.0).contains(&spec.pre_event_cb_price_yuan)
        && (50.0..=130.0).contains(&spec.pre_event_pure_bond_floor_yuan)
        && spec.pre_event_pure_bond_floor_yuan <= spec.pre_event_cb_price_yuan
        && (0.25..=6.0).contains(&spec.bond_effective_duration_years)
        && spec.pre_event_shares_million >= 10.0
        && spec.pre_event_shares_million <= 100_000.0
        && spec.pre_event_net_income_million_yuan >= 1.0
        && spec.pre_event_net_income_million_yuan <= 100_000.0
        && (0.0..=50_000.0).contains(&spec.target_acquired_net_income_million_yuan)
        && (0.0..=50_000.0).contains(&spec.new_consideration_shares_issued_million)
        && (0.05..=0.99).contains(&spec.deal_completion_probability)
        && (-200.0..=500.0).contains(&spec.success_credit_spread_compression_bps)
        && (0.01..=0.50).contains(&spec.failure_stock_drawdown_fraction)
        && (0.0..=1.0).contains(&spec.post_deal_conversion_premium_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB major asset restructuring event input is invalid".into(),
        ));
    }

    let pre_event_eps_yuan = spec.pre_event_net_income_million_yuan / spec.pre_event_shares_million;
    let post_shares = spec.pre_event_shares_million + spec.new_consideration_shares_issued_million;
    let pro_forma_post_deal_eps_yuan = (spec.pre_event_net_income_million_yuan
        + spec.target_acquired_net_income_million_yuan)
        / post_shares;
    let eps_accretion_rate =
        (pro_forma_post_deal_eps_yuan - pre_event_eps_yuan) / pre_event_eps_yuan;
    let success_implied_stock_price_yuan =
        spec.pre_event_stock_price_yuan * (1.0 + eps_accretion_rate).max(0.10);
    let success_post_deal_parity_100 =
        100.0 * success_implied_stock_price_yuan / spec.conversion_price_yuan;
    let success_post_deal_bond_floor_yuan = spec.pre_event_pure_bond_floor_yuan
        * (1.0
            + spec.bond_effective_duration_years
                * (spec.success_credit_spread_compression_bps / 10_000.0));
    let success_cb_target_price_yuan = (success_post_deal_parity_100
        * (1.0 + spec.post_deal_conversion_premium_rate))
        .max(success_post_deal_bond_floor_yuan);
    let failure_stock_price =
        spec.pre_event_stock_price_yuan * (1.0 - spec.failure_stock_drawdown_fraction);
    let failure_parity_100 = 100.0 * failure_stock_price / spec.conversion_price_yuan;
    let failure_cb_fallback_price_yuan = (failure_parity_100
        * (1.0 + 0.5 * spec.post_deal_conversion_premium_rate))
        .max(spec.pre_event_pure_bond_floor_yuan);
    let probability_weighted_expected_cb_price_yuan = spec.deal_completion_probability
        * success_cb_target_price_yuan
        + (1.0 - spec.deal_completion_probability) * failure_cb_fallback_price_yuan;
    let expected_event_return_rate = (probability_weighted_expected_cb_price_yuan
        - spec.pre_event_cb_price_yuan)
        / spec.pre_event_cb_price_yuan;
    let report = CbMajorAssetRestructuringEventReport {
        pre_event_eps_yuan,
        pro_forma_post_deal_eps_yuan,
        eps_accretion_rate,
        success_implied_stock_price_yuan,
        success_post_deal_parity_100,
        success_post_deal_bond_floor_yuan,
        success_cb_target_price_yuan,
        failure_cb_fallback_price_yuan,
        probability_weighted_expected_cb_price_yuan,
        expected_event_return_rate,
        is_deal_eps_accretive: eps_accretion_rate > 1e-9,
    };
    let numeric_fields = [
        report.pre_event_eps_yuan,
        report.pro_forma_post_deal_eps_yuan,
        report.eps_accretion_rate,
        report.success_implied_stock_price_yuan,
        report.success_post_deal_parity_100,
        report.success_post_deal_bond_floor_yuan,
        report.success_cb_target_price_yuan,
        report.failure_cb_fallback_price_yuan,
        report.probability_weighted_expected_cb_price_yuan,
        report.expected_event_return_rate,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB major asset restructuring event result is non-finite".into(),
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
    let gross_additional_put_payout_yuan =
        spec.put_par_price_yuan + spec.current_year_accrued_coupon_yuan;
    let tax_deduction = if spec.is_subject_to_20pct_coupon_withholding_tax {
        0.20 * spec.current_year_accrued_coupon_yuan
    } else {
        0.0
    };
    let after_tax_additional_put_payout_yuan = gross_additional_put_payout_yuan - tax_deduction;
    let funding_cost_yuan = spec.pre_announcement_cb_price_yuan
        * spec.annualized_funding_cost_rate
        * (spec.days_to_put_cash_settlement as f64 / 365.0);
    let net_additional_put_arbitrage_spread_yuan = after_tax_additional_put_payout_yuan
        - spec.pre_announcement_cb_price_yuan
        - funding_cost_yuan;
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpinOffSubsidiaryListingEventSpec {
    pub parent_pre_spinoff_market_cap_billion_yuan: f64,
    pub parent_total_shares_billion: f64,
    pub parent_pre_spinoff_bps_yuan: f64,
    pub parent_cb_conversion_price_yuan: f64,
    pub pre_spinoff_parent_ownership_fraction: f64,
    pub subsidiary_ipo_new_share_dilution_fraction: f64,
    pub pre_spinoff_subsidiary_implicit_valuation_billion_yuan: f64,
    pub post_spinoff_subsidiary_ipo_market_cap_billion_yuan: f64,
    pub subsidiary_ipo_net_proceeds_billion_yuan: f64,
    pub parent_holding_company_discount_fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpinOffSubsidiaryListingEventReport {
    pub post_spinoff_parent_ownership_fraction: f64,
    pub parent_sotp_equity_value_uplift_billion_yuan: f64,
    pub implied_parent_stock_return_fraction: f64,
    pub pre_spinoff_cb_parity_yuan: f64,
    pub post_spinoff_cb_parity_yuan: f64,
    pub parent_capital_reserve_accretion_per_share_yuan: f64,
    pub post_spinoff_parent_bps_reset_floor_yuan: f64,
}

pub fn evaluate_cb_spin_off_subsidiary_listing_sotp_and_bps_shift(
    spec: &CbSpinOffSubsidiaryListingEventSpec,
) -> Result<CbSpinOffSubsidiaryListingEventReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.parent_pre_spinoff_market_cap_billion_yuan,
        spec.parent_total_shares_billion,
        spec.parent_pre_spinoff_bps_yuan,
        spec.parent_cb_conversion_price_yuan,
        spec.pre_spinoff_parent_ownership_fraction,
        spec.subsidiary_ipo_new_share_dilution_fraction,
        spec.pre_spinoff_subsidiary_implicit_valuation_billion_yuan,
        spec.post_spinoff_subsidiary_ipo_market_cap_billion_yuan,
        spec.subsidiary_ipo_net_proceeds_billion_yuan,
        spec.parent_holding_company_discount_fraction,
    ];
    let valid = all_finite(&finite_fields)
        && (2.0..=1_000.0).contains(&spec.parent_pre_spinoff_market_cap_billion_yuan)
        && (0.10..=100.0).contains(&spec.parent_total_shares_billion)
        && (1.0..=200.0).contains(&spec.parent_pre_spinoff_bps_yuan)
        && (1.0..=300.0).contains(&spec.parent_cb_conversion_price_yuan)
        && (0.50..=1.0).contains(&spec.pre_spinoff_parent_ownership_fraction)
        && (0.10..=0.35).contains(&spec.subsidiary_ipo_new_share_dilution_fraction)
        && (0.50..=300.0).contains(&spec.pre_spinoff_subsidiary_implicit_valuation_billion_yuan)
        && spec.pre_spinoff_subsidiary_implicit_valuation_billion_yuan
            <= spec.post_spinoff_subsidiary_ipo_market_cap_billion_yuan
        && spec.post_spinoff_subsidiary_ipo_market_cap_billion_yuan <= 500.0
        && (0.10..=100.0).contains(&spec.subsidiary_ipo_net_proceeds_billion_yuan)
        && (0.0..=0.50).contains(&spec.parent_holding_company_discount_fraction);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB spin-off subsidiary listing event input is invalid".into(),
        ));
    }

    let parent_pre_stock_price_yuan =
        spec.parent_pre_spinoff_market_cap_billion_yuan / spec.parent_total_shares_billion;
    let post_spinoff_parent_ownership_fraction = spec.pre_spinoff_parent_ownership_fraction
        * (1.0 - spec.subsidiary_ipo_new_share_dilution_fraction);
    let look_through_post_stake_value = post_spinoff_parent_ownership_fraction
        * spec.post_spinoff_subsidiary_ipo_market_cap_billion_yuan
        * (1.0 - spec.parent_holding_company_discount_fraction);
    let pre_stake_implicit_value = spec.pre_spinoff_parent_ownership_fraction
        * spec.pre_spinoff_subsidiary_implicit_valuation_billion_yuan;
    let parent_sotp_equity_value_uplift_billion_yuan =
        (look_through_post_stake_value - pre_stake_implicit_value).max(0.0);
    let implied_parent_stock_return_fraction = parent_sotp_equity_value_uplift_billion_yuan
        / spec.parent_pre_spinoff_market_cap_billion_yuan;
    let pre_spinoff_cb_parity_yuan =
        (100.0 / spec.parent_cb_conversion_price_yuan) * parent_pre_stock_price_yuan;
    let post_spinoff_cb_parity_yuan =
        pre_spinoff_cb_parity_yuan * (1.0 + implied_parent_stock_return_fraction);
    let parent_capital_reserve_accretion_per_share_yuan = (post_spinoff_parent_ownership_fraction
        * spec.subsidiary_ipo_net_proceeds_billion_yuan)
        / spec.parent_total_shares_billion;
    let post_spinoff_parent_bps_reset_floor_yuan =
        spec.parent_pre_spinoff_bps_yuan + parent_capital_reserve_accretion_per_share_yuan;
    let report = CbSpinOffSubsidiaryListingEventReport {
        post_spinoff_parent_ownership_fraction,
        parent_sotp_equity_value_uplift_billion_yuan,
        implied_parent_stock_return_fraction,
        pre_spinoff_cb_parity_yuan,
        post_spinoff_cb_parity_yuan,
        parent_capital_reserve_accretion_per_share_yuan,
        post_spinoff_parent_bps_reset_floor_yuan,
    };
    let numeric_fields = [
        report.post_spinoff_parent_ownership_fraction,
        report.parent_sotp_equity_value_uplift_billion_yuan,
        report.implied_parent_stock_return_fraction,
        report.pre_spinoff_cb_parity_yuan,
        report.post_spinoff_cb_parity_yuan,
        report.parent_capital_reserve_accretion_per_share_yuan,
        report.post_spinoff_parent_bps_reset_floor_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB spin-off subsidiary listing event result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEquityIncentiveCatalystAlignmentSpec {
    pub cb_conversion_price_yuan: f64,
    pub incentive_exercise_price_yuan: f64,
    pub baseline_eps_yuan: f64,
    pub incentive_target_eps_cagr: f64,
    pub unlock_horizon_years: f64,
    pub sector_fair_pe_multiple: f64,
    pub annual_cb_after_tax_interest_expense_billion_yuan: f64,
    pub baseline_net_profit_billion_yuan: f64,
}

impl CbEquityIncentiveCatalystAlignmentSpec {
    /// Construct and validate an incentive-alignment scenario from core analytics.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 300.0);
        let spec = Self {
            cb_conversion_price_yuan,
            incentive_exercise_price_yuan: (cb_conversion_price_yuan * 0.78).clamp(0.5, 250.0),
            baseline_eps_yuan: (cb_conversion_price_yuan * 0.045).clamp(0.05, 50.0),
            incentive_target_eps_cagr: 0.18,
            unlock_horizon_years: 2.0,
            sector_fair_pe_multiple: 24.0,
            annual_cb_after_tax_interest_expense_billion_yuan: 0.035,
            baseline_net_profit_billion_yuan: 0.65,
        };
        let _ = evaluate_cb_equity_incentive_unlock_and_conversion_catalyst_alignment(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEquityIncentiveCatalystAlignmentReport {
    pub cb_soft_call_trigger_price_yuan: f64,
    pub incentive_to_soft_call_price_alignment_ratio: f64,
    pub implied_stock_price_at_unlock_target_yuan: f64,
    pub implied_cb_parity_at_unlock_target_yuan: f64,
    pub interest_saving_net_profit_uplift_fraction: f64,
    pub is_soft_call_satisfied_at_incentive_target: bool,
    pub management_conversion_alignment_score: f64,
}

pub fn evaluate_cb_equity_incentive_unlock_and_conversion_catalyst_alignment(
    spec: &CbEquityIncentiveCatalystAlignmentSpec,
) -> Result<CbEquityIncentiveCatalystAlignmentReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.cb_conversion_price_yuan,
        spec.incentive_exercise_price_yuan,
        spec.baseline_eps_yuan,
        spec.incentive_target_eps_cagr,
        spec.unlock_horizon_years,
        spec.sector_fair_pe_multiple,
        spec.annual_cb_after_tax_interest_expense_billion_yuan,
        spec.baseline_net_profit_billion_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (1.0..=300.0).contains(&spec.cb_conversion_price_yuan)
        && (1.0..=300.0).contains(&spec.incentive_exercise_price_yuan)
        && (0.05..=50.0).contains(&spec.baseline_eps_yuan)
        && (0.02..=1.00).contains(&spec.incentive_target_eps_cagr)
        && (0.50..=5.0).contains(&spec.unlock_horizon_years)
        && (5.0..=100.0).contains(&spec.sector_fair_pe_multiple)
        && (0.001..=5.0).contains(&spec.annual_cb_after_tax_interest_expense_billion_yuan)
        && (0.02..=100.0).contains(&spec.baseline_net_profit_billion_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB equity incentive catalyst alignment input is invalid".into(),
        ));
    }

    let cb_soft_call_trigger_price_yuan = 1.30 * spec.cb_conversion_price_yuan;
    let incentive_to_soft_call_price_alignment_ratio =
        spec.incentive_exercise_price_yuan / cb_soft_call_trigger_price_yuan;
    let implied_stock_price_at_unlock_target_yuan = spec.baseline_eps_yuan
        * (1.0 + spec.incentive_target_eps_cagr).powf(spec.unlock_horizon_years)
        * spec.sector_fair_pe_multiple;
    let implied_cb_parity_at_unlock_target_yuan =
        (100.0 / spec.cb_conversion_price_yuan) * implied_stock_price_at_unlock_target_yuan;
    let interest_saving_net_profit_uplift_fraction = spec
        .annual_cb_after_tax_interest_expense_billion_yuan
        / spec.baseline_net_profit_billion_yuan;
    let is_soft_call_satisfied_at_incentive_target =
        implied_stock_price_at_unlock_target_yuan >= cb_soft_call_trigger_price_yuan;
    let management_conversion_alignment_score = (50.0
        * (implied_stock_price_at_unlock_target_yuan / cb_soft_call_trigger_price_yuan).min(1.5)
        + 25.0 * (interest_saving_net_profit_uplift_fraction / 0.10).min(1.0))
    .clamp(0.0, 100.0);
    let report = CbEquityIncentiveCatalystAlignmentReport {
        cb_soft_call_trigger_price_yuan,
        incentive_to_soft_call_price_alignment_ratio,
        implied_stock_price_at_unlock_target_yuan,
        implied_cb_parity_at_unlock_target_yuan,
        interest_saving_net_profit_uplift_fraction,
        is_soft_call_satisfied_at_incentive_target,
        management_conversion_alignment_score,
    };
    let numeric_fields = [
        report.cb_soft_call_trigger_price_yuan,
        report.incentive_to_soft_call_price_alignment_ratio,
        report.implied_stock_price_at_unlock_target_yuan,
        report.implied_cb_parity_at_unlock_target_yuan,
        report.interest_saving_net_profit_uplift_fraction,
        report.management_conversion_alignment_score,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB equity incentive catalyst alignment result is non-finite".into(),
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

    let net_issue_proceeds_yuan =
        spec.par_value_yuan * (1.0 - spec.underwriting_and_issuance_fee_rate);
    let r = spec.comparable_straight_bond_discount_rate_annual;
    let gross_liability_present_value_yuan = (1..=5)
        .map(|t| spec.step_up_annual_coupons_yuan[t - 1] / (1.0 + r).powi(t as i32))
        .sum::<f64>()
        + spec.maturity_redemption_price_incl_final_coupon_yuan / (1.0 + r).powi(6);
    if gross_liability_present_value_yuan >= spec.par_value_yuan {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB compound instrument liability PV must be below par".into(),
        ));
    }

    let initial_allocated_liability_component_yuan =
        gross_liability_present_value_yuan * (1.0 - spec.underwriting_and_issuance_fee_rate);
    let initial_allocated_other_equity_instrument_yuan =
        (net_issue_proceeds_yuan - initial_allocated_liability_component_yuan).max(0.0);
    let first_year_effective_interest_expense_yuan = initial_allocated_liability_component_yuan * r;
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
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
    let after_tax_interest_saved_billion_yuan = spec.cb_effective_interest_expense_billion_yuan
        * (1.0 - spec.corporate_income_tax_rate)
        * spec.period_outstanding_time_weight;
    let incremental_if_converted_shares_billion = (spec.outstanding_cb_par_billion_yuan
        / spec.conversion_price_yuan)
        * spec.period_outstanding_time_weight;
    let incremental_cb_eps_yuan =
        after_tax_interest_saved_billion_yuan / incremental_if_converted_shares_billion;
    let raw_if_converted_eps_yuan = (spec.net_profit_attributable_to_common_billion_yuan
        + after_tax_interest_saved_billion_yuan)
        / (spec.weighted_average_common_shares_billion + incremental_if_converted_shares_billion);
    let is_cb_dilutive = incremental_cb_eps_yuan < basic_eps_yuan;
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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

    let maximum_regulatory_bond_quota_billion_yuan =
        spec.issuer_net_assets_billion_yuan * spec.regulatory_bond_to_net_asset_cap;
    let unconverted_post_issuance_bond_ratio = (spec.existing_non_cb_bond_balance_billion_yuan
        + spec.old_cb_remaining_balance_billion_yuan
        + spec.planned_new_cb_issuance_billion_yuan)
        / spec.issuer_net_assets_billion_yuan;
    let post_old_cb_conversion_bond_ratio = (spec.existing_non_cb_bond_balance_billion_yuan
        + spec.planned_new_cb_issuance_billion_yuan)
        / (spec.issuer_net_assets_billion_yuan + spec.old_cb_remaining_balance_billion_yuan);
    let minimum_old_cb_conversion_fraction_for_quota =
        if spec.old_cb_remaining_balance_billion_yuan > 1e-9 {
            ((spec.existing_non_cb_bond_balance_billion_yuan
                + spec.old_cb_remaining_balance_billion_yuan
                + spec.planned_new_cb_issuance_billion_yuan
                - maximum_regulatory_bond_quota_billion_yuan)
                / (spec.old_cb_remaining_balance_billion_yuan
                    * (1.0 + spec.regulatory_bond_to_net_asset_cap)))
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
pub struct CbTargetedMergerConvertibleClauseSpec {
    pub initial_conversion_price_yuan: f64,
    pub current_ma20_stock_price_yuan: f64,
    pub upward_reset_trigger_ratio: f64,
    pub downward_reset_trigger_ratio: f64,
    pub upward_reset_cap_multiplier: f64,
    pub downward_reset_floor_multiplier: f64,
    pub vendor_held_targeted_cb_par_million_yuan: f64,
    pub committed_cumulative_net_profit_million_yuan: f64,
    pub realized_cumulative_net_profit_million_yuan: f64,
    pub total_acquisition_consideration_million_yuan: f64,
}

impl CbTargetedMergerConvertibleClauseSpec {
    /// Resolve conversion price and spot while retaining the reset-cap and earnout schema.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        upward_reset_trigger_ratio: f64,
        downward_reset_trigger_ratio: f64,
        upward_reset_cap_multiplier: f64,
        downward_reset_floor_multiplier: f64,
        vendor_held_targeted_cb_par_million_yuan: f64,
        committed_cumulative_net_profit_million_yuan: f64,
        realized_cumulative_net_profit_million_yuan: f64,
        total_acquisition_consideration_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _ = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let initial_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(2.0, 500.0);
        let spec = Self {
            initial_conversion_price_yuan,
            current_ma20_stock_price_yuan: ctx.market.spot.clamp(1.0, 500.0),
            upward_reset_trigger_ratio,
            downward_reset_trigger_ratio,
            upward_reset_cap_multiplier,
            downward_reset_floor_multiplier,
            vendor_held_targeted_cb_par_million_yuan,
            committed_cumulative_net_profit_million_yuan,
            realized_cumulative_net_profit_million_yuan,
            total_acquisition_consideration_million_yuan,
        };
        let _ = evaluate_cb_targeted_merger_bidirectional_reset_and_earnout_clawback(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbTargetedMergerConvertibleClauseReport {
    pub is_upward_reset_triggered: bool,
    pub is_downward_reset_triggered: bool,
    pub bidirectional_adjusted_conversion_price_yuan: f64,
    pub post_adjustment_parity_yuan: f64,
    pub performance_shortfall_ratio: f64,
    pub required_earnout_compensation_million_yuan: f64,
    pub cancelled_targeted_cb_par_million_yuan: f64,
    pub surviving_vendor_cb_par_million_yuan: f64,
}

pub fn evaluate_cb_targeted_merger_bidirectional_reset_and_earnout_clawback(
    spec: &CbTargetedMergerConvertibleClauseSpec,
) -> Result<CbTargetedMergerConvertibleClauseReport, crate::errors::CcbError> {
    let valid = spec.initial_conversion_price_yuan.is_finite()
        && (2.0..=500.0).contains(&spec.initial_conversion_price_yuan)
        && spec.current_ma20_stock_price_yuan.is_finite()
        && (1.0..=500.0).contains(&spec.current_ma20_stock_price_yuan)
        && spec.upward_reset_trigger_ratio.is_finite()
        && (1.10..=1.60).contains(&spec.upward_reset_trigger_ratio)
        && spec.downward_reset_trigger_ratio.is_finite()
        && (0.50..=0.90).contains(&spec.downward_reset_trigger_ratio)
        && spec.upward_reset_cap_multiplier.is_finite()
        && (1.10..=2.00).contains(&spec.upward_reset_cap_multiplier)
        && spec.upward_reset_cap_multiplier >= spec.upward_reset_trigger_ratio
        && spec.downward_reset_floor_multiplier.is_finite()
        && (0.50..=0.95).contains(&spec.downward_reset_floor_multiplier)
        && spec.downward_reset_floor_multiplier <= spec.downward_reset_trigger_ratio
        && spec.vendor_held_targeted_cb_par_million_yuan.is_finite()
        && (10.0..=20_000.0).contains(&spec.vendor_held_targeted_cb_par_million_yuan)
        && spec
            .committed_cumulative_net_profit_million_yuan
            .is_finite()
        && (10.0..=20_000.0).contains(&spec.committed_cumulative_net_profit_million_yuan)
        && spec.realized_cumulative_net_profit_million_yuan.is_finite()
        && (-5_000.0..=30_000.0).contains(&spec.realized_cumulative_net_profit_million_yuan)
        && spec
            .total_acquisition_consideration_million_yuan
            .is_finite()
        && (20.0..=50_000.0).contains(&spec.total_acquisition_consideration_million_yuan)
        && spec.vendor_held_targeted_cb_par_million_yuan
            <= spec.total_acquisition_consideration_million_yuan;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid targeted merger convertible clause market data".into(),
        ));
    }
    let stock_to_initial_conv_ratio =
        spec.current_ma20_stock_price_yuan / spec.initial_conversion_price_yuan;
    let is_upward_reset_triggered = stock_to_initial_conv_ratio >= spec.upward_reset_trigger_ratio;
    let is_downward_reset_triggered =
        stock_to_initial_conv_ratio <= spec.downward_reset_trigger_ratio;
    let upward_cap_price = spec.initial_conversion_price_yuan * spec.upward_reset_cap_multiplier;
    let downward_floor_price =
        spec.initial_conversion_price_yuan * spec.downward_reset_floor_multiplier;
    let bidirectional_adjusted_conversion_price_yuan = if is_upward_reset_triggered {
        spec.current_ma20_stock_price_yuan
            .min(upward_cap_price)
            .max(spec.initial_conversion_price_yuan)
    } else if is_downward_reset_triggered {
        spec.current_ma20_stock_price_yuan
            .max(downward_floor_price)
            .min(spec.initial_conversion_price_yuan)
    } else {
        spec.initial_conversion_price_yuan
    };
    let post_adjustment_parity_yuan =
        (100.0 / bidirectional_adjusted_conversion_price_yuan) * spec.current_ma20_stock_price_yuan;
    let performance_shortfall_ratio = ((spec.committed_cumulative_net_profit_million_yuan
        - spec.realized_cumulative_net_profit_million_yuan)
        .max(0.0)
        / spec.committed_cumulative_net_profit_million_yuan)
        .clamp(0.0, 1.0);
    let required_earnout_compensation_million_yuan =
        performance_shortfall_ratio * spec.total_acquisition_consideration_million_yuan;
    let cancelled_targeted_cb_par_million_yuan = required_earnout_compensation_million_yuan
        .min(spec.vendor_held_targeted_cb_par_million_yuan);
    let surviving_vendor_cb_par_million_yuan =
        spec.vendor_held_targeted_cb_par_million_yuan - cancelled_targeted_cb_par_million_yuan;
    let report = CbTargetedMergerConvertibleClauseReport {
        is_upward_reset_triggered,
        is_downward_reset_triggered,
        bidirectional_adjusted_conversion_price_yuan,
        post_adjustment_parity_yuan,
        performance_shortfall_ratio,
        required_earnout_compensation_million_yuan,
        cancelled_targeted_cb_par_million_yuan,
        surviving_vendor_cb_par_million_yuan,
    };
    let values = [
        report.bidirectional_adjusted_conversion_price_yuan,
        report.post_adjustment_parity_yuan,
        report.performance_shortfall_ratio,
        report.required_earnout_compensation_million_yuan,
        report.cancelled_targeted_cb_par_million_yuan,
        report.surviving_vendor_cb_par_million_yuan,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "targeted merger convertible clause result is non-finite".into(),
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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

    let gross_additional_put_price_per_100 = 100.0 + spec.current_year_accrued_interest_per_100;
    let after_tax_additional_put_proceeds_per_100 = 100.0
        + spec.current_year_accrued_interest_per_100 * (1.0 - spec.interest_withholding_tax_rate);
    let unconditional_put_spread_per_100 =
        after_tax_additional_put_proceeds_per_100 - spec.secondary_market_dirty_price_per_100;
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
    let dedicated_capex_escrow_budget_million_yuan =
        spec.net_cb_proceeds_raised_million_yuan * (1.0 - spec.working_capital_replenishment_share);
    let capex_within_budget = spec.cumulative_capex_disbursed_million_yuan
        <= dedicated_capex_escrow_budget_million_yuan + 1e-9;
    let unspent_escrow_total_balance_million_yuan = (dedicated_capex_escrow_budget_million_yuan
        - spec.cumulative_capex_disbursed_million_yuan)
        .max(0.0);
    let diversions_within_balance = spec.temporary_working_capital_loan_from_escrow_million_yuan
        + spec.structured_deposit_cash_management_million_yuan
        <= unspent_escrow_total_balance_million_yuan + 1e-9;
    if !finite_and_bounded || !capex_within_budget || !diversions_within_balance {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb raised fund escrow burn rate spec".to_string(),
        ));
    }

    let immediately_recoverable_escrow_cash_million_yuan =
        (unspent_escrow_total_balance_million_yuan
            - spec.temporary_working_capital_loan_from_escrow_million_yuan)
            .max(0.0);
    let annual_escrow_cash_management_income_million_yuan =
        spec.structured_deposit_cash_management_million_yuan * spec.structured_deposit_annual_yield;
    let realized_capex_completion_ratio = spec.cumulative_capex_disbursed_million_yuan
        / dedicated_capex_escrow_budget_million_yuan.max(1.0);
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
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
    let after_tax_cb_interest_addback_million_yuan = spec.cb_liability_carrying_amount_million_yuan
        * spec.cb_effective_interest_rate_annual
        * (1.0 - spec.corporate_income_tax_rate);
    let potential_converted_shares_million =
        spec.outstanding_cb_par_million_yuan / spec.current_conversion_price_yuan;
    let incremental_cb_eps_yuan =
        after_tax_cb_interest_addback_million_yuan / potential_converted_shares_million;
    let is_cb_anti_dilutive_under_cas34 = incremental_cb_eps_yuan >= basic_eps_yuan;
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
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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

/// Restricted-share issuance, prospectus adjustment threshold, and a
/// caller-supplied first-year vesting expense weight. The CAS 11 cost is a
/// spot-minus-grant-price proxy, not a full grant-date fair-value valuation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEquityIncentiveUnlockAndAntiDilutionSpec {
    pub pre_grant_conversion_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub pre_grant_total_shares_million: f64,
    pub incentive_new_shares_granted_million: f64,
    pub incentive_grant_price_yuan: f64,
    pub first_year_vesting_amortization_weight: f64,
    pub pre_amortization_net_profit_million_yuan: f64,
    pub prospectus_min_adjustment_threshold_yuan: f64,
}

impl CbEquityIncentiveUnlockAndAntiDilutionSpec {
    /// Resolve live conversion and stock prices, then validate the grant terms.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_grant_total_shares_million: f64,
        incentive_new_shares_granted_million: f64,
        incentive_grant_price_yuan: f64,
        first_year_vesting_amortization_weight: f64,
        pre_amortization_net_profit_million_yuan: f64,
        prospectus_min_adjustment_threshold_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            pre_grant_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            current_stock_price_yuan: ctx.market.spot,
            pre_grant_total_shares_million,
            incentive_new_shares_granted_million,
            incentive_grant_price_yuan,
            first_year_vesting_amortization_weight,
            pre_amortization_net_profit_million_yuan,
            prospectus_min_adjustment_threshold_yuan,
        };
        if !cb_equity_incentive_unlock_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB equity incentive anti-dilution input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Rounded adjustment deferral, uncompensated parity, and vesting expense drag.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEquityIncentiveUnlockAndAntiDilutionReport {
    pub share_expansion_rate_k: f64,
    pub theoretical_unrounded_conversion_price_yuan: f64,
    pub theoretical_conversion_price_drop_yuan: f64,
    pub is_adjustment_deferred_by_threshold: bool,
    pub effective_applied_conversion_price_yuan: f64,
    pub uncompensated_parity_leakage_per_100_yuan: f64,
    pub total_cas11_share_based_payment_cost_million_yuan: f64,
    pub first_year_cas11_amortization_expense_million_yuan: f64,
    pub post_amortization_net_profit_million_yuan: f64,
    pub cas11_earnings_drag_pct: f64,
}

fn cb_equity_incentive_unlock_inputs_valid(
    spec: &CbEquityIncentiveUnlockAndAntiDilutionSpec,
) -> bool {
    let finite_fields = [
        spec.pre_grant_conversion_price_yuan,
        spec.current_stock_price_yuan,
        spec.pre_grant_total_shares_million,
        spec.incentive_new_shares_granted_million,
        spec.incentive_grant_price_yuan,
        spec.first_year_vesting_amortization_weight,
        spec.pre_amortization_net_profit_million_yuan,
        spec.prospectus_min_adjustment_threshold_yuan,
    ];
    all_finite(&finite_fields)
        && (0.0..=2_000.0).contains(&spec.pre_grant_conversion_price_yuan)
        && spec.pre_grant_conversion_price_yuan > 0.0
        && (0.0..=2_000.0).contains(&spec.current_stock_price_yuan)
        && spec.current_stock_price_yuan > 0.0
        && spec.pre_grant_total_shares_million > 0.0
        && spec.incentive_new_shares_granted_million > 0.0
        && spec.incentive_new_shares_granted_million <= spec.pre_grant_total_shares_million * 0.10
        && spec.incentive_grant_price_yuan > 0.0
        && spec.incentive_grant_price_yuan <= spec.current_stock_price_yuan
        && (0.0..=1.0).contains(&spec.first_year_vesting_amortization_weight)
        && spec.first_year_vesting_amortization_weight > 0.0
        && spec.pre_amortization_net_profit_million_yuan > 0.0
        && (0.0..=1.0).contains(&spec.prospectus_min_adjustment_threshold_yuan)
}

/// Evaluate the grant anti-dilution formula and the supplied CAS 11 expense
/// proxy. The adjustment threshold is an absolute yuan amount, not a ratio.
pub fn evaluate_cb_equity_incentive_unlock_and_anti_dilution(
    spec: &CbEquityIncentiveUnlockAndAntiDilutionSpec,
) -> Result<CbEquityIncentiveUnlockAndAntiDilutionReport, crate::errors::CcbError> {
    if !cb_equity_incentive_unlock_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB equity incentive anti-dilution input is invalid".into(),
        ));
    }
    let share_expansion_rate_k =
        spec.incentive_new_shares_granted_million / spec.pre_grant_total_shares_million;
    let theoretical_unrounded_conversion_price_yuan = (spec.pre_grant_conversion_price_yuan
        + spec.incentive_grant_price_yuan * share_expansion_rate_k)
        / (1.0 + share_expansion_rate_k);
    let theoretical_rounded_conversion_price_yuan =
        ((theoretical_unrounded_conversion_price_yuan * 100.0).round() / 100.0).max(0.01);
    let theoretical_conversion_price_drop_yuan =
        (spec.pre_grant_conversion_price_yuan - theoretical_rounded_conversion_price_yuan).max(0.0);
    let is_adjustment_deferred_by_threshold =
        theoretical_conversion_price_drop_yuan < spec.prospectus_min_adjustment_threshold_yuan;
    let effective_applied_conversion_price_yuan = if is_adjustment_deferred_by_threshold {
        spec.pre_grant_conversion_price_yuan
    } else {
        theoretical_rounded_conversion_price_yuan
    };
    let uncompensated_parity_leakage_per_100_yuan = 100.0
        * spec.current_stock_price_yuan
        * (1.0 / theoretical_rounded_conversion_price_yuan
            - 1.0 / effective_applied_conversion_price_yuan)
            .max(0.0);
    let total_cas11_share_based_payment_cost_million_yuan =
        (spec.current_stock_price_yuan - spec.incentive_grant_price_yuan).max(0.0)
            * spec.incentive_new_shares_granted_million;
    let first_year_cas11_amortization_expense_million_yuan =
        total_cas11_share_based_payment_cost_million_yuan
            * spec.first_year_vesting_amortization_weight;
    let post_amortization_net_profit_million_yuan = spec.pre_amortization_net_profit_million_yuan
        - first_year_cas11_amortization_expense_million_yuan;
    let cas11_earnings_drag_pct = first_year_cas11_amortization_expense_million_yuan
        / spec.pre_amortization_net_profit_million_yuan;
    let report = CbEquityIncentiveUnlockAndAntiDilutionReport {
        share_expansion_rate_k,
        theoretical_unrounded_conversion_price_yuan,
        theoretical_conversion_price_drop_yuan,
        is_adjustment_deferred_by_threshold,
        effective_applied_conversion_price_yuan,
        uncompensated_parity_leakage_per_100_yuan,
        total_cas11_share_based_payment_cost_million_yuan,
        first_year_cas11_amortization_expense_million_yuan,
        post_amortization_net_profit_million_yuan,
        cas11_earnings_drag_pct,
    };
    if [
        report.share_expansion_rate_k,
        report.theoretical_unrounded_conversion_price_yuan,
        report.theoretical_conversion_price_drop_yuan,
        report.effective_applied_conversion_price_yuan,
        report.uncompensated_parity_leakage_per_100_yuan,
        report.total_cas11_share_based_payment_cost_million_yuan,
        report.first_year_cas11_amortization_expense_million_yuan,
        report.post_amortization_net_profit_million_yuan,
        report.cas11_earnings_drag_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB equity incentive anti-dilution result is non-finite".into(),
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

/// Cash and bonus-share anti-dilution scenario with a caller-supplied contractual
/// floor and equity tax rate. Neither the floor nor tax treatment is inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCashDividendVsBonusShareAntiDilutionDivergenceSpec {
    pub pre_action_stock_price_yuan: f64,
    pub pre_action_conversion_price_yuan: f64,
    pub pre_action_cb_dirty_price_per_100: f64,
    pub cash_dividend_per_share_yuan: f64,
    pub bonus_and_transfer_shares_per_share: f64,
    pub statutory_conversion_price_floor_yuan: f64,
    pub cb_pass_through_ratio_to_parity_jump: f64,
    pub short_term_equity_dividend_tax_rate: f64,
    pub round_trip_cb_execution_cost_bps: f64,
}

impl CbCashDividendVsBonusShareAntiDilutionDivergenceSpec {
    /// Use current resolved conversion terms and the bridge's effective dirty quote.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cash_dividend_per_share_yuan: f64,
        bonus_and_transfer_shares_per_share: f64,
        statutory_conversion_price_floor_yuan: f64,
        cb_pass_through_ratio_to_parity_jump: f64,
        short_term_equity_dividend_tax_rate: f64,
        round_trip_cb_execution_cost_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let pre_action_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            pre_action_stock_price_yuan: ctx.market.spot,
            pre_action_conversion_price_yuan,
            pre_action_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            cash_dividend_per_share_yuan,
            bonus_and_transfer_shares_per_share,
            statutory_conversion_price_floor_yuan,
            cb_pass_through_ratio_to_parity_jump,
            short_term_equity_dividend_tax_rate,
            round_trip_cb_execution_cost_bps,
        };
        let _ = evaluate_cb_cash_dividend_vs_bonus_share_anti_dilution_divergence(&spec)?;
        Ok(spec)
    }
}

/// Parity and capture diagnostics after cent rounding and floor truncation.
/// Equity dividend tax drag is informational, not added to the CB capture edge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCashDividendVsBonusShareAntiDilutionDivergenceReport {
    pub theoretical_ex_action_stock_price_yuan: f64,
    pub unrounded_formula_conversion_price_yuan: f64,
    pub rounded_formula_conversion_price_yuan: f64,
    pub effective_post_action_conversion_price_yuan: f64,
    pub parity_neutral_theoretical_conversion_price_yuan: f64,
    pub pre_action_conversion_parity_per_100: f64,
    pub post_action_unfloored_conversion_parity_per_100: f64,
    pub post_action_effective_conversion_parity_per_100: f64,
    pub mechanical_cash_dividend_parity_jump_per_100: f64,
    pub floor_truncation_parity_leakage_per_100: f64,
    pub equity_holder_dividend_tax_drag_per_100_parity: f64,
    pub net_ex_dividend_cb_capture_edge_bps: f64,
    pub is_itm_cash_dividend_parity_boost_regime: bool,
    pub is_ex_dividend_rush_arbitrage_profitable: bool,
}

/// Compare additive cash and multiplicative share adjustments. Bonus-share parity
/// neutrality holds before rounding and a binding floor; neither the parity jump
/// nor assumed price pass-through guarantees an executable arbitrage.
pub fn evaluate_cb_cash_dividend_vs_bonus_share_anti_dilution_divergence(
    spec: &CbCashDividendVsBonusShareAntiDilutionDivergenceSpec,
) -> Result<CbCashDividendVsBonusShareAntiDilutionDivergenceReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.pre_action_stock_price_yuan,
        spec.pre_action_conversion_price_yuan,
        spec.pre_action_cb_dirty_price_per_100,
        spec.cash_dividend_per_share_yuan,
        spec.bonus_and_transfer_shares_per_share,
        spec.statutory_conversion_price_floor_yuan,
        spec.cb_pass_through_ratio_to_parity_jump,
        spec.short_term_equity_dividend_tax_rate,
        spec.round_trip_cb_execution_cost_bps,
    ];
    if !all_finite(&finite_fields)
        || !(spec.pre_action_stock_price_yuan > 0.5
            && spec.pre_action_stock_price_yuan <= 2_000.0
            && spec.pre_action_conversion_price_yuan > 0.5
            && spec.pre_action_conversion_price_yuan <= 2_000.0
            && spec.pre_action_cb_dirty_price_per_100 > 50.0
            && spec.pre_action_cb_dirty_price_per_100 <= 500.0
            && spec.cash_dividend_per_share_yuan >= 0.0
            && spec.cash_dividend_per_share_yuan < spec.pre_action_stock_price_yuan * 0.50
            && spec.cash_dividend_per_share_yuan < spec.pre_action_conversion_price_yuan * 0.80
            && (0.0..=3.0).contains(&spec.bonus_and_transfer_shares_per_share)
            && spec.cash_dividend_per_share_yuan + spec.bonus_and_transfer_shares_per_share > 0.0
            && (0.0..=2_000.0).contains(&spec.statutory_conversion_price_floor_yuan)
            && spec.statutory_conversion_price_floor_yuan <= spec.pre_action_conversion_price_yuan
            && (0.05..=1.0).contains(&spec.cb_pass_through_ratio_to_parity_jump)
            && (0.0..=0.30).contains(&spec.short_term_equity_dividend_tax_rate)
            && (0.0..=200.0).contains(&spec.round_trip_cb_execution_cost_bps))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB cash-dividend vs bonus-share anti-dilution input is invalid".into(),
        ));
    }
    let share_factor = 1.0 + spec.bonus_and_transfer_shares_per_share;
    let theoretical_ex_action_stock_price_yuan =
        (spec.pre_action_stock_price_yuan - spec.cash_dividend_per_share_yuan) / share_factor;
    let unrounded_formula_conversion_price_yuan =
        (spec.pre_action_conversion_price_yuan - spec.cash_dividend_per_share_yuan) / share_factor;
    let rounded_formula_conversion_price_yuan =
        ((unrounded_formula_conversion_price_yuan * 100.0).round() / 100.0).max(0.01);
    let effective_post_action_conversion_price_yuan =
        rounded_formula_conversion_price_yuan.max(spec.statutory_conversion_price_floor_yuan);
    let parity_neutral_theoretical_conversion_price_yuan = spec.pre_action_conversion_price_yuan
        * (theoretical_ex_action_stock_price_yuan / spec.pre_action_stock_price_yuan);
    let pre_action_conversion_parity_per_100 =
        100.0 * spec.pre_action_stock_price_yuan / spec.pre_action_conversion_price_yuan;
    let post_action_unfloored_conversion_parity_per_100 =
        100.0 * theoretical_ex_action_stock_price_yuan / rounded_formula_conversion_price_yuan;
    let post_action_effective_conversion_parity_per_100 = 100.0
        * theoretical_ex_action_stock_price_yuan
        / effective_post_action_conversion_price_yuan;
    let mechanical_cash_dividend_parity_jump_per_100 =
        post_action_effective_conversion_parity_per_100 - pre_action_conversion_parity_per_100;
    let floor_truncation_parity_leakage_per_100 = (post_action_unfloored_conversion_parity_per_100
        - post_action_effective_conversion_parity_per_100)
        .max(0.0);
    let equity_holder_dividend_tax_drag_per_100_parity = (100.0
        / spec.pre_action_conversion_price_yuan)
        * spec.cash_dividend_per_share_yuan
        * spec.short_term_equity_dividend_tax_rate;
    let expected_cb_price_uplift_per_100 =
        spec.cb_pass_through_ratio_to_parity_jump * mechanical_cash_dividend_parity_jump_per_100;
    let net_ex_dividend_cb_capture_edge_bps = 10_000.0
        * (expected_cb_price_uplift_per_100 / spec.pre_action_cb_dirty_price_per_100)
        - spec.round_trip_cb_execution_cost_bps;
    let is_itm_cash_dividend_parity_boost_regime = spec.cash_dividend_per_share_yuan > 0.0
        && spec.pre_action_stock_price_yuan > spec.pre_action_conversion_price_yuan
        && mechanical_cash_dividend_parity_jump_per_100 > 0.0;
    let is_ex_dividend_rush_arbitrage_profitable = net_ex_dividend_cb_capture_edge_bps > 0.0;
    let report = CbCashDividendVsBonusShareAntiDilutionDivergenceReport {
        theoretical_ex_action_stock_price_yuan,
        unrounded_formula_conversion_price_yuan,
        rounded_formula_conversion_price_yuan,
        effective_post_action_conversion_price_yuan,
        parity_neutral_theoretical_conversion_price_yuan,
        pre_action_conversion_parity_per_100,
        post_action_unfloored_conversion_parity_per_100,
        post_action_effective_conversion_parity_per_100,
        mechanical_cash_dividend_parity_jump_per_100,
        floor_truncation_parity_leakage_per_100,
        equity_holder_dividend_tax_drag_per_100_parity,
        net_ex_dividend_cb_capture_edge_bps,
        is_itm_cash_dividend_parity_boost_regime,
        is_ex_dividend_rush_arbitrage_profitable,
    };
    if [
        report.theoretical_ex_action_stock_price_yuan,
        report.unrounded_formula_conversion_price_yuan,
        report.rounded_formula_conversion_price_yuan,
        report.effective_post_action_conversion_price_yuan,
        report.parity_neutral_theoretical_conversion_price_yuan,
        report.pre_action_conversion_parity_per_100,
        report.post_action_unfloored_conversion_parity_per_100,
        report.post_action_effective_conversion_parity_per_100,
        report.mechanical_cash_dividend_parity_jump_per_100,
        report.floor_truncation_parity_leakage_per_100,
        report.equity_holder_dividend_tax_drag_per_100_parity,
        report.net_ex_dividend_cb_capture_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB cash-dividend vs bonus-share anti-dilution result is non-finite".into(),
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
    let gross_additional_put_payout_yuan =
        spec.additional_put_base_principal_yuan + spec.additional_put_accrued_interest_yuan;
    let net_after_tax_put_payout_yuan = spec.additional_put_base_principal_yuan
        + spec.additional_put_accrued_interest_yuan * (1.0 - spec.investor_coupon_tax_rate);
    let settlement_funding_drag_yuan = spec.pre_event_cb_dirty_price_yuan
        * spec.declaration_to_payout_funding_rate
        * (spec.total_settlement_cycle_days as f64 / 365.0);
    let direct_put_execution_net_profit_yuan = net_after_tax_put_payout_yuan
        - spec.pre_event_cb_dirty_price_yuan
        - settlement_funding_drag_yuan;
    let companion_reset_sweetener_net_profit_yuan = (spec.companion_reset_sweetener_cb_price_yuan
        - spec.pre_event_cb_dirty_price_yuan
        - settlement_funding_drag_yuan)
        .max(direct_put_execution_net_profit_yuan);
    let proposal_withdrawn_net_pnl_yuan = spec.proposal_withdrawn_fallback_price_yuan
        - spec.pre_event_cb_dirty_price_yuan
        - settlement_funding_drag_yuan;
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

/// Supplied restructuring payoffs and issuance terms, not inferred legal rights.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMergerAcqMajorAssetRestructuringPutAndConversionSpec {
    pub pre_restructuring_spot_price: f64,
    pub initial_conversion_price: f64,
    pub pre_restructuring_cb_dirty_price: f64,
    pub statutory_restructuring_put_price_yuan: f64,
    pub restructuring_share_issuance_price: f64,
    pub new_shares_to_existing_equity_ratio: f64,
    pub approved_fundamental_rerating_multiple: f64,
    pub terminated_fallback_price_multiple: f64,
    pub csrc_approval_probability: f64,
    pub deal_failure_cb_floor_price_yuan: f64,
    pub restructuring_review_duration_days: usize,
    pub annualized_funding_cost_rate: f64,
}

impl CbMergerAcqMajorAssetRestructuringPutAndConversionSpec {
    /// Use current spot, conversion price, effective dirty quote, and engine
    /// bond floor without clamping. Event rights and review terms are supplied,
    /// not inferred from a restructuring announcement.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        statutory_restructuring_put_price_yuan: f64,
        restructuring_share_issuance_price: f64,
        new_shares_to_existing_equity_ratio: f64,
        approved_fundamental_rerating_multiple: f64,
        terminated_fallback_price_multiple: f64,
        csrc_approval_probability: f64,
        restructuring_review_duration_days: usize,
        annualized_funding_cost_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            pre_restructuring_spot_price: ctx.market.spot,
            initial_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            pre_restructuring_cb_dirty_price: bridge.effective_dirty_price_per_100,
            statutory_restructuring_put_price_yuan,
            restructuring_share_issuance_price,
            new_shares_to_existing_equity_ratio,
            approved_fundamental_rerating_multiple,
            terminated_fallback_price_multiple,
            csrc_approval_probability,
            deal_failure_cb_floor_price_yuan: bridge.engine_bond_floor_per_100,
            restructuring_review_duration_days,
            annualized_funding_cost_rate,
        };
        evaluate_cb_merger_acq_major_asset_restructuring_put_and_conversion(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMergerAcqMajorAssetRestructuringPutAndConversionReport {
    pub post_restructuring_conversion_price: f64,
    pub conversion_price_anti_dilution_reduction_yuan: f64,
    pub approved_post_deal_stock_price: f64,
    pub approved_post_deal_conversion_parity: f64,
    pub approved_optimal_cb_exit_value_yuan: f64,
    pub terminated_post_deal_stock_price: f64,
    pub terminated_post_deal_conversion_parity: f64,
    pub terminated_cb_value_yuan: f64,
    pub probability_weighted_expected_cb_value_yuan: f64,
    pub review_period_funding_carry_cost_yuan: f64,
    pub net_restructuring_event_expected_return_pct: f64,
    pub restructuring_put_dominates_in_failure_state: bool,
}

/// Only approval receives the adjusted conversion price and put-valued exit.
/// The failure-state put flag is a comparison, not an added failure payoff floor.
pub fn evaluate_cb_merger_acq_major_asset_restructuring_put_and_conversion(
    spec: &CbMergerAcqMajorAssetRestructuringPutAndConversionSpec,
) -> Result<CbMergerAcqMajorAssetRestructuringPutAndConversionReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb merger acq major asset restructuring put and conversion spec".to_string(),
        )
    };
    if [
        spec.pre_restructuring_spot_price,
        spec.initial_conversion_price,
        spec.pre_restructuring_cb_dirty_price,
        spec.statutory_restructuring_put_price_yuan,
        spec.restructuring_share_issuance_price,
        spec.new_shares_to_existing_equity_ratio,
        spec.approved_fundamental_rerating_multiple,
        spec.terminated_fallback_price_multiple,
        spec.csrc_approval_probability,
        spec.deal_failure_cb_floor_price_yuan,
        spec.annualized_funding_cost_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.pre_restructuring_spot_price <= 0.0
        || spec.initial_conversion_price <= 0.0
        || spec.pre_restructuring_cb_dirty_price <= 0.0
        || spec.statutory_restructuring_put_price_yuan < 100.0
        || spec.restructuring_share_issuance_price <= 0.0
        || !(0.0..=2.0).contains(&spec.new_shares_to_existing_equity_ratio)
        || spec.approved_fundamental_rerating_multiple <= 0.2
        || spec.approved_fundamental_rerating_multiple > 5.0
        || spec.terminated_fallback_price_multiple <= 0.2
        || spec.terminated_fallback_price_multiple > 1.5
        || !(0.0..=1.0).contains(&spec.csrc_approval_probability)
        || spec.deal_failure_cb_floor_price_yuan <= 0.0
        || !(1..=365).contains(&spec.restructuring_review_duration_days)
        || !(0.0..=0.50).contains(&spec.annualized_funding_cost_rate)
    {
        return Err(invalid());
    }
    let raw_adj_conv_price = (spec.initial_conversion_price
        + spec.restructuring_share_issuance_price * spec.new_shares_to_existing_equity_ratio)
        / (1.0 + spec.new_shares_to_existing_equity_ratio);
    let post_restructuring_conversion_price = raw_adj_conv_price
        .min(spec.initial_conversion_price)
        .max(0.01);
    let conversion_price_anti_dilution_reduction_yuan =
        spec.initial_conversion_price - post_restructuring_conversion_price;
    let approved_post_deal_stock_price =
        spec.pre_restructuring_spot_price * spec.approved_fundamental_rerating_multiple;
    let approved_post_deal_conversion_parity =
        100.0 / post_restructuring_conversion_price * approved_post_deal_stock_price;
    let approved_optimal_cb_exit_value_yuan =
        approved_post_deal_conversion_parity.max(spec.statutory_restructuring_put_price_yuan);
    let terminated_post_deal_stock_price =
        spec.pre_restructuring_spot_price * spec.terminated_fallback_price_multiple;
    let terminated_post_deal_conversion_parity =
        100.0 / spec.initial_conversion_price * terminated_post_deal_stock_price;
    let terminated_cb_value_yuan =
        terminated_post_deal_conversion_parity.max(spec.deal_failure_cb_floor_price_yuan);
    let probability_weighted_expected_cb_value_yuan = spec.csrc_approval_probability
        * approved_optimal_cb_exit_value_yuan
        + (1.0 - spec.csrc_approval_probability) * terminated_cb_value_yuan;
    let review_period_funding_carry_cost_yuan = spec.pre_restructuring_cb_dirty_price
        * spec.annualized_funding_cost_rate
        * (spec.restructuring_review_duration_days as f64 / 365.0);
    let net_restructuring_event_expected_return_pct = (probability_weighted_expected_cb_value_yuan
        - spec.pre_restructuring_cb_dirty_price
        - review_period_funding_carry_cost_yuan)
        / spec.pre_restructuring_cb_dirty_price
        * 100.0;
    let restructuring_put_dominates_in_failure_state =
        spec.statutory_restructuring_put_price_yuan > terminated_cb_value_yuan;
    let report = CbMergerAcqMajorAssetRestructuringPutAndConversionReport {
        post_restructuring_conversion_price,
        conversion_price_anti_dilution_reduction_yuan,
        approved_post_deal_stock_price,
        approved_post_deal_conversion_parity,
        approved_optimal_cb_exit_value_yuan,
        terminated_post_deal_stock_price,
        terminated_post_deal_conversion_parity,
        terminated_cb_value_yuan,
        probability_weighted_expected_cb_value_yuan,
        review_period_funding_carry_cost_yuan,
        net_restructuring_event_expected_return_pct,
        restructuring_put_dominates_in_failure_state,
    };
    if [
        report.post_restructuring_conversion_price,
        report.conversion_price_anti_dilution_reduction_yuan,
        report.approved_post_deal_stock_price,
        report.approved_post_deal_conversion_parity,
        report.approved_optimal_cb_exit_value_yuan,
        report.terminated_post_deal_stock_price,
        report.terminated_post_deal_conversion_parity,
        report.terminated_cb_value_yuan,
        report.probability_weighted_expected_cb_value_yuan,
        report.review_period_funding_carry_cost_yuan,
        report.net_restructuring_event_expected_return_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied cash-dividend schedule and passive conversion-price adjustments.
/// Timing is measured from the start of a unit year; stock price is held fixed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbInterimDividendFrequencyIncreaseAndCumulativeResetVelocitySpec {
    pub face_value: f64,
    pub stock_price: f64,
    pub initial_conversion_price: f64,
    pub audited_bps_per_share: f64,
    pub scheduled_sub_dividends_per_share: Vec<f64>,
    pub ex_dividend_timing_fractions_of_year: Vec<f64>,
    pub conversion_price_floor: f64,
}

impl CbInterimDividendFrequencyIncreaseAndCumulativeResetVelocitySpec {
    /// Retain contract-face units and the conversion price resolved at valuation.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        audited_bps_per_share: f64,
        scheduled_sub_dividends_per_share: Vec<f64>,
        ex_dividend_timing_fractions_of_year: Vec<f64>,
        conversion_price_floor: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            face_value: ctx.contract.spec.spec.face_per_unit,
            stock_price: ctx.market.spot,
            initial_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            audited_bps_per_share,
            scheduled_sub_dividends_per_share,
            ex_dividend_timing_fractions_of_year,
            conversion_price_floor,
        };
        let _ = evaluate_cb_interim_dividend_frequency_increase_and_cumulative_reset_velocity(
            &candidate,
        )?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInterimDividendFrequencyIncreaseAndCumulativeResetVelocityReport {
    pub total_annual_dividend_per_share: f64,
    pub single_annual_lump_sum_conversion_price: f64,
    pub multi_frequency_final_conversion_price: f64,
    pub multi_step_rounding_drift_cny: f64,
    pub time_weighted_average_conversion_price: f64,
    pub time_weighted_parity_advancement_cny: f64,
    pub terminal_parity_uplift_cny: f64,
    pub effective_bps_floor_penetration_cny: f64,
    pub bypasses_pb_below_one_active_reset_lock: bool,
}

/// Compare sequential two-decimal passive resets with one year-end reset.
/// BPS penetration is a numerical diagnostic, not a legal reset eligibility test.
pub fn evaluate_cb_interim_dividend_frequency_increase_and_cumulative_reset_velocity(
    spec: &CbInterimDividendFrequencyIncreaseAndCumulativeResetVelocitySpec,
) -> Result<
    CbInterimDividendFrequencyIncreaseAndCumulativeResetVelocityReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB interim dividend frequency increase and cumulative reset velocity input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.face_value,
        spec.stock_price,
        spec.initial_conversion_price,
        spec.audited_bps_per_share,
        spec.conversion_price_floor,
    ]
    .iter()
    .chain(spec.scheduled_sub_dividends_per_share.iter())
    .chain(spec.ex_dividend_timing_fractions_of_year.iter())
    .all(|value| value.is_finite())
        && spec.face_value > 0.0
        && spec.stock_price > 0.0
        && spec.initial_conversion_price > 0.0
        && spec.audited_bps_per_share > 0.0
        && spec.conversion_price_floor > 0.0
        && spec.conversion_price_floor <= spec.initial_conversion_price
        && !spec.scheduled_sub_dividends_per_share.is_empty()
        && spec.scheduled_sub_dividends_per_share.len() <= 6
        && spec.scheduled_sub_dividends_per_share.len()
            == spec.ex_dividend_timing_fractions_of_year.len()
        && spec
            .scheduled_sub_dividends_per_share
            .iter()
            .all(|&d| d > 0.0)
        && spec.scheduled_sub_dividends_per_share.iter().sum::<f64>()
            < spec.initial_conversion_price * 0.5
        && spec
            .ex_dividend_timing_fractions_of_year
            .iter()
            .all(|&t| t > 0.0 && t <= 1.0)
        && spec
            .ex_dividend_timing_fractions_of_year
            .windows(2)
            .all(|w| w[0] < w[1]);
    if !valid {
        return Err(invalid());
    }
    let round_2dp = |x: f64| -> f64 { ((x + 1e-9) * 100.0).round() / 100.0 };
    let total_annual_dividend_per_share: f64 = spec.scheduled_sub_dividends_per_share.iter().sum();
    let single_annual_lump_sum_conversion_price =
        round_2dp(spec.initial_conversion_price - total_annual_dividend_per_share)
            .max(spec.conversion_price_floor);
    let mut p_curr = spec.initial_conversion_price;
    let mut t_prev = 0.0;
    let mut tw_conv_price_acc = 0.0;
    let mut tw_parity_acc = 0.0;
    for (&d_k, &t_k) in spec
        .scheduled_sub_dividends_per_share
        .iter()
        .zip(spec.ex_dividend_timing_fractions_of_year.iter())
    {
        let dt = t_k - t_prev;
        tw_conv_price_acc += p_curr * dt;
        tw_parity_acc += (spec.face_value / p_curr) * spec.stock_price * dt;
        p_curr = round_2dp(p_curr - d_k).max(spec.conversion_price_floor);
        t_prev = t_k;
    }
    let dt_rem = 1.0 - t_prev;
    tw_conv_price_acc += p_curr * dt_rem;
    tw_parity_acc += (spec.face_value / p_curr) * spec.stock_price * dt_rem;
    let multi_frequency_final_conversion_price = p_curr;
    let multi_step_rounding_drift_cny =
        multi_frequency_final_conversion_price - single_annual_lump_sum_conversion_price;
    let time_weighted_average_conversion_price = tw_conv_price_acc;
    let baseline_pre_year_end_parity =
        (spec.face_value / spec.initial_conversion_price) * spec.stock_price;
    let time_weighted_parity_advancement_cny =
        (tw_parity_acc - baseline_pre_year_end_parity).max(0.0);
    let terminal_parity_uplift_cny = (spec.face_value / multi_frequency_final_conversion_price
        - spec.face_value / spec.initial_conversion_price)
        * spec.stock_price;
    let effective_bps_floor_penetration_cny =
        (spec.audited_bps_per_share - multi_frequency_final_conversion_price).max(0.0);
    let bypasses_pb_below_one_active_reset_lock =
        multi_frequency_final_conversion_price < spec.audited_bps_per_share;
    let report = CbInterimDividendFrequencyIncreaseAndCumulativeResetVelocityReport {
        total_annual_dividend_per_share,
        single_annual_lump_sum_conversion_price,
        multi_frequency_final_conversion_price,
        multi_step_rounding_drift_cny,
        time_weighted_average_conversion_price,
        time_weighted_parity_advancement_cny,
        terminal_parity_uplift_cny,
        effective_bps_floor_penetration_cny,
        bypasses_pb_below_one_active_reset_lock,
    };
    if ![
        report.total_annual_dividend_per_share,
        report.single_annual_lump_sum_conversion_price,
        report.multi_frequency_final_conversion_price,
        report.multi_step_rounding_drift_cny,
        report.time_weighted_average_conversion_price,
        report.time_weighted_parity_advancement_cny,
        report.terminal_parity_uplift_cny,
        report.effective_bps_floor_penetration_cny,
    ]
    .iter()
    .all(|value| value.is_finite())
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
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
    let remaining_statutory_issuance_headroom_cny =
        (max_statutory_bond_balance_50pct_cny - spec.existing_bond_and_cb_balance_cny).max(0.0);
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

/// Cent-rounded anti-dilution and threshold carryover under the supplied terms.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAntiDilutionRoundingCumulativeDriftAndCarryoverSpec {
    pub initial_conversion_price_yuan: f64,
    pub pre_ex_date_stock_price_yuan: f64,
    pub pre_ex_date_cb_dirty_price_yuan: f64,
    pub cash_dividend_per_share_yuan: f64,
    pub bonus_and_transfer_shares_per_share: f64,
    pub prior_carried_over_unadjusted_deduction_yuan: f64,
    pub minimum_adjustment_threshold_fraction: f64,
    pub remaining_dividend_cycles_to_maturity: usize,
    pub round_trip_arbitrage_cost_bps: f64,
}

impl CbAntiDilutionRoundingCumulativeDriftAndCarryoverSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cash_dividend_per_share_yuan: f64,
        bonus_and_transfer_shares_per_share: f64,
        prior_carried_over_unadjusted_deduction_yuan: f64,
        minimum_adjustment_threshold_fraction: f64,
        remaining_dividend_cycles_to_maturity: usize,
        round_trip_arbitrage_cost_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let initial_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let spec = Self {
            initial_conversion_price_yuan,
            pre_ex_date_stock_price_yuan: ctx.market.spot.clamp(1.0, 500.0),
            pre_ex_date_cb_dirty_price_yuan: bridge
                .effective_dirty_price_per_100
                .clamp(50.0, 400.0),
            cash_dividend_per_share_yuan,
            bonus_and_transfer_shares_per_share,
            prior_carried_over_unadjusted_deduction_yuan,
            minimum_adjustment_threshold_fraction,
            remaining_dividend_cycles_to_maturity,
            round_trip_arbitrage_cost_bps,
        };
        let _ = evaluate_cb_anti_dilution_rounding_cumulative_drift_and_carryover(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAntiDilutionRoundingCumulativeDriftAndCarryoverReport {
    pub exact_unrounded_conversion_price_yuan: f64,
    pub relative_unrounded_adjustment_fraction: f64,
    pub adjustment_deferred_by_threshold: bool,
    pub effective_rounded_conversion_price_yuan: f64,
    pub newly_carried_over_deduction_yuan: f64,
    pub single_cycle_rounding_error_yuan: f64,
    pub cumulative_multi_year_rounding_drift_yuan: f64,
    pub pre_ex_date_conversion_ratio: f64,
    pub post_ex_date_conversion_ratio: f64,
    pub ex_dividend_stock_reference_price_yuan: f64,
    pub pre_ex_date_parity_yuan: f64,
    pub post_ex_date_parity_yuan: f64,
    pub overnight_parity_jump_yuan_per_100_par: f64,
    pub net_ex_dividend_jump_arb_return_bps: f64,
    pub ex_dividend_jump_arbitrage_attractive: bool,
}

/// Evaluate the supplied one-cycle scenario and linear repeated-rounding drift.
/// The jump return is a parity proxy, not an executable arbitrage guarantee.
pub fn evaluate_cb_anti_dilution_rounding_cumulative_drift_and_carryover(
    spec: &CbAntiDilutionRoundingCumulativeDriftAndCarryoverSpec,
) -> Result<CbAntiDilutionRoundingCumulativeDriftAndCarryoverReport, crate::errors::CcbError> {
    let d_eff =
        spec.cash_dividend_per_share_yuan + spec.prior_carried_over_unadjusted_deduction_yuan;
    let valid = [
        spec.initial_conversion_price_yuan,
        spec.pre_ex_date_stock_price_yuan,
        spec.pre_ex_date_cb_dirty_price_yuan,
        spec.cash_dividend_per_share_yuan,
        spec.bonus_and_transfer_shares_per_share,
        spec.prior_carried_over_unadjusted_deduction_yuan,
        spec.minimum_adjustment_threshold_fraction,
        spec.round_trip_arbitrage_cost_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=500.0).contains(&spec.initial_conversion_price_yuan)
        && (1.0..=500.0).contains(&spec.pre_ex_date_stock_price_yuan)
        && (50.0..=400.0).contains(&spec.pre_ex_date_cb_dirty_price_yuan)
        && (0.0..=50.0).contains(&spec.cash_dividend_per_share_yuan)
        && (0.0..=3.0).contains(&spec.bonus_and_transfer_shares_per_share)
        && spec.cash_dividend_per_share_yuan + spec.bonus_and_transfer_shares_per_share > 0.0
        && (0.0..=10.0).contains(&spec.prior_carried_over_unadjusted_deduction_yuan)
        && d_eff < spec.initial_conversion_price_yuan * 0.90
        && d_eff < spec.pre_ex_date_stock_price_yuan * 0.90
        && (0.0..=0.05).contains(&spec.minimum_adjustment_threshold_fraction)
        && (1..=6).contains(&spec.remaining_dividend_cycles_to_maturity)
        && (0.0..=300.0).contains(&spec.round_trip_arbitrage_cost_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb anti dilution rounding cumulative drift and carryover inputs".into(),
        ));
    }
    let f_share = 1.0 + spec.bonus_and_transfer_shares_per_share;
    let exact_unrounded_conversion_price_yuan =
        ((spec.initial_conversion_price_yuan - d_eff) / f_share).max(0.01);
    let relative_unrounded_adjustment_fraction =
        (spec.initial_conversion_price_yuan - exact_unrounded_conversion_price_yuan).abs()
            / spec.initial_conversion_price_yuan;
    let adjustment_deferred_by_threshold =
        relative_unrounded_adjustment_fraction < spec.minimum_adjustment_threshold_fraction;
    let round_cent = |x: f64| ((x * 100.0 + 0.5000000001).floor()) / 100.0;
    let (
        effective_rounded_conversion_price_yuan,
        newly_carried_over_deduction_yuan,
        single_cycle_rounding_error_yuan,
    ) = if adjustment_deferred_by_threshold {
        (
            spec.initial_conversion_price_yuan,
            spec.initial_conversion_price_yuan - exact_unrounded_conversion_price_yuan,
            0.0,
        )
    } else {
        let r = round_cent(exact_unrounded_conversion_price_yuan).max(0.01);
        (r, 0.0, r - exact_unrounded_conversion_price_yuan)
    };
    let cumulative_multi_year_rounding_drift_yuan =
        single_cycle_rounding_error_yuan * spec.remaining_dividend_cycles_to_maturity as f64;
    let pre_ex_date_conversion_ratio = 100.0 / spec.initial_conversion_price_yuan;
    let post_ex_date_conversion_ratio = 100.0 / effective_rounded_conversion_price_yuan;
    let ex_dividend_stock_reference_price_yuan = round_cent(
        (spec.pre_ex_date_stock_price_yuan - spec.cash_dividend_per_share_yuan) / f_share,
    )
    .max(0.01);
    let pre_ex_date_parity_yuan = pre_ex_date_conversion_ratio * spec.pre_ex_date_stock_price_yuan;
    let post_ex_date_parity_yuan =
        post_ex_date_conversion_ratio * ex_dividend_stock_reference_price_yuan;
    let overnight_parity_jump_yuan_per_100_par = post_ex_date_parity_yuan - pre_ex_date_parity_yuan;
    let net_ex_dividend_jump_arb_return_bps =
        (overnight_parity_jump_yuan_per_100_par / spec.pre_ex_date_cb_dirty_price_yuan) * 10_000.0
            - spec.round_trip_arbitrage_cost_bps;
    let ex_dividend_jump_arbitrage_attractive =
        net_ex_dividend_jump_arb_return_bps > 0.0 && !adjustment_deferred_by_threshold;
    let report = CbAntiDilutionRoundingCumulativeDriftAndCarryoverReport {
        exact_unrounded_conversion_price_yuan,
        relative_unrounded_adjustment_fraction,
        adjustment_deferred_by_threshold,
        effective_rounded_conversion_price_yuan,
        newly_carried_over_deduction_yuan,
        single_cycle_rounding_error_yuan,
        cumulative_multi_year_rounding_drift_yuan,
        pre_ex_date_conversion_ratio,
        post_ex_date_conversion_ratio,
        ex_dividend_stock_reference_price_yuan,
        pre_ex_date_parity_yuan,
        post_ex_date_parity_yuan,
        overnight_parity_jump_yuan_per_100_par,
        net_ex_dividend_jump_arb_return_bps,
        ex_dividend_jump_arbitrage_attractive,
    };
    if ![
        report.exact_unrounded_conversion_price_yuan,
        report.relative_unrounded_adjustment_fraction,
        report.effective_rounded_conversion_price_yuan,
        report.newly_carried_over_deduction_yuan,
        report.single_cycle_rounding_error_yuan,
        report.cumulative_multi_year_rounding_drift_yuan,
        report.pre_ex_date_conversion_ratio,
        report.post_ex_date_conversion_ratio,
        report.ex_dividend_stock_reference_price_yuan,
        report.pre_ex_date_parity_yuan,
        report.post_ex_date_parity_yuan,
        report.overnight_parity_jump_yuan_per_100_par,
        report.net_ex_dividend_jump_arb_return_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb anti dilution rounding cumulative drift and carryover report".into(),
        ));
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
    let max_bond_cap_headroom_million_yuan = (spec.statutory_bond_to_net_asset_cap_ratio
        * spec.latest_net_assets_million_yuan
        - spec.existing_cumulative_bond_balance_million_yuan)
        .max(0.0);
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

/// Supplied cumulative payout commitment and cash-dividend adjustment scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpecialCashDividendAndCumulativeDistributableProfitClauseSpec {
    pub pre_dividend_stock_price_yuan: f64,
    pub pre_dividend_conversion_price_yuan: f64,
    pub proposed_cash_dividend_per_share_yuan: f64,
    pub audited_net_asset_per_share_floor_yuan: f64,
    pub enforce_bps_floor_on_dividend_adjustment: bool,
    pub three_year_avg_annual_distributable_profit_million_yuan: f64,
    pub prior_two_year_cumulative_cash_dividends_million_yuan: f64,
    pub total_common_shares_million: f64,
    pub statutory_three_year_cumulative_payout_ratio_floor: f64,
    pub cb_conversion_option_delta: f64,
}

impl CbSpecialCashDividendAndCumulativeDistributableProfitClauseSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        proposed_cash_dividend_per_share_yuan: f64,
        audited_net_asset_per_share_floor_yuan: f64,
        enforce_bps_floor_on_dividend_adjustment: bool,
        three_year_avg_annual_distributable_profit_million_yuan: f64,
        prior_two_year_cumulative_cash_dividends_million_yuan: f64,
        total_common_shares_million: f64,
        statutory_three_year_cumulative_payout_ratio_floor: f64,
        cb_conversion_option_delta: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let pre_dividend_stock_price_yuan = ctx.market.spot.clamp(1.5, 500.0);
        let pre_dividend_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.5, 500.0);
        Ok(Self {
            pre_dividend_stock_price_yuan,
            pre_dividend_conversion_price_yuan,
            proposed_cash_dividend_per_share_yuan,
            audited_net_asset_per_share_floor_yuan,
            enforce_bps_floor_on_dividend_adjustment,
            three_year_avg_annual_distributable_profit_million_yuan,
            prior_two_year_cumulative_cash_dividends_million_yuan,
            total_common_shares_million,
            statutory_three_year_cumulative_payout_ratio_floor,
            cb_conversion_option_delta,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpecialCashDividendAndCumulativeDistributableProfitClauseReport {
    pub current_year_total_cash_dividend_million_yuan: f64,
    pub three_year_cumulative_cash_payout_ratio: f64,
    pub minimum_dividend_per_share_to_satisfy_three_year_clause_yuan: f64,
    pub theoretical_unrounded_ex_dividend_conversion_price_yuan: f64,
    pub cent_rounded_ex_dividend_conversion_price_yuan: f64,
    pub effective_ex_dividend_conversion_price_yuan: f64,
    pub pre_dividend_conversion_parity_per_100: f64,
    pub post_dividend_conversion_parity_per_100: f64,
    pub ex_dividend_parity_mechanical_jump_per_100: f64,
    pub bps_floor_blocked_conversion_price_cut_yuan: f64,
    pub expected_cb_price_jump_per_100: f64,
    pub satisfies_three_year_cumulative_dividend_commitment: bool,
}

/// Apply the supplied payout threshold, cent rounding and optional audited-BPS floor.
/// This is a contractual scenario, not a determination of refinancing eligibility.
pub fn evaluate_cb_special_cash_dividend_and_cumulative_distributable_profit_clause(
    spec: &CbSpecialCashDividendAndCumulativeDistributableProfitClauseSpec,
) -> Result<
    CbSpecialCashDividendAndCumulativeDistributableProfitClauseReport,
    crate::errors::CcbError,
> {
    let domains = [
        (spec.pre_dividend_stock_price_yuan, 1.0, 1_000.0),
        (spec.pre_dividend_conversion_price_yuan, 1.0, 1_000.0),
        (
            spec.proposed_cash_dividend_per_share_yuan,
            0.001,
            0.50 * spec
                .pre_dividend_stock_price_yuan
                .min(spec.pre_dividend_conversion_price_yuan),
        ),
        (spec.audited_net_asset_per_share_floor_yuan, 1.0, 500.0),
        (
            spec.three_year_avg_annual_distributable_profit_million_yuan,
            1.0,
            500_000.0,
        ),
        (
            spec.prior_two_year_cumulative_cash_dividends_million_yuan,
            0.0,
            500_000.0,
        ),
        (spec.total_common_shares_million, 10.0, 500_000.0),
        (
            spec.statutory_three_year_cumulative_payout_ratio_floor,
            0.10,
            1.00,
        ),
        (spec.cb_conversion_option_delta, 0.0, 1.0),
    ];
    if domains
        .iter()
        .any(|&(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cash-dividend commitment inputs are outside their finite domains".into(),
        ));
    }
    let current_year_total_cash_dividend_million_yuan =
        spec.proposed_cash_dividend_per_share_yuan * spec.total_common_shares_million;
    let three_year_cumulative_dividends = spec
        .prior_two_year_cumulative_cash_dividends_million_yuan
        + current_year_total_cash_dividend_million_yuan;
    let three_year_cumulative_cash_payout_ratio = three_year_cumulative_dividends
        / spec.three_year_avg_annual_distributable_profit_million_yuan;
    let required_three_year_dividend_million = spec
        .statutory_three_year_cumulative_payout_ratio_floor
        * spec.three_year_avg_annual_distributable_profit_million_yuan;
    let minimum_dividend_per_share_to_satisfy_three_year_clause_yuan =
        (required_three_year_dividend_million
            - spec.prior_two_year_cumulative_cash_dividends_million_yuan)
            .max(0.0)
            / spec.total_common_shares_million;
    let theoretical_unrounded_ex_dividend_conversion_price_yuan =
        (spec.pre_dividend_conversion_price_yuan - spec.proposed_cash_dividend_per_share_yuan)
            .max(1.0);
    let cent_rounded_ex_dividend_conversion_price_yuan =
        ((theoretical_unrounded_ex_dividend_conversion_price_yuan * 100.0).round() / 100.0)
            .max(1.0);
    let effective_ex_dividend_conversion_price_yuan =
        if spec.enforce_bps_floor_on_dividend_adjustment {
            cent_rounded_ex_dividend_conversion_price_yuan
                .max(spec.audited_net_asset_per_share_floor_yuan.max(1.0))
        } else {
            cent_rounded_ex_dividend_conversion_price_yuan
        };
    let bps_floor_blocked_conversion_price_cut_yuan = (effective_ex_dividend_conversion_price_yuan
        - cent_rounded_ex_dividend_conversion_price_yuan)
        .max(0.0);
    let pre_dividend_conversion_parity_per_100 =
        (100.0 / spec.pre_dividend_conversion_price_yuan) * spec.pre_dividend_stock_price_yuan;
    let ex_dividend_stock_price_yuan =
        (spec.pre_dividend_stock_price_yuan - spec.proposed_cash_dividend_per_share_yuan).max(0.01);
    let post_dividend_conversion_parity_per_100 =
        (100.0 / effective_ex_dividend_conversion_price_yuan) * ex_dividend_stock_price_yuan;
    let ex_dividend_parity_mechanical_jump_per_100 =
        post_dividend_conversion_parity_per_100 - pre_dividend_conversion_parity_per_100;
    let expected_cb_price_jump_per_100 =
        spec.cb_conversion_option_delta * ex_dividend_parity_mechanical_jump_per_100;
    let satisfies_three_year_cumulative_dividend_commitment =
        three_year_cumulative_cash_payout_ratio
            >= spec.statutory_three_year_cumulative_payout_ratio_floor;
    let report = CbSpecialCashDividendAndCumulativeDistributableProfitClauseReport {
        current_year_total_cash_dividend_million_yuan,
        three_year_cumulative_cash_payout_ratio,
        minimum_dividend_per_share_to_satisfy_three_year_clause_yuan,
        theoretical_unrounded_ex_dividend_conversion_price_yuan,
        cent_rounded_ex_dividend_conversion_price_yuan,
        effective_ex_dividend_conversion_price_yuan,
        pre_dividend_conversion_parity_per_100,
        post_dividend_conversion_parity_per_100,
        ex_dividend_parity_mechanical_jump_per_100,
        bps_floor_blocked_conversion_price_cut_yuan,
        expected_cb_price_jump_per_100,
        satisfies_three_year_cumulative_dividend_commitment,
    };
    if [
        report.current_year_total_cash_dividend_million_yuan,
        report.three_year_cumulative_cash_payout_ratio,
        report.minimum_dividend_per_share_to_satisfy_three_year_clause_yuan,
        report.theoretical_unrounded_ex_dividend_conversion_price_yuan,
        report.cent_rounded_ex_dividend_conversion_price_yuan,
        report.effective_ex_dividend_conversion_price_yuan,
        report.pre_dividend_conversion_parity_per_100,
        report.post_dividend_conversion_parity_per_100,
        report.ex_dividend_parity_mechanical_jump_per_100,
        report.bps_floor_blocked_conversion_price_cut_yuan,
        report.expected_cb_price_jump_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cash-dividend commitment result is non-finite".into(),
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
/// Capex completion below 50% is a risk proxy, not a legal put determination;
/// loan tenor, project IRR and bondholder approvals are not modeled inputs.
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

/// Supplied bonus-share, share-premium reserve-transfer and cash distribution.
/// Tax treatment is a scenario assumption, not a determination of holder status.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStockDividendBonusShareAndCapitalReserveTransferRoundingSpec {
    pub pre_ex_conversion_price_yuan: f64,
    pub cum_rights_stock_close_price_yuan: f64,
    pub cash_dividend_per_share_yuan: f64,
    pub bonus_shares_per_ten_shares: f64,
    pub capital_reserve_transfer_shares_per_ten_shares: f64,
    pub short_term_holder_dividend_tax_rate: f64,
}

impl CbStockDividendBonusShareAndCapitalReserveTransferRoundingSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cash_dividend_per_share_yuan: f64,
        bonus_shares_per_ten_shares: f64,
        capital_reserve_transfer_shares_per_ten_shares: f64,
        short_term_holder_dividend_tax_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let pre_ex_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.5, 500.0);
        let cum_rights_stock_close_price_yuan = ctx.market.spot.clamp(1.5, 500.0);
        Ok(Self {
            pre_ex_conversion_price_yuan,
            cum_rights_stock_close_price_yuan,
            cash_dividend_per_share_yuan,
            bonus_shares_per_ten_shares,
            capital_reserve_transfer_shares_per_ten_shares,
            short_term_holder_dividend_tax_rate,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStockDividendBonusShareAndCapitalReserveTransferRoundingReport {
    pub total_expansion_factor_one_plus_n: f64,
    pub exact_unrounded_post_ex_conversion_price_yuan: f64,
    pub prospectus_rounded_post_ex_conversion_price_yuan: f64,
    pub conversion_price_rounding_error_fen: f64,
    pub quoted_ex_rights_stock_reference_price_yuan: f64,
    pub pre_ex_conversion_parity_per_100: f64,
    pub post_ex_rounded_conversion_parity_per_100: f64,
    pub ex_date_parity_jump_from_rounding_per_100: f64,
    pub short_term_equity_holder_dividend_tax_per_share_yuan: f64,
    pub cb_holder_tax_shield_advantage_bps_of_stock: f64,
    pub is_rounding_favorable_to_cb_holder: bool,
}

/// Round both ex-date prices half-up to cents, with a RMB 1 conversion floor.
/// The reported parity jump also includes cash-dividend and price-floor effects;
/// it is not a pure rounding attribution or a guaranteed arbitrage profit.
pub fn evaluate_cb_stock_dividend_bonus_share_and_capital_reserve_transfer_rounding(
    spec: &CbStockDividendBonusShareAndCapitalReserveTransferRoundingSpec,
) -> Result<CbStockDividendBonusShareAndCapitalReserveTransferRoundingReport, crate::errors::CcbError>
{
    let domains = [
        (spec.pre_ex_conversion_price_yuan, 1.5, 500.0),
        (spec.cum_rights_stock_close_price_yuan, 1.5, 500.0),
        (spec.bonus_shares_per_ten_shares, 0.0, 20.0),
        (
            spec.capital_reserve_transfer_shares_per_ten_shares,
            0.0,
            20.0,
        ),
        (spec.short_term_holder_dividend_tax_rate, 0.0, 0.20),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
        || !spec.cash_dividend_per_share_yuan.is_finite()
        || spec.cash_dividend_per_share_yuan < 0.0
        || spec.cash_dividend_per_share_yuan >= 0.50 * spec.pre_ex_conversion_price_yuan
        || spec.cash_dividend_per_share_yuan >= 0.50 * spec.cum_rights_stock_close_price_yuan
        || spec.bonus_shares_per_ten_shares + spec.capital_reserve_transfer_shares_per_ten_shares
            < 0.5
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB stock dividend and capital reserve transfer rounding specification".into(),
        ));
    }
    let n_bonus = spec.bonus_shares_per_ten_shares / 10.0;
    let n_trans = spec.capital_reserve_transfer_shares_per_ten_shares / 10.0;
    let total_expansion_factor_one_plus_n = 1.0 + n_bonus + n_trans;
    let exact_unrounded_post_ex_conversion_price_yuan = (spec.pre_ex_conversion_price_yuan
        - spec.cash_dividend_per_share_yuan)
        / total_expansion_factor_one_plus_n;
    let prospectus_rounded_post_ex_conversion_price_yuan =
        ((exact_unrounded_post_ex_conversion_price_yuan * 100.0 + 0.5 + 1e-9).floor() / 100.0)
            .max(1.0);
    let conversion_price_rounding_error_fen = 100.0
        * (prospectus_rounded_post_ex_conversion_price_yuan
            - exact_unrounded_post_ex_conversion_price_yuan);
    let exact_ex_stock = (spec.cum_rights_stock_close_price_yuan
        - spec.cash_dividend_per_share_yuan)
        / total_expansion_factor_one_plus_n;
    let quoted_ex_rights_stock_reference_price_yuan =
        ((exact_ex_stock * 100.0 + 0.5 + 1e-9).floor() / 100.0).max(0.01);
    let pre_ex_conversion_parity_per_100 =
        (100.0 / spec.pre_ex_conversion_price_yuan) * spec.cum_rights_stock_close_price_yuan;
    let post_ex_rounded_conversion_parity_per_100 = (100.0
        / prospectus_rounded_post_ex_conversion_price_yuan)
        * quoted_ex_rights_stock_reference_price_yuan;
    let ex_date_parity_jump_from_rounding_per_100 =
        post_ex_rounded_conversion_parity_per_100 - pre_ex_conversion_parity_per_100;
    let short_term_equity_holder_dividend_tax_per_share_yuan = spec
        .short_term_holder_dividend_tax_rate
        * (spec.cash_dividend_per_share_yuan + 1.0 * n_bonus);
    let cb_holder_tax_shield_advantage_bps_of_stock = 10_000.0
        * short_term_equity_holder_dividend_tax_per_share_yuan
        / spec.cum_rights_stock_close_price_yuan;
    let is_rounding_favorable_to_cb_holder = prospectus_rounded_post_ex_conversion_price_yuan
        < exact_unrounded_post_ex_conversion_price_yuan;
    let report = CbStockDividendBonusShareAndCapitalReserveTransferRoundingReport {
        total_expansion_factor_one_plus_n,
        exact_unrounded_post_ex_conversion_price_yuan,
        prospectus_rounded_post_ex_conversion_price_yuan,
        conversion_price_rounding_error_fen,
        quoted_ex_rights_stock_reference_price_yuan,
        pre_ex_conversion_parity_per_100,
        post_ex_rounded_conversion_parity_per_100,
        ex_date_parity_jump_from_rounding_per_100,
        short_term_equity_holder_dividend_tax_per_share_yuan,
        cb_holder_tax_shield_advantage_bps_of_stock,
        is_rounding_favorable_to_cb_holder,
    };
    if [
        report.total_expansion_factor_one_plus_n,
        report.exact_unrounded_post_ex_conversion_price_yuan,
        report.prospectus_rounded_post_ex_conversion_price_yuan,
        report.conversion_price_rounding_error_fen,
        report.quoted_ex_rights_stock_reference_price_yuan,
        report.pre_ex_conversion_parity_per_100,
        report.post_ex_rounded_conversion_parity_per_100,
        report.ex_date_parity_jump_from_rounding_per_100,
        report.short_term_equity_holder_dividend_tax_per_share_yuan,
        report.cb_holder_tax_shield_advantage_bps_of_stock,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB stock dividend and capital reserve transfer rounding result is non-finite".into(),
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
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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

    let max_cumulative_bond_balance_million_yuan = spec.latest_audited_net_assets_million_yuan
        * spec.statutory_cumulative_bond_to_net_asset_cap_ratio;
    let net_asset_headroom_for_new_cb_million_yuan = (max_cumulative_bond_balance_million_yuan
        - spec.existing_counted_corporate_bond_balance_million_yuan)
        .max(0.0);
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

/// Targeted acquisition consideration, performance compensation and unlock assumptions.
/// The ratios are caller-supplied scenarios, not a determination of contractual duties.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaterialAssetRestructuringConsiderationAndMandatoryConversionResetSpec {
    pub current_cb_price_yuan: f64,
    pub pure_bond_floor_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub initial_conversion_price_yuan: f64,
    pub total_common_shares_million: f64,
    pub restructuring_cb_issue_size_million_yuan: f64,
    pub committed_cumulative_net_profit_million_yuan: f64,
    pub realized_cumulative_net_profit_million_yuan: f64,
    pub performance_compensation_share_ratio: f64,
    pub has_upward_conversion_reset_clause: bool,
    pub upward_reset_trigger_multiplier: f64,
    pub upcoming_unlock_tranche_fraction: f64,
    pub average_daily_cb_turnover_million_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaterialAssetRestructuringConsiderationAndMandatoryConversionResetReport {
    pub performance_fulfillment_ratio: f64,
    pub performance_shortfall_ratio: f64,
    pub mandatory_cb_forfeiture_compensation_million_yuan: f64,
    pub cancelled_compensation_shares_million: f64,
    pub passive_anti_dilution_adjusted_conversion_price_yuan: f64,
    pub upward_reset_capped_conversion_price_yuan: f64,
    pub effective_post_audit_conversion_value_yuan: f64,
    pub unlock_tranche_overhang_to_adv_days: f64,
    pub unlock_liquidity_discount_bps: f64,
    pub restructuring_adjusted_cb_fair_value_yuan: f64,
    pub performance_forfeiture_and_unlock_overhang_triggered: bool,
}

impl CbMaterialAssetRestructuringConsiderationAndMandatoryConversionResetSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_cb_price_yuan = bridge.effective_dirty_price_per_100.clamp(70.0, 240.0);
        let pure_bond_floor_yuan = bridge
            .engine_bond_floor_per_100
            .clamp(65.0, current_cb_price_yuan.min(125.0));
        let initial_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(2.0, 250.0);
        let current_stock_price_yuan = ctx.market.spot.clamp(1.5, 250.0);
        let restructuring_cb_issue_size_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(20.0, 5_000.0);
        let committed_cumulative_net_profit_million_yuan =
            (restructuring_cb_issue_size_million_yuan * 0.35).clamp(10.0, 2_000.0);
        let realized_cumulative_net_profit_million_yuan =
            (committed_cumulative_net_profit_million_yuan * 0.85).clamp(0.0, 3_000.0);
        let spec = Self {
            current_cb_price_yuan,
            pure_bond_floor_yuan,
            current_stock_price_yuan,
            initial_conversion_price_yuan,
            total_common_shares_million: 450.0,
            restructuring_cb_issue_size_million_yuan,
            committed_cumulative_net_profit_million_yuan,
            realized_cumulative_net_profit_million_yuan,
            performance_compensation_share_ratio: 0.08,
            has_upward_conversion_reset_clause: true,
            upward_reset_trigger_multiplier: 1.35,
            upcoming_unlock_tranche_fraction: 0.40,
            average_daily_cb_turnover_million_yuan: 25.0,
        };
        let _ =
            evaluate_cb_material_asset_restructuring_consideration_and_mandatory_conversion_reset(
                &spec,
            )?;
        Ok(spec)
    }
}

/// Apply forfeiture, passive share-cancellation adjustment, an optional upward
/// reset and a capped liquidity haircut, preserving the supplied bond floor.
pub fn evaluate_cb_material_asset_restructuring_consideration_and_mandatory_conversion_reset(
    spec: &CbMaterialAssetRestructuringConsiderationAndMandatoryConversionResetSpec,
) -> Result<
    CbMaterialAssetRestructuringConsiderationAndMandatoryConversionResetReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.current_cb_price_yuan,
        spec.pure_bond_floor_yuan,
        spec.current_stock_price_yuan,
        spec.initial_conversion_price_yuan,
        spec.total_common_shares_million,
        spec.restructuring_cb_issue_size_million_yuan,
        spec.committed_cumulative_net_profit_million_yuan,
        spec.realized_cumulative_net_profit_million_yuan,
        spec.performance_compensation_share_ratio,
        spec.upward_reset_trigger_multiplier,
        spec.upcoming_unlock_tranche_fraction,
        spec.average_daily_cb_turnover_million_yuan,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "all restructuring consideration CB inputs must be finite".into(),
        ));
    }
    if !(65.0..=260.0).contains(&spec.current_cb_price_yuan)
        || !(60.0..=130.0).contains(&spec.pure_bond_floor_yuan)
        || spec.pure_bond_floor_yuan > spec.current_cb_price_yuan + 20.0
        || !(1.0..=300.0).contains(&spec.current_stock_price_yuan)
        || !(1.0..=300.0).contains(&spec.initial_conversion_price_yuan)
        || !(20.0..=50_000.0).contains(&spec.total_common_shares_million)
        || !(10.0..=10_000.0).contains(&spec.restructuring_cb_issue_size_million_yuan)
        || !(5.0..=5_000.0).contains(&spec.committed_cumulative_net_profit_million_yuan)
        || !(-2_000.0..=10_000.0).contains(&spec.realized_cumulative_net_profit_million_yuan)
        || !(0.0..=0.35).contains(&spec.performance_compensation_share_ratio)
        || !(1.15..=2.00).contains(&spec.upward_reset_trigger_multiplier)
        || !(0.0..=1.0).contains(&spec.upcoming_unlock_tranche_fraction)
        || !(0.5..=2_000.0).contains(&spec.average_daily_cb_turnover_million_yuan)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "restructuring consideration CB inputs failed domain validation".into(),
        ));
    }

    let performance_fulfillment_ratio = (spec.realized_cumulative_net_profit_million_yuan
        / spec.committed_cumulative_net_profit_million_yuan)
        .clamp(-1.0, 2.5);
    let performance_shortfall_ratio = (1.0 - performance_fulfillment_ratio).clamp(0.0, 1.0);
    let mandatory_cb_forfeiture_compensation_million_yuan =
        spec.restructuring_cb_issue_size_million_yuan * performance_shortfall_ratio;
    let cancelled_compensation_shares_million = spec.total_common_shares_million
        * spec.performance_compensation_share_ratio
        * performance_shortfall_ratio;
    let share_change_ratio = (-cancelled_compensation_shares_million
        / spec.total_common_shares_million)
        .clamp(-0.35, 0.0);
    let passive_anti_dilution_adjusted_conversion_price_yuan =
        (spec.initial_conversion_price_yuan / (1.0 + share_change_ratio)).max(0.01);

    let upward_trigger_stock_price =
        spec.initial_conversion_price_yuan * spec.upward_reset_trigger_multiplier;
    let upward_reset_capped_conversion_price_yuan = if spec.has_upward_conversion_reset_clause
        && spec.current_stock_price_yuan > upward_trigger_stock_price
    {
        passive_anti_dilution_adjusted_conversion_price_yuan
            .max(spec.current_stock_price_yuan / spec.upward_reset_trigger_multiplier)
    } else {
        passive_anti_dilution_adjusted_conversion_price_yuan
    };

    let effective_post_audit_conversion_value_yuan =
        (100.0 / upward_reset_capped_conversion_price_yuan) * spec.current_stock_price_yuan;
    let surviving_cb_par_million_yuan = (spec.restructuring_cb_issue_size_million_yuan
        - mandatory_cb_forfeiture_compensation_million_yuan)
        .max(0.0);
    let unlock_tranche_overhang_to_adv_days = (surviving_cb_par_million_yuan
        * spec.upcoming_unlock_tranche_fraction)
        / spec.average_daily_cb_turnover_million_yuan;
    let unlock_liquidity_discount_bps = (unlock_tranche_overhang_to_adv_days * 28.0
        + performance_shortfall_ratio * 180.0)
        .clamp(0.0, 1_200.0);

    let embedded_option_spread = (spec.current_cb_price_yuan
        - (100.0 / spec.initial_conversion_price_yuan) * spec.current_stock_price_yuan)
        .max(0.0);
    let raw_fair_value = effective_post_audit_conversion_value_yuan + embedded_option_spread * 0.65;
    let restructuring_adjusted_cb_fair_value_yuan = (raw_fair_value
        * (1.0 - unlock_liquidity_discount_bps * 1e-4))
        .max(spec.pure_bond_floor_yuan);
    let performance_forfeiture_and_unlock_overhang_triggered =
        performance_shortfall_ratio >= 0.15 || unlock_tranche_overhang_to_adv_days >= 5.0;

    let report = CbMaterialAssetRestructuringConsiderationAndMandatoryConversionResetReport {
        performance_fulfillment_ratio,
        performance_shortfall_ratio,
        mandatory_cb_forfeiture_compensation_million_yuan,
        cancelled_compensation_shares_million,
        passive_anti_dilution_adjusted_conversion_price_yuan,
        upward_reset_capped_conversion_price_yuan,
        effective_post_audit_conversion_value_yuan,
        unlock_tranche_overhang_to_adv_days,
        unlock_liquidity_discount_bps,
        restructuring_adjusted_cb_fair_value_yuan,
        performance_forfeiture_and_unlock_overhang_triggered,
    };
    if [
        report.performance_fulfillment_ratio,
        report.performance_shortfall_ratio,
        report.mandatory_cb_forfeiture_compensation_million_yuan,
        report.cancelled_compensation_shares_million,
        report.passive_anti_dilution_adjusted_conversion_price_yuan,
        report.upward_reset_capped_conversion_price_yuan,
        report.effective_post_audit_conversion_value_yuan,
        report.unlock_tranche_overhang_to_adv_days,
        report.unlock_liquidity_discount_bps,
        report.restructuring_adjusted_cb_fair_value_yuan,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite output in evaluate_cb_material_asset_restructuring_consideration_and_mandatory_conversion_reset".into(),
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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

/// Restricted-stock vesting anti-dilution and management diluted-EPS scenario.
/// Prior carried shares enter the price adjustment only: they are already in
/// the pre-vesting share count used by the EPS calculation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEquityIncentiveVestingAntiDilutionAndResetTimingConflictSpec {
    pub current_conversion_price_yuan: f64,
    pub current_stock_spot_price_yuan: f64,
    pub pre_vesting_total_shares_million: f64,
    pub current_tranche_vested_shares_million: f64,
    pub prior_carried_forward_unadjusted_shares_million: f64,
    pub incentive_grant_or_exercise_price_yuan: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub forecast_annual_net_profit_million_yuan: f64,
    pub management_kpi_min_diluted_eps_yuan: f64,
}

impl CbEquityIncentiveVestingAntiDilutionAndResetTimingConflictSpec {
    /// Validate the unified bridge and retain observed spot and resolved
    /// conversion price. Outstanding principal is the million-yuan scenario
    /// proxy bounded to 10..=50,000; the evaluator rejects the open lower bound.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_vesting_total_shares_million: f64,
        current_tranche_vested_shares_million: f64,
        prior_carried_forward_unadjusted_shares_million: f64,
        incentive_grant_or_exercise_price_yuan: f64,
        forecast_annual_net_profit_million_yuan: f64,
        management_kpi_min_diluted_eps_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            current_stock_spot_price_yuan: ctx.market.spot,
            pre_vesting_total_shares_million,
            current_tranche_vested_shares_million,
            prior_carried_forward_unadjusted_shares_million,
            incentive_grant_or_exercise_price_yuan,
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 50_000.0),
            forecast_annual_net_profit_million_yuan,
            management_kpi_min_diluted_eps_yuan,
        };
        evaluate_cb_equity_incentive_vesting_anti_dilution_and_reset_timing_conflict(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEquityIncentiveVestingAntiDilutionAndResetTimingConflictReport {
    pub cumulative_share_expansion_rate_k: f64,
    pub unrounded_adjusted_conversion_price_yuan: f64,
    pub raw_conversion_price_reduction_yuan: f64,
    pub triggers_immediate_one_cent_adjustment: bool,
    pub effective_post_event_conversion_price_yuan: f64,
    pub next_carried_forward_shares_million: f64,
    pub passive_parity_uplift_per_100_yuan: f64,
    pub pro_forma_if_converted_eps_yuan: f64,
    pub management_kpi_floor_conversion_price_yuan: f64,
    pub is_voluntary_reset_blocked_by_management_kpi: bool,
}

/// Apply the supplied cent-rounded carryover convention and the capped KPI
/// conversion-price floor. The reset block is an incentive diagnostic, not a
/// legal prohibition; diluted EPS is an if-converted scenario without interest
/// add-back or an estimate of management's actual reset decision.
pub fn evaluate_cb_equity_incentive_vesting_anti_dilution_and_reset_timing_conflict(
    spec: &CbEquityIncentiveVestingAntiDilutionAndResetTimingConflictSpec,
) -> Result<CbEquityIncentiveVestingAntiDilutionAndResetTimingConflictReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB equity incentive vesting anti-dilution and reset timing conflict input is invalid"
                .into(),
        )
    };
    if [
        spec.current_conversion_price_yuan,
        spec.current_stock_spot_price_yuan,
        spec.pre_vesting_total_shares_million,
        spec.current_tranche_vested_shares_million,
        spec.prior_carried_forward_unadjusted_shares_million,
        spec.incentive_grant_or_exercise_price_yuan,
        spec.outstanding_cb_par_million_yuan,
        spec.forecast_annual_net_profit_million_yuan,
        spec.management_kpi_min_diluted_eps_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(spec.current_conversion_price_yuan > 1.0
            && spec.current_conversion_price_yuan <= 500.0)
        || !(spec.current_stock_spot_price_yuan > 1.0
            && spec.current_stock_spot_price_yuan <= 500.0)
        || !(spec.pre_vesting_total_shares_million > 10.0
            && spec.pre_vesting_total_shares_million <= 100_000.0)
        || !(spec.current_tranche_vested_shares_million > 0.0
            && spec.current_tranche_vested_shares_million
                <= 0.10 * spec.pre_vesting_total_shares_million)
        || !(0.0..=0.05 * spec.pre_vesting_total_shares_million)
            .contains(&spec.prior_carried_forward_unadjusted_shares_million)
        || !(spec.incentive_grant_or_exercise_price_yuan > 0.5
            && spec.incentive_grant_or_exercise_price_yuan <= spec.current_stock_spot_price_yuan)
        || !(spec.outstanding_cb_par_million_yuan > 10.0
            && spec.outstanding_cb_par_million_yuan <= 50_000.0)
        || !(spec.forecast_annual_net_profit_million_yuan > 0.0
            && spec.forecast_annual_net_profit_million_yuan <= 50_000.0)
        || !(spec.management_kpi_min_diluted_eps_yuan > 0.0
            && spec.management_kpi_min_diluted_eps_yuan <= 50.0)
    {
        return Err(invalid());
    }

    let total_event_shares = spec.current_tranche_vested_shares_million
        + spec.prior_carried_forward_unadjusted_shares_million;
    let cumulative_share_expansion_rate_k =
        total_event_shares / spec.pre_vesting_total_shares_million;
    let unrounded_adjusted_conversion_price_yuan = ((spec.current_conversion_price_yuan
        + spec.incentive_grant_or_exercise_price_yuan * cumulative_share_expansion_rate_k)
        / (1.0 + cumulative_share_expansion_rate_k))
        .min(spec.current_conversion_price_yuan);
    let raw_conversion_price_reduction_yuan =
        (spec.current_conversion_price_yuan - unrounded_adjusted_conversion_price_yuan).max(0.0);
    let rounded_candidate = (unrounded_adjusted_conversion_price_yuan * 100.0).round() / 100.0;
    let triggers_immediate_one_cent_adjustment =
        (spec.current_conversion_price_yuan - rounded_candidate) >= 0.01 - 1e-9;
    let effective_post_event_conversion_price_yuan = if triggers_immediate_one_cent_adjustment {
        rounded_candidate.max(1.0)
    } else {
        spec.current_conversion_price_yuan
    };
    let next_carried_forward_shares_million = if triggers_immediate_one_cent_adjustment {
        0.0
    } else {
        total_event_shares
    };
    let pre_parity =
        100.0 * spec.current_stock_spot_price_yuan / spec.current_conversion_price_yuan;
    let post_parity =
        100.0 * spec.current_stock_spot_price_yuan / effective_post_event_conversion_price_yuan;
    let passive_parity_uplift_per_100_yuan = (post_parity - pre_parity).max(0.0);
    let post_vesting_shares =
        spec.pre_vesting_total_shares_million + spec.current_tranche_vested_shares_million;
    let cb_converted_shares =
        spec.outstanding_cb_par_million_yuan / effective_post_event_conversion_price_yuan;
    let pro_forma_if_converted_eps_yuan =
        spec.forecast_annual_net_profit_million_yuan / (post_vesting_shares + cb_converted_shares);
    let max_allowable_total_shares_for_kpi =
        spec.forecast_annual_net_profit_million_yuan / spec.management_kpi_min_diluted_eps_yuan;
    let max_allowable_cb_shares =
        (max_allowable_total_shares_for_kpi - post_vesting_shares).max(1e-4);
    let management_kpi_floor_conversion_price_yuan =
        (spec.outstanding_cb_par_million_yuan / max_allowable_cb_shares).clamp(1.0, 5_000.0);
    let is_voluntary_reset_blocked_by_management_kpi = management_kpi_floor_conversion_price_yuan
        >= effective_post_event_conversion_price_yuan - 1e-9;
    let report = CbEquityIncentiveVestingAntiDilutionAndResetTimingConflictReport {
        cumulative_share_expansion_rate_k,
        unrounded_adjusted_conversion_price_yuan,
        raw_conversion_price_reduction_yuan,
        triggers_immediate_one_cent_adjustment,
        effective_post_event_conversion_price_yuan,
        next_carried_forward_shares_million,
        passive_parity_uplift_per_100_yuan,
        pro_forma_if_converted_eps_yuan,
        management_kpi_floor_conversion_price_yuan,
        is_voluntary_reset_blocked_by_management_kpi,
    };
    if [
        report.cumulative_share_expansion_rate_k,
        report.unrounded_adjusted_conversion_price_yuan,
        report.raw_conversion_price_reduction_yuan,
        report.effective_post_event_conversion_price_yuan,
        report.next_carried_forward_shares_million,
        report.passive_parity_uplift_per_100_yuan,
        report.pro_forma_if_converted_eps_yuan,
        report.management_kpi_floor_conversion_price_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Parametric make-whole share schedule for a supplied acquisition scenario.
/// The time/moneyness decay and parity cap approximate a contractual table;
/// they do not infer the issuer's actual fundamental-change entitlement.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMakeWholeFundamentalChangeAcquisitionConversionUpliftSpec {
    pub cb_market_price_100: f64,
    pub pre_announcement_stock_price: f64,
    pub acquisition_offer_stock_price: f64,
    pub base_conversion_price: f64,
    pub remaining_years_to_maturity: f64,
    pub original_maturity_years: f64,
    pub max_make_whole_additional_shares_per_100: f64,
    pub make_whole_cap_stock_price: f64,
    pub fundamental_change_put_price_100: f64,
    pub deal_completion_probability: f64,
    pub standalone_cb_fair_value_100: f64,
}

impl CbMakeWholeFundamentalChangeAcquisitionConversionUpliftSpec {
    /// Use the resolved dirty quote, spot, active conversion price and tenor.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        acquisition_offer_stock_price: f64,
        original_maturity_years: f64,
        max_make_whole_additional_shares_per_100: f64,
        make_whole_cap_stock_price: f64,
        fundamental_change_put_price_100: f64,
        deal_completion_probability: f64,
        standalone_cb_fair_value_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let remaining_years_to_maturity = bridge.remaining_maturity_years.clamp(0.05, 10.0);
        let spec = Self {
            cb_market_price_100: bridge.effective_dirty_price_per_100,
            pre_announcement_stock_price: ctx.market.spot,
            acquisition_offer_stock_price,
            base_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            remaining_years_to_maturity,
            original_maturity_years: original_maturity_years.max(remaining_years_to_maturity),
            max_make_whole_additional_shares_per_100,
            make_whole_cap_stock_price,
            fundamental_change_put_price_100,
            deal_completion_probability,
            standalone_cb_fair_value_100,
        };
        evaluate_cb_make_whole_fundamental_change_acquisition_conversion_uplift(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMakeWholeFundamentalChangeAcquisitionConversionUpliftReport {
    pub base_conversion_ratio_per_100: f64,
    pub time_decay_weight: f64,
    pub moneyness_decay_weight: f64,
    pub make_whole_additional_shares_per_100: f64,
    pub effective_adjusted_conversion_ratio_per_100: f64,
    pub effective_adjusted_conversion_price: f64,
    pub unadjusted_acquisition_parity_100: f64,
    pub make_whole_uplifted_parity_100: f64,
    pub make_whole_dollar_uplift_100: f64,
    pub optimal_fundamental_change_exit_value_100: f64,
    pub probability_weighted_expected_cb_value_100: f64,
    pub expected_event_arbitrage_spread_100: f64,
}

/// Evaluate capped additional shares and the probability-weighted event spread.
/// Pre-announcement spot is contextual; the offer price drives the share table.
pub fn evaluate_cb_make_whole_fundamental_change_acquisition_conversion_uplift(
    spec: &CbMakeWholeFundamentalChangeAcquisitionConversionUpliftSpec,
) -> Result<CbMakeWholeFundamentalChangeAcquisitionConversionUpliftReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "CB make-whole fundamental-change acquisition conversion uplift is invalid".into(),
        )
    };
    if [
        spec.cb_market_price_100,
        spec.pre_announcement_stock_price,
        spec.acquisition_offer_stock_price,
        spec.base_conversion_price,
        spec.remaining_years_to_maturity,
        spec.original_maturity_years,
        spec.max_make_whole_additional_shares_per_100,
        spec.make_whole_cap_stock_price,
        spec.fundamental_change_put_price_100,
        spec.deal_completion_probability,
        spec.standalone_cb_fair_value_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.cb_market_price_100 <= 0.0
        || spec.pre_announcement_stock_price <= 0.0
        || spec.acquisition_offer_stock_price <= 0.0
        || spec.base_conversion_price <= 0.0
        || !(0.0..=10.0).contains(&spec.remaining_years_to_maturity)
        || spec.remaining_years_to_maturity <= 0.0
        || spec.original_maturity_years < spec.remaining_years_to_maturity
        || spec.original_maturity_years > 10.0
        || spec.max_make_whole_additional_shares_per_100 < 0.0
        || spec.make_whole_cap_stock_price <= spec.base_conversion_price
        || spec.fundamental_change_put_price_100 <= 0.0
        || !(0.0..=1.0).contains(&spec.deal_completion_probability)
        || spec.standalone_cb_fair_value_100 <= 0.0
    {
        return Err(invalid());
    }

    let base_conversion_ratio_per_100 = 100.0 / spec.base_conversion_price;
    let time_decay_weight =
        (spec.remaining_years_to_maturity / spec.original_maturity_years).clamp(0.0, 1.0);
    let moneyness_decay_weight = if spec.acquisition_offer_stock_price < spec.base_conversion_price
        || spec.acquisition_offer_stock_price >= spec.make_whole_cap_stock_price
    {
        0.0
    } else {
        1.0 - (spec.acquisition_offer_stock_price - spec.base_conversion_price)
            / (spec.make_whole_cap_stock_price - spec.base_conversion_price)
    };
    let raw_additional =
        spec.max_make_whole_additional_shares_per_100 * time_decay_weight * moneyness_decay_weight;
    let cap_ratio = (100.0 * (spec.make_whole_cap_stock_price / spec.base_conversion_price))
        / spec.acquisition_offer_stock_price;
    let make_whole_additional_shares_per_100 =
        raw_additional.min((cap_ratio - base_conversion_ratio_per_100).max(0.0));
    let effective_adjusted_conversion_ratio_per_100 =
        base_conversion_ratio_per_100 + make_whole_additional_shares_per_100;
    let effective_adjusted_conversion_price = 100.0 / effective_adjusted_conversion_ratio_per_100;
    let unadjusted_acquisition_parity_100 =
        base_conversion_ratio_per_100 * spec.acquisition_offer_stock_price;
    let make_whole_uplifted_parity_100 =
        effective_adjusted_conversion_ratio_per_100 * spec.acquisition_offer_stock_price;
    let make_whole_dollar_uplift_100 =
        make_whole_uplifted_parity_100 - unadjusted_acquisition_parity_100;
    let optimal_fundamental_change_exit_value_100 =
        make_whole_uplifted_parity_100.max(spec.fundamental_change_put_price_100);
    let probability_weighted_expected_cb_value_100 = spec.deal_completion_probability
        * optimal_fundamental_change_exit_value_100
        + (1.0 - spec.deal_completion_probability) * spec.standalone_cb_fair_value_100;
    let expected_event_arbitrage_spread_100 =
        probability_weighted_expected_cb_value_100 - spec.cb_market_price_100;
    let report = CbMakeWholeFundamentalChangeAcquisitionConversionUpliftReport {
        base_conversion_ratio_per_100,
        time_decay_weight,
        moneyness_decay_weight,
        make_whole_additional_shares_per_100,
        effective_adjusted_conversion_ratio_per_100,
        effective_adjusted_conversion_price,
        unadjusted_acquisition_parity_100,
        make_whole_uplifted_parity_100,
        make_whole_dollar_uplift_100,
        optimal_fundamental_change_exit_value_100,
        probability_weighted_expected_cb_value_100,
        expected_event_arbitrage_spread_100,
    };
    if [
        report.base_conversion_ratio_per_100,
        report.time_decay_weight,
        report.moneyness_decay_weight,
        report.make_whole_additional_shares_per_100,
        report.effective_adjusted_conversion_ratio_per_100,
        report.effective_adjusted_conversion_price,
        report.unadjusted_acquisition_parity_100,
        report.make_whole_uplifted_parity_100,
        report.make_whole_dollar_uplift_100,
        report.optimal_fundamental_change_exit_value_100,
        report.probability_weighted_expected_cb_value_100,
        report.expected_event_arbitrage_spread_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
