//! Targeted merger convertibles, earnout clawbacks, major and material asset restructurings, subsidiary spin-offs, and make-whole fundamental-change uplift analytics.

use super::{cash_sum, decimal_product};
use crate::analytics::common::{all_finite, validated_bridge};
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use ql_math::scaled_math::mul_ratio;
use serde::{Deserialize, Serialize};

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
        let bridge = validated_bridge(ctx)?;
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

// A capped shortfall is a unit-width call spread. Reflect around 1/2 to
// preserve a small surviving balance when most bonds are cancelled.
fn earnout_fractions(
    commitment: f64,
    expected: f64,
    deviation: f64,
    multiplier: f64,
) -> (f64, f64) {
    let mean = mul_ratio(multiplier, commitment - expected, commitment);
    let volatility = mul_ratio(multiplier, deviation, commitment);
    let reflected = mean > 0.5;
    let small = if volatility > 1.0 {
        // For a narrow spread in standard deviations, integrate the digital
        // over [0,1] to avoid subtracting two nearly equal option prices.
        let z = (commitment - expected) / deviation;
        let rule = ql_math::quadrature::gauss_legendre(24);
        rule.nodes()
            .iter()
            .zip(rule.weights())
            .map(|(&x, &weight)| {
                let d = z - (0.5 + 0.5 * x) / volatility;
                0.5 * weight * ql_math::norm_cdf(if reflected { -d } else { d })
            })
            .sum()
    } else if mean.is_finite() {
        let f = if reflected {
            (1.0 - multiplier) + mul_ratio(multiplier, expected, commitment)
        } else {
            mean
        };
        let call = |strike| ql_vol::bachelier_price(f, strike, volatility, 1.0, 1.0, true);
        call(0.0) - call(1.0)
    } else {
        // An unrepresentably negative standardized mean has no positive tail.
        0.0
    };
    if reflected {
        (1.0 - small, small)
    } else {
        (small, 1.0 - small)
    }
}

/// The supplied benchmark is the 20-day pricing alternative. Profit is normal
/// in this scenario. Cancellation is capped at par in every outcome, while the
/// profit shortfall is uncapped. Zero compensation disables both exposures.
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

    let statutory_80pct_conversion_price_floor =
        decimal_product(0.80, spec.benchmark_20d_avg_stock_price);
    let satisfies_statutory_pricing_floor =
        spec.contracted_conversion_price >= statutory_80pct_conversion_price_floor;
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
        mul_ratio(100.0, call_per_share, spec.contracted_conversion_price);
    let put_atm_fraction = ql_math::erf(
        0.5 * spec.stock_volatility * spec.lockup_years.sqrt() * std::f64::consts::FRAC_1_SQRT_2,
    );
    let lockup_illiquidity_discount_fraction =
        (0.50 * put_atm_fraction * (spec.lockup_years / spec.maturity_years).sqrt())
            .clamp(0.0, 0.50);
    let lockup_adjusted_option_value_100 =
        unrestricted_embedded_call_value_100 * (1.0 - lockup_illiquidity_discount_fraction);
    let pre_clawback_fair_value_100 = spec.pure_bond_floor_100 + lockup_adjusted_option_value_100;

    let commitment = spec.committed_cumulative_net_profit_cny;
    let expected = spec.expected_realized_net_profit_cny;
    let deviation = spec.net_profit_standard_deviation_cny;
    let multiplier = spec.earnout_compensation_multiplier;
    let (
        earnout_shortfall_probability,
        expected_profit_shortfall_cny,
        (expected_cb_cancellation_clawback_fraction, surviving_fraction),
    ) = if multiplier == 0.0 {
        (0.0, 0.0, (0.0, 1.0))
    } else {
        (
            ql_math::norm_cdf((commitment - expected) / deviation),
            ql_vol::bachelier_price(expected, commitment, deviation, 1.0, 1.0, false),
            earnout_fractions(commitment, expected, deviation, multiplier),
        )
    };
    let earnout_clawback_haircut_100 =
        pre_clawback_fair_value_100 * expected_cb_cancellation_clawback_fraction;
    let net_targeted_cb_fair_value_100 = pre_clawback_fair_value_100 * surviving_fraction;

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
        let bridge = validated_bridge(ctx)?;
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
    let raw_adj_conv_price = crate::resolve::ex_rights_level(
        spec.initial_conversion_price,
        0.0,
        spec.new_shares_to_existing_equity_ratio,
        spec.restructuring_share_issuance_price,
        0.0,
    );
    let post_restructuring_conversion_price = raw_adj_conv_price
        .min(spec.initial_conversion_price)
        .max(0.01);
    let conversion_price_anti_dilution_reduction_yuan =
        spec.initial_conversion_price - post_restructuring_conversion_price;
    let approved_post_deal_stock_price =
        spec.pre_restructuring_spot_price * spec.approved_fundamental_rerating_multiple;
    let approved_post_deal_conversion_parity = mul_ratio(
        100.0,
        approved_post_deal_stock_price,
        post_restructuring_conversion_price,
    );
    let approved_optimal_cb_exit_value_yuan =
        approved_post_deal_conversion_parity.max(spec.statutory_restructuring_put_price_yuan);
    let terminated_post_deal_stock_price =
        spec.pre_restructuring_spot_price * spec.terminated_fallback_price_multiple;
    let terminated_post_deal_conversion_parity = mul_ratio(
        100.0,
        terminated_post_deal_stock_price,
        spec.initial_conversion_price,
    );
    let terminated_cb_value_yuan =
        terminated_post_deal_conversion_parity.max(spec.deal_failure_cb_floor_price_yuan);
    let probability_weighted_expected_cb_value_yuan = spec.csrc_approval_probability
        * approved_optimal_cb_exit_value_yuan
        + (1.0 - spec.csrc_approval_probability) * terminated_cb_value_yuan;
    let review_period_funding_carry_cost_yuan = spec.pre_restructuring_cb_dirty_price
        * spec.annualized_funding_cost_rate
        * (spec.restructuring_review_duration_days as f64 / 365.0);
    let net_restructuring_event_expected_return_pct = cash_sum([
        probability_weighted_expected_cb_value_yuan,
        -spec.pre_restructuring_cb_dirty_price,
        -review_period_funding_carry_cost_yuan,
    ]) / spec.pre_restructuring_cb_dirty_price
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
        let bridge = validated_bridge(ctx)?;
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
        let bridge = validated_bridge(ctx)?;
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
    let offer = spec.acquisition_offer_stock_price;
    let cap = spec.make_whole_cap_stock_price;
    let moneyness_decay_weight = if offer < spec.base_conversion_price || offer >= cap {
        0.0
    } else {
        (cap - offer) / (cap - spec.base_conversion_price)
    };
    let raw_additional = mul_ratio(
        spec.max_make_whole_additional_shares_per_100,
        spec.remaining_years_to_maturity,
        spec.original_maturity_years,
    ) * moneyness_decay_weight;
    let headroom = mul_ratio(base_conversion_ratio_per_100, (cap - offer).max(0.0), offer);
    let make_whole_additional_shares_per_100 = raw_additional.min(headroom);
    let effective_adjusted_conversion_ratio_per_100 =
        base_conversion_ratio_per_100 + make_whole_additional_shares_per_100;
    let effective_adjusted_conversion_price = 100.0 / effective_adjusted_conversion_ratio_per_100;
    let unadjusted_acquisition_parity_100 =
        base_conversion_ratio_per_100 * spec.acquisition_offer_stock_price;
    let make_whole_dollar_uplift_100 = make_whole_additional_shares_per_100 * offer;
    let make_whole_uplifted_parity_100 =
        unadjusted_acquisition_parity_100 + make_whole_dollar_uplift_100;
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
