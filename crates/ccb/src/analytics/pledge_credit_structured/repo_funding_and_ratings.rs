//! Exchange and CSDC repo haircuts, tri-party basket substitution, PBOC SFISF relending, rating-downgrade cascades, and supervision friction analytics.

use super::super::common::all_finite;
use super::super::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use ql_ad::ScaledJetCoeff;
use ql_math::scaled_math::{mul_ratio, scaled_exp, scaled_exp_m1, scaled_sqrt};
use serde::{Deserialize, Serialize};

// Selling a fraction of pledged inventory destroys the same fraction
// of remaining quota. Exhaust inventory if even a full sale cannot cure.
fn liquidation(shortfall: f64, inventory: f64, market_value: f64, quota: f64) -> f64 {
    let available = market_value - quota;
    if shortfall <= 0. {
        0.
    } else if shortfall >= available {
        inventory
    } else {
        mul_ratio(inventory, shortfall, available)
    }
}

/// Specification for Chinese convertible bond rating downgrade, CSDC repo
/// haircut, and forced de-leveraging impact. Supply published factors
/// as financing quota per unit of face, as defined in the SSE general
/// pledged repo guideline no. 2.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRepoDeleveragingSpec {
    /// Outstanding CB par amount (RMB, `> 0`).
    pub outstanding_par_rmb: f64,
    /// Fraction of outstanding par currently pledged in exchange repo.
    pub repo_pledged_par_share: f64,
    /// Pre-downgrade clean price per 100 par (`> 0`).
    pub initial_clean_price_100: f64,
    /// Pre-downgrade CSDC standard-bond conversion factor.
    pub initial_csdc_conversion_factor: f64,
    /// Post-downgrade CSDC standard-bond conversion factor (`0.0` if expelled).
    pub post_downgrade_csdc_conversion_factor: f64,
    /// Average repo utilization ratio of pledged accounts.
    pub pledged_account_utilization_ratio: f64,
    /// Fraction of margin shortfall met by external cash.
    pub external_cash_buffer_coverage_ratio: f64,
    /// Modified credit spread duration of the CB (years, `> 0`).
    pub credit_spread_duration: f64,
    /// Fundamental credit spread widening upon rating downgrade (bps).
    pub downgrade_credit_spread_widening_bps: f64,
    /// Average daily trading turnover before downgrade (RMB, `> 0`).
    pub average_daily_turnover_rmb: f64,
    /// Post-downgrade turnover contraction factor.
    pub post_downgrade_liquidity_retention: f64,
    /// Daily CB return volatility (`> 0`).
    pub daily_volatility: f64,
    /// Square-root market impact coefficient `Y`.
    pub impact_coeff: f64,
}

/// Report for Chinese convertible bond rating downgrade, CSDC repo haircut,
/// and forced de-leveraging impact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRepoDeleveragingReport {
    /// Pre-downgrade pledged market value (RMB).
    pub initial_pledged_market_value_rmb: f64,
    /// Pre-downgrade maximum repo borrowing capacity (RMB).
    pub initial_repo_borrowing_capacity_rmb: f64,
    /// Active repo debt outstanding across pledged accounts (RMB).
    pub active_repo_debt_rmb: f64,
    /// Fundamental clean price after credit spread widening.
    pub fundamental_post_downgrade_clean_price_100: f64,
    /// Post-downgrade repo borrowing capacity (RMB).
    pub post_downgrade_repo_capacity_rmb: f64,
    /// Aggregate repo collateral margin shortfall (RMB).
    pub aggregate_repo_margin_shortfall_rmb: f64,
    /// Gross sale at the post-credit mark, capped at pledged inventory
    /// (RMB). A funding deficiency may remain even after full liquidation.
    pub forced_deleveraging_sell_notional_rmb: f64,
    /// Fundamental credit-spread price drop (bps).
    pub fundamental_price_drop_bps: f64,
    /// Additional fire-sale market-impact price drop (bps).
    pub forced_deleveraging_impact_bps: f64,
    /// Equilibrium stressed clean price after widening and liquidation.
    pub equilibrium_stressed_clean_price_100: f64,
    /// Total peak-to-trough drawdown percentage.
    pub total_downgrade_drawdown_pct: f64,
}

/// Size liquidation at the fundamental mark after a rating downgrade.
/// Assume interim funding permits de-pledging before sale. Sale proceeds
/// repay debt while released face loses its financing quota. Apply the
/// resulting market impact once, with no second margin call.
pub fn evaluate_cb_repo_haircut_and_deleveraging_spiral(
    spec: &CbRepoDeleveragingSpec,
) -> Result<CbRepoDeleveragingReport, crate::errors::CbPricingError> {
    let finite = [
        spec.outstanding_par_rmb,
        spec.repo_pledged_par_share,
        spec.initial_clean_price_100,
        spec.initial_csdc_conversion_factor,
        spec.post_downgrade_csdc_conversion_factor,
        spec.pledged_account_utilization_ratio,
        spec.external_cash_buffer_coverage_ratio,
        spec.credit_spread_duration,
        spec.downgrade_credit_spread_widening_bps,
        spec.average_daily_turnover_rmb,
        spec.post_downgrade_liquidity_retention,
        spec.daily_volatility,
        spec.impact_coeff,
    ];
    if !all_finite(&finite) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "repo-deleveraging inputs must be finite".into(),
        ));
    }
    if spec.outstanding_par_rmb <= 0.0
        || !(0.0..=1.0).contains(&spec.repo_pledged_par_share)
        || spec.initial_clean_price_100 <= 0.0
        || !(0.0..=1.0).contains(&spec.initial_csdc_conversion_factor)
        || !(0.0..=1.0).contains(&spec.post_downgrade_csdc_conversion_factor)
        || spec.post_downgrade_csdc_conversion_factor > spec.initial_csdc_conversion_factor + 1e-12
        || !(0.0..=1.0).contains(&spec.pledged_account_utilization_ratio)
        || spec.pledged_account_utilization_ratio <= 0.0
        || !(0.0..=1.0).contains(&spec.external_cash_buffer_coverage_ratio)
        || spec.credit_spread_duration <= 0.0
        || spec.downgrade_credit_spread_widening_bps < 0.0
        || spec.average_daily_turnover_rmb <= 0.0
        || !(0.0..=1.0).contains(&spec.post_downgrade_liquidity_retention)
        || spec.post_downgrade_liquidity_retention <= 0.0
        || spec.daily_volatility <= 0.0
        || !(0.0..=5.0).contains(&spec.impact_coeff)
        || spec.impact_coeff <= 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "repo-deleveraging inputs are outside their domain".into(),
        ));
    }

    let wide = ScaledJetCoeff::from_f64;
    let pledged = wide(spec.outstanding_par_rmb) * spec.repo_pledged_par_share;
    let initial_value = pledged * spec.initial_clean_price_100 / 100.;
    let initial_pledged_market_value_rmb = initial_value.to_f64();
    let initial_repo_borrowing_capacity_rmb =
        (pledged * spec.initial_csdc_conversion_factor).to_f64();
    let active_repo_debt_rmb =
        initial_repo_borrowing_capacity_rmb * spec.pledged_account_utilization_ratio;
    let shock =
        -wide(spec.credit_spread_duration) * spec.downgrade_credit_spread_widening_bps / 10_000.;
    let factor = scaled_exp(shock);
    let fundamental_post_downgrade_clean_price_100 =
        (factor * spec.initial_clean_price_100).to_f64();
    let fundamental_price_drop_bps = (-scaled_exp_m1(shock) * 10_000.).to_f64();
    let post_downgrade_repo_capacity_rmb =
        (pledged * spec.post_downgrade_csdc_conversion_factor).to_f64();
    let aggregate_repo_margin_shortfall_rmb =
        (active_repo_debt_rmb - post_downgrade_repo_capacity_rmb).max(0.);
    let uncovered =
        aggregate_repo_margin_shortfall_rmb * (1. - spec.external_cash_buffer_coverage_ratio);
    let market_value = (initial_value * factor).to_f64();
    let forced_deleveraging_sell_notional_rmb = liquidation(
        uncovered,
        market_value,
        market_value,
        post_downgrade_repo_capacity_rmb,
    );
    let adv = wide(spec.average_daily_turnover_rmb) * spec.post_downgrade_liquidity_retention;
    let impact = scaled_sqrt(wide(forced_deleveraging_sell_notional_rmb) / adv)
        * spec.impact_coeff
        * spec.daily_volatility;
    let forced_deleveraging_impact_bps = (impact * 10_000.).to_f64();
    let equilibrium_stressed_clean_price_100 =
        (scaled_exp(shock - impact) * spec.initial_clean_price_100).to_f64();
    let total_downgrade_drawdown_pct = (-scaled_exp_m1(shock - impact)).to_f64();
    let report = CbRepoDeleveragingReport {
        initial_pledged_market_value_rmb,
        initial_repo_borrowing_capacity_rmb,
        active_repo_debt_rmb,
        fundamental_post_downgrade_clean_price_100,
        post_downgrade_repo_capacity_rmb,
        aggregate_repo_margin_shortfall_rmb,
        forced_deleveraging_sell_notional_rmb,
        fundamental_price_drop_bps,
        forced_deleveraging_impact_bps,
        equilibrium_stressed_clean_price_100,
        total_downgrade_drawdown_pct,
    };
    if [
        report.initial_pledged_market_value_rmb,
        report.initial_repo_borrowing_capacity_rmb,
        report.active_repo_debt_rmb,
        report.fundamental_post_downgrade_clean_price_100,
        report.post_downgrade_repo_capacity_rmb,
        report.aggregate_repo_margin_shortfall_rmb,
        report.forced_deleveraging_sell_notional_rmb,
        report.fundamental_price_drop_bps,
        report.forced_deleveraging_impact_bps,
        report.equilibrium_stressed_clean_price_100,
        report.total_downgrade_drawdown_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

/// Financing ratios are fractions of market value. For a face-based
/// factor use `100 * factor / price_per_100`. A sale assumes the position
/// can first be released from pledge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeRepoStandardBondHaircutSpec {
    pub cb_holding_par_million_yuan: f64,
    pub cb_clean_price_per_100: f64,
    pub cb_expected_annual_carry_yield_rate: f64,
    pub exchange_repo_financing_annual_rate: f64,
    pub initial_standard_bond_conversion_ratio: f64,
    pub shocked_standard_bond_conversion_ratio: f64,
    pub mandate_leverage_cap_multiplier: f64,
    pub utilization_fraction_of_standard_bond_quota: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeRepoStandardBondHaircutReport {
    pub initial_market_value_million_yuan: f64,
    pub initial_standard_bond_quota_million_yuan: f64,
    pub repo_borrowing_balance_million_yuan: f64,
    pub effective_portfolio_leverage_multiplier: f64,
    pub levered_net_annual_carry_yield_rate: f64,
    pub post_shock_standard_bond_quota_million_yuan: f64,
    pub standard_bond_deficit_shortfall_million_yuan: f64,
    pub forced_cb_liquidation_par_to_cure_deficit_million_yuan: f64,
    pub is_standard_bond_deficit_triggered: bool,
}

pub fn evaluate_cb_exchange_repo_standard_bond_conversion_ratio_and_haircut_shock(
    spec: &CbExchangeRepoStandardBondHaircutSpec,
) -> Result<CbExchangeRepoStandardBondHaircutReport, crate::errors::CcbError> {
    let finite_domain = spec.cb_holding_par_million_yuan.is_finite()
        && spec.cb_clean_price_per_100.is_finite()
        && spec.cb_expected_annual_carry_yield_rate.is_finite()
        && spec.exchange_repo_financing_annual_rate.is_finite()
        && spec.initial_standard_bond_conversion_ratio.is_finite()
        && spec.shocked_standard_bond_conversion_ratio.is_finite()
        && spec.mandate_leverage_cap_multiplier.is_finite()
        && spec.utilization_fraction_of_standard_bond_quota.is_finite()
        && spec.cb_holding_par_million_yuan > 1.0
        && spec.cb_holding_par_million_yuan <= 50_000.0
        && spec.cb_clean_price_per_100 > 70.0
        && spec.cb_clean_price_per_100 <= 250.0
        && (-0.05..=0.25).contains(&spec.cb_expected_annual_carry_yield_rate)
        && (0.005..=0.15).contains(&spec.exchange_repo_financing_annual_rate)
        && (0.10..=0.90).contains(&spec.initial_standard_bond_conversion_ratio)
        && (0.0..=spec.initial_standard_bond_conversion_ratio)
            .contains(&spec.shocked_standard_bond_conversion_ratio)
        && (1.0..=3.0).contains(&spec.mandate_leverage_cap_multiplier)
        && (0.10..=1.0).contains(&spec.utilization_fraction_of_standard_bond_quota);
    if !finite_domain {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB exchange-repo standard-bond haircut input is invalid".into(),
        ));
    }

    let initial_market_value_million_yuan =
        spec.cb_holding_par_million_yuan * (spec.cb_clean_price_per_100 / 100.0);
    let initial_standard_bond_quota_million_yuan =
        initial_market_value_million_yuan * spec.initial_standard_bond_conversion_ratio;
    let max_mandate_borrowing =
        initial_market_value_million_yuan * (1.0 - 1.0 / spec.mandate_leverage_cap_multiplier);
    let repo_borrowing_balance_million_yuan = (initial_standard_bond_quota_million_yuan
        * spec.utilization_fraction_of_standard_bond_quota)
        .min(max_mandate_borrowing);
    let net_equity_million_yuan =
        initial_market_value_million_yuan - repo_borrowing_balance_million_yuan;
    let effective_portfolio_leverage_multiplier =
        initial_market_value_million_yuan / net_equity_million_yuan;
    let levered_net_annual_carry_yield_rate = spec.cb_expected_annual_carry_yield_rate
        + (effective_portfolio_leverage_multiplier - 1.0)
            * (spec.cb_expected_annual_carry_yield_rate - spec.exchange_repo_financing_annual_rate);
    let post_shock_standard_bond_quota_million_yuan =
        initial_market_value_million_yuan * spec.shocked_standard_bond_conversion_ratio;
    let standard_bond_deficit_shortfall_million_yuan = (repo_borrowing_balance_million_yuan
        - post_shock_standard_bond_quota_million_yuan)
        .max(0.0);
    let forced_cb_liquidation_par_to_cure_deficit_million_yuan = liquidation(
        standard_bond_deficit_shortfall_million_yuan,
        spec.cb_holding_par_million_yuan,
        initial_market_value_million_yuan,
        post_shock_standard_bond_quota_million_yuan,
    );
    let is_standard_bond_deficit_triggered = standard_bond_deficit_shortfall_million_yuan > 0.0;

    let report = CbExchangeRepoStandardBondHaircutReport {
        initial_market_value_million_yuan,
        initial_standard_bond_quota_million_yuan,
        repo_borrowing_balance_million_yuan,
        effective_portfolio_leverage_multiplier,
        levered_net_annual_carry_yield_rate,
        post_shock_standard_bond_quota_million_yuan,
        standard_bond_deficit_shortfall_million_yuan,
        forced_cb_liquidation_par_to_cure_deficit_million_yuan,
        is_standard_bond_deficit_triggered,
    };
    let numeric_fields = [
        report.initial_market_value_million_yuan,
        report.initial_standard_bond_quota_million_yuan,
        report.repo_borrowing_balance_million_yuan,
        report.effective_portfolio_leverage_multiplier,
        report.levered_net_annual_carry_yield_rate,
        report.post_shock_standard_bond_quota_million_yuan,
        report.standard_bond_deficit_shortfall_million_yuan,
        report.forced_cb_liquidation_par_to_cure_deficit_million_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB exchange-repo standard-bond haircut result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRatingDowngradeForcedSellingSpec {
    pub pre_downgrade_cb_price_yuan: f64,
    pub pre_downgrade_pure_bond_floor_yuan: f64,
    pub bond_effective_duration_years: f64,
    pub fundamental_credit_spread_widening_bps: f64,
    pub outstanding_par_million_yuan: f64,
    pub restricted_mandate_holding_fraction: f64,
    pub repo_pledged_leverage_unwind_fraction: f64,
    pub compliance_liquidation_window_days: usize,
    pub average_daily_turnover_million_yuan: f64,
    pub liquidity_impact_bps_per_ten_pct_adv: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRatingDowngradeForcedSellingReport {
    pub post_downgrade_fundamental_bond_floor_yuan: f64,
    pub fundamental_credit_drawdown_bps: f64,
    pub total_forced_selling_par_million_yuan: f64,
    pub daily_forced_selling_to_adv_ratio: f64,
    pub transient_liquidity_overshoot_bps: f64,
    pub stressed_trough_cb_price_yuan: f64,
    pub total_peak_to_trough_drawdown_bps: f64,
    pub post_liquidation_mean_reversion_upside_bps: f64,
}

pub fn evaluate_cb_rating_downgrade_repo_ineligibility_and_forced_selling_cliff(
    spec: &CbRatingDowngradeForcedSellingSpec,
) -> Result<CbRatingDowngradeForcedSellingReport, crate::errors::CcbError> {
    let valid = spec.pre_downgrade_cb_price_yuan.is_finite()
        && spec.pre_downgrade_pure_bond_floor_yuan.is_finite()
        && spec.bond_effective_duration_years.is_finite()
        && spec.fundamental_credit_spread_widening_bps.is_finite()
        && spec.outstanding_par_million_yuan.is_finite()
        && spec.restricted_mandate_holding_fraction.is_finite()
        && spec.repo_pledged_leverage_unwind_fraction.is_finite()
        && spec.average_daily_turnover_million_yuan.is_finite()
        && spec.liquidity_impact_bps_per_ten_pct_adv.is_finite()
        && (60.0..=200.0).contains(&spec.pre_downgrade_cb_price_yuan)
        && (50.0..=120.0).contains(&spec.pre_downgrade_pure_bond_floor_yuan)
        && spec.pre_downgrade_pure_bond_floor_yuan <= spec.pre_downgrade_cb_price_yuan
        && (0.25..=6.0).contains(&spec.bond_effective_duration_years)
        && (10.0..=1_500.0).contains(&spec.fundamental_credit_spread_widening_bps)
        && spec.outstanding_par_million_yuan >= 10.0
        && spec.outstanding_par_million_yuan <= 50_000.0
        && (0.0..=0.90).contains(&spec.restricted_mandate_holding_fraction)
        && (0.0..=0.50).contains(&spec.repo_pledged_leverage_unwind_fraction)
        && spec.restricted_mandate_holding_fraction + spec.repo_pledged_leverage_unwind_fraction
            <= 0.95
        && (1..=30).contains(&spec.compliance_liquidation_window_days)
        && spec.average_daily_turnover_million_yuan >= 1.0
        && spec.average_daily_turnover_million_yuan <= 10_000.0
        && (1.0..=300.0).contains(&spec.liquidity_impact_bps_per_ten_pct_adv);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB rating-downgrade forced-selling input is invalid".into(),
        ));
    }

    let floor_drop_fraction = (spec.bond_effective_duration_years
        * (spec.fundamental_credit_spread_widening_bps / 10_000.0))
        .min(0.60);
    let post_downgrade_fundamental_bond_floor_yuan =
        spec.pre_downgrade_pure_bond_floor_yuan * (1.0 - floor_drop_fraction);
    let fundamental_floor_loss_yuan =
        spec.pre_downgrade_pure_bond_floor_yuan - post_downgrade_fundamental_bond_floor_yuan;
    let fundamental_credit_drawdown_bps =
        10_000.0 * fundamental_floor_loss_yuan / spec.pre_downgrade_cb_price_yuan;
    let total_forced_selling_par_million_yuan = spec.outstanding_par_million_yuan
        * (spec.restricted_mandate_holding_fraction + spec.repo_pledged_leverage_unwind_fraction);
    let daily_forced_selling_mv = (total_forced_selling_par_million_yuan
        * (spec.pre_downgrade_cb_price_yuan / 100.0))
        / spec.compliance_liquidation_window_days as f64;
    let daily_forced_selling_to_adv_ratio =
        daily_forced_selling_mv / spec.average_daily_turnover_million_yuan;
    let transient_liquidity_overshoot_bps =
        (daily_forced_selling_to_adv_ratio / 0.10) * spec.liquidity_impact_bps_per_ten_pct_adv;
    let total_peak_to_trough_drawdown_bps =
        (fundamental_credit_drawdown_bps + transient_liquidity_overshoot_bps).min(8_000.0);
    let stressed_trough_cb_price_yuan =
        spec.pre_downgrade_cb_price_yuan * (1.0 - total_peak_to_trough_drawdown_bps / 10_000.0);
    let fundamental_fair_cb_price = (spec.pre_downgrade_cb_price_yuan
        - fundamental_floor_loss_yuan)
        .max(post_downgrade_fundamental_bond_floor_yuan);
    let post_liquidation_mean_reversion_upside_bps = 10_000.0
        * ((fundamental_fair_cb_price - stressed_trough_cb_price_yuan)
            / stressed_trough_cb_price_yuan)
            .max(0.0);
    let report = CbRatingDowngradeForcedSellingReport {
        post_downgrade_fundamental_bond_floor_yuan,
        fundamental_credit_drawdown_bps,
        total_forced_selling_par_million_yuan,
        daily_forced_selling_to_adv_ratio,
        transient_liquidity_overshoot_bps,
        stressed_trough_cb_price_yuan,
        total_peak_to_trough_drawdown_bps,
        post_liquidation_mean_reversion_upside_bps,
    };
    let numeric_fields = [
        report.post_downgrade_fundamental_bond_floor_yuan,
        report.fundamental_credit_drawdown_bps,
        report.total_forced_selling_par_million_yuan,
        report.daily_forced_selling_to_adv_ratio,
        report.transient_liquidity_overshoot_bps,
        report.stressed_trough_cb_price_yuan,
        report.total_peak_to_trough_drawdown_bps,
        report.post_liquidation_mean_reversion_upside_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB rating-downgrade forced-selling result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Financing ratios are fractions of market value. For a face-based
/// factor use `100 * factor / price_per_100`. A sale assumes the position
/// can first be released from pledge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCsdcStandardBondRepoHaircutSpec {
    pub held_cb_par_million_yuan: f64,
    pub pre_shock_cb_price_yuan: f64,
    pub post_shock_cb_price_yuan: f64,
    pub pre_shock_csdc_conversion_factor: f64,
    pub post_shock_csdc_conversion_factor: f64,
    pub outstanding_repo_borrowing_million_yuan: f64,
    pub available_cash_margin_buffer_million_yuan: f64,
    pub daily_market_turnover_million_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCsdcStandardBondRepoHaircutReport {
    pub pre_shock_standard_bond_quota_million_yuan: f64,
    pub post_shock_standard_bond_quota_million_yuan: f64,
    pub standard_bond_collateral_deficit_million_yuan: f64,
    pub unbuffered_margin_shortfall_million_yuan: f64,
    /// Gross sale capped at the post-shock market value. Any residual
    /// deficit still requires outside support.
    pub forced_cb_liquidation_market_value_million_yuan: f64,
    pub liquidation_share_of_daily_turnover: f64,
    pub estimated_fire_sale_price_impact_bps: f64,
    pub is_forced_deleveraging_triggered: bool,
}

pub fn evaluate_cb_csdc_standard_bond_repo_haircut_and_deleveraging(
    spec: &CbCsdcStandardBondRepoHaircutSpec,
) -> Result<CbCsdcStandardBondRepoHaircutReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.held_cb_par_million_yuan,
        spec.pre_shock_cb_price_yuan,
        spec.post_shock_cb_price_yuan,
        spec.pre_shock_csdc_conversion_factor,
        spec.post_shock_csdc_conversion_factor,
        spec.outstanding_repo_borrowing_million_yuan,
        spec.available_cash_margin_buffer_million_yuan,
        spec.daily_market_turnover_million_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (1.0..=5000.0).contains(&spec.held_cb_par_million_yuan)
        && (70.0..=250.0).contains(&spec.pre_shock_cb_price_yuan)
        && (60.0..=250.0).contains(&spec.post_shock_cb_price_yuan)
        && (0.0..=0.90).contains(&spec.pre_shock_csdc_conversion_factor)
        && (0.0..=0.90).contains(&spec.post_shock_csdc_conversion_factor)
        && spec.post_shock_csdc_conversion_factor <= spec.pre_shock_csdc_conversion_factor + 1e-12
        && (0.0..=4500.0).contains(&spec.outstanding_repo_borrowing_million_yuan)
        && (0.0..=1000.0).contains(&spec.available_cash_margin_buffer_million_yuan)
        && (5.0..=10_000.0).contains(&spec.daily_market_turnover_million_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB CSDC standard-bond repo haircut input is invalid".into(),
        ));
    }

    let pre_shock_standard_bond_quota_million_yuan = spec.held_cb_par_million_yuan
        * (spec.pre_shock_cb_price_yuan / 100.0)
        * spec.pre_shock_csdc_conversion_factor;
    let post_market_value = spec.held_cb_par_million_yuan * (spec.post_shock_cb_price_yuan / 100.);
    let post_shock_standard_bond_quota_million_yuan =
        post_market_value * spec.post_shock_csdc_conversion_factor;
    let standard_bond_collateral_deficit_million_yuan = (spec
        .outstanding_repo_borrowing_million_yuan
        - post_shock_standard_bond_quota_million_yuan)
        .max(0.0);
    let unbuffered_margin_shortfall_million_yuan = (standard_bond_collateral_deficit_million_yuan
        - spec.available_cash_margin_buffer_million_yuan)
        .max(0.0);
    let forced_cb_liquidation_market_value_million_yuan = liquidation(
        unbuffered_margin_shortfall_million_yuan,
        post_market_value,
        post_market_value,
        post_shock_standard_bond_quota_million_yuan,
    );
    let liquidation_share_of_daily_turnover =
        forced_cb_liquidation_market_value_million_yuan / spec.daily_market_turnover_million_yuan;
    let estimated_fire_sale_price_impact_bps = 150.0 * liquidation_share_of_daily_turnover.sqrt();
    let is_forced_deleveraging_triggered = unbuffered_margin_shortfall_million_yuan > 0.0;
    let report = CbCsdcStandardBondRepoHaircutReport {
        pre_shock_standard_bond_quota_million_yuan,
        post_shock_standard_bond_quota_million_yuan,
        standard_bond_collateral_deficit_million_yuan,
        unbuffered_margin_shortfall_million_yuan,
        forced_cb_liquidation_market_value_million_yuan,
        liquidation_share_of_daily_turnover,
        estimated_fire_sale_price_impact_bps,
        is_forced_deleveraging_triggered,
    };
    let numeric_fields = [
        report.pre_shock_standard_bond_quota_million_yuan,
        report.post_shock_standard_bond_quota_million_yuan,
        report.standard_bond_collateral_deficit_million_yuan,
        report.unbuffered_margin_shortfall_million_yuan,
        report.forced_cb_liquidation_market_value_million_yuan,
        report.liquidation_share_of_daily_turnover,
        report.estimated_fire_sale_price_impact_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB CSDC standard-bond repo haircut result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a credit-rating downgrade and institutional forced-liquidation
/// cascade in a Chinese convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRatingDowngradeForcedLiquidationSpec {
    pub pre_downgrade_dirty_price_per_100: f64,
    pub pre_downgrade_bond_floor_per_100: f64,
    pub modified_duration_years: f64,
    pub valuation_spread_widening_bps: f64,
    pub outstanding_par_million_yuan: f64,
    pub restricted_institutional_holding_share: f64,
    pub mandatory_liquidation_window_days: usize,
    pub average_daily_turnover_million_yuan: f64,
    pub kyle_lambda_impact_coeff: f64,
}

impl CbRatingDowngradeForcedLiquidationSpec {
    /// Build downgrade inputs from the resolved contract and market bridge.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        valuation_spread_widening_bps: f64,
        outstanding_par_million_yuan: f64,
        restricted_institutional_holding_share: f64,
        mandatory_liquidation_window_days: usize,
        average_daily_turnover_million_yuan: f64,
        kyle_lambda_impact_coeff: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let modified_duration_years = ctx
            .valuation_report
            .filter(|valuation| {
                valuation.greeks.cs01.is_finite()
                    && valuation.greeks.cs01.abs() > 1e-6
                    && bridge.engine_bond_floor_per_100 > 1.0
            })
            .map(|valuation| {
                (valuation.greeks.cs01.abs() * 10_000.0 / bridge.engine_bond_floor_per_100)
                    .clamp(0.25, 10.0)
            })
            .unwrap_or_else(|| bridge.remaining_maturity_years.clamp(0.25, 10.0) * 0.85);
        let spec = Self {
            pre_downgrade_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            pre_downgrade_bond_floor_per_100: bridge.engine_bond_floor_per_100,
            modified_duration_years,
            valuation_spread_widening_bps,
            outstanding_par_million_yuan,
            restricted_institutional_holding_share,
            mandatory_liquidation_window_days,
            average_daily_turnover_million_yuan,
            kyle_lambda_impact_coeff,
        };
        let _ = evaluate_cb_rating_downgrade_forced_liquidation_cascade(&spec)?;
        Ok(spec)
    }
}

/// Price and market-impact outputs for a rating-downgrade liquidation cascade.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRatingDowngradeForcedLiquidationReport {
    pub post_downgrade_bond_floor_per_100: f64,
    pub fundamental_floor_markdown_per_100: f64,
    pub total_forced_selling_notional_million_yuan: f64,
    pub daily_forced_selling_million_yuan: f64,
    pub daily_adv_participation_rate: f64,
    pub liquidity_fire_sale_discount_pct: f64,
    pub liquidity_fire_sale_markdown_per_100: f64,
    pub shocked_clearing_dirty_price_per_100: f64,
    pub total_drawdown_pct: f64,
}

/// Evaluate the bond-floor spread shock and square-root forced-selling impact.
pub fn evaluate_cb_rating_downgrade_forced_liquidation_cascade(
    spec: &CbRatingDowngradeForcedLiquidationSpec,
) -> Result<CbRatingDowngradeForcedLiquidationReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.pre_downgrade_dirty_price_per_100,
        spec.pre_downgrade_bond_floor_per_100,
        spec.modified_duration_years,
        spec.valuation_spread_widening_bps,
        spec.outstanding_par_million_yuan,
        spec.restricted_institutional_holding_share,
        spec.average_daily_turnover_million_yuan,
        spec.kyle_lambda_impact_coeff,
    ];
    let valid = all_finite(&finite_fields)
        && spec.pre_downgrade_dirty_price_per_100 > 0.0
        && spec.pre_downgrade_bond_floor_per_100 > 0.0
        && spec.modified_duration_years > 0.0
        && spec.modified_duration_years <= 10.0
        && spec.valuation_spread_widening_bps >= 0.0
        && spec.valuation_spread_widening_bps <= 5_000.0
        && spec.outstanding_par_million_yuan > 0.0
        && spec.restricted_institutional_holding_share >= 0.0
        && spec.restricted_institutional_holding_share <= 1.0
        && spec.mandatory_liquidation_window_days > 0
        && spec.mandatory_liquidation_window_days <= 60
        && spec.average_daily_turnover_million_yuan > 0.0
        && spec.kyle_lambda_impact_coeff >= 0.0
        && spec.kyle_lambda_impact_coeff <= 2.0;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid rating-downgrade forced-liquidation input".into(),
        ));
    }

    let spread_shock = spec.valuation_spread_widening_bps * 1e-4;
    let post_downgrade_bond_floor_per_100 = spec.pre_downgrade_bond_floor_per_100
        * (-spec.modified_duration_years * spread_shock).exp();
    let fundamental_floor_markdown_per_100 =
        (spec.pre_downgrade_bond_floor_per_100 - post_downgrade_bond_floor_per_100).max(0.0);
    let total_forced_selling_notional_million_yuan = spec.outstanding_par_million_yuan
        * spec.restricted_institutional_holding_share
        * (spec.pre_downgrade_dirty_price_per_100 / 100.0);
    let daily_forced_selling_million_yuan =
        total_forced_selling_notional_million_yuan / spec.mandatory_liquidation_window_days as f64;
    let daily_adv_participation_rate =
        daily_forced_selling_million_yuan / spec.average_daily_turnover_million_yuan;
    let liquidity_fire_sale_discount_pct =
        (spec.kyle_lambda_impact_coeff * daily_adv_participation_rate.sqrt()).min(0.60);
    let post_fundamental_price = (spec.pre_downgrade_dirty_price_per_100
        - fundamental_floor_markdown_per_100)
        .max(post_downgrade_bond_floor_per_100 * 0.50);
    let shocked_clearing_dirty_price_per_100 =
        post_fundamental_price * (1.0 - liquidity_fire_sale_discount_pct);
    let liquidity_fire_sale_markdown_per_100 =
        post_fundamental_price - shocked_clearing_dirty_price_per_100;
    let total_drawdown_pct = (spec.pre_downgrade_dirty_price_per_100
        - shocked_clearing_dirty_price_per_100)
        / spec.pre_downgrade_dirty_price_per_100;
    let report = CbRatingDowngradeForcedLiquidationReport {
        post_downgrade_bond_floor_per_100,
        fundamental_floor_markdown_per_100,
        total_forced_selling_notional_million_yuan,
        daily_forced_selling_million_yuan,
        daily_adv_participation_rate,
        liquidity_fire_sale_discount_pct,
        liquidity_fire_sale_markdown_per_100,
        shocked_clearing_dirty_price_per_100,
        total_drawdown_pct,
    };
    let outputs = [
        report.post_downgrade_bond_floor_per_100,
        report.fundamental_floor_markdown_per_100,
        report.total_forced_selling_notional_million_yuan,
        report.daily_forced_selling_million_yuan,
        report.daily_adv_participation_rate,
        report.liquidity_fire_sale_discount_pct,
        report.liquidity_fire_sale_markdown_per_100,
        report.shocked_clearing_dirty_price_per_100,
        report.total_drawdown_pct,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "rating-downgrade forced-liquidation result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Dual-market funding segmentation and quarter-end liquidity stress inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInterbankVsExchangeRepoSpreadSpec {
    pub leveraged_cb_portfolio_market_value_million_yuan: f64,
    pub portfolio_leverage_multiple: f64,
    pub cb_portfolio_running_ytm: f64,
    pub cb_portfolio_effective_duration_years: f64,
    pub interbank_dr007_rate: f64,
    pub interbank_r007_nonbank_rate: f64,
    pub exchange_gc007_normal_rate: f64,
    pub exchange_gc001_quarter_end_spike_rate: f64,
    pub spike_duration_trading_days: f64,
    pub holding_window_trading_days: f64,
    pub funding_spread_to_cb_yield_beta: f64,
}

impl CbInterbankVsExchangeRepoSpreadSpec {
    /// Derive duration and redemption-only running yield from the unified bridge.
    /// The existing schema models exchange-funded carry only: the funding share
    /// must be exactly one. Mixed funding requires a separately specified model.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        leveraged_cb_portfolio_market_value_million_yuan: f64,
        portfolio_leverage_multiple: f64,
        exchange_repo_funding_share: f64,
        interbank_dr007_rate: f64,
        interbank_r007_nonbank_rate: f64,
        exchange_gc007_normal_rate: f64,
        exchange_gc001_quarter_end_spike_rate: f64,
        spike_duration_trading_days: f64,
        holding_window_trading_days: f64,
        funding_spread_to_cb_yield_beta: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        if exchange_repo_funding_share != 1.0 {
            return Err(crate::errors::CcbError::InvalidSpec(
                "exchange repo funding share must be one for the exchange-funded model".into(),
            ));
        }
        let candidate = Self {
            leveraged_cb_portfolio_market_value_million_yuan,
            portfolio_leverage_multiple,
            cb_portfolio_effective_duration_years: bridge.remaining_maturity_years.clamp(0.10, 6.0),
            cb_portfolio_running_ytm: ((ctx.contract.spec.spec.maturity_redemption_pct
                / bridge.effective_dirty_price_per_100)
                .ln()
                / bridge.remaining_maturity_years)
                .clamp(-0.10, 0.30),
            interbank_dr007_rate,
            interbank_r007_nonbank_rate,
            exchange_gc007_normal_rate,
            exchange_gc001_quarter_end_spike_rate,
            spike_duration_trading_days,
            holding_window_trading_days,
            funding_spread_to_cb_yield_beta,
        };
        let _ = evaluate_cb_interbank_vs_exchange_repo_spread(&candidate)?;
        Ok(candidate)
    }
}

/// Exchange-funded carry and duration-based drawdown under an MPA scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInterbankVsExchangeRepoSpreadReport {
    pub nonbank_stratification_spread_bps: f64,
    pub exchange_over_interbank_spike_basis_bps: f64,
    pub blended_effective_repo_rate: f64,
    pub leveraged_net_carry_annualized_roe: f64,
    pub holding_window_net_carry_pnl_million_yuan: f64,
    pub quarter_end_valuation_drawdown_million_yuan: f64,
    pub total_quarter_end_leveraged_pnl_million_yuan: f64,
    pub breakeven_carry_max_leverage_multiple: f64,
    pub is_quarter_end_carry_inverted: bool,
    pub triggers_pre_quarter_end_deleveraging: bool,
}

/// Evaluate funding stratification, negative carry, and liquidity drawdown.
pub fn evaluate_cb_interbank_vs_exchange_repo_spread(
    spec: &CbInterbankVsExchangeRepoSpreadSpec,
) -> Result<CbInterbankVsExchangeRepoSpreadReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.leveraged_cb_portfolio_market_value_million_yuan,
        spec.portfolio_leverage_multiple,
        spec.cb_portfolio_running_ytm,
        spec.cb_portfolio_effective_duration_years,
        spec.interbank_dr007_rate,
        spec.interbank_r007_nonbank_rate,
        spec.exchange_gc007_normal_rate,
        spec.exchange_gc001_quarter_end_spike_rate,
        spec.spike_duration_trading_days,
        spec.holding_window_trading_days,
        spec.funding_spread_to_cb_yield_beta,
    ];
    let valid = all_finite(&finite_fields)
        && spec.leveraged_cb_portfolio_market_value_million_yuan > 0.0
        && (1.0..=5.0).contains(&spec.portfolio_leverage_multiple)
        && (-0.10..=0.30).contains(&spec.cb_portfolio_running_ytm)
        && spec.cb_portfolio_effective_duration_years > 0.0
        && spec.cb_portfolio_effective_duration_years <= 6.0
        && (0.005..=0.10).contains(&spec.interbank_dr007_rate)
        && spec.interbank_r007_nonbank_rate >= spec.interbank_dr007_rate
        && spec.interbank_r007_nonbank_rate <= 0.20
        && spec.exchange_gc007_normal_rate >= spec.interbank_dr007_rate
        && spec.exchange_gc007_normal_rate <= 0.20
        && spec.exchange_gc001_quarter_end_spike_rate >= spec.exchange_gc007_normal_rate
        && spec.exchange_gc001_quarter_end_spike_rate <= 0.50
        && (0.0..=30.0).contains(&spec.spike_duration_trading_days)
        && spec.holding_window_trading_days >= spec.spike_duration_trading_days.max(1.0)
        && spec.holding_window_trading_days <= 252.0
        && (0.0..=1.0).contains(&spec.funding_spread_to_cb_yield_beta);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB interbank versus exchange repo inputs".into(),
        ));
    }
    let nonbank_stratification_spread_bps =
        10_000.0 * (spec.interbank_r007_nonbank_rate - spec.interbank_dr007_rate);
    let exchange_over_interbank_spike_basis_bps =
        10_000.0 * (spec.exchange_gc001_quarter_end_spike_rate - spec.interbank_dr007_rate);
    let spike_weight = spec.spike_duration_trading_days / spec.holding_window_trading_days;
    let blended_effective_repo_rate = (1.0 - spike_weight) * spec.exchange_gc007_normal_rate
        + spike_weight * spec.exchange_gc001_quarter_end_spike_rate;
    let leveraged_net_carry_annualized_roe = spec.portfolio_leverage_multiple
        * spec.cb_portfolio_running_ytm
        - (spec.portfolio_leverage_multiple - 1.0) * blended_effective_repo_rate;
    let equity_capital_million_yuan =
        spec.leveraged_cb_portfolio_market_value_million_yuan / spec.portfolio_leverage_multiple;
    let holding_window_net_carry_pnl_million_yuan = equity_capital_million_yuan
        * leveraged_net_carry_annualized_roe
        * (spec.holding_window_trading_days / 252.0);
    let liquidity_yield_widening = spec.funding_spread_to_cb_yield_beta
        * (spec.exchange_gc001_quarter_end_spike_rate - spec.exchange_gc007_normal_rate)
        * spike_weight;
    let quarter_end_valuation_drawdown_million_yuan = spec
        .leveraged_cb_portfolio_market_value_million_yuan
        * spec.cb_portfolio_effective_duration_years
        * liquidity_yield_widening;
    let total_quarter_end_leveraged_pnl_million_yuan =
        holding_window_net_carry_pnl_million_yuan - quarter_end_valuation_drawdown_million_yuan;
    let breakeven_carry_max_leverage_multiple =
        if blended_effective_repo_rate <= spec.cb_portfolio_running_ytm {
            5.0
        } else if spec.cb_portfolio_running_ytm <= 0.0 {
            1.0
        } else {
            (blended_effective_repo_rate
                / (blended_effective_repo_rate - spec.cb_portfolio_running_ytm))
                .clamp(1.0, 5.0)
        };
    let report = CbInterbankVsExchangeRepoSpreadReport {
        nonbank_stratification_spread_bps,
        exchange_over_interbank_spike_basis_bps,
        blended_effective_repo_rate,
        leveraged_net_carry_annualized_roe,
        holding_window_net_carry_pnl_million_yuan,
        quarter_end_valuation_drawdown_million_yuan,
        total_quarter_end_leveraged_pnl_million_yuan,
        breakeven_carry_max_leverage_multiple,
        is_quarter_end_carry_inverted: blended_effective_repo_rate > spec.cb_portfolio_running_ytm,
        triggers_pre_quarter_end_deleveraging: total_quarter_end_leveraged_pnl_million_yuan < 0.0,
    };
    if [
        report.nonbank_stratification_spread_bps,
        report.exchange_over_interbank_spike_basis_bps,
        report.blended_effective_repo_rate,
        report.leveraged_net_carry_annualized_roe,
        report.holding_window_net_carry_pnl_million_yuan,
        report.quarter_end_valuation_drawdown_million_yuan,
        report.total_quarter_end_leveraged_pnl_million_yuan,
        report.breakeven_carry_max_leverage_multiple,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB interbank versus exchange repo result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Par-anchored standard-bond collateral and caller-supplied concentration guidance.
/// Redlines and cuts are scenario inputs, not a live clearing-house eligibility rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRepoPledgeConcentrationCapAndWindowGuidanceDeleveragingSpec {
    pub pledged_cb_par_million_yuan: f64,
    pub cb_dirty_price_per_100: f64,
    pub initial_standard_bond_conversion_factor: f64,
    pub outstanding_repo_borrowing_million_yuan: f64,
    pub market_pledged_share_of_issue: f64,
    pub concentration_redline_ratio: f64,
    pub concentration_penalty_slope: f64,
    pub window_guidance_haircut_cut_fraction: f64,
    pub fire_sale_execution_slippage_rate: f64,
    pub csdc_daily_shortfall_penalty_rate: f64,
}

impl CbRepoPledgeConcentrationCapAndWindowGuidanceDeleveragingSpec {
    /// Bridge the per-100 dirty quote while retaining explicit collateral inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pledged_cb_par_million_yuan: f64,
        initial_standard_bond_conversion_factor: f64,
        outstanding_repo_borrowing_million_yuan: f64,
        market_pledged_share_of_issue: f64,
        concentration_redline_ratio: f64,
        concentration_penalty_slope: f64,
        window_guidance_haircut_cut_fraction: f64,
        fire_sale_execution_slippage_rate: f64,
        csdc_daily_shortfall_penalty_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            pledged_cb_par_million_yuan,
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(50.0, 400.0),
            initial_standard_bond_conversion_factor,
            outstanding_repo_borrowing_million_yuan,
            market_pledged_share_of_issue,
            concentration_redline_ratio,
            concentration_penalty_slope,
            window_guidance_haircut_cut_fraction,
            fire_sale_execution_slippage_rate,
            csdc_daily_shortfall_penalty_rate,
        };
        if !cb_repo_pledge_concentration_cap_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB repo pledge concentration cap and window guidance input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// T+1 quota shortfall and inventory-capped de-pledging liquidation proxy.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRepoPledgeConcentrationCapAndWindowGuidanceDeleveragingReport {
    pub pledged_cb_market_value_million_yuan: f64,
    pub pre_cut_standard_bond_quota_million_yuan: f64,
    pub post_cut_conversion_factor: f64,
    pub post_cut_standard_bond_quota_million_yuan: f64,
    pub effective_post_cut_financing_ratio_of_market_value: f64,
    pub is_concentration_redline_breached: bool,
    pub standard_bond_collateral_shortfall_million_yuan: f64,
    pub net_collateral_relief_per_million_par_sold: f64,
    pub required_cb_par_liquidation_million_yuan: f64,
    pub fire_sale_slippage_and_shortfall_penalty_loss_million_yuan: f64,
    pub triggers_t1_forced_repo_deleveraging_spiral: bool,
}

fn cb_repo_pledge_concentration_cap_inputs_valid(
    spec: &CbRepoPledgeConcentrationCapAndWindowGuidanceDeleveragingSpec,
) -> bool {
    [
        spec.pledged_cb_par_million_yuan,
        spec.cb_dirty_price_per_100,
        spec.initial_standard_bond_conversion_factor,
        spec.outstanding_repo_borrowing_million_yuan,
        spec.market_pledged_share_of_issue,
        spec.concentration_redline_ratio,
        spec.concentration_penalty_slope,
        spec.window_guidance_haircut_cut_fraction,
        spec.fire_sale_execution_slippage_rate,
        spec.csdc_daily_shortfall_penalty_rate,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.pledged_cb_par_million_yuan > 0.0
        && spec.pledged_cb_par_million_yuan <= 50_000.0
        && (50.0..=400.0).contains(&spec.cb_dirty_price_per_100)
        && spec.initial_standard_bond_conversion_factor > 0.05
        && spec.initial_standard_bond_conversion_factor <= 0.95
        && spec.outstanding_repo_borrowing_million_yuan >= 0.0
        && spec.outstanding_repo_borrowing_million_yuan
            <= spec.pledged_cb_par_million_yuan * spec.initial_standard_bond_conversion_factor
                + 1e-9
        && (0.0..=0.80).contains(&spec.market_pledged_share_of_issue)
        && (0.05..=0.40).contains(&spec.concentration_redline_ratio)
        && (0.0..=5.0).contains(&spec.concentration_penalty_slope)
        && (0.0..=0.90).contains(&spec.window_guidance_haircut_cut_fraction)
        && (0.0..=0.15).contains(&spec.fire_sale_execution_slippage_rate)
        && (0.0..=0.01).contains(&spec.csdc_daily_shortfall_penalty_rate)
}

/// Apply the guidance cut, then account for quota destroyed by selling pledged par.
/// The relief floor and inventory cap are explicit stress-model conventions.
pub fn evaluate_cb_repo_pledge_concentration_cap_and_window_guidance_deleveraging(
    spec: &CbRepoPledgeConcentrationCapAndWindowGuidanceDeleveragingSpec,
) -> Result<CbRepoPledgeConcentrationCapAndWindowGuidanceDeleveragingReport, crate::errors::CcbError>
{
    if !cb_repo_pledge_concentration_cap_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB repo pledge concentration cap and window guidance input is invalid".into(),
        ));
    }
    let pledged_cb_market_value_million_yuan =
        spec.pledged_cb_par_million_yuan * (spec.cb_dirty_price_per_100 / 100.0);
    let pre_cut_standard_bond_quota_million_yuan =
        spec.pledged_cb_par_million_yuan * spec.initial_standard_bond_conversion_factor;
    let is_concentration_redline_breached =
        spec.market_pledged_share_of_issue > spec.concentration_redline_ratio;
    let excess_concentration =
        (spec.market_pledged_share_of_issue - spec.concentration_redline_ratio).max(0.0);
    let concentration_retention =
        (1.0 - spec.concentration_penalty_slope * excess_concentration).clamp(0.0, 1.0);
    let post_cut_conversion_factor = spec.initial_standard_bond_conversion_factor
        * (1.0 - spec.window_guidance_haircut_cut_fraction)
        * concentration_retention;
    let post_cut_standard_bond_quota_million_yuan =
        spec.pledged_cb_par_million_yuan * post_cut_conversion_factor;
    let effective_post_cut_financing_ratio_of_market_value =
        (100.0 * post_cut_conversion_factor) / spec.cb_dirty_price_per_100;
    let standard_bond_collateral_shortfall_million_yuan =
        (spec.outstanding_repo_borrowing_million_yuan - post_cut_standard_bond_quota_million_yuan)
            .max(0.0);
    let net_cash_per_million_par =
        (spec.cb_dirty_price_per_100 / 100.0) * (1.0 - spec.fire_sale_execution_slippage_rate);
    let net_collateral_relief_per_million_par_sold =
        (net_cash_per_million_par - post_cut_conversion_factor).max(0.01);
    let required_cb_par_liquidation_million_yuan = (standard_bond_collateral_shortfall_million_yuan
        / net_collateral_relief_per_million_par_sold)
        .min(spec.pledged_cb_par_million_yuan);
    let liquidated_market_value_million_yuan =
        required_cb_par_liquidation_million_yuan * (spec.cb_dirty_price_per_100 / 100.0);
    let fire_sale_slippage_and_shortfall_penalty_loss_million_yuan =
        liquidated_market_value_million_yuan * spec.fire_sale_execution_slippage_rate
            + standard_bond_collateral_shortfall_million_yuan
                * spec.csdc_daily_shortfall_penalty_rate;
    let triggers_t1_forced_repo_deleveraging_spiral =
        standard_bond_collateral_shortfall_million_yuan > 0.0
            && required_cb_par_liquidation_million_yuan >= 0.20 * spec.pledged_cb_par_million_yuan;
    let report = CbRepoPledgeConcentrationCapAndWindowGuidanceDeleveragingReport {
        pledged_cb_market_value_million_yuan,
        pre_cut_standard_bond_quota_million_yuan,
        post_cut_conversion_factor,
        post_cut_standard_bond_quota_million_yuan,
        effective_post_cut_financing_ratio_of_market_value,
        is_concentration_redline_breached,
        standard_bond_collateral_shortfall_million_yuan,
        net_collateral_relief_per_million_par_sold,
        required_cb_par_liquidation_million_yuan,
        fire_sale_slippage_and_shortfall_penalty_loss_million_yuan,
        triggers_t1_forced_repo_deleveraging_spiral,
    };
    if [
        report.pledged_cb_market_value_million_yuan,
        report.pre_cut_standard_bond_quota_million_yuan,
        report.post_cut_conversion_factor,
        report.post_cut_standard_bond_quota_million_yuan,
        report.effective_post_cut_financing_ratio_of_market_value,
        report.standard_bond_collateral_shortfall_million_yuan,
        report.net_collateral_relief_per_million_par_sold,
        report.required_cb_par_liquidation_million_yuan,
        report.fire_sale_slippage_and_shortfall_penalty_loss_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB repo pledge concentration cap and window guidance result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Programmatic reporting and combined submission/cancellation counts with
/// supplied fee and latency assumptions, not a live venue tariff lookup.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbProgrammaticOrderReportingAndHighFrequencyFeeTierSpec {
    pub is_programmatic_account_pre_reported: bool,
    pub peak_orders_and_cancels_per_second: f64,
    pub daily_total_orders_and_cancels: f64,
    /// Fraction of combined messages modeled as nonexecuting. Remaining
    /// messages each contribute one trade to the turnover estimate.
    pub cancel_to_order_ratio: f64,
    pub average_executed_trade_notional_yuan: f64,
    pub gross_intraday_t0_alpha_bps: f64,
    pub base_exchange_execution_fee_bps: f64,
    pub differentiated_hft_per_order_fee_yuan: f64,
    pub broker_risk_gateway_latency_ms: f64,
    pub alpha_decay_rate_per_ms: f64,
}

impl CbProgrammaticOrderReportingAndHighFrequencyFeeTierSpec {
    /// Scale the effective dirty quote to trade notional and volatility to a
    /// bounded gross-alpha scenario; neither is an execution or profit forecast.
    /// Volatility comes from the required equity surface's flat volatility.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        is_programmatic_account_pre_reported: bool,
        peak_orders_and_cancels_per_second: f64,
        daily_total_orders_and_cancels: f64,
        cancel_to_order_ratio: f64,
        base_exchange_execution_fee_bps: f64,
        differentiated_hft_per_order_fee_yuan: f64,
        broker_risk_gateway_latency_ms: f64,
        alpha_decay_rate_per_ms: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            is_programmatic_account_pre_reported,
            peak_orders_and_cancels_per_second,
            daily_total_orders_and_cancels,
            cancel_to_order_ratio,
            average_executed_trade_notional_yuan: (bridge.effective_dirty_price_per_100 * 100.0)
                .clamp(1_000.0, 5_000_000.0),
            gross_intraday_t0_alpha_bps: (ctx
                .market
                .equity_surface
                .as_ref()
                .ok_or_else(|| {
                    crate::errors::CcbError::InvalidMarketData(
                        "equity volatility is required for the programmatic trading alpha scenario"
                            .into(),
                    )
                })?
                .flat_volatility
                * 25.0)
                .clamp(0.5, 100.0),
            base_exchange_execution_fee_bps,
            differentiated_hft_per_order_fee_yuan,
            broker_risk_gateway_latency_ms,
            alpha_decay_rate_per_ms,
        };
        evaluate_cb_programmatic_order_reporting_and_high_frequency_fee_tier(&candidate)?;
        Ok(candidate)
    }
}

/// HFT and monitoring screens, modeled fee burden, and latency-decayed T+0 edge.
/// A reporting breach flags monitoring; it does not authorize trading or zero P&L.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbProgrammaticOrderReportingAndHighFrequencyFeeTierReport {
    pub is_classified_as_high_frequency_trading: bool,
    pub triggers_exchange_abnormal_trading_monitoring: bool,
    pub daily_executed_trades_count: f64,
    pub order_to_execution_ratio: f64,
    pub daily_executed_turnover_yuan: f64,
    pub differentiated_fee_tier_multiplier: f64,
    pub total_daily_exchange_and_hft_fees_yuan: f64,
    pub effective_all_in_fee_bps_of_turnover: f64,
    pub post_latency_gross_alpha_bps: f64,
    pub net_t0_strategy_edge_bps: f64,
    pub net_daily_t0_strategy_pnl_yuan: f64,
}

/// Apply the inclusive 300-per-second / 20,000-per-day HFT thresholds and
/// the supplied tiered per-message surcharge to the modeled executed turnover.
pub fn evaluate_cb_programmatic_order_reporting_and_high_frequency_fee_tier(
    spec: &CbProgrammaticOrderReportingAndHighFrequencyFeeTierSpec,
) -> Result<CbProgrammaticOrderReportingAndHighFrequencyFeeTierReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb programmatic order reporting and high frequency fee tier spec".to_string(),
        )
    };
    if [
        spec.peak_orders_and_cancels_per_second,
        spec.daily_total_orders_and_cancels,
        spec.cancel_to_order_ratio,
        spec.average_executed_trade_notional_yuan,
        spec.gross_intraday_t0_alpha_bps,
        spec.base_exchange_execution_fee_bps,
        spec.differentiated_hft_per_order_fee_yuan,
        spec.broker_risk_gateway_latency_ms,
        spec.alpha_decay_rate_per_ms,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(1.0..=2000.0).contains(&spec.peak_orders_and_cancels_per_second)
        || !(100.0..=500_000.0).contains(&spec.daily_total_orders_and_cancels)
        || spec.daily_total_orders_and_cancels < spec.peak_orders_and_cancels_per_second
        || !(0.0..=0.99).contains(&spec.cancel_to_order_ratio)
        || !(1_000.0..=5_000_000.0).contains(&spec.average_executed_trade_notional_yuan)
        || !(0.5..=100.0).contains(&spec.gross_intraday_t0_alpha_bps)
        || !(0.1..=10.0).contains(&spec.base_exchange_execution_fee_bps)
        || !(0.0..=5.0).contains(&spec.differentiated_hft_per_order_fee_yuan)
        || !(0.05..=50.0).contains(&spec.broker_risk_gateway_latency_ms)
        || !(0.0..=0.20).contains(&spec.alpha_decay_rate_per_ms)
    {
        return Err(invalid());
    }
    let is_classified_as_high_frequency_trading = spec.peak_orders_and_cancels_per_second >= 300.0
        || spec.daily_total_orders_and_cancels >= 20_000.0;
    let high_cancel_anomaly = spec.cancel_to_order_ratio >= 0.50
        && (spec.peak_orders_and_cancels_per_second >= 100.0
            || spec.daily_total_orders_and_cancels >= 10_000.0);
    let triggers_exchange_abnormal_trading_monitoring = !spec.is_programmatic_account_pre_reported
        || high_cancel_anomaly
        || (is_classified_as_high_frequency_trading && spec.cancel_to_order_ratio >= 0.40);
    let daily_executed_trades_count =
        spec.daily_total_orders_and_cancels * (1.0 - spec.cancel_to_order_ratio);
    let order_to_execution_ratio = 1.0 / (1.0 - spec.cancel_to_order_ratio);
    let daily_executed_turnover_yuan =
        daily_executed_trades_count * spec.average_executed_trade_notional_yuan;
    let differentiated_fee_tier_multiplier =
        if is_classified_as_high_frequency_trading || spec.cancel_to_order_ratio >= 0.50 {
            let hft_addon = if is_classified_as_high_frequency_trading {
                0.5
            } else {
                0.0
            };
            let cancel_addon = if spec.cancel_to_order_ratio >= 0.80 {
                2.5
            } else if spec.cancel_to_order_ratio >= 0.50 {
                1.0
            } else {
                0.0
            };
            1.0 + hft_addon + cancel_addon
        } else {
            0.0
        };
    let base_fee_yuan =
        daily_executed_turnover_yuan * spec.base_exchange_execution_fee_bps / 10_000.0;
    let hft_order_surcharge_yuan = spec.daily_total_orders_and_cancels
        * spec.differentiated_hft_per_order_fee_yuan
        * differentiated_fee_tier_multiplier;
    let total_daily_exchange_and_hft_fees_yuan = base_fee_yuan + hft_order_surcharge_yuan;
    let effective_all_in_fee_bps_of_turnover =
        total_daily_exchange_and_hft_fees_yuan / daily_executed_turnover_yuan * 10_000.0;
    let post_latency_gross_alpha_bps = spec.gross_intraday_t0_alpha_bps
        * (-spec.alpha_decay_rate_per_ms * spec.broker_risk_gateway_latency_ms).exp();
    let net_t0_strategy_edge_bps =
        post_latency_gross_alpha_bps - effective_all_in_fee_bps_of_turnover;
    let net_daily_t0_strategy_pnl_yuan =
        daily_executed_turnover_yuan * net_t0_strategy_edge_bps / 10_000.0;
    let report = CbProgrammaticOrderReportingAndHighFrequencyFeeTierReport {
        is_classified_as_high_frequency_trading,
        triggers_exchange_abnormal_trading_monitoring,
        daily_executed_trades_count,
        order_to_execution_ratio,
        daily_executed_turnover_yuan,
        differentiated_fee_tier_multiplier,
        total_daily_exchange_and_hft_fees_yuan,
        effective_all_in_fee_bps_of_turnover,
        post_latency_gross_alpha_bps,
        net_t0_strategy_edge_bps,
        net_daily_t0_strategy_pnl_yuan,
    };
    if [
        report.daily_executed_trades_count,
        report.order_to_execution_ratio,
        report.daily_executed_turnover_yuan,
        report.differentiated_fee_tier_multiplier,
        report.total_daily_exchange_and_hft_fees_yuan,
        report.effective_all_in_fee_bps_of_turnover,
        report.post_latency_gross_alpha_bps,
        report.net_t0_strategy_edge_bps,
        report.net_daily_t0_strategy_pnl_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Sponsor inquiry and credit-watch scenario with an explicit rating-tier
/// whitelist cliff. Review timing and actual institutional rules are external.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSponsorOngoingSupervisionAndCreditWatchDowngradeSpec {
    pub pre_review_pure_bond_floor_per_100: f64,
    pub pre_review_cb_dirty_price_per_100: f64,
    pub pure_bond_modified_duration_years: f64,
    pub operating_profit_yoy_change_pct: f64,
    pub short_term_debt_to_cash_ratio: f64,
    pub has_non_standard_audit_opinion: bool,
    pub pre_review_rating_tier_score: usize,
    pub rating_notches_downgraded: usize,
    pub spread_widening_per_downgrade_tier_bps: f64,
    pub supervision_warning_spread_surcharge_bps: f64,
    pub institutional_whitelist_exit_discount_rate: f64,
}

impl CbSponsorOngoingSupervisionAndCreditWatchDowngradeSpec {
    /// Clamp the bridge floor, dirty quote and maturity to the scenario domain.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        operating_profit_yoy_change_pct: f64,
        short_term_debt_to_cash_ratio: f64,
        has_non_standard_audit_opinion: bool,
        pre_review_rating_tier_score: usize,
        rating_notches_downgraded: usize,
        spread_widening_per_downgrade_tier_bps: f64,
        supervision_warning_spread_surcharge_bps: f64,
        institutional_whitelist_exit_discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let pre_review_pure_bond_floor_per_100 =
            bridge.engine_bond_floor_per_100.clamp(50.0, 120.0);
        let pre_review_cb_dirty_price_per_100 = bridge
            .effective_dirty_price_per_100
            .clamp(50.0, 250.0)
            .max(pre_review_pure_bond_floor_per_100);
        let candidate = Self {
            pre_review_pure_bond_floor_per_100,
            pre_review_cb_dirty_price_per_100,
            pure_bond_modified_duration_years: bridge.remaining_maturity_years.clamp(0.20, 6.0),
            operating_profit_yoy_change_pct,
            short_term_debt_to_cash_ratio,
            has_non_standard_audit_opinion,
            pre_review_rating_tier_score,
            rating_notches_downgraded,
            spread_widening_per_downgrade_tier_bps,
            supervision_warning_spread_surcharge_bps,
            institutional_whitelist_exit_discount_rate,
        };
        let _ = evaluate_cb_sponsor_ongoing_supervision_and_credit_watch_downgrade(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSponsorOngoingSupervisionAndCreditWatchDowngradeReport {
    pub triggers_sponsor_supervision_special_inquiry: bool,
    pub placed_on_credit_watch_or_downgraded: bool,
    pub post_review_rating_tier_score: usize,
    pub loses_aa_institutional_whitelist_and_repo_eligibility: bool,
    pub total_credit_spread_widening_bps: f64,
    pub post_review_pure_bond_floor_per_100: f64,
    pub pure_bond_floor_erosion_per_100: f64,
    pub expected_post_review_cb_dirty_price_per_100: f64,
    pub total_expected_cb_drawdown_pct: f64,
}

/// Apply duration-based credit-floor erosion, then the supplied whitelist exit
/// discount only on a crossing from tier three or above to below tier three.
pub fn evaluate_cb_sponsor_ongoing_supervision_and_credit_watch_downgrade(
    spec: &CbSponsorOngoingSupervisionAndCreditWatchDowngradeSpec,
) -> Result<CbSponsorOngoingSupervisionAndCreditWatchDowngradeReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB sponsor ongoing supervision and credit watch input is invalid".into(),
        )
    };
    let valid = [
        spec.pre_review_pure_bond_floor_per_100,
        spec.pre_review_cb_dirty_price_per_100,
        spec.pure_bond_modified_duration_years,
        spec.operating_profit_yoy_change_pct,
        spec.short_term_debt_to_cash_ratio,
        spec.spread_widening_per_downgrade_tier_bps,
        spec.supervision_warning_spread_surcharge_bps,
        spec.institutional_whitelist_exit_discount_rate,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=120.0).contains(&spec.pre_review_pure_bond_floor_per_100)
        && (50.0..=250.0).contains(&spec.pre_review_cb_dirty_price_per_100)
        && spec.pre_review_pure_bond_floor_per_100 <= spec.pre_review_cb_dirty_price_per_100
        && (0.20..=6.0).contains(&spec.pure_bond_modified_duration_years)
        && (-5.0..=5.0).contains(&spec.operating_profit_yoy_change_pct)
        && (0.0..=20.0).contains(&spec.short_term_debt_to_cash_ratio)
        && (1..=4).contains(&spec.pre_review_rating_tier_score)
        && (0..=3).contains(&spec.rating_notches_downgraded)
        && (20.0..=500.0).contains(&spec.spread_widening_per_downgrade_tier_bps)
        && (0.0..=400.0).contains(&spec.supervision_warning_spread_surcharge_bps)
        && (0.0..=0.25).contains(&spec.institutional_whitelist_exit_discount_rate);
    if !valid {
        return Err(invalid());
    }
    let triggers_sponsor_supervision_special_inquiry =
        spec.operating_profit_yoy_change_pct <= -0.50 || spec.has_non_standard_audit_opinion;
    let placed_on_credit_watch_or_downgraded = triggers_sponsor_supervision_special_inquiry
        || spec.short_term_debt_to_cash_ratio >= 2.50
        || spec.rating_notches_downgraded >= 1;
    let post_review_rating_tier_score = spec
        .pre_review_rating_tier_score
        .saturating_sub(spec.rating_notches_downgraded)
        .max(1);
    let loses_aa_institutional_whitelist_and_repo_eligibility =
        spec.pre_review_rating_tier_score >= 3 && post_review_rating_tier_score < 3;
    let warning_surcharge = if placed_on_credit_watch_or_downgraded {
        spec.supervision_warning_spread_surcharge_bps
    } else {
        0.0
    };
    let total_credit_spread_widening_bps = (spec.rating_notches_downgraded as f64)
        * spec.spread_widening_per_downgrade_tier_bps
        + warning_surcharge;
    let post_review_pure_bond_floor_per_100 = spec.pre_review_pure_bond_floor_per_100
        * (-spec.pure_bond_modified_duration_years * (total_credit_spread_widening_bps / 10_000.0))
            .exp();
    let pure_bond_floor_erosion_per_100 =
        spec.pre_review_pure_bond_floor_per_100 - post_review_pure_bond_floor_per_100;
    let whitelist_discount = if loses_aa_institutional_whitelist_and_repo_eligibility {
        spec.institutional_whitelist_exit_discount_rate
    } else {
        0.0
    };
    let expected_post_review_cb_dirty_price_per_100 = ((spec.pre_review_cb_dirty_price_per_100
        - pure_bond_floor_erosion_per_100)
        * (1.0 - whitelist_discount))
        .max(30.0);
    let total_expected_cb_drawdown_pct = (spec.pre_review_cb_dirty_price_per_100
        - expected_post_review_cb_dirty_price_per_100)
        / spec.pre_review_cb_dirty_price_per_100;
    let report = CbSponsorOngoingSupervisionAndCreditWatchDowngradeReport {
        triggers_sponsor_supervision_special_inquiry,
        placed_on_credit_watch_or_downgraded,
        post_review_rating_tier_score,
        loses_aa_institutional_whitelist_and_repo_eligibility,
        total_credit_spread_widening_bps,
        post_review_pure_bond_floor_per_100,
        pure_bond_floor_erosion_per_100,
        expected_post_review_cb_dirty_price_per_100,
        total_expected_cb_drawdown_pct,
    };
    if [
        report.total_credit_spread_widening_bps,
        report.post_review_pure_bond_floor_per_100,
        report.pure_bond_floor_erosion_per_100,
        report.expected_post_review_cb_dirty_price_per_100,
        report.total_expected_cb_drawdown_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Scenario inputs for a concentration-limited CB repo basket and maintenance top-up.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPledgedBondTriPartyBasketRepoAndCrossRatingSubstitutionSpec {
    pub pledged_cb_par_million_yuan: f64,
    pub cb_dirty_price_per_100: f64,
    pub other_basket_collateral_market_value_million_yuan: f64,
    pub other_basket_collateral_conversion_ratio: f64,
    pub cb_initial_basket_conversion_ratio: f64,
    pub single_cb_basket_concentration_cap_ratio: f64,
    pub target_repo_borrowing_million_yuan: f64,
    pub repo_maintenance_coverage_floor_ratio: f64,
    pub stress_cb_price_drawdown_ratio: f64,
    pub stress_downgrade_conversion_ratio_cut: f64,
    pub substitute_aaa_bond_conversion_ratio: f64,
    pub tri_party_repo_annual_rate: f64,
    pub gc001_benchmark_repo_annual_rate: f64,
    pub cb_expected_annualized_carry_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPledgedBondTriPartyBasketRepoAndCrossRatingSubstitutionReport {
    pub cb_gross_market_value_million_yuan: f64,
    pub total_basket_market_value_million_yuan: f64,
    pub cb_basket_market_value_share_ratio: f64,
    pub eligible_cb_market_value_under_concentration_cap_million_yuan: f64,
    pub concentration_disallowed_cb_market_value_million_yuan: f64,
    pub initial_effective_basket_collateral_million_yuan: f64,
    pub initial_collateral_coverage_ratio: f64,
    pub post_stress_effective_basket_collateral_million_yuan: f64,
    pub post_stress_collateral_coverage_ratio: f64,
    pub required_substitute_aaa_bond_market_value_million_yuan: f64,
    pub annualized_net_leveraged_carry_million_yuan: f64,
    pub tri_party_vs_gc001_funding_spread_bps: f64,
    pub breaches_maintenance_coverage_after_stress: bool,
}

impl CbPledgedBondTriPartyBasketRepoAndCrossRatingSubstitutionSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        other_basket_collateral_market_value_million_yuan: f64,
        other_basket_collateral_conversion_ratio: f64,
        cb_initial_basket_conversion_ratio: f64,
        single_cb_basket_concentration_cap_ratio: f64,
        target_repo_borrowing_million_yuan: f64,
        repo_maintenance_coverage_floor_ratio: f64,
        stress_cb_price_drawdown_ratio: f64,
        stress_downgrade_conversion_ratio_cut: f64,
        substitute_aaa_bond_conversion_ratio: f64,
        tri_party_repo_annual_rate: f64,
        gc001_benchmark_repo_annual_rate: f64,
        cb_expected_annualized_carry_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let pledged_cb_par_million_yuan =
            (ctx.contract.state.outstanding_principal * 0.10).clamp(5.0, 2_000.0);
        let cb_dirty_price_per_100 = bridge.effective_dirty_price_per_100.clamp(70.0, 250.0);
        Ok(Self {
            pledged_cb_par_million_yuan,
            cb_dirty_price_per_100,
            other_basket_collateral_market_value_million_yuan,
            other_basket_collateral_conversion_ratio,
            cb_initial_basket_conversion_ratio,
            single_cb_basket_concentration_cap_ratio,
            target_repo_borrowing_million_yuan,
            repo_maintenance_coverage_floor_ratio,
            stress_cb_price_drawdown_ratio,
            stress_downgrade_conversion_ratio_cut,
            substitute_aaa_bond_conversion_ratio,
            tri_party_repo_annual_rate,
            gc001_benchmark_repo_annual_rate,
            cb_expected_annualized_carry_rate,
        })
    }
}

/// Apply the supplied basket haircut, re-mark the concentration cap after stress,
/// and fund any maintenance shortfall with the supplied substitute conversion ratio.
pub fn evaluate_cb_pledged_bond_tri_party_basket_repo_and_cross_rating_substitution(
    spec: &CbPledgedBondTriPartyBasketRepoAndCrossRatingSubstitutionSpec,
) -> Result<CbPledgedBondTriPartyBasketRepoAndCrossRatingSubstitutionReport, crate::errors::CcbError>
{
    let domains = [
        (spec.pledged_cb_par_million_yuan, 1.0, 5_000.0),
        (spec.cb_dirty_price_per_100, 70.0, 250.0),
        (
            spec.other_basket_collateral_market_value_million_yuan,
            0.0,
            50_000.0,
        ),
        (spec.other_basket_collateral_conversion_ratio, 0.50, 1.00),
        (spec.cb_initial_basket_conversion_ratio, 0.30, 0.90),
        (spec.single_cb_basket_concentration_cap_ratio, 0.05, 0.50),
        (spec.target_repo_borrowing_million_yuan, 1.0, 50_000.0),
        (spec.repo_maintenance_coverage_floor_ratio, 1.00, 1.50),
        (spec.stress_cb_price_drawdown_ratio, 0.0, 0.50),
        (
            spec.stress_downgrade_conversion_ratio_cut,
            0.0,
            spec.cb_initial_basket_conversion_ratio,
        ),
        (spec.substitute_aaa_bond_conversion_ratio, 0.80, 1.00),
        (spec.tri_party_repo_annual_rate, 0.005, 0.10),
        (spec.gc001_benchmark_repo_annual_rate, 0.005, 0.10),
        (spec.cb_expected_annualized_carry_rate, -0.05, 0.25),
    ];
    if domains
        .iter()
        .any(|&(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "tri-party repo basket inputs are outside their finite domains".into(),
        ));
    }
    let cb_gross_market_value_million_yuan =
        spec.pledged_cb_par_million_yuan * (spec.cb_dirty_price_per_100 / 100.0);
    let total_basket_market_value_million_yuan =
        cb_gross_market_value_million_yuan + spec.other_basket_collateral_market_value_million_yuan;
    let cb_basket_market_value_share_ratio =
        cb_gross_market_value_million_yuan / total_basket_market_value_million_yuan;
    let max_single_cb_mv =
        spec.single_cb_basket_concentration_cap_ratio * total_basket_market_value_million_yuan;
    let eligible_cb_market_value_under_concentration_cap_million_yuan =
        cb_gross_market_value_million_yuan.min(max_single_cb_mv);
    let concentration_disallowed_cb_market_value_million_yuan = (cb_gross_market_value_million_yuan
        - eligible_cb_market_value_under_concentration_cap_million_yuan)
        .max(0.0);
    let other_effective_collateral = spec.other_basket_collateral_market_value_million_yuan
        * spec.other_basket_collateral_conversion_ratio;
    let initial_effective_basket_collateral_million_yuan = other_effective_collateral
        + eligible_cb_market_value_under_concentration_cap_million_yuan
            * spec.cb_initial_basket_conversion_ratio;
    let initial_collateral_coverage_ratio =
        initial_effective_basket_collateral_million_yuan / spec.target_repo_borrowing_million_yuan;
    let post_stress_cb_mv =
        cb_gross_market_value_million_yuan * (1.0 - spec.stress_cb_price_drawdown_ratio);
    let post_stress_total_mv =
        post_stress_cb_mv + spec.other_basket_collateral_market_value_million_yuan;
    let post_stress_eligible_cb_mv =
        post_stress_cb_mv.min(spec.single_cb_basket_concentration_cap_ratio * post_stress_total_mv);
    let post_stress_cb_conversion_ratio = (spec.cb_initial_basket_conversion_ratio
        - spec.stress_downgrade_conversion_ratio_cut)
        .max(0.0);
    let post_stress_effective_basket_collateral_million_yuan =
        other_effective_collateral + post_stress_eligible_cb_mv * post_stress_cb_conversion_ratio;
    let post_stress_collateral_coverage_ratio = post_stress_effective_basket_collateral_million_yuan
        / spec.target_repo_borrowing_million_yuan;
    let required_effective_collateral =
        spec.target_repo_borrowing_million_yuan * spec.repo_maintenance_coverage_floor_ratio;
    let effective_collateral_shortfall = (required_effective_collateral
        - post_stress_effective_basket_collateral_million_yuan)
        .max(0.0);
    let required_substitute_aaa_bond_market_value_million_yuan =
        effective_collateral_shortfall / spec.substitute_aaa_bond_conversion_ratio;
    let annualized_net_leveraged_carry_million_yuan = cb_gross_market_value_million_yuan
        * spec.cb_expected_annualized_carry_rate
        - spec.target_repo_borrowing_million_yuan * spec.tri_party_repo_annual_rate;
    let tri_party_vs_gc001_funding_spread_bps =
        10_000.0 * (spec.tri_party_repo_annual_rate - spec.gc001_benchmark_repo_annual_rate);
    let breaches_maintenance_coverage_after_stress =
        post_stress_collateral_coverage_ratio < spec.repo_maintenance_coverage_floor_ratio;
    let report = CbPledgedBondTriPartyBasketRepoAndCrossRatingSubstitutionReport {
        cb_gross_market_value_million_yuan,
        total_basket_market_value_million_yuan,
        cb_basket_market_value_share_ratio,
        eligible_cb_market_value_under_concentration_cap_million_yuan,
        concentration_disallowed_cb_market_value_million_yuan,
        initial_effective_basket_collateral_million_yuan,
        initial_collateral_coverage_ratio,
        post_stress_effective_basket_collateral_million_yuan,
        post_stress_collateral_coverage_ratio,
        required_substitute_aaa_bond_market_value_million_yuan,
        annualized_net_leveraged_carry_million_yuan,
        tri_party_vs_gc001_funding_spread_bps,
        breaches_maintenance_coverage_after_stress,
    };
    if [
        report.cb_gross_market_value_million_yuan,
        report.total_basket_market_value_million_yuan,
        report.cb_basket_market_value_share_ratio,
        report.eligible_cb_market_value_under_concentration_cap_million_yuan,
        report.concentration_disallowed_cb_market_value_million_yuan,
        report.initial_effective_basket_collateral_million_yuan,
        report.initial_collateral_coverage_ratio,
        report.post_stress_effective_basket_collateral_million_yuan,
        report.post_stress_collateral_coverage_ratio,
        report.required_substitute_aaa_bond_market_value_million_yuan,
        report.annualized_net_leveraged_carry_million_yuan,
        report.tri_party_vs_gc001_funding_spread_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "tri-party repo basket result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Supplied swap and buyback assumptions. The fee applies to gross
/// collateral and funding to the haircut-adjusted amount. Price support
/// includes one year of positive funding savings on the full dirty price.
/// The leverage figure assumes repeated reinvestment at a constant haircut.
/// These are scenario assumptions, separate from facility eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPbocSfisfSwapAndBuybackRelendingSupportSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub current_cb_bond_floor_per_100: f64,
    /// Price sensitivity to one unit of conversion parity. The context
    /// bridge uses the clipped engine delta as a proxy or 0.50 if absent.
    /// Supply a parity-normalized delta for a direct sensitivity estimate.
    pub cb_effective_delta: f64,
    pub sfisf_pledge_haircut_ratio: f64,
    pub pboc_sfisf_swap_fee_rate: f64,
    pub interbank_cgb_repo_funding_rate: f64,
    pub baseline_non_sfisf_funding_rate: f64,
    pub buyback_relending_loan_rate: f64,
    pub underlying_stock_dividend_yield: f64,
    pub relending_buyback_share_of_free_float: f64,
    pub buyback_price_impact_elasticity: f64,
}

impl CbPbocSfisfSwapAndBuybackRelendingSupportSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        sfisf_pledge_haircut_ratio: f64,
        pboc_sfisf_swap_fee_rate: f64,
        interbank_cgb_repo_funding_rate: f64,
        baseline_non_sfisf_funding_rate: f64,
        buyback_relending_loan_rate: f64,
        underlying_stock_dividend_yield: f64,
        relending_buyback_share_of_free_float: f64,
        buyback_price_impact_elasticity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_effective_delta = ctx
            .valuation_report
            .map_or(0.50, |r| r.greeks.delta.clamp(0.0, 1.0));
        let spec = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(60.0, 400.0),
            current_conversion_parity_per_100: bridge.parity_per_100.clamp(30.0, 400.0),
            current_cb_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 150.0),
            cb_effective_delta,
            sfisf_pledge_haircut_ratio,
            pboc_sfisf_swap_fee_rate,
            interbank_cgb_repo_funding_rate,
            baseline_non_sfisf_funding_rate,
            buyback_relending_loan_rate,
            underlying_stock_dividend_yield,
            relending_buyback_share_of_free_float,
            buyback_price_impact_elasticity,
        };
        let _ = evaluate_cb_pboc_sfisf_swap_and_buyback_relending_support(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPbocSfisfSwapAndBuybackRelendingSupportReport {
    pub sfisf_effective_all_in_funding_rate: f64,
    pub sfisf_annual_funding_cost_saving_bps: f64,
    pub sfisf_pledge_leverage_multiplier: f64,
    pub buyback_relending_dividend_carry_spread_bps: f64,
    pub expected_stock_price_support_uplift_pct: f64,
    pub post_support_conversion_parity_per_100: f64,
    pub cb_delta_transmitted_price_uplift_per_100: f64,
    pub post_policy_fair_cb_dirty_price_per_100: f64,
    pub is_relending_self_funding_positive_carry: bool,
}

pub fn evaluate_cb_pboc_sfisf_swap_and_buyback_relending_support(
    spec: &CbPbocSfisfSwapAndBuybackRelendingSupportSpec,
) -> Result<CbPbocSfisfSwapAndBuybackRelendingSupportReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid swap-facility and buyback re-lending support inputs".into(),
        )
    };
    if [
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.current_cb_bond_floor_per_100,
        spec.cb_effective_delta,
        spec.sfisf_pledge_haircut_ratio,
        spec.pboc_sfisf_swap_fee_rate,
        spec.interbank_cgb_repo_funding_rate,
        spec.baseline_non_sfisf_funding_rate,
        spec.buyback_relending_loan_rate,
        spec.underlying_stock_dividend_yield,
        spec.relending_buyback_share_of_free_float,
        spec.buyback_price_impact_elasticity,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(60.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        || !(30.0..=400.0).contains(&spec.current_conversion_parity_per_100)
        || !(50.0..=150.0).contains(&spec.current_cb_bond_floor_per_100)
        || !(0.0..=1.0).contains(&spec.cb_effective_delta)
        || !(0.05..=0.50).contains(&spec.sfisf_pledge_haircut_ratio)
        || !(0.0005..=0.015).contains(&spec.pboc_sfisf_swap_fee_rate)
        || !(0.005..=0.06).contains(&spec.interbank_cgb_repo_funding_rate)
        || !(0.01..=0.10).contains(&spec.baseline_non_sfisf_funding_rate)
        || spec.baseline_non_sfisf_funding_rate < spec.interbank_cgb_repo_funding_rate
        || !(0.01..=0.05).contains(&spec.buyback_relending_loan_rate)
        || !(0.0..=0.15).contains(&spec.underlying_stock_dividend_yield)
        || !(0.0..=0.25).contains(&spec.relending_buyback_share_of_free_float)
        || !(0.10..=3.0).contains(&spec.buyback_price_impact_elasticity)
    {
        return Err(invalid());
    }
    let sfisf_effective_all_in_funding_rate = spec.interbank_cgb_repo_funding_rate
        + spec.pboc_sfisf_swap_fee_rate / (1.0 - spec.sfisf_pledge_haircut_ratio);
    let sfisf_annual_funding_cost_saving_bps =
        (spec.baseline_non_sfisf_funding_rate - sfisf_effective_all_in_funding_rate).max(0.0)
            * 10_000.0;
    let sfisf_pledge_leverage_multiplier = 1.0 / spec.sfisf_pledge_haircut_ratio;
    let buyback_relending_dividend_carry_spread_bps =
        (spec.underlying_stock_dividend_yield - spec.buyback_relending_loan_rate) * 10_000.0;
    let expected_stock_price_support_uplift_pct =
        spec.buyback_price_impact_elasticity * spec.relending_buyback_share_of_free_float;
    let post_support_conversion_parity_per_100 =
        spec.current_conversion_parity_per_100 * (1.0 + expected_stock_price_support_uplift_pct);
    let cb_delta_transmitted_price_uplift_per_100 = spec.cb_effective_delta
        * spec.current_conversion_parity_per_100
        * expected_stock_price_support_uplift_pct
        + spec.current_cb_dirty_price_per_100 * (sfisf_annual_funding_cost_saving_bps * 1e-4);
    let post_policy_fair_cb_dirty_price_per_100 = spec
        .current_cb_bond_floor_per_100
        .max(spec.current_cb_dirty_price_per_100 + cb_delta_transmitted_price_uplift_per_100);
    let is_relending_self_funding_positive_carry =
        spec.underlying_stock_dividend_yield >= spec.buyback_relending_loan_rate;
    Ok(CbPbocSfisfSwapAndBuybackRelendingSupportReport {
        sfisf_effective_all_in_funding_rate,
        sfisf_annual_funding_cost_saving_bps,
        sfisf_pledge_leverage_multiplier,
        buyback_relending_dividend_carry_spread_bps,
        expected_stock_price_support_uplift_pct,
        post_support_conversion_parity_per_100,
        cb_delta_transmitted_price_uplift_per_100,
        post_policy_fair_cb_dirty_price_per_100,
        is_relending_self_funding_positive_carry,
    })
}

/// Supplied issuer/bond rating scores and institutional credit-veto assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSplitIssuerVsBondRatingWedgeAndInternalCreditCutoffSpec {
    pub standalone_issuer_rating_notch_score: f64,
    pub headline_bond_rating_notch_score: f64,
    pub institutional_min_issuer_rating_cutoff: f64,
    pub matched_headline_rating_cb_oas_bps: f64,
    pub standalone_issuer_unenhanced_oas_bps: f64,
    pub guarantor_issuer_default_correlation: f64,
    pub look_through_institutional_market_share: f64,
    pub segmentation_illiquidity_penalty_bps_per_notch: f64,
    pub unadjusted_headline_bond_floor_per_100: f64,
    pub modified_duration_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSplitIssuerVsBondRatingWedgeAndInternalCreditCutoffReport {
    pub rating_split_notch_wedge: f64,
    pub triggers_institutional_look_through_veto: bool,
    pub excluded_institutional_demand_fraction: f64,
    pub wrong_way_correlation_look_through_weight: f64,
    pub credit_look_through_spread_addon_bps: f64,
    pub segmentation_illiquidity_spread_addon_bps: f64,
    pub effective_split_rated_cb_oas_bps: f64,
    pub look_through_adjusted_bond_floor_per_100: f64,
    pub split_rating_bond_floor_haircut_per_100: f64,
}

pub fn evaluate_cb_split_issuer_vs_bond_rating_wedge_and_internal_credit_cutoff(
    spec: &CbSplitIssuerVsBondRatingWedgeAndInternalCreditCutoffSpec,
) -> Result<CbSplitIssuerVsBondRatingWedgeAndInternalCreditCutoffReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid split issuer/bond rating and institutional credit-cutoff inputs".into(),
        )
    };
    if [
        spec.standalone_issuer_rating_notch_score,
        spec.headline_bond_rating_notch_score,
        spec.institutional_min_issuer_rating_cutoff,
        spec.matched_headline_rating_cb_oas_bps,
        spec.standalone_issuer_unenhanced_oas_bps,
        spec.guarantor_issuer_default_correlation,
        spec.look_through_institutional_market_share,
        spec.segmentation_illiquidity_penalty_bps_per_notch,
        spec.unadjusted_headline_bond_floor_per_100,
        spec.modified_duration_years,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(1.0..=10.0).contains(&spec.standalone_issuer_rating_notch_score)
        || !(spec.standalone_issuer_rating_notch_score..=10.0)
            .contains(&spec.headline_bond_rating_notch_score)
        || !(4.0..=8.0).contains(&spec.institutional_min_issuer_rating_cutoff)
        || !(20.0..=1_000.0).contains(&spec.matched_headline_rating_cb_oas_bps)
        || !(spec.matched_headline_rating_cb_oas_bps..=2_500.0)
            .contains(&spec.standalone_issuer_unenhanced_oas_bps)
        || !(0.0..=0.95).contains(&spec.guarantor_issuer_default_correlation)
        || !(0.05..=0.95).contains(&spec.look_through_institutional_market_share)
        || !(5.0..=200.0).contains(&spec.segmentation_illiquidity_penalty_bps_per_notch)
        || !(60.0..=130.0).contains(&spec.unadjusted_headline_bond_floor_per_100)
        || !(0.25..=6.0).contains(&spec.modified_duration_years)
    {
        return Err(invalid());
    }
    let rating_split_notch_wedge =
        spec.headline_bond_rating_notch_score - spec.standalone_issuer_rating_notch_score;
    let triggers_institutional_look_through_veto =
        spec.standalone_issuer_rating_notch_score < spec.institutional_min_issuer_rating_cutoff;
    let excluded_institutional_demand_fraction = if triggers_institutional_look_through_veto {
        spec.look_through_institutional_market_share
            * ((spec.institutional_min_issuer_rating_cutoff
                - spec.standalone_issuer_rating_notch_score)
                / 2.0)
                .clamp(0.25, 1.0)
    } else {
        0.0
    };
    let wrong_way_correlation_look_through_weight =
        (0.20 + 0.80 * spec.guarantor_issuer_default_correlation).clamp(0.0, 1.0);
    let credit_look_through_spread_addon_bps = wrong_way_correlation_look_through_weight
        * (spec.standalone_issuer_unenhanced_oas_bps - spec.matched_headline_rating_cb_oas_bps);
    let segmentation_illiquidity_spread_addon_bps = excluded_institutional_demand_fraction
        * rating_split_notch_wedge
        * spec.segmentation_illiquidity_penalty_bps_per_notch;
    let effective_split_rated_cb_oas_bps = spec.matched_headline_rating_cb_oas_bps
        + credit_look_through_spread_addon_bps
        + segmentation_illiquidity_spread_addon_bps;
    let look_through_adjusted_bond_floor_per_100 = spec.unadjusted_headline_bond_floor_per_100
        * (-spec.modified_duration_years
            * (credit_look_through_spread_addon_bps + segmentation_illiquidity_spread_addon_bps)
            * 1e-4)
            .exp();
    let split_rating_bond_floor_haircut_per_100 =
        spec.unadjusted_headline_bond_floor_per_100 - look_through_adjusted_bond_floor_per_100;
    Ok(
        CbSplitIssuerVsBondRatingWedgeAndInternalCreditCutoffReport {
            rating_split_notch_wedge,
            triggers_institutional_look_through_veto,
            excluded_institutional_demand_fraction,
            wrong_way_correlation_look_through_weight,
            credit_look_through_spread_addon_bps,
            segmentation_illiquidity_spread_addon_bps,
            effective_split_rated_cb_oas_bps,
            look_through_adjusted_bond_floor_per_100,
            split_rating_bond_floor_haircut_per_100,
        },
    )
}
