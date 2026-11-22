//! A-H dual-listed parity, cross-border QFII/TRS/SBLC, BSE/NEEQ transfer and custodial tiers, ETF/futures basis, and primary listing lifecycle analytics.

use super::common::all_finite;
use super::*;
use serde::{Deserialize, Serialize};

/// Inputs to the shareholder preemptive-placement allocation calculation used
/// for Chinese exchange convertible-bond offerings.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreemptivePlacementSpec {
    pub venue: crate::contract::Venue,
    /// Total CB issue par amount in RMB.
    pub issue_par_amount: f64,
    /// Total issuer common shares eligible for placement.
    pub total_common_shares: f64,
    /// Investor's held common shares on the T-1 equity record date.
    pub investor_shares: f64,
    /// SSE exact-algorithm fractional-hand carry cutoff in (0, 1].
    pub sse_exact_carry_cutoff: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct PreemptivePlacementReport {
    pub placement_par_per_share: f64,
    pub placement_unit_par: f64,
    pub theoretical_units: f64,
    pub base_integer_units: u64,
    pub fractional_remainder: f64,
    pub fractional_carry_awarded: bool,
    pub allocated_units: u64,
    pub allocated_par_amount: f64,
    pub min_shares_for_one_unit: u64,
}

pub fn evaluate_preemptive_placement_allocation(
    spec: &PreemptivePlacementSpec,
) -> Result<PreemptivePlacementReport, crate::errors::CbPricingError> {
    if !spec.issue_par_amount.is_finite()
        || spec.issue_par_amount <= 0.0
        || !spec.total_common_shares.is_finite()
        || spec.total_common_shares <= 0.0
        || !spec.investor_shares.is_finite()
        || spec.investor_shares < 0.0
        || !spec.sse_exact_carry_cutoff.is_finite()
        || spec.sse_exact_carry_cutoff <= 0.0
        || spec.sse_exact_carry_cutoff > 1.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "preemptive-placement inputs are outside their finite domain".into(),
        ));
    }
    let placement_par_per_share = spec.issue_par_amount / spec.total_common_shares;
    let placement_unit_par = match spec.venue {
        crate::contract::Venue::Sse => 1_000.0,
        crate::contract::Venue::Szse | crate::contract::Venue::Cibm => 100.0,
    };
    let theoretical_units = spec.investor_shares * placement_par_per_share / placement_unit_par;
    if !placement_par_per_share.is_finite() || !theoretical_units.is_finite() {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "preemptive-placement arithmetic is non-finite".into(),
        ));
    }
    let base_integer_units = (theoretical_units + 1e-12).floor() as u64;
    let fractional_remainder = (theoretical_units - base_integer_units as f64).clamp(0.0, 1.0);
    let fractional_carry_awarded = match spec.venue {
        crate::contract::Venue::Sse => fractional_remainder + 1e-9 >= spec.sse_exact_carry_cutoff,
        crate::contract::Venue::Szse | crate::contract::Venue::Cibm => false,
    };
    let allocated_units = base_integer_units + u64::from(fractional_carry_awarded);
    let allocated_par_amount = allocated_units as f64 * placement_unit_par;
    let min_units_shares = match spec.venue {
        crate::contract::Venue::Sse => {
            spec.sse_exact_carry_cutoff * placement_unit_par / placement_par_per_share
        }
        crate::contract::Venue::Szse | crate::contract::Venue::Cibm => {
            placement_unit_par / placement_par_per_share
        }
    };
    let min_shares_for_one_unit = (min_units_shares - 1e-9).ceil().max(1.0) as u64;
    Ok(PreemptivePlacementReport {
        placement_par_per_share,
        placement_unit_par,
        theoretical_units,
        base_integer_units,
        fractional_remainder,
        fractional_carry_awarded,
        allocated_units,
        allocated_par_amount,
        min_shares_for_one_unit,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbIpoSubscriptionSpec {
    pub venue: crate::contract::Venue,
    /// Total CB issue par amount in RMB.
    pub issue_par_amount: f64,
    /// Fraction of issue placed with existing shareholders in [0.0, 1.0).
    pub shareholder_placement_ratio: f64,
    /// Total valid online lottery subscription demand in RMB.
    pub online_total_subscription_par: f64,
    /// Per-account maximum online subscription par.
    pub per_account_subscription_par: f64,
    /// Underlying stock price on the T-1 equity record date.
    pub record_date_spot: f64,
    /// Initial conversion price K_0.
    pub initial_conversion_price: f64,
    /// Expected peer conversion premium rate on listing day.
    pub expected_listing_premium_rate: f64,
    /// Total issuer common shares eligible for placement.
    pub total_common_shares: f64,
    /// Investor held shares on T-1 for preemptive placement evaluation.
    pub investor_shares: f64,
    /// SSE exact-algorithm fractional-hand carry cutoff in (0, 1].
    pub sse_exact_carry_cutoff: f64,
    /// Round-trip equity + CB transaction cost rate.
    pub round_trip_cost_rate: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CbIpoSubscriptionReport {
    pub online_pool_par_amount: f64,
    pub online_lottery_win_rate: f64,
    pub expected_winning_par_per_account: f64,
    pub initial_parity_100: f64,
    pub unconstrained_listing_price_100: f64,
    /// Capped by SSE/SZSE Day-1 [43.3, 157.3] RMB circuit-breaker range.
    pub first_day_capped_listing_price_100: f64,
    pub expected_online_profit_per_account: f64,
    pub placement_allocated_par: f64,
    pub placement_expected_cb_profit: f64,
    /// Maximum T-day stock drop fraction before the placement strategy loses money.
    pub placement_stock_safety_buffer_pct: f64,
}

pub fn evaluate_cb_ipo_subscription_and_placement_safety_buffer(
    spec: &CbIpoSubscriptionSpec,
) -> Result<CbIpoSubscriptionReport, crate::errors::CbPricingError> {
    let numeric_inputs = [
        spec.issue_par_amount,
        spec.shareholder_placement_ratio,
        spec.online_total_subscription_par,
        spec.per_account_subscription_par,
        spec.record_date_spot,
        spec.initial_conversion_price,
        spec.expected_listing_premium_rate,
        spec.total_common_shares,
        spec.investor_shares,
        spec.sse_exact_carry_cutoff,
        spec.round_trip_cost_rate,
    ];
    if !all_finite(&numeric_inputs)
        || spec.issue_par_amount <= 0.0
        || !(0.0..1.0).contains(&spec.shareholder_placement_ratio)
        || spec.online_total_subscription_par <= 0.0
        || spec.per_account_subscription_par <= 0.0
        || spec.record_date_spot <= 0.0
        || spec.initial_conversion_price <= 0.0
        || spec.expected_listing_premium_rate <= -1.0
        || spec.total_common_shares <= 0.0
        || spec.investor_shares < 0.0
        || spec.sse_exact_carry_cutoff <= 0.0
        || spec.sse_exact_carry_cutoff > 1.0
        || spec.round_trip_cost_rate < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "IPO subscription and placement inputs are outside their finite domain".into(),
        ));
    }
    let online_pool_par_amount = spec.issue_par_amount * (1.0 - spec.shareholder_placement_ratio);
    let online_lottery_win_rate =
        (online_pool_par_amount / spec.online_total_subscription_par).clamp(0.0, 1.0);
    let expected_winning_par_per_account =
        spec.per_account_subscription_par * online_lottery_win_rate;
    let initial_parity_100 = 100.0 * spec.record_date_spot / spec.initial_conversion_price;
    let unconstrained_listing_price_100 =
        initial_parity_100 * (1.0 + spec.expected_listing_premium_rate);
    let first_day_capped_listing_price_100 = unconstrained_listing_price_100.clamp(43.3, 157.3);
    let listing_return = first_day_capped_listing_price_100 / 100.0 - 1.0;
    let expected_online_profit_per_account = expected_winning_par_per_account * listing_return;
    let placement = evaluate_preemptive_placement_allocation(&PreemptivePlacementSpec {
        venue: spec.venue,
        issue_par_amount: spec.issue_par_amount,
        total_common_shares: spec.total_common_shares,
        investor_shares: spec.investor_shares,
        sse_exact_carry_cutoff: spec.sse_exact_carry_cutoff,
    })?;
    let placement_allocated_par = placement.allocated_par_amount;
    let placement_expected_cb_profit = placement_allocated_par * listing_return;
    let placement_stock_safety_buffer_pct = if spec.investor_shares > 0.0 {
        let equity_notional = spec.investor_shares * spec.record_date_spot;
        (placement_expected_cb_profit - equity_notional * spec.round_trip_cost_rate)
            / equity_notional
    } else {
        0.0
    };
    let report = CbIpoSubscriptionReport {
        online_pool_par_amount,
        online_lottery_win_rate,
        expected_winning_par_per_account,
        initial_parity_100,
        unconstrained_listing_price_100,
        first_day_capped_listing_price_100,
        expected_online_profit_per_account,
        placement_allocated_par,
        placement_expected_cb_profit,
        placement_stock_safety_buffer_pct,
    };
    if [
        report.online_pool_par_amount,
        report.online_lottery_win_rate,
        report.expected_winning_par_per_account,
        report.initial_parity_100,
        report.unconstrained_listing_price_100,
        report.first_day_capped_listing_price_100,
        report.expected_online_profit_per_account,
        report.placement_allocated_par,
        report.placement_expected_cb_profit,
        report.placement_stock_safety_buffer_pct,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        Ok(report)
    } else {
        Err(crate::errors::CbPricingError::NonFiniteResult)
    }
}

/// Controlling-shareholder placement and six-month lockup inputs for a
/// Chinese exchange convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ControllingShareholderPlacementSpec {
    pub venue: crate::contract::Venue,
    pub issue_par_amount: f64,
    pub total_common_shares: f64,
    pub shareholder_held_shares: f64,
    pub spot_price: f64,
    pub initial_conversion_price: f64,
    pub expected_listing_clean_price_100: f64,
    pub lockup_years: f64,
    pub pledge_repo_financing_rate_annual: f64,
    pub pledge_advance_rate: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub equity_volatility: f64,
    pub first_year_coupon_rate: f64,
    pub put_hedge_strike_moneyness: f64,
    pub call_overwrite_strike_moneyness: f64,
}

/// Placement allocation, financing carry, and collar-hedge analytics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ControllingShareholderPlacementReport {
    pub shareholding_ratio: f64,
    pub subject_to_six_month_short_swing_lockup: bool,
    pub allocated_par_amount: f64,
    pub anti_dilution_ownership_preserved_pct: f64,
    pub repo_financed_amount: f64,
    pub self_funded_equity_cash: f64,
    pub lockup_financing_interest_cost: f64,
    pub lockup_accrued_coupon_income: f64,
    pub lockup_illiquidity_put_discount_100: f64,
    pub collar_hedge_net_cost_rmb: f64,
    pub unhedged_expected_net_profit_rmb: f64,
    pub collar_hedged_expected_net_profit_rmb: f64,
    pub levered_return_on_self_funded_cash: f64,
    pub breakeven_post_lockup_clean_price_100: f64,
}

/// Evaluate preferential placement, pledge-repo carry, and a stock collar
/// for a shareholder subject to the PRC short-swing lockup rule.
pub fn evaluate_controlling_shareholder_cb_placement(
    spec: &ControllingShareholderPlacementSpec,
) -> Result<ControllingShareholderPlacementReport, crate::errors::CcbError> {
    let scalar_inputs = [
        spec.issue_par_amount,
        spec.total_common_shares,
        spec.shareholder_held_shares,
        spec.spot_price,
        spec.initial_conversion_price,
        spec.expected_listing_clean_price_100,
        spec.lockup_years,
        spec.pledge_repo_financing_rate_annual,
        spec.pledge_advance_rate,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.equity_volatility,
        spec.first_year_coupon_rate,
        spec.put_hedge_strike_moneyness,
        spec.call_overwrite_strike_moneyness,
    ];
    if !all_finite(&scalar_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "controlling-shareholder placement inputs must be finite".into(),
        ));
    }
    if spec.issue_par_amount <= 0.0
        || spec.total_common_shares <= 0.0
        || spec.shareholder_held_shares <= 0.0
        || spec.shareholder_held_shares > spec.total_common_shares
        || spec.spot_price <= 0.0
        || spec.initial_conversion_price <= 0.0
        || spec.expected_listing_clean_price_100 <= 0.0
        || spec.lockup_years <= 0.0
        || spec.lockup_years > 3.0
        || spec.pledge_repo_financing_rate_annual < 0.0
        || !(0.0..=0.95).contains(&spec.pledge_advance_rate)
        || spec.equity_volatility <= 0.0
        || spec.first_year_coupon_rate < 0.0
        || spec.put_hedge_strike_moneyness <= 0.2
        || spec.put_hedge_strike_moneyness > 1.0
        || !(1.0..3.0).contains(&spec.call_overwrite_strike_moneyness)
        || spec.call_overwrite_strike_moneyness <= spec.put_hedge_strike_moneyness
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "controlling-shareholder placement inputs are outside their domain".into(),
        ));
    }

    let shareholding_ratio = spec.shareholder_held_shares / spec.total_common_shares;
    let subject_to_six_month_short_swing_lockup = shareholding_ratio >= 0.05;
    let placement = evaluate_preemptive_placement_allocation(&PreemptivePlacementSpec {
        venue: spec.venue,
        issue_par_amount: spec.issue_par_amount,
        total_common_shares: spec.total_common_shares,
        investor_shares: spec.shareholder_held_shares,
        sse_exact_carry_cutoff: 0.5,
    })?;
    let allocated_par_amount = placement.allocated_par_amount;

    let new_shares = spec.issue_par_amount / spec.initial_conversion_price;
    let diluted_ratio =
        spec.shareholder_held_shares / (spec.total_common_shares + new_shares).max(1e-12);
    let anti_dilution_ownership_preserved_pct = shareholding_ratio - diluted_ratio;

    let repo_financed_amount = allocated_par_amount * spec.pledge_advance_rate;
    let self_funded_equity_cash = (allocated_par_amount - repo_financed_amount).max(1e-6);
    let effective_lockup_years = if subject_to_six_month_short_swing_lockup {
        spec.lockup_years
    } else {
        0.0
    };
    let lockup_financing_interest_cost =
        repo_financed_amount * spec.pledge_repo_financing_rate_annual * effective_lockup_years;
    let lockup_accrued_coupon_income =
        allocated_par_amount * spec.first_year_coupon_rate * effective_lockup_years;

    let conversion_ratio_per_100 = 100.0 / spec.initial_conversion_price;
    let delta_fraction = ql_vol::black_scholes_delta(
        spec.spot_price,
        spec.initial_conversion_price,
        spec.equity_volatility,
        spec.lockup_years.max(0.5),
        spec.risk_free_rate,
        spec.dividend_yield,
        true,
    )
    .clamp(0.15, 0.95);
    let effective_cb_volatility = delta_fraction * spec.equity_volatility;
    let lockup_illiquidity_put_discount_100 = if subject_to_six_month_short_swing_lockup {
        ql_vol::black_scholes_price(
            spec.expected_listing_clean_price_100,
            spec.expected_listing_clean_price_100,
            effective_cb_volatility,
            spec.lockup_years,
            spec.risk_free_rate,
            spec.first_year_coupon_rate,
            false,
        )
    } else {
        0.0
    };

    let n_delta = allocated_par_amount / 100.0 * conversion_ratio_per_100 * delta_fraction;
    let put_strike = spec.spot_price * spec.put_hedge_strike_moneyness;
    let call_strike = spec.spot_price * spec.call_overwrite_strike_moneyness;
    let protective_put = ql_vol::black_scholes_price(
        spec.spot_price,
        put_strike,
        spec.equity_volatility,
        spec.lockup_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        false,
    );
    let overwritten_call = ql_vol::black_scholes_price(
        spec.spot_price,
        call_strike,
        spec.equity_volatility,
        spec.lockup_years,
        spec.risk_free_rate,
        spec.dividend_yield,
        true,
    );
    let collar_hedge_net_cost_rmb = if subject_to_six_month_short_swing_lockup {
        n_delta * (protective_put - overwritten_call)
    } else {
        0.0
    };

    let gross_gain = allocated_par_amount * (spec.expected_listing_clean_price_100 / 100.0 - 1.0);
    let unhedged_expected_net_profit_rmb =
        gross_gain + lockup_accrued_coupon_income - lockup_financing_interest_cost;
    let collar_hedged_expected_net_profit_rmb =
        unhedged_expected_net_profit_rmb - collar_hedge_net_cost_rmb;
    let levered_return_on_self_funded_cash =
        unhedged_expected_net_profit_rmb / self_funded_equity_cash;
    let breakeven_post_lockup_clean_price_100 = 100.0
        * (1.0
            + (lockup_financing_interest_cost - lockup_accrued_coupon_income)
                / allocated_par_amount.max(1e-6));

    let report = ControllingShareholderPlacementReport {
        shareholding_ratio,
        subject_to_six_month_short_swing_lockup,
        allocated_par_amount,
        anti_dilution_ownership_preserved_pct,
        repo_financed_amount,
        self_funded_equity_cash,
        lockup_financing_interest_cost,
        lockup_accrued_coupon_income,
        lockup_illiquidity_put_discount_100,
        collar_hedge_net_cost_rmb,
        unhedged_expected_net_profit_rmb,
        collar_hedged_expected_net_profit_rmb,
        levered_return_on_self_funded_cash,
        breakeven_post_lockup_clean_price_100,
    };
    let outputs = [
        report.shareholding_ratio,
        report.allocated_par_amount,
        report.anti_dilution_ownership_preserved_pct,
        report.repo_financed_amount,
        report.self_funded_equity_cash,
        report.lockup_financing_interest_cost,
        report.lockup_accrued_coupon_income,
        report.lockup_illiquidity_put_discount_100,
        report.collar_hedge_net_cost_rmb,
        report.unhedged_expected_net_profit_rmb,
        report.collar_hedged_expected_net_profit_rmb,
        report.levered_return_on_self_funded_cash,
        report.breakeven_post_lockup_clean_price_100,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::NonFiniteResult);
    }
    Ok(report)
}

/// Specification for Chinese convertible bond listing-day valuation, call-auction band, and IPO flipper pressure.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbListingDayPricingSpec {
    /// Total CB issue size (RMB par, `> 0`).
    pub issue_size_rmb: f64,
    /// Share of issue placed with existing shareholders (`原股东配售比例`, in `[0, 1]`).
    pub shareholder_placement_share: f64,
    /// Share of issue held by controlling shareholder subject to 6-month lockup (`控股股东限售比例`, in `[0, shareholder_placement_share]`).
    pub locked_controlling_shareholder_share: f64,
    /// Expected Day-1 sell fraction among unrestricted shareholder-placed units (`in [0, 1]`).
    pub unrestricted_shareholder_day1_flip_rate: f64,
    /// Expected Day-1 sell fraction among online lottery retail winners (`网上中签首日抛售率`, in `[0, 1]`).
    pub online_lottery_day1_flip_rate: f64,
    /// Underlying stock price on listing morning (`> 0`).
    pub listing_morning_spot: f64,
    /// Initial conversion price (`> 0`).
    pub initial_conversion_price: f64,
    /// Pure bond floor per 100 par (`> 0`).
    pub pure_bond_floor_100: f64,
    /// Seasoned peer benchmark conversion premium rate at current parity (`>= -0.2`).
    pub peer_benchmark_conversion_premium_rate: f64,
    /// Seasoned peer benchmark pure-bond premium rate (`>= 0`).
    pub peer_benchmark_bond_floor_premium_rate: f64,
    /// Weight on parity-based valuation vs. bond-floor valuation in `[0, 1]`.
    pub parity_valuation_weight: f64,
    /// Expected Day-1 institutional & market-maker absorption demand (RMB, `> 0`).
    pub day1_institutional_absorption_demand_rmb: f64,
    /// Supply-demand price elasticity coefficient in `(0, 0.5]`.
    pub flipper_supply_discount_elasticity: f64,
}

impl CbListingDayPricingSpec {
    /// Use market spot, the resolved conversion price and the bridge floor per
    /// 100; issue-level placement and listing-day demand remain caller inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        issue_size_rmb: f64,
        shareholder_placement_share: f64,
        locked_controlling_shareholder_share: f64,
        unrestricted_shareholder_day1_flip_rate: f64,
        online_lottery_day1_flip_rate: f64,
        peer_benchmark_conversion_premium_rate: f64,
        peer_benchmark_bond_floor_premium_rate: f64,
        parity_valuation_weight: f64,
        day1_institutional_absorption_demand_rmb: f64,
        flipper_supply_discount_elasticity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            issue_size_rmb,
            shareholder_placement_share,
            locked_controlling_shareholder_share,
            unrestricted_shareholder_day1_flip_rate,
            online_lottery_day1_flip_rate,
            listing_morning_spot: ctx.market.spot,
            initial_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            pure_bond_floor_100: bridge.engine_bond_floor_per_100,
            peer_benchmark_conversion_premium_rate,
            peer_benchmark_bond_floor_premium_rate,
            parity_valuation_weight,
            day1_institutional_absorption_demand_rmb,
            flipper_supply_discount_elasticity,
        };
        evaluate_cb_listing_day_pricing_and_flipper_pressure(&candidate)?;
        Ok(candidate)
    }
}

/// Report for Chinese convertible bond listing-day valuation, call-auction band, and IPO flipper pressure.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbListingDayPricingReport {
    /// Listing-morning conversion parity per 100 par.
    pub listing_parity_100: f64,
    /// Seasoned fundamental fair clean price per 100 par before Day-1 flipper discount.
    pub fundamental_fair_clean_price_100: f64,
    /// Immediately tradable unrestricted par amount on Day 1 (RMB).
    pub day1_tradable_float_par_rmb: f64,
    /// Expected Day-1 IPO flipper sell par amount (RMB).
    pub expected_day1_flipper_sell_par_rmb: f64,
    /// Expected Day-1 flipper turnover rate as a fraction of tradable float (`in [0, 1]`).
    pub expected_day1_float_turnover_rate: f64,
    /// Day-1 IPO flipper supply discount in basis points (`>= 0`).
    pub day1_flipper_supply_discount_bps: f64,
    /// Expected Day-1 equilibrium clean price per 100 par (clamped to `[56.7, 157.3]`).
    pub expected_day1_equilibrium_price_100: f64,
    /// Expected 9:25 opening call-auction print per 100 par (clamped to `[70.0, 130.0]`).
    pub expected_opening_auction_price_100: f64,
    /// Whether the opening print hits `130.0` and triggers an immediate 9:30–10:00 suspension.
    pub triggers_immediate_opening_suspension: bool,
    /// Post-resumption (10:00) expected upside gap per 100 par above the capped 9:25 opening auction price (`>= 0`).
    pub post_resumption_upside_gap_100: f64,
}

/// Evaluate listing-day parity, the exchange call-auction band, and expected IPO flipper supply.
pub fn evaluate_cb_listing_day_pricing_and_flipper_pressure(
    spec: &CbListingDayPricingSpec,
) -> Result<CbListingDayPricingReport, crate::errors::CbPricingError> {
    let finite = [
        spec.issue_size_rmb,
        spec.shareholder_placement_share,
        spec.locked_controlling_shareholder_share,
        spec.unrestricted_shareholder_day1_flip_rate,
        spec.online_lottery_day1_flip_rate,
        spec.listing_morning_spot,
        spec.initial_conversion_price,
        spec.pure_bond_floor_100,
        spec.peer_benchmark_conversion_premium_rate,
        spec.peer_benchmark_bond_floor_premium_rate,
        spec.parity_valuation_weight,
        spec.day1_institutional_absorption_demand_rmb,
        spec.flipper_supply_discount_elasticity,
    ];
    if !all_finite(&finite) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "listing-day pricing inputs must be finite".into(),
        ));
    }
    if spec.issue_size_rmb <= 0.0
        || !(0.0..=1.0).contains(&spec.shareholder_placement_share)
        || !(0.0..=1.0).contains(&spec.locked_controlling_shareholder_share)
        || spec.locked_controlling_shareholder_share > spec.shareholder_placement_share + 1e-12
        || spec.locked_controlling_shareholder_share >= 1.0
        || !(0.0..=1.0).contains(&spec.unrestricted_shareholder_day1_flip_rate)
        || !(0.0..=1.0).contains(&spec.online_lottery_day1_flip_rate)
        || spec.listing_morning_spot <= 0.0
        || spec.initial_conversion_price <= 0.0
        || spec.pure_bond_floor_100 <= 0.0
        || spec.peer_benchmark_conversion_premium_rate < -0.2
        || spec.peer_benchmark_bond_floor_premium_rate < 0.0
        || !(0.0..=1.0).contains(&spec.parity_valuation_weight)
        || spec.day1_institutional_absorption_demand_rmb <= 0.0
        || !(0.0..=0.5).contains(&spec.flipper_supply_discount_elasticity)
        || spec.flipper_supply_discount_elasticity <= 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "listing-day pricing inputs are outside their domain".into(),
        ));
    }

    let listing_parity_100 = (100.0 / spec.initial_conversion_price) * spec.listing_morning_spot;
    let parity_implied_price =
        listing_parity_100 * (1.0 + spec.peer_benchmark_conversion_premium_rate);
    let bond_floor_implied_price =
        spec.pure_bond_floor_100 * (1.0 + spec.peer_benchmark_bond_floor_premium_rate);
    let fundamental_fair_clean_price_100 = (spec.parity_valuation_weight * parity_implied_price
        + (1.0 - spec.parity_valuation_weight) * bond_floor_implied_price)
        .max(spec.pure_bond_floor_100.min(parity_implied_price));

    let unrestricted_shareholder_share =
        (spec.shareholder_placement_share - spec.locked_controlling_shareholder_share).max(0.0);
    let online_lottery_share = (1.0 - spec.shareholder_placement_share).max(0.0);
    let day1_tradable_float_par_rmb =
        spec.issue_size_rmb * (1.0 - spec.locked_controlling_shareholder_share);
    let expected_day1_flipper_sell_par_rmb = spec.issue_size_rmb
        * (unrestricted_shareholder_share * spec.unrestricted_shareholder_day1_flip_rate
            + online_lottery_share * spec.online_lottery_day1_flip_rate);
    let expected_day1_float_turnover_rate =
        (expected_day1_flipper_sell_par_rmb / day1_tradable_float_par_rmb).clamp(0.0, 1.0);
    let expected_flipper_market_value_rmb =
        expected_day1_flipper_sell_par_rmb * (fundamental_fair_clean_price_100 / 100.0);
    let supply_demand_ratio =
        expected_flipper_market_value_rmb / spec.day1_institutional_absorption_demand_rmb;
    let day1_flipper_supply_discount_bps =
        10_000.0 * spec.flipper_supply_discount_elasticity * (supply_demand_ratio - 1.0).max(0.0);
    let raw_equilibrium_price =
        fundamental_fair_clean_price_100 * (-1e-4 * day1_flipper_supply_discount_bps).exp();
    let expected_day1_equilibrium_price_100 = raw_equilibrium_price.clamp(56.7, 157.3);
    let expected_opening_auction_price_100 = expected_day1_equilibrium_price_100.clamp(70.0, 130.0);
    let triggers_immediate_opening_suspension = expected_opening_auction_price_100 >= 130.0 - 1e-9;
    let post_resumption_upside_gap_100 =
        (expected_day1_equilibrium_price_100 - expected_opening_auction_price_100).max(0.0);
    let report = CbListingDayPricingReport {
        listing_parity_100,
        fundamental_fair_clean_price_100,
        day1_tradable_float_par_rmb,
        expected_day1_flipper_sell_par_rmb,
        expected_day1_float_turnover_rate,
        day1_flipper_supply_discount_bps,
        expected_day1_equilibrium_price_100,
        expected_opening_auction_price_100,
        triggers_immediate_opening_suspension,
        post_resumption_upside_gap_100,
    };
    if [
        report.listing_parity_100,
        report.fundamental_fair_clean_price_100,
        report.day1_tradable_float_par_rmb,
        report.expected_day1_flipper_sell_par_rmb,
        report.expected_day1_float_turnover_rate,
        report.day1_flipper_supply_discount_bps,
        report.expected_day1_equilibrium_price_100,
        report.expected_opening_auction_price_100,
        report.post_resumption_upside_gap_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExRightsPlacementArbitrageSpec {
    pub is_shanghai_venue_lot_rounding: bool,
    pub spot_price_t_minus_1: f64,
    pub total_shares_outstanding: f64,
    pub total_cb_issue_par_cny: f64,
    pub shares_purchased_by_investor: usize,
    pub expected_cb_listing_clean_price_100: f64,
    pub stock_round_trip_cost_rate: f64,
    pub cb_exit_commission_rate: f64,
    pub daily_stock_volatility: f64,
    pub ex_rights_sell_pressure_multiplier: f64,
}

impl CbExRightsPlacementArbitrageSpec {
    /// Bridge venue, spot, clean quote and volatility (30% if absent). Aggregate
    /// shares and issue par, investor size, costs and selling pressure are
    /// illustrative assumptions, not observed issuance or executable returns.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            is_shanghai_venue_lot_rounding: ctx.contract.spec.spec.venue
                == crate::contract::Venue::Sse,
            spot_price_t_minus_1: ctx.market.spot,
            total_shares_outstanding: 1_000_000_000.0,
            total_cb_issue_par_cny: 1_000_000_000.0,
            shares_purchased_by_investor: 1_000,
            expected_cb_listing_clean_price_100: bridge.effective_clean_price_per_100,
            stock_round_trip_cost_rate: 0.001,
            cb_exit_commission_rate: 0.0002,
            daily_stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility)
                / 252.0_f64.sqrt(),
            ex_rights_sell_pressure_multiplier: 1.0,
        };
        evaluate_cb_ex_rights_placement_arbitrage(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExRightsPlacementArbitrageReport {
    pub theoretical_cb_par_per_share_cny: f64,
    pub theoretical_cb_par_per_100_stock_cny: f64,
    pub stock_position_market_value_cny: f64,
    pub allocated_cb_par_cny: f64,
    pub effective_cb_par_per_100_stock_cny: f64,
    pub lot_rounding_amplification_ratio: f64,
    pub minimum_shares_for_shanghai_half_lot: usize,
    pub expected_cb_listing_net_profit_cny: f64,
    pub stock_round_trip_friction_cny: f64,
    pub breakeven_stock_drop_safety_cushion_pct: f64,
    pub expected_ex_rights_stock_gap_drop_pct: f64,
    pub unhedged_expected_net_profit_cny: f64,
    pub overnight_stock_va_r_99_cny: f64,
    pub return_on_committed_capital: f64,
}

pub fn evaluate_cb_ex_rights_placement_arbitrage(
    spec: &CbExRightsPlacementArbitrageSpec,
) -> Result<CbExRightsPlacementArbitrageReport, crate::errors::CcbError> {
    let floating_inputs = [
        spec.spot_price_t_minus_1,
        spec.total_shares_outstanding,
        spec.total_cb_issue_par_cny,
        spec.expected_cb_listing_clean_price_100,
        spec.stock_round_trip_cost_rate,
        spec.cb_exit_commission_rate,
        spec.daily_stock_volatility,
        spec.ex_rights_sell_pressure_multiplier,
    ];
    if !all_finite(&floating_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "ex-rights placement inputs must be finite".into(),
        ));
    }
    if spec.spot_price_t_minus_1 <= 0.0
        || spec.total_shares_outstanding <= 0.0
        || spec.total_cb_issue_par_cny <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "spot, shares outstanding, and issue par must be positive".into(),
        ));
    }
    if spec.shares_purchased_by_investor < 100 || spec.shares_purchased_by_investor % 100 != 0 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "shares purchased must be a positive 100-share lot multiple".into(),
        ));
    }
    if spec.expected_cb_listing_clean_price_100 <= 80.0
        || spec.expected_cb_listing_clean_price_100 > 250.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "expected CB listing price must be in (80, 250]".into(),
        ));
    }
    if !(0.0..0.05).contains(&spec.stock_round_trip_cost_rate)
        || !(0.0..0.02).contains(&spec.cb_exit_commission_rate)
        || !(0.0..0.50).contains(&spec.daily_stock_volatility)
        || !(0.0..=5.0).contains(&spec.ex_rights_sell_pressure_multiplier)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "ex-rights cost, volatility, and pressure inputs are outside their domains".into(),
        ));
    }

    let theoretical_cb_par_per_share_cny =
        spec.total_cb_issue_par_cny / spec.total_shares_outstanding;
    let theoretical_cb_par_per_100_stock_cny =
        100.0 * theoretical_cb_par_per_share_cny / spec.spot_price_t_minus_1;
    let stock_position_market_value_cny =
        spec.shares_purchased_by_investor as f64 * spec.spot_price_t_minus_1;
    let raw_entitlement_cny =
        spec.shares_purchased_by_investor as f64 * theoretical_cb_par_per_share_cny;
    let allocated_cb_par_cny = if spec.is_shanghai_venue_lot_rounding {
        ((raw_entitlement_cny / 1_000.0 + 0.5).floor()).max(0.0) * 1_000.0
    } else {
        (raw_entitlement_cny / 100.0).floor().max(0.0) * 100.0
    };
    if allocated_cb_par_cny <= 0.0 || !allocated_cb_par_cny.is_finite() {
        return Err(crate::errors::CcbError::InvalidRequest(
            "allocated CB par must be positive".into(),
        ));
    }
    let effective_cb_par_per_100_stock_cny =
        100.0 * allocated_cb_par_cny / stock_position_market_value_cny;
    let lot_rounding_amplification_ratio =
        effective_cb_par_per_100_stock_cny / theoretical_cb_par_per_100_stock_cny;

    let raw_min_shares_f64 = (500.0 / theoretical_cb_par_per_share_cny).ceil();
    if !raw_min_shares_f64.is_finite() || raw_min_shares_f64 > usize::MAX as f64 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "minimum half-lot share count is outside the supported range".into(),
        ));
    }
    let raw_min_shares = raw_min_shares_f64 as usize;
    let minimum_shares_for_shanghai_half_lot =
        ((raw_min_shares.saturating_add(99) / 100).max(1)) * 100;

    let gross_cb_profit_cny =
        (allocated_cb_par_cny / 100.0) * (spec.expected_cb_listing_clean_price_100 - 100.0);
    let cb_exit_cost_cny = (allocated_cb_par_cny / 100.0)
        * spec.expected_cb_listing_clean_price_100
        * spec.cb_exit_commission_rate;
    let expected_cb_listing_net_profit_cny = gross_cb_profit_cny - cb_exit_cost_cny;
    let stock_round_trip_friction_cny =
        stock_position_market_value_cny * spec.stock_round_trip_cost_rate;
    let breakeven_stock_drop_safety_cushion_pct = ((expected_cb_listing_net_profit_cny
        - stock_round_trip_friction_cny)
        / stock_position_market_value_cny)
        .max(0.0);
    let total_equity_market_cap_cny = spec.total_shares_outstanding * spec.spot_price_t_minus_1;
    let implied_issue_wealth_transfer_ratio = (spec.total_cb_issue_par_cny
        * (spec.expected_cb_listing_clean_price_100 / 100.0 - 1.0).max(0.0))
        / total_equity_market_cap_cny;
    let expected_ex_rights_stock_gap_drop_pct =
        implied_issue_wealth_transfer_ratio * spec.ex_rights_sell_pressure_multiplier;
    let unhedged_expected_net_profit_cny = expected_cb_listing_net_profit_cny
        - stock_round_trip_friction_cny
        - stock_position_market_value_cny * expected_ex_rights_stock_gap_drop_pct;
    let overnight_stock_va_r_99_cny =
        2.326_347_874_040_840_8 * spec.daily_stock_volatility * stock_position_market_value_cny;
    let return_on_committed_capital =
        unhedged_expected_net_profit_cny / (stock_position_market_value_cny + allocated_cb_par_cny);

    let report = CbExRightsPlacementArbitrageReport {
        theoretical_cb_par_per_share_cny,
        theoretical_cb_par_per_100_stock_cny,
        stock_position_market_value_cny,
        allocated_cb_par_cny,
        effective_cb_par_per_100_stock_cny,
        lot_rounding_amplification_ratio,
        minimum_shares_for_shanghai_half_lot,
        expected_cb_listing_net_profit_cny,
        stock_round_trip_friction_cny,
        breakeven_stock_drop_safety_cushion_pct,
        expected_ex_rights_stock_gap_drop_pct,
        unhedged_expected_net_profit_cny,
        overnight_stock_va_r_99_cny,
        return_on_committed_capital,
    };
    if [
        report.theoretical_cb_par_per_share_cny,
        report.theoretical_cb_par_per_100_stock_cny,
        report.stock_position_market_value_cny,
        report.allocated_cb_par_cny,
        report.effective_cb_par_per_100_stock_cny,
        report.lot_rounding_amplification_ratio,
        report.expected_cb_listing_net_profit_cny,
        report.stock_round_trip_friction_cny,
        report.breakeven_stock_drop_safety_cushion_pct,
        report.expected_ex_rights_stock_gap_drop_pct,
        report.unhedged_expected_net_profit_cny,
        report.overnight_stock_va_r_99_cny,
        report.return_on_committed_capital,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "ex-rights placement result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingConsolidationSpec {
    pub spot_price: f64,
    pub conversion_price: f64,
    pub cb_clean_price_100: f64,
    pub trading_days_to_conversion_open: usize,
    pub cumulative_post_ipo_turnover_rate: f64,
    pub retail_initial_allotment_fraction: f64,
    pub stock_borrow_annual_rate: f64,
    pub funding_annual_rate: f64,
    pub expected_dividend_yield_annual: f64,
    pub equity_volatility_annual: f64,
}

impl CbSubNewListingConsolidationSpec {
    /// Seed convergence inputs from observed spot, conversion price and clean
    /// price. Calendar days to conversion are scaled by 252/365, rounded up and
    /// bounded to 1..=130 as a trading-day proxy, not an exchange-day count.
    /// Assume one turn of turnover, 50% retail allotment, 3% stock borrow, 2.5%
    /// funding and no dividends; missing equity volatility defaults to 30%.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let days_to_conversion =
            (ctx.contract.spec.spec.conversion.window_start - ctx.contract.valuation_date) as f64;
        let spec = Self {
            spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            cb_clean_price_100: bridge.effective_clean_price_per_100,
            trading_days_to_conversion_open: (days_to_conversion * 252.0 / 365.0)
                .ceil()
                .clamp(1.0, 130.0) as usize,
            cumulative_post_ipo_turnover_rate: 1.0,
            retail_initial_allotment_fraction: 0.50,
            stock_borrow_annual_rate: 0.03,
            funding_annual_rate: 0.025,
            expected_dividend_yield_annual: 0.0,
            equity_volatility_annual: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
        };
        evaluate_cb_sub_new_listing_and_unlock_convergence(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingConsolidationReport {
    pub conversion_parity_100: f64,
    pub observed_conversion_premium_rate: f64,
    pub observed_parity_discount_100: f64,
    pub remaining_retail_flipper_overhang_fraction: f64,
    pub institutional_chip_consolidation_score: f64,
    pub lockup_horizon_years: f64,
    pub theoretical_lockup_hedge_carry_cost_100: f64,
    pub unhedged_lockup_atm_put_protection_cost_100: f64,
    pub net_locked_in_convergence_arbitrage_100: f64,
    pub annualized_convergence_arbitrage_yield: f64,
}

pub fn evaluate_cb_sub_new_listing_and_unlock_convergence(
    spec: &CbSubNewListingConsolidationSpec,
) -> Result<CbSubNewListingConsolidationReport, crate::errors::CcbError> {
    let numeric_inputs = [
        spec.spot_price,
        spec.conversion_price,
        spec.cb_clean_price_100,
        spec.cumulative_post_ipo_turnover_rate,
        spec.retail_initial_allotment_fraction,
        spec.stock_borrow_annual_rate,
        spec.funding_annual_rate,
        spec.expected_dividend_yield_annual,
        spec.equity_volatility_annual,
    ];
    if !all_finite(&numeric_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "sub-new convertible-bond inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.cb_clean_price_100 <= 0.0
        || !(1..=130).contains(&spec.trading_days_to_conversion_open)
        || !(0.0..=20.0).contains(&spec.cumulative_post_ipo_turnover_rate)
        || !(0.0..=1.0).contains(&spec.retail_initial_allotment_fraction)
        || !(0.0..=0.30).contains(&spec.stock_borrow_annual_rate)
        || !(0.0..=0.15).contains(&spec.funding_annual_rate)
        || !(0.0..=0.15).contains(&spec.expected_dividend_yield_annual)
        || !(0.0 < spec.equity_volatility_annual && spec.equity_volatility_annual <= 2.0)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "sub-new convertible-bond inputs are outside their domains".into(),
        ));
    }

    let conversion_parity_100 = 100.0 * spec.spot_price / spec.conversion_price;
    let observed_conversion_premium_rate =
        (spec.cb_clean_price_100 - conversion_parity_100) / conversion_parity_100;
    let observed_parity_discount_100 = (conversion_parity_100 - spec.cb_clean_price_100).max(0.0);
    let remaining_retail_flipper_overhang_fraction = spec.retail_initial_allotment_fraction
        * (-0.85 * spec.cumulative_post_ipo_turnover_rate).exp();
    let institutional_chip_consolidation_score =
        (1.0 - remaining_retail_flipper_overhang_fraction).clamp(0.0, 1.0);
    let lockup_horizon_years = spec.trading_days_to_conversion_open as f64 / 252.0;
    let theoretical_lockup_hedge_carry_cost_100 = (conversion_parity_100
        * (spec.stock_borrow_annual_rate + spec.expected_dividend_yield_annual)
        + spec.cb_clean_price_100 * spec.funding_annual_rate)
        * lockup_horizon_years;
    let atm_put_per_share = ql_vol::black_scholes_price(
        spec.spot_price,
        spec.spot_price,
        spec.equity_volatility_annual,
        lockup_horizon_years,
        spec.funding_annual_rate,
        spec.expected_dividend_yield_annual,
        false,
    );
    let unhedged_lockup_atm_put_protection_cost_100 =
        (100.0 / spec.conversion_price) * atm_put_per_share;
    let net_locked_in_convergence_arbitrage_100 =
        observed_parity_discount_100 - theoretical_lockup_hedge_carry_cost_100;
    let annualized_convergence_arbitrage_yield =
        (net_locked_in_convergence_arbitrage_100 / spec.cb_clean_price_100) / lockup_horizon_years;
    let report = CbSubNewListingConsolidationReport {
        conversion_parity_100,
        observed_conversion_premium_rate,
        observed_parity_discount_100,
        remaining_retail_flipper_overhang_fraction,
        institutional_chip_consolidation_score,
        lockup_horizon_years,
        theoretical_lockup_hedge_carry_cost_100,
        unhedged_lockup_atm_put_protection_cost_100,
        net_locked_in_convergence_arbitrage_100,
        annualized_convergence_arbitrage_yield,
    };
    if [
        report.conversion_parity_100,
        report.observed_conversion_premium_rate,
        report.observed_parity_discount_100,
        report.remaining_retail_flipper_overhang_fraction,
        report.institutional_chip_consolidation_score,
        report.lockup_horizon_years,
        report.theoretical_lockup_hedge_carry_cost_100,
        report.unhedged_lockup_atm_put_protection_cost_100,
        report.net_locked_in_convergence_arbitrage_100,
        report.annualized_convergence_arbitrage_yield,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "sub-new convertible-bond result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAhCrossMarketRelativeValueSpec {
    pub a_share_spot_cny: f64,
    pub h_share_spot_hkd: f64,
    pub hkd_to_cny_spot_fx: f64,
    pub hkd_to_cny_annual_fx_hedging_cost_rate: f64,
    pub holding_horizon_years: f64,
    pub onshore_cb_clean_price_100_cny: f64,
    pub onshore_conversion_price_cny: f64,
    pub onshore_bond_floor_100_cny: f64,
    pub offshore_cb_clean_price_100_hkd: f64,
    pub offshore_conversion_price_hkd: f64,
    pub offshore_bond_floor_100_hkd: f64,
    pub cross_border_borrow_and_friction_cost_100: f64,
}

impl CbAhCrossMarketRelativeValueSpec {
    /// Combine resolved onshore terms with caller-supplied offshore assumptions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        h_share_spot_hkd: f64,
        hkd_to_cny_spot_fx: f64,
        hkd_to_cny_annual_fx_hedging_cost_rate: f64,
        holding_horizon_years: f64,
        onshore_bond_floor_100_cny: f64,
        offshore_cb_clean_price_100_hkd: f64,
        offshore_conversion_price_hkd: f64,
        offshore_bond_floor_100_hkd: f64,
        cross_border_borrow_and_friction_cost_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            a_share_spot_cny: ctx.market.spot,
            h_share_spot_hkd,
            hkd_to_cny_spot_fx,
            hkd_to_cny_annual_fx_hedging_cost_rate,
            holding_horizon_years,
            onshore_cb_clean_price_100_cny: bridge.effective_clean_price_per_100,
            onshore_conversion_price_cny: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            onshore_bond_floor_100_cny,
            offshore_cb_clean_price_100_hkd,
            offshore_conversion_price_hkd,
            offshore_bond_floor_100_hkd,
            cross_border_borrow_and_friction_cost_100,
        };
        evaluate_cb_ah_cross_market_relative_value(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAhCrossMarketRelativeValueReport {
    pub h_share_spot_cny_equivalent: f64,
    pub ah_equity_premium_ratio: f64,
    pub onshore_conversion_parity_100: f64,
    pub offshore_conversion_parity_100: f64,
    pub onshore_conversion_premium_ratio: f64,
    pub offshore_conversion_premium_ratio: f64,
    pub onshore_embedded_option_value_100: f64,
    pub offshore_embedded_option_value_100: f64,
    pub fx_hedging_carry_cost_100: f64,
    pub cross_market_conversion_premium_spread: f64,
    pub fx_adjusted_net_arbitrage_edge_100: f64,
}

pub fn evaluate_cb_ah_cross_market_relative_value(
    spec: &CbAhCrossMarketRelativeValueSpec,
) -> Result<CbAhCrossMarketRelativeValueReport, crate::errors::CcbError> {
    if !spec.a_share_spot_cny.is_finite()
        || spec.a_share_spot_cny <= 0.0
        || !spec.h_share_spot_hkd.is_finite()
        || spec.h_share_spot_hkd <= 0.0
        || !spec.hkd_to_cny_spot_fx.is_finite()
        || !(spec.hkd_to_cny_spot_fx > 0.1 && spec.hkd_to_cny_spot_fx < 5.0)
        || !spec.hkd_to_cny_annual_fx_hedging_cost_rate.is_finite()
        || !(-0.20..=0.20).contains(&spec.hkd_to_cny_annual_fx_hedging_cost_rate)
        || !spec.holding_horizon_years.is_finite()
        || !(spec.holding_horizon_years > 0.0 && spec.holding_horizon_years <= 10.0)
        || !spec.onshore_cb_clean_price_100_cny.is_finite()
        || spec.onshore_cb_clean_price_100_cny <= 0.0
        || !spec.onshore_conversion_price_cny.is_finite()
        || spec.onshore_conversion_price_cny <= 0.0
        || !spec.onshore_bond_floor_100_cny.is_finite()
        || !(spec.onshore_bond_floor_100_cny > 0.0 && spec.onshore_bond_floor_100_cny <= 150.0)
        || !spec.offshore_cb_clean_price_100_hkd.is_finite()
        || spec.offshore_cb_clean_price_100_hkd <= 0.0
        || !spec.offshore_conversion_price_hkd.is_finite()
        || spec.offshore_conversion_price_hkd <= 0.0
        || !spec.offshore_bond_floor_100_hkd.is_finite()
        || !(spec.offshore_bond_floor_100_hkd > 0.0 && spec.offshore_bond_floor_100_hkd <= 150.0)
        || !spec.cross_border_borrow_and_friction_cost_100.is_finite()
        || !(0.0..=20.0).contains(&spec.cross_border_borrow_and_friction_cost_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-market convertible-bond inputs are outside their domains".into(),
        ));
    }

    let h_share_spot_cny_equivalent = spec.h_share_spot_hkd * spec.hkd_to_cny_spot_fx;
    let ah_equity_premium_ratio = spec.a_share_spot_cny / h_share_spot_cny_equivalent - 1.0;
    let onshore_conversion_parity_100 =
        100.0 * spec.a_share_spot_cny / spec.onshore_conversion_price_cny;
    let offshore_conversion_parity_100 =
        100.0 * spec.h_share_spot_hkd / spec.offshore_conversion_price_hkd;
    let onshore_conversion_premium_ratio =
        spec.onshore_cb_clean_price_100_cny / onshore_conversion_parity_100 - 1.0;
    let offshore_conversion_premium_ratio =
        spec.offshore_cb_clean_price_100_hkd / offshore_conversion_parity_100 - 1.0;
    let onshore_embedded_option_value_100 =
        (spec.onshore_cb_clean_price_100_cny - spec.onshore_bond_floor_100_cny).max(0.0);
    let offshore_embedded_option_value_100 =
        (spec.offshore_cb_clean_price_100_hkd - spec.offshore_bond_floor_100_hkd).max(0.0);
    let fx_hedging_carry_cost_100 =
        100.0 * spec.hkd_to_cny_annual_fx_hedging_cost_rate * spec.holding_horizon_years;
    let cross_market_conversion_premium_spread =
        onshore_conversion_premium_ratio - offshore_conversion_premium_ratio;
    let fx_adjusted_net_arbitrage_edge_100 = (onshore_embedded_option_value_100
        - offshore_embedded_option_value_100)
        - fx_hedging_carry_cost_100
        - spec.cross_border_borrow_and_friction_cost_100;
    let report = CbAhCrossMarketRelativeValueReport {
        h_share_spot_cny_equivalent,
        ah_equity_premium_ratio,
        onshore_conversion_parity_100,
        offshore_conversion_parity_100,
        onshore_conversion_premium_ratio,
        offshore_conversion_premium_ratio,
        onshore_embedded_option_value_100,
        offshore_embedded_option_value_100,
        fx_hedging_carry_cost_100,
        cross_market_conversion_premium_spread,
        fx_adjusted_net_arbitrage_edge_100,
    };
    if [
        report.h_share_spot_cny_equivalent,
        report.ah_equity_premium_ratio,
        report.onshore_conversion_parity_100,
        report.offshore_conversion_parity_100,
        report.onshore_conversion_premium_ratio,
        report.offshore_conversion_premium_ratio,
        report.onshore_embedded_option_value_100,
        report.offshore_embedded_option_value_100,
        report.fx_hedging_carry_cost_100,
        report.cross_market_conversion_premium_spread,
        report.fx_adjusted_net_arbitrage_edge_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-market convertible-bond result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConversionUnlockArbitrageSpec {
    pub cb_dirty_price_100: f64,
    pub stock_spot_price: f64,
    pub conversion_price: f64,
    pub days_until_conversion_window_opens: usize,
    pub annual_stock_borrow_fee_rate: f64,
    pub annual_funding_cost_rate: f64,
    pub stock_annualized_volatility: f64,
    pub expected_first_day_conversion_share_of_float: f64,
    pub unlock_day_stock_price_impact_coefficient: f64,
    pub round_trip_execution_cost_100: f64,
}

impl CbPreConversionUnlockArbitrageSpec {
    /// Resolve the market inputs while retaining the whole-trading-day horizon.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        days_until_conversion_window_opens: f64,
        annual_stock_borrow_fee_rate: f64,
        annual_funding_cost_rate: f64,
        expected_first_day_conversion_share_of_float: f64,
        unlock_day_stock_price_impact_coefficient: f64,
        round_trip_execution_cost_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        if !days_until_conversion_window_opens.is_finite()
            || !(1.0..=252.0).contains(&days_until_conversion_window_opens)
            || days_until_conversion_window_opens.fract() != 0.0
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "conversion-window opening days must be whole trading days in 1..=252".into(),
            ));
        }
        let stock_annualized_volatility = ctx
            .market
            .equity_vol_view(crate::market::CurveExtrapolation::Reject)?
            .implied_volatility(bridge.remaining_maturity_years, ctx.market.spot)?;
        let spec = Self {
            cb_dirty_price_100: bridge.effective_dirty_price_per_100,
            stock_spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            days_until_conversion_window_opens: days_until_conversion_window_opens as usize,
            annual_stock_borrow_fee_rate,
            annual_funding_cost_rate,
            stock_annualized_volatility,
            expected_first_day_conversion_share_of_float,
            unlock_day_stock_price_impact_coefficient,
            round_trip_execution_cost_100,
        };
        evaluate_cb_pre_conversion_unlock_negative_premium_arbitrage(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConversionUnlockArbitrageReport {
    pub holding_horizon_years: f64,
    pub conversion_ratio: f64,
    pub current_conversion_parity_100: f64,
    pub current_conversion_premium_ratio: f64,
    pub raw_negative_premium_discount_100: f64,
    pub short_borrow_and_funding_carry_cost_100: f64,
    pub locked_short_hedge_net_arbitrage_profit_100: f64,
    pub locked_short_hedge_annualized_return: f64,
    pub unlock_day_selling_pressure_slippage_100: f64,
    pub unhedged_holding_95_var_100: f64,
    pub unhedged_breakeven_stock_drawdown_ratio: f64,
}

pub fn evaluate_cb_pre_conversion_unlock_negative_premium_arbitrage(
    spec: &CbPreConversionUnlockArbitrageSpec,
) -> Result<CbPreConversionUnlockArbitrageReport, crate::errors::CcbError> {
    if !spec.cb_dirty_price_100.is_finite() || spec.cb_dirty_price_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond dirty price must be finite and positive".into(),
        ));
    }
    if !spec.stock_spot_price.is_finite() || spec.stock_spot_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "stock spot price must be finite and positive".into(),
        ));
    }
    if !spec.conversion_price.is_finite() || spec.conversion_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "conversion price must be finite and positive".into(),
        ));
    }
    if !(1..=252).contains(&spec.days_until_conversion_window_opens) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "conversion-window opening days must be in 1..=252".into(),
        ));
    }
    if !spec.annual_stock_borrow_fee_rate.is_finite()
        || !(0.0..=0.50).contains(&spec.annual_stock_borrow_fee_rate)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "annual stock borrow fee rate must be finite and in [0, 0.50]".into(),
        ));
    }
    if !spec.annual_funding_cost_rate.is_finite()
        || !(0.0..=0.25).contains(&spec.annual_funding_cost_rate)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "annual funding cost rate must be finite and in [0, 0.25]".into(),
        ));
    }
    if !spec.stock_annualized_volatility.is_finite()
        || spec.stock_annualized_volatility <= 0.0
        || spec.stock_annualized_volatility > 3.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "stock volatility must be finite, positive, and at most 3.0".into(),
        ));
    }
    if !spec
        .expected_first_day_conversion_share_of_float
        .is_finite()
        || !(0.0..=0.50).contains(&spec.expected_first_day_conversion_share_of_float)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "expected first-day conversion share must be finite and in [0, 0.50]".into(),
        ));
    }
    if !spec.unlock_day_stock_price_impact_coefficient.is_finite()
        || !(0.0..=2.0).contains(&spec.unlock_day_stock_price_impact_coefficient)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "unlock-day stock-price impact coefficient must be finite and in [0, 2.0]".into(),
        ));
    }
    if !spec.round_trip_execution_cost_100.is_finite()
        || !(0.0..=10.0).contains(&spec.round_trip_execution_cost_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "round-trip execution cost must be finite and in [0, 10]".into(),
        ));
    }

    let holding_horizon_years = spec.days_until_conversion_window_opens as f64 / 252.0;
    let conversion_ratio = 100.0 / spec.conversion_price;
    let current_conversion_parity_100 = conversion_ratio * spec.stock_spot_price;
    let current_conversion_premium_ratio =
        spec.cb_dirty_price_100 / current_conversion_parity_100 - 1.0;
    let raw_negative_premium_discount_100 =
        (current_conversion_parity_100 - spec.cb_dirty_price_100).max(0.0);
    let short_borrow_and_funding_carry_cost_100 =
        current_conversion_parity_100 * spec.annual_stock_borrow_fee_rate * holding_horizon_years
            + spec.cb_dirty_price_100 * spec.annual_funding_cost_rate * holding_horizon_years;
    let locked_short_hedge_net_arbitrage_profit_100 = raw_negative_premium_discount_100
        - short_borrow_and_funding_carry_cost_100
        - spec.round_trip_execution_cost_100;
    let locked_short_hedge_annualized_return = (locked_short_hedge_net_arbitrage_profit_100
        / spec.cb_dirty_price_100)
        / holding_horizon_years;
    let unlock_day_selling_pressure_slippage_100 = current_conversion_parity_100
        * spec.unlock_day_stock_price_impact_coefficient
        * spec.expected_first_day_conversion_share_of_float;
    let unhedged_holding_95_var_100 = 1.6448536269514722
        * current_conversion_parity_100
        * spec.stock_annualized_volatility
        * holding_horizon_years.sqrt();
    let unhedged_breakeven_stock_drawdown_ratio = (raw_negative_premium_discount_100
        - unlock_day_selling_pressure_slippage_100
        - spec.round_trip_execution_cost_100)
        .max(0.0)
        / current_conversion_parity_100;

    let report = CbPreConversionUnlockArbitrageReport {
        holding_horizon_years,
        conversion_ratio,
        current_conversion_parity_100,
        current_conversion_premium_ratio,
        raw_negative_premium_discount_100,
        short_borrow_and_funding_carry_cost_100,
        locked_short_hedge_net_arbitrage_profit_100,
        locked_short_hedge_annualized_return,
        unlock_day_selling_pressure_slippage_100,
        unhedged_holding_95_var_100,
        unhedged_breakeven_stock_drawdown_ratio,
    };
    if [
        report.holding_horizon_years,
        report.conversion_ratio,
        report.current_conversion_parity_100,
        report.current_conversion_premium_ratio,
        report.raw_negative_premium_discount_100,
        report.short_borrow_and_funding_carry_cost_100,
        report.locked_short_hedge_net_arbitrage_profit_100,
        report.locked_short_hedge_annualized_return,
        report.unlock_day_selling_pressure_slippage_100,
        report.unhedged_holding_95_var_100,
        report.unhedged_breakeven_stock_drawdown_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-conversion arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfBasketCreationArbitrageSpec {
    pub etf_secondary_market_price: f64,
    pub basket_realtime_iopv_per_share: f64,
    pub creation_redemption_unit_shares: f64,
    pub basket_constituent_bid_ask_half_spread_bps: f64,
    pub cash_substitution_slippage_bps: f64,
    pub creation_redemption_fee_bps: f64,
    pub market_maker_inventory_units: f64,
    pub inventory_risk_aversion_gamma: f64,
    pub intraday_remaining_horizon_days: f64,
    pub iopv_daily_price_volatility: f64,
    pub order_book_liquidity_kappa: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfBasketCreationArbitrageReport {
    pub etf_premium_discount_ratio: f64,
    pub etf_premium_discount_bps: f64,
    pub total_arbitrage_friction_bps: f64,
    pub net_creation_sell_etf_arbitrage_bps: f64,
    pub net_buy_etf_redemption_arbitrage_bps: f64,
    pub unit_creation_or_redemption_net_profit_cny: f64,
    pub avellaneda_stoikov_inventory_skew_price_offset: f64,
    pub avellaneda_stoikov_reservation_price: f64,
    pub avellaneda_stoikov_optimal_full_spread: f64,
    pub market_maker_optimal_bid_price: f64,
    pub market_maker_optimal_ask_price: f64,
}

pub fn evaluate_cb_etf_iopv_creation_redemption_and_market_maker_quote(
    spec: &CbEtfBasketCreationArbitrageSpec,
) -> Result<CbEtfBasketCreationArbitrageReport, crate::errors::CcbError> {
    if !spec.etf_secondary_market_price.is_finite() || spec.etf_secondary_market_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "ETF secondary-market price must be finite and positive".into(),
        ));
    }
    if !spec.basket_realtime_iopv_per_share.is_finite()
        || spec.basket_realtime_iopv_per_share <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "basket realtime IOPV must be finite and positive".into(),
        ));
    }
    if !spec.creation_redemption_unit_shares.is_finite()
        || !(10_000.0..=10_000_000.0).contains(&spec.creation_redemption_unit_shares)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "creation/redemption unit shares must be finite and in [10000, 10000000]".into(),
        ));
    }
    if !spec.basket_constituent_bid_ask_half_spread_bps.is_finite()
        || !(0.0..=200.0).contains(&spec.basket_constituent_bid_ask_half_spread_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "basket constituent half-spread must be finite and in [0, 200] bps".into(),
        ));
    }
    if !spec.cash_substitution_slippage_bps.is_finite()
        || !(0.0..=300.0).contains(&spec.cash_substitution_slippage_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cash substitution slippage must be finite and in [0, 300] bps".into(),
        ));
    }
    if !spec.creation_redemption_fee_bps.is_finite()
        || !(0.0..=100.0).contains(&spec.creation_redemption_fee_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "creation/redemption fee must be finite and in [0, 100] bps".into(),
        ));
    }
    if !spec.market_maker_inventory_units.is_finite()
        || !(-1000.0..=1000.0).contains(&spec.market_maker_inventory_units)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "market-maker inventory must be finite and in [-1000, 1000] units".into(),
        ));
    }
    if !spec.inventory_risk_aversion_gamma.is_finite()
        || spec.inventory_risk_aversion_gamma <= 0.0
        || spec.inventory_risk_aversion_gamma > 10.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "inventory risk aversion must be finite and in (0, 10]".into(),
        ));
    }
    if !spec.intraday_remaining_horizon_days.is_finite()
        || spec.intraday_remaining_horizon_days <= 0.0
        || spec.intraday_remaining_horizon_days > 5.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "intraday horizon must be finite and in (0, 5] days".into(),
        ));
    }
    if !spec.iopv_daily_price_volatility.is_finite()
        || spec.iopv_daily_price_volatility <= 0.0
        || spec.iopv_daily_price_volatility > 10.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "IOPV volatility must be finite and in (0, 10]".into(),
        ));
    }
    if !spec.order_book_liquidity_kappa.is_finite()
        || spec.order_book_liquidity_kappa <= 0.0
        || spec.order_book_liquidity_kappa > 1000.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "order-book liquidity kappa must be finite and in (0, 1000]".into(),
        ));
    }

    let etf_premium_discount_ratio =
        spec.etf_secondary_market_price / spec.basket_realtime_iopv_per_share - 1.0;
    let etf_premium_discount_bps = 10_000.0 * etf_premium_discount_ratio;
    let total_arbitrage_friction_bps = spec.basket_constituent_bid_ask_half_spread_bps
        + spec.cash_substitution_slippage_bps
        + spec.creation_redemption_fee_bps;
    let net_creation_sell_etf_arbitrage_bps =
        (etf_premium_discount_bps - total_arbitrage_friction_bps).max(0.0);
    let net_buy_etf_redemption_arbitrage_bps =
        (-etf_premium_discount_bps - total_arbitrage_friction_bps).max(0.0);
    let unit_creation_or_redemption_net_profit_cny = spec.creation_redemption_unit_shares
        * spec.basket_realtime_iopv_per_share
        * (net_creation_sell_etf_arbitrage_bps.max(net_buy_etf_redemption_arbitrage_bps) * 1e-4);
    let variance_over_horizon = spec.iopv_daily_price_volatility
        * spec.iopv_daily_price_volatility
        * spec.intraday_remaining_horizon_days;
    let avellaneda_stoikov_inventory_skew_price_offset = -spec.market_maker_inventory_units
        * spec.inventory_risk_aversion_gamma
        * variance_over_horizon;
    let avellaneda_stoikov_reservation_price =
        spec.basket_realtime_iopv_per_share + avellaneda_stoikov_inventory_skew_price_offset;
    let avellaneda_stoikov_optimal_full_spread = spec.inventory_risk_aversion_gamma
        * variance_over_horizon
        + (2.0 / spec.inventory_risk_aversion_gamma)
            * (1.0 + spec.inventory_risk_aversion_gamma / spec.order_book_liquidity_kappa).ln();
    let market_maker_optimal_bid_price = (avellaneda_stoikov_reservation_price
        - 0.5 * avellaneda_stoikov_optimal_full_spread)
        .max(1e-6);
    let market_maker_optimal_ask_price =
        avellaneda_stoikov_reservation_price + 0.5 * avellaneda_stoikov_optimal_full_spread;

    let report = CbEtfBasketCreationArbitrageReport {
        etf_premium_discount_ratio,
        etf_premium_discount_bps,
        total_arbitrage_friction_bps,
        net_creation_sell_etf_arbitrage_bps,
        net_buy_etf_redemption_arbitrage_bps,
        unit_creation_or_redemption_net_profit_cny,
        avellaneda_stoikov_inventory_skew_price_offset,
        avellaneda_stoikov_reservation_price,
        avellaneda_stoikov_optimal_full_spread,
        market_maker_optimal_bid_price,
        market_maker_optimal_ask_price,
    };
    if [
        report.etf_premium_discount_ratio,
        report.etf_premium_discount_bps,
        report.total_arbitrage_friction_bps,
        report.net_creation_sell_etf_arbitrage_bps,
        report.net_buy_etf_redemption_arbitrage_bps,
        report.unit_creation_or_redemption_net_profit_cny,
        report.avellaneda_stoikov_inventory_skew_price_offset,
        report.avellaneda_stoikov_reservation_price,
        report.avellaneda_stoikov_optimal_full_spread,
        report.market_maker_optimal_bid_price,
        report.market_maker_optimal_ask_price,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "ETF arbitrage and quote result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMajorShareholderPlacementFinancingSpec {
    pub total_cb_issue_amount_yuan: f64,
    pub major_shareholder_ownership_ratio: f64,
    pub shareholder_placement_participation_ratio: f64,
    pub debt_financed_subscription_fraction: f64,
    pub annualized_pledge_financing_rate: f64,
    pub upfront_channel_and_advisory_fee_ratio: f64,
    pub lockup_holding_period_years: f64,
    pub expected_coupon_accrual_during_lockup_100: f64,
    pub post_unlock_expected_cb_market_price_100: f64,
    pub block_trade_and_10pct_disclosure_slippage_ratio: f64,
    pub target_annualized_roe_on_own_capital: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMajorShareholderPlacementFinancingReport {
    pub subscribed_cb_par_amount_yuan: f64,
    pub shareholder_share_of_total_issue_ratio: f64,
    pub mandatory_10pct_disclosure_filings_for_full_exit: usize,
    pub borrowed_financing_principal_yuan: f64,
    pub own_equity_capital_committed_yuan: f64,
    pub financing_interest_and_fee_per_100_par: f64,
    pub net_holding_cost_per_100_par: f64,
    pub breakeven_unlock_market_price_100: f64,
    pub target_roe_unlock_market_price_100: f64,
    pub net_realized_exit_price_per_100_par: f64,
    pub net_profit_per_100_par: f64,
    pub total_shareholder_net_profit_yuan: f64,
    pub has_downward_reset_or_bullish_release_incentive: bool,
}

pub fn evaluate_cb_major_shareholder_placement_financing_and_unlock_breakeven(
    spec: &CbMajorShareholderPlacementFinancingSpec,
) -> Result<CbMajorShareholderPlacementFinancingReport, crate::errors::CcbError> {
    if !spec.total_cb_issue_amount_yuan.is_finite()
        || spec.total_cb_issue_amount_yuan <= 0.0
        || !spec.major_shareholder_ownership_ratio.is_finite()
        || !(0.05..=0.90).contains(&spec.major_shareholder_ownership_ratio)
        || spec.major_shareholder_ownership_ratio <= 0.05
        || !spec.shareholder_placement_participation_ratio.is_finite()
        || !(0.0..=1.0).contains(&spec.shareholder_placement_participation_ratio)
        || spec.shareholder_placement_participation_ratio <= 0.0
        || !spec.debt_financed_subscription_fraction.is_finite()
        || !(0.0..=1.0).contains(&spec.debt_financed_subscription_fraction)
        || !spec.annualized_pledge_financing_rate.is_finite()
        || !(0.0..=0.25).contains(&spec.annualized_pledge_financing_rate)
        || !spec.upfront_channel_and_advisory_fee_ratio.is_finite()
        || !(0.0..=0.05).contains(&spec.upfront_channel_and_advisory_fee_ratio)
        || !spec.lockup_holding_period_years.is_finite()
        || !(0.25..=2.0).contains(&spec.lockup_holding_period_years)
        || !spec.expected_coupon_accrual_during_lockup_100.is_finite()
        || !(0.0..=5.0).contains(&spec.expected_coupon_accrual_during_lockup_100)
        || !spec.post_unlock_expected_cb_market_price_100.is_finite()
        || !(70.0..=250.0).contains(&spec.post_unlock_expected_cb_market_price_100)
        || !spec
            .block_trade_and_10pct_disclosure_slippage_ratio
            .is_finite()
        || !(0.0..=0.15).contains(&spec.block_trade_and_10pct_disclosure_slippage_ratio)
        || !spec.target_annualized_roe_on_own_capital.is_finite()
        || !(0.0..=0.50).contains(&spec.target_annualized_roe_on_own_capital)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "major-shareholder placement financing inputs violate their domains".into(),
        ));
    }

    let shareholder_share_of_total_issue_ratio =
        spec.major_shareholder_ownership_ratio * spec.shareholder_placement_participation_ratio;
    let subscribed_cb_par_amount_yuan =
        spec.total_cb_issue_amount_yuan * shareholder_share_of_total_issue_ratio;
    let mandatory_10pct_disclosure_filings_for_full_exit =
        (shareholder_share_of_total_issue_ratio / 0.10).floor() as usize;
    let borrowed_financing_principal_yuan =
        subscribed_cb_par_amount_yuan * spec.debt_financed_subscription_fraction;
    let own_equity_capital_committed_yuan =
        subscribed_cb_par_amount_yuan * (1.0 - spec.debt_financed_subscription_fraction);
    let financing_interest_and_fee_per_100_par = 100.0
        * (spec.debt_financed_subscription_fraction
            * spec.annualized_pledge_financing_rate
            * spec.lockup_holding_period_years
            + spec.upfront_channel_and_advisory_fee_ratio);
    let net_holding_cost_per_100_par = (financing_interest_and_fee_per_100_par
        - spec.expected_coupon_accrual_during_lockup_100)
        .max(0.0);
    let slippage_keep = 1.0 - spec.block_trade_and_10pct_disclosure_slippage_ratio;
    let breakeven_unlock_market_price_100 = (100.0 + financing_interest_and_fee_per_100_par
        - spec.expected_coupon_accrual_during_lockup_100)
        / slippage_keep;
    let target_roe_unlock_market_price_100 = (100.0 + financing_interest_and_fee_per_100_par
        - spec.expected_coupon_accrual_during_lockup_100
        + 100.0
            * (1.0 - spec.debt_financed_subscription_fraction)
            * spec.target_annualized_roe_on_own_capital
            * spec.lockup_holding_period_years)
        / slippage_keep;
    let net_realized_exit_price_per_100_par = spec.post_unlock_expected_cb_market_price_100
        * slippage_keep
        + spec.expected_coupon_accrual_during_lockup_100;
    let net_profit_per_100_par =
        net_realized_exit_price_per_100_par - 100.0 - financing_interest_and_fee_per_100_par;
    let total_shareholder_net_profit_yuan =
        subscribed_cb_par_amount_yuan * (net_profit_per_100_par / 100.0);
    let report = CbMajorShareholderPlacementFinancingReport {
        subscribed_cb_par_amount_yuan,
        shareholder_share_of_total_issue_ratio,
        mandatory_10pct_disclosure_filings_for_full_exit,
        borrowed_financing_principal_yuan,
        own_equity_capital_committed_yuan,
        financing_interest_and_fee_per_100_par,
        net_holding_cost_per_100_par,
        breakeven_unlock_market_price_100,
        target_roe_unlock_market_price_100,
        net_realized_exit_price_per_100_par,
        net_profit_per_100_par,
        total_shareholder_net_profit_yuan,
        has_downward_reset_or_bullish_release_incentive: spec
            .post_unlock_expected_cb_market_price_100
            < target_roe_unlock_market_price_100,
    };
    if [
        report.subscribed_cb_par_amount_yuan,
        report.shareholder_share_of_total_issue_ratio,
        report.borrowed_financing_principal_yuan,
        report.own_equity_capital_committed_yuan,
        report.financing_interest_and_fee_per_100_par,
        report.net_holding_cost_per_100_par,
        report.breakeven_unlock_market_price_100,
        report.target_roe_unlock_market_price_100,
        report.net_realized_exit_price_per_100_par,
        report.net_profit_per_100_par,
        report.total_shareholder_net_profit_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "major-shareholder placement financing result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbUnderwriterStandbyCommitmentSpec {
    pub total_cb_issue_amount_million_yuan: f64,
    pub existing_shareholder_placement_ratio: f64,
    pub public_lottery_forfeiture_rate_of_online_pool: f64,
    pub direct_institutional_underwriting_shortfall_ratio: f64,
    pub underwriting_and_sponsorship_fee_rate: f64,
    pub regulatory_abort_underwriting_cap_ratio: f64,
    pub expected_listing_day_vwap_price_100: f64,
    pub underwriter_inventory_liquidation_slippage_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbUnderwriterStandbyCommitmentReport {
    pub online_public_pool_share_ratio: f64,
    pub online_forfeited_share_of_total_issue_ratio: f64,
    pub total_underwriter_standby_takeup_ratio: f64,
    pub triggers_30pct_regulatory_issuance_abort_warning: bool,
    pub underwriter_standby_par_inventory_million_yuan: f64,
    pub gross_underwriting_fee_revenue_million_yuan: f64,
    pub fee_cushion_per_100_standby_par: f64,
    pub underwriter_fee_adjusted_breakeven_price_100: f64,
    pub net_realized_liquidation_price_100: f64,
    pub standby_inventory_trading_pnl_million_yuan: f64,
    pub total_underwriter_net_deal_profit_million_yuan: f64,
    pub is_underwriter_net_profitable_on_deal: bool,
}

pub fn evaluate_cb_underwriter_standby_commitment_and_forfeiture_absorption(
    spec: &CbUnderwriterStandbyCommitmentSpec,
) -> Result<CbUnderwriterStandbyCommitmentReport, crate::errors::CcbError> {
    if !spec.total_cb_issue_amount_million_yuan.is_finite()
        || !(50.0..=50_000.0).contains(&spec.total_cb_issue_amount_million_yuan)
        || spec.total_cb_issue_amount_million_yuan <= 50.0
        || !spec.existing_shareholder_placement_ratio.is_finite()
        || !(0.0..=0.95).contains(&spec.existing_shareholder_placement_ratio)
        || !spec
            .public_lottery_forfeiture_rate_of_online_pool
            .is_finite()
        || !(0.0..=0.60).contains(&spec.public_lottery_forfeiture_rate_of_online_pool)
        || !spec
            .direct_institutional_underwriting_shortfall_ratio
            .is_finite()
        || !(0.0..=0.30).contains(&spec.direct_institutional_underwriting_shortfall_ratio)
        || !spec.underwriting_and_sponsorship_fee_rate.is_finite()
        || !(0.001..=0.05).contains(&spec.underwriting_and_sponsorship_fee_rate)
        || !spec.regulatory_abort_underwriting_cap_ratio.is_finite()
        || !(0.15..=0.50).contains(&spec.regulatory_abort_underwriting_cap_ratio)
        || !spec.expected_listing_day_vwap_price_100.is_finite()
        || !(70.0..=160.0).contains(&spec.expected_listing_day_vwap_price_100)
        || !spec
            .underwriter_inventory_liquidation_slippage_100
            .is_finite()
        || !(0.0..=5.0).contains(&spec.underwriter_inventory_liquidation_slippage_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "underwriter standby commitment fields are outside their finite domains".into(),
        ));
    }
    let online_public_pool_share_ratio = 1.0 - spec.existing_shareholder_placement_ratio;
    let online_forfeited_share_of_total_issue_ratio =
        online_public_pool_share_ratio * spec.public_lottery_forfeiture_rate_of_online_pool;
    let total_underwriter_standby_takeup_ratio = (online_forfeited_share_of_total_issue_ratio
        + spec.direct_institutional_underwriting_shortfall_ratio)
        .min(1.0);
    let triggers_30pct_regulatory_issuance_abort_warning =
        total_underwriter_standby_takeup_ratio >= spec.regulatory_abort_underwriting_cap_ratio;
    let underwriter_standby_par_inventory_million_yuan =
        spec.total_cb_issue_amount_million_yuan * total_underwriter_standby_takeup_ratio;
    let gross_underwriting_fee_revenue_million_yuan =
        spec.total_cb_issue_amount_million_yuan * spec.underwriting_and_sponsorship_fee_rate;
    let fee_cushion_per_100_standby_par = if total_underwriter_standby_takeup_ratio > 1e-9 {
        100.0
            * (spec.underwriting_and_sponsorship_fee_rate / total_underwriter_standby_takeup_ratio)
    } else {
        100.0
    };
    let underwriter_fee_adjusted_breakeven_price_100 = (100.0 - fee_cushion_per_100_standby_par
        + spec.underwriter_inventory_liquidation_slippage_100)
        .max(0.0);
    let net_realized_liquidation_price_100 = spec.expected_listing_day_vwap_price_100
        - spec.underwriter_inventory_liquidation_slippage_100;
    let standby_inventory_trading_pnl_million_yuan = underwriter_standby_par_inventory_million_yuan
        * ((net_realized_liquidation_price_100 - 100.0) / 100.0);
    let total_underwriter_net_deal_profit_million_yuan =
        gross_underwriting_fee_revenue_million_yuan + standby_inventory_trading_pnl_million_yuan;
    let report = CbUnderwriterStandbyCommitmentReport {
        online_public_pool_share_ratio,
        online_forfeited_share_of_total_issue_ratio,
        total_underwriter_standby_takeup_ratio,
        triggers_30pct_regulatory_issuance_abort_warning,
        underwriter_standby_par_inventory_million_yuan,
        gross_underwriting_fee_revenue_million_yuan,
        fee_cushion_per_100_standby_par,
        underwriter_fee_adjusted_breakeven_price_100,
        net_realized_liquidation_price_100,
        standby_inventory_trading_pnl_million_yuan,
        total_underwriter_net_deal_profit_million_yuan,
        is_underwriter_net_profitable_on_deal: total_underwriter_net_deal_profit_million_yuan > 0.0,
    };
    if [
        report.online_public_pool_share_ratio,
        report.online_forfeited_share_of_total_issue_ratio,
        report.total_underwriter_standby_takeup_ratio,
        report.underwriter_standby_par_inventory_million_yuan,
        report.gross_underwriting_fee_revenue_million_yuan,
        report.fee_cushion_per_100_standby_par,
        report.underwriter_fee_adjusted_breakeven_price_100,
        report.net_realized_liquidation_price_100,
        report.standby_inventory_trading_pnl_million_yuan,
        report.total_underwriter_net_deal_profit_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "underwriter standby commitment result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketAhRelativeValueSpec {
    pub a_share_price_rmb: f64,
    pub h_share_price_hkd: f64,
    pub hkd_to_rmb_spot_rate: f64,
    pub onshore_cb_price_per_100: f64,
    pub onshore_cb_conversion_price_rmb: f64,
    pub onshore_cb_ytm_rate: f64,
    pub offshore_cb_price_per_100: f64,
    pub offshore_cb_conversion_price_hkd: f64,
    pub offshore_cb_ytm_rate: f64,
    pub fx_hedging_annual_cost_rate: f64,
    pub offshore_short_stock_borrow_fee_rate: f64,
    pub onshore_short_stock_borrow_fee_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketAhRelativeValueReport {
    pub h_share_price_in_rmb: f64,
    pub ah_premium_index_100: f64,
    pub onshore_cb_parity_100: f64,
    pub onshore_cb_conversion_premium_ratio: f64,
    pub offshore_cb_parity_100: f64,
    pub offshore_cb_conversion_premium_ratio: f64,
    pub offshore_vs_onshore_conversion_premium_discount: f64,
    pub fx_hedged_offshore_ytm_pickup_rate: f64,
    pub offshore_vs_onshore_short_borrow_cost_saving_rate: f64,
    pub composite_offshore_relative_value_edge_score: f64,
}

pub fn evaluate_cb_cross_market_ah_relative_value_and_carry_edge(
    spec: &CbCrossMarketAhRelativeValueSpec,
) -> Result<CbCrossMarketAhRelativeValueReport, crate::errors::CcbError> {
    let valid = spec.a_share_price_rmb.is_finite()
        && spec.a_share_price_rmb > 0.0
        && spec.h_share_price_hkd.is_finite()
        && spec.h_share_price_hkd > 0.0
        && spec.hkd_to_rmb_spot_rate.is_finite()
        && spec.hkd_to_rmb_spot_rate > 0.5
        && spec.hkd_to_rmb_spot_rate <= 1.5
        && spec.onshore_cb_price_per_100.is_finite()
        && spec.onshore_cb_price_per_100 > 70.0
        && spec.onshore_cb_price_per_100 <= 300.0
        && spec.onshore_cb_conversion_price_rmb.is_finite()
        && spec.onshore_cb_conversion_price_rmb > 0.0
        && spec.onshore_cb_ytm_rate.is_finite()
        && (-0.20..=0.20).contains(&spec.onshore_cb_ytm_rate)
        && spec.offshore_cb_price_per_100.is_finite()
        && spec.offshore_cb_price_per_100 > 50.0
        && spec.offshore_cb_price_per_100 <= 300.0
        && spec.offshore_cb_conversion_price_hkd.is_finite()
        && spec.offshore_cb_conversion_price_hkd > 0.0
        && spec.offshore_cb_ytm_rate.is_finite()
        && (-0.10..=0.35).contains(&spec.offshore_cb_ytm_rate)
        && spec.fx_hedging_annual_cost_rate.is_finite()
        && (-0.08..=0.08).contains(&spec.fx_hedging_annual_cost_rate)
        && spec.offshore_short_stock_borrow_fee_rate.is_finite()
        && (0.002..=0.20).contains(&spec.offshore_short_stock_borrow_fee_rate)
        && spec.onshore_short_stock_borrow_fee_rate.is_finite()
        && (0.005..=0.30).contains(&spec.onshore_short_stock_borrow_fee_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-market A+H relative-value fields are outside their finite domains".into(),
        ));
    }

    let h_share_price_in_rmb = spec.h_share_price_hkd * spec.hkd_to_rmb_spot_rate;
    let ah_premium_index_100 = 100.0 * spec.a_share_price_rmb / h_share_price_in_rmb;
    let onshore_cb_parity_100 =
        100.0 * spec.a_share_price_rmb / spec.onshore_cb_conversion_price_rmb;
    let onshore_cb_conversion_premium_ratio =
        (spec.onshore_cb_price_per_100 - onshore_cb_parity_100) / onshore_cb_parity_100;
    let offshore_cb_parity_100 =
        100.0 * spec.h_share_price_hkd / spec.offshore_cb_conversion_price_hkd;
    let offshore_cb_conversion_premium_ratio =
        (spec.offshore_cb_price_per_100 - offshore_cb_parity_100) / offshore_cb_parity_100;
    let offshore_vs_onshore_conversion_premium_discount =
        onshore_cb_conversion_premium_ratio - offshore_cb_conversion_premium_ratio;
    let fx_hedged_offshore_ytm_pickup_rate =
        (spec.offshore_cb_ytm_rate - spec.fx_hedging_annual_cost_rate) - spec.onshore_cb_ytm_rate;
    let offshore_vs_onshore_short_borrow_cost_saving_rate =
        spec.onshore_short_stock_borrow_fee_rate - spec.offshore_short_stock_borrow_fee_rate;
    let composite_offshore_relative_value_edge_score =
        offshore_vs_onshore_conversion_premium_discount
            + fx_hedged_offshore_ytm_pickup_rate
            + offshore_vs_onshore_short_borrow_cost_saving_rate;
    let report = CbCrossMarketAhRelativeValueReport {
        h_share_price_in_rmb,
        ah_premium_index_100,
        onshore_cb_parity_100,
        onshore_cb_conversion_premium_ratio,
        offshore_cb_parity_100,
        offshore_cb_conversion_premium_ratio,
        offshore_vs_onshore_conversion_premium_discount,
        fx_hedged_offshore_ytm_pickup_rate,
        offshore_vs_onshore_short_borrow_cost_saving_rate,
        composite_offshore_relative_value_edge_score,
    };
    if [
        report.h_share_price_in_rmb,
        report.ah_premium_index_100,
        report.onshore_cb_parity_100,
        report.onshore_cb_conversion_premium_ratio,
        report.offshore_cb_parity_100,
        report.offshore_cb_conversion_premium_ratio,
        report.offshore_vs_onshore_conversion_premium_discount,
        report.fx_hedged_offshore_ytm_pickup_rate,
        report.offshore_vs_onshore_short_borrow_cost_saving_rate,
        report.composite_offshore_relative_value_edge_score,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-market A+H relative-value result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConversionLockupArbitrageSpec {
    pub cb_dirty_price_per_100: f64,
    pub current_stock_price: f64,
    pub initial_conversion_price: f64,
    pub remaining_days_to_conversion_window: f64,
    pub stock_borrow_annual_fee_rate: f64,
    pub short_margin_deposit_ratio: f64,
    pub funding_opportunity_cost_rate: f64,
    pub expected_cash_dividend_per_share_before_entry: f64,
    pub probability_of_forced_recall: f64,
    pub expected_loss_per_100_if_recalled: f64,
}

impl CbPreConversionLockupArbitrageSpec {
    /// Derive contract prices while retaining the existing dividend, funding,
    /// margin-deposit and recall-loss scenario conventions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        remaining_days_to_conversion_window: f64,
        stock_borrow_annual_fee_rate: f64,
        short_margin_deposit_ratio: f64,
        funding_opportunity_cost_rate: f64,
        expected_cash_dividend_per_share_before_entry: f64,
        probability_of_forced_recall: f64,
        expected_loss_per_100_if_recalled: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_dirty_price_per_100 = bridge.effective_dirty_price_per_100.clamp(80.01, 400.0);
        let current_stock_price = ctx.market.spot;
        let initial_conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        Ok(Self {
            cb_dirty_price_per_100,
            current_stock_price,
            initial_conversion_price,
            remaining_days_to_conversion_window,
            stock_borrow_annual_fee_rate,
            short_margin_deposit_ratio,
            funding_opportunity_cost_rate,
            expected_cash_dividend_per_share_before_entry,
            probability_of_forced_recall,
            expected_loss_per_100_if_recalled,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConversionLockupArbitrageReport {
    pub initial_conversion_parity_100: f64,
    pub initial_negative_conversion_premium_ratio: f64,
    pub gross_locked_discount_spread_per_100: f64,
    pub dividend_adjusted_conversion_price: f64,
    pub dividend_clause_net_extra_share_bonus_per_100: f64,
    pub holding_period_borrow_and_margin_cost_per_100: f64,
    pub expected_recall_tail_cost_per_100: f64,
    pub expected_net_arbitrage_profit_per_100: f64,
    pub annualized_net_arbitrage_return_rate: f64,
    pub breakeven_stock_borrow_annual_fee_rate: f64,
}

pub fn evaluate_cb_pre_conversion_lockup_negative_premium_box_arbitrage(
    spec: &CbPreConversionLockupArbitrageSpec,
) -> Result<CbPreConversionLockupArbitrageReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.cb_dirty_price_per_100,
        spec.current_stock_price,
        spec.initial_conversion_price,
        spec.remaining_days_to_conversion_window,
        spec.stock_borrow_annual_fee_rate,
        spec.short_margin_deposit_ratio,
        spec.funding_opportunity_cost_rate,
        spec.expected_cash_dividend_per_share_before_entry,
        spec.probability_of_forced_recall,
        spec.expected_loss_per_100_if_recalled,
    ];
    if !all_finite(&finite_inputs)
        || !(spec.cb_dirty_price_per_100 > 80.0 && spec.cb_dirty_price_per_100 <= 400.0)
        || spec.current_stock_price <= 0.0
        || spec.initial_conversion_price <= 0.0
        || !(1.0..=185.0).contains(&spec.remaining_days_to_conversion_window)
        || !(0.005..=0.35).contains(&spec.stock_borrow_annual_fee_rate)
        || !(0.20..=1.20).contains(&spec.short_margin_deposit_ratio)
        || !(0.0..=0.15).contains(&spec.funding_opportunity_cost_rate)
        || !(spec.expected_cash_dividend_per_share_before_entry >= 0.0
            && spec.expected_cash_dividend_per_share_before_entry
                < 0.30 * spec.initial_conversion_price)
        || !(0.0..=0.80).contains(&spec.probability_of_forced_recall)
        || !(0.0..=40.0).contains(&spec.expected_loss_per_100_if_recalled)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-conversion lockup arbitrage inputs are outside the finite domain".into(),
        ));
    }

    let initial_conversion_parity_100 =
        100.0 * spec.current_stock_price / spec.initial_conversion_price;
    if !initial_conversion_parity_100.is_finite()
        || spec.cb_dirty_price_per_100 >= initial_conversion_parity_100
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible bond must trade below initial conversion parity".into(),
        ));
    }

    let initial_negative_conversion_premium_ratio = (spec.cb_dirty_price_per_100
        - initial_conversion_parity_100)
        / initial_conversion_parity_100;
    let gross_locked_discount_spread_per_100 =
        initial_conversion_parity_100 - spec.cb_dirty_price_per_100;
    let dividend_adjusted_conversion_price =
        spec.initial_conversion_price - spec.expected_cash_dividend_per_share_before_entry;
    let ex_dividend_stock_price =
        (spec.current_stock_price - spec.expected_cash_dividend_per_share_before_entry).max(0.01);
    let extra_shares_from_reset =
        (100.0 / dividend_adjusted_conversion_price) - (100.0 / spec.initial_conversion_price);
    let short_dividend_reimbursement = (100.0 / spec.initial_conversion_price)
        * spec.expected_cash_dividend_per_share_before_entry;
    let dividend_clause_net_extra_share_bonus_per_100 =
        (extra_shares_from_reset * ex_dividend_stock_price - short_dividend_reimbursement).max(0.0);
    let tau = spec.remaining_days_to_conversion_window / 365.0;
    let holding_period_borrow_and_margin_cost_per_100 = initial_conversion_parity_100
        * tau
        * (spec.stock_borrow_annual_fee_rate
            + spec.short_margin_deposit_ratio * spec.funding_opportunity_cost_rate);
    let expected_recall_tail_cost_per_100 =
        spec.probability_of_forced_recall * spec.expected_loss_per_100_if_recalled;
    let expected_net_arbitrage_profit_per_100 = gross_locked_discount_spread_per_100
        + dividend_clause_net_extra_share_bonus_per_100
        - holding_period_borrow_and_margin_cost_per_100
        - expected_recall_tail_cost_per_100;
    let total_capital_deployed_per_100 = spec.cb_dirty_price_per_100
        + initial_conversion_parity_100 * spec.short_margin_deposit_ratio;
    let annualized_net_arbitrage_return_rate =
        (expected_net_arbitrage_profit_per_100 / total_capital_deployed_per_100) / tau;
    let breakeven_stock_borrow_annual_fee_rate = ((gross_locked_discount_spread_per_100
        + dividend_clause_net_extra_share_bonus_per_100
        - expected_recall_tail_cost_per_100)
        / (initial_conversion_parity_100 * tau))
        - spec.short_margin_deposit_ratio * spec.funding_opportunity_cost_rate;

    let report = CbPreConversionLockupArbitrageReport {
        initial_conversion_parity_100,
        initial_negative_conversion_premium_ratio,
        gross_locked_discount_spread_per_100,
        dividend_adjusted_conversion_price,
        dividend_clause_net_extra_share_bonus_per_100,
        holding_period_borrow_and_margin_cost_per_100,
        expected_recall_tail_cost_per_100,
        expected_net_arbitrage_profit_per_100,
        annualized_net_arbitrage_return_rate,
        breakeven_stock_borrow_annual_fee_rate,
    };
    let report_values = [
        report.initial_conversion_parity_100,
        report.initial_negative_conversion_premium_ratio,
        report.gross_locked_discount_spread_per_100,
        report.dividend_adjusted_conversion_price,
        report.dividend_clause_net_extra_share_bonus_per_100,
        report.holding_period_borrow_and_margin_cost_per_100,
        report.expected_recall_tail_cost_per_100,
        report.expected_net_arbitrage_profit_per_100,
        report.annualized_net_arbitrage_return_rate,
        report.breakeven_stock_borrow_annual_fee_rate,
    ];
    if !all_finite(&report_values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-conversion lockup arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDelistingCreditDistressWarningSpec {
    pub current_stock_price_yuan: f64,
    pub consecutive_days_below_one_yuan: usize,
    pub current_conversion_price_yuan: f64,
    pub audited_bps_floor_yuan: f64,
    pub cb_market_price_per_100: f64,
    pub maturity_redemption_price_per_100: f64,
    pub remaining_maturity_years: f64,
    pub unencumbered_liquidation_assets_million_yuan: f64,
    pub total_pari_passu_debt_million_yuan: f64,
    pub bankruptcy_legal_and_time_discount_ratio: f64,
    pub estimated_delisting_or_default_probability: f64,
}

impl CbDelistingCreditDistressWarningSpec {
    /// Derive price and maturity fields without replacing the existing recovery scenarios.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        consecutive_days_below_one_yuan: usize,
        audited_bps_floor_yuan: f64,
        maturity_redemption_price_per_100: f64,
        unencumbered_liquidation_assets_million_yuan: f64,
        total_pari_passu_debt_million_yuan: f64,
        bankruptcy_legal_and_time_discount_ratio: f64,
        estimated_delisting_or_default_probability: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_stock_price_yuan = ctx.market.spot.clamp(0.06, 10.0);
        let current_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(0.51, 500.0);
        let cb_market_price_per_100 = bridge.effective_dirty_price_per_100.clamp(15.01, 130.0);
        let remaining_maturity_years = bridge.remaining_maturity_years.clamp(0.06, 6.0);
        Ok(Self {
            current_stock_price_yuan,
            consecutive_days_below_one_yuan,
            current_conversion_price_yuan,
            audited_bps_floor_yuan,
            cb_market_price_per_100,
            maturity_redemption_price_per_100,
            remaining_maturity_years,
            unencumbered_liquidation_assets_million_yuan,
            total_pari_passu_debt_million_yuan,
            bankruptcy_legal_and_time_discount_ratio,
            estimated_delisting_or_default_probability,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDelistingCreditDistressWarningReport {
    pub remaining_trading_days_before_par_delisting_lock: usize,
    pub required_daily_rebound_rate_to_reclaim_one_yuan: f64,
    pub maximum_parity_achievable_at_bps_floor_100: f64,
    pub is_downward_reset_blocked_from_restoring_par: bool,
    pub estimated_default_recovery_per_100: f64,
    pub probability_weighted_expected_payoff_per_100: f64,
    pub market_implied_default_probability: f64,
    pub distressed_annualized_ytm_rate: f64,
    pub distress_alert_severity_code: u8,
}

pub fn evaluate_cb_delisting_and_credit_distress_early_warning(
    spec: &CbDelistingCreditDistressWarningSpec,
) -> Result<CbDelistingCreditDistressWarningReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.audited_bps_floor_yuan,
        spec.cb_market_price_per_100,
        spec.maturity_redemption_price_per_100,
        spec.remaining_maturity_years,
        spec.unencumbered_liquidation_assets_million_yuan,
        spec.total_pari_passu_debt_million_yuan,
        spec.bankruptcy_legal_and_time_discount_ratio,
        spec.estimated_delisting_or_default_probability,
    ];
    if !all_finite(&finite_inputs)
        || spec.current_stock_price_yuan <= 0.05
        || spec.current_stock_price_yuan > 10.0
        || spec.consecutive_days_below_one_yuan > 19
        || spec.current_conversion_price_yuan <= 0.5
        || spec.current_conversion_price_yuan > 500.0
        || !(1.0..=200.0).contains(&spec.audited_bps_floor_yuan)
        || spec.cb_market_price_per_100 <= 15.0
        || spec.cb_market_price_per_100 > 130.0
        || !(100.0..=130.0).contains(&spec.maturity_redemption_price_per_100)
        || spec.remaining_maturity_years <= 0.05
        || spec.remaining_maturity_years > 6.0
        || !(0.0..=200_000.0).contains(&spec.unencumbered_liquidation_assets_million_yuan)
        || spec.total_pari_passu_debt_million_yuan <= 1.0
        || spec.total_pari_passu_debt_million_yuan > 500_000.0
        || !(0.0..=0.80).contains(&spec.bankruptcy_legal_and_time_discount_ratio)
        || !(0.0..=1.0).contains(&spec.estimated_delisting_or_default_probability)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB delisting and credit-distress inputs are outside the finite domain".into(),
        ));
    }

    let remaining_trading_days_before_par_delisting_lock =
        20 - spec.consecutive_days_below_one_yuan;
    let required_daily_rebound_rate_to_reclaim_one_yuan = if spec.current_stock_price_yuan >= 1.0 {
        0.0
    } else {
        (1.0 / spec.current_stock_price_yuan)
            .powf(1.0 / remaining_trading_days_before_par_delisting_lock as f64)
            - 1.0
    };
    let effective_reset_floor = spec.audited_bps_floor_yuan.max(1.0);
    let maximum_parity_achievable_at_bps_floor_100 =
        100.0 * spec.current_stock_price_yuan / effective_reset_floor;
    let is_downward_reset_blocked_from_restoring_par =
        maximum_parity_achievable_at_bps_floor_100 < 100.0;
    let raw_coverage = (spec.unencumbered_liquidation_assets_million_yuan
        / spec.total_pari_passu_debt_million_yuan)
        .clamp(0.0, 1.0);
    let estimated_default_recovery_per_100 =
        100.0 * raw_coverage * (1.0 - spec.bankruptcy_legal_and_time_discount_ratio);
    let probability_weighted_expected_payoff_per_100 = (1.0
        - spec.estimated_delisting_or_default_probability)
        * spec.maturity_redemption_price_per_100
        + spec.estimated_delisting_or_default_probability * estimated_default_recovery_per_100;
    let denom =
        (spec.maturity_redemption_price_per_100 - estimated_default_recovery_per_100).max(1.0);
    let market_implied_default_probability =
        ((spec.maturity_redemption_price_per_100 - spec.cb_market_price_per_100) / denom)
            .clamp(0.0, 1.0);
    let distressed_annualized_ytm_rate = (spec.maturity_redemption_price_per_100
        / spec.cb_market_price_per_100)
        .powf(1.0 / spec.remaining_maturity_years)
        - 1.0;
    let distress_alert_severity_code =
        if spec.current_stock_price_yuan < 1.0 && spec.consecutive_days_below_one_yuan >= 10 {
            3
        } else if spec.current_stock_price_yuan < 1.5 || spec.cb_market_price_per_100 < 80.0 {
            2
        } else {
            1
        };

    let report = CbDelistingCreditDistressWarningReport {
        remaining_trading_days_before_par_delisting_lock,
        required_daily_rebound_rate_to_reclaim_one_yuan,
        maximum_parity_achievable_at_bps_floor_100,
        is_downward_reset_blocked_from_restoring_par,
        estimated_default_recovery_per_100,
        probability_weighted_expected_payoff_per_100,
        market_implied_default_probability,
        distressed_annualized_ytm_rate,
        distress_alert_severity_code,
    };
    let report_values = [
        report.required_daily_rebound_rate_to_reclaim_one_yuan,
        report.maximum_parity_achievable_at_bps_floor_100,
        report.estimated_default_recovery_per_100,
        report.probability_weighted_expected_payoff_per_100,
        report.market_implied_default_probability,
        report.distressed_annualized_ytm_rate,
    ];
    if !all_finite(&report_values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB delisting and credit-distress result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfIndexTrackingArbitrageSpec {
    pub etf_secondary_market_price: f64,
    pub intraday_iopv_per_unit: f64,
    pub creation_redemption_unit_notional_yuan: f64,
    pub annual_forced_redemption_index_weight_turnover_ratio: f64,
    pub average_premium_compression_on_redemption_exit_ratio: f64,
    pub basket_execution_one_way_slippage_bps: f64,
    pub cash_substitution_haircut_cost_bps: f64,
    pub etf_broker_and_creation_fee_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfIndexTrackingArbitrageReport {
    pub secondary_to_iopv_premium_or_discount_bps: f64,
    pub annual_forced_redemption_turnover_drag_bps: f64,
    pub total_one_way_arbitrage_friction_bps: f64,
    pub net_arbitrage_edge_bps: f64,
    pub net_profit_per_creation_redemption_unit_yuan: f64,
    pub arbitrage_direction_code: u8,
}

pub fn evaluate_cb_etf_index_tracking_drag_and_pcf_arbitrage(
    spec: &CbEtfIndexTrackingArbitrageSpec,
) -> Result<CbEtfIndexTrackingArbitrageReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.etf_secondary_market_price,
        spec.intraday_iopv_per_unit,
        spec.creation_redemption_unit_notional_yuan,
        spec.annual_forced_redemption_index_weight_turnover_ratio,
        spec.average_premium_compression_on_redemption_exit_ratio,
        spec.basket_execution_one_way_slippage_bps,
        spec.cash_substitution_haircut_cost_bps,
        spec.etf_broker_and_creation_fee_bps,
    ];
    if !all_finite(&finite_inputs)
        || spec.etf_secondary_market_price <= 1.0
        || spec.etf_secondary_market_price > 200.0
        || spec.intraday_iopv_per_unit <= 1.0
        || spec.intraday_iopv_per_unit > 200.0
        || !(100_000.0..=100_000_000.0).contains(&spec.creation_redemption_unit_notional_yuan)
        || !(0.0..=1.0).contains(&spec.annual_forced_redemption_index_weight_turnover_ratio)
        || !(0.0..=0.30).contains(&spec.average_premium_compression_on_redemption_exit_ratio)
        || !(0.0..=100.0).contains(&spec.basket_execution_one_way_slippage_bps)
        || !(0.0..=100.0).contains(&spec.cash_substitution_haircut_cost_bps)
        || !(0.0..=50.0).contains(&spec.etf_broker_and_creation_fee_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB ETF tracking and PCF arbitrage inputs are outside the finite domain".into(),
        ));
    }

    let secondary_to_iopv_premium_or_discount_bps = ((spec.etf_secondary_market_price
        - spec.intraday_iopv_per_unit)
        / spec.intraday_iopv_per_unit)
        * 10_000.0;
    let annual_forced_redemption_turnover_drag_bps = spec
        .annual_forced_redemption_index_weight_turnover_ratio
        * spec.average_premium_compression_on_redemption_exit_ratio
        * 10_000.0;
    let total_one_way_arbitrage_friction_bps = spec.basket_execution_one_way_slippage_bps
        + spec.cash_substitution_haircut_cost_bps
        + spec.etf_broker_and_creation_fee_bps;
    let net_arbitrage_edge_bps = (secondary_to_iopv_premium_or_discount_bps.abs()
        - total_one_way_arbitrage_friction_bps)
        .max(0.0);
    let net_profit_per_creation_redemption_unit_yuan =
        spec.creation_redemption_unit_notional_yuan * (net_arbitrage_edge_bps * 1e-4);
    let arbitrage_direction_code = if net_arbitrage_edge_bps <= 0.0 {
        0
    } else if secondary_to_iopv_premium_or_discount_bps > 0.0 {
        1
    } else {
        2
    };

    let report = CbEtfIndexTrackingArbitrageReport {
        secondary_to_iopv_premium_or_discount_bps,
        annual_forced_redemption_turnover_drag_bps,
        total_one_way_arbitrage_friction_bps,
        net_arbitrage_edge_bps,
        net_profit_per_creation_redemption_unit_yuan,
        arbitrage_direction_code,
    };
    let report_values = [
        report.secondary_to_iopv_premium_or_discount_bps,
        report.annual_forced_redemption_turnover_drag_bps,
        report.total_one_way_arbitrage_friction_bps,
        report.net_arbitrage_edge_bps,
        report.net_profit_per_creation_redemption_unit_yuan,
    ];
    if !all_finite(&report_values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB ETF tracking and PCF arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingGoldenPitSpec {
    pub sub_new_cb_market_price_yuan: f64,
    pub conversion_parity_100: f64,
    pub pure_bond_floor_yuan: f64,
    pub seasoned_peer_fair_conversion_premium_rate: f64,
    pub cumulative_free_float_turnover_since_listing: f64,
    pub target_chip_settlement_turnover_threshold: f64,
    pub expected_reversion_horizon_days: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingGoldenPitReport {
    pub sub_new_observed_conversion_premium_rate: f64,
    pub seasoned_peer_fair_cb_price_yuan: f64,
    pub sub_new_valuation_discount_yuan: f64,
    pub sub_new_valuation_discount_bps: f64,
    pub downside_cushion_to_bond_floor_pct: f64,
    pub chip_settlement_completion_ratio: f64,
    pub expected_annualized_reversion_alpha: f64,
    pub is_golden_pit_entry_signal: bool,
}

pub fn evaluate_cb_sub_new_listing_golden_pit_and_chip_settlement(
    spec: &CbSubNewListingGoldenPitSpec,
) -> Result<CbSubNewListingGoldenPitReport, crate::errors::CcbError> {
    let valid = spec.sub_new_cb_market_price_yuan.is_finite()
        && spec.conversion_parity_100.is_finite()
        && spec.pure_bond_floor_yuan.is_finite()
        && spec.seasoned_peer_fair_conversion_premium_rate.is_finite()
        && spec
            .cumulative_free_float_turnover_since_listing
            .is_finite()
        && spec.target_chip_settlement_turnover_threshold.is_finite()
        && (70.0..=200.0).contains(&spec.sub_new_cb_market_price_yuan)
        && (50.0..=160.0).contains(&spec.conversion_parity_100)
        && (60.0..=120.0).contains(&spec.pure_bond_floor_yuan)
        && spec.pure_bond_floor_yuan <= spec.sub_new_cb_market_price_yuan
        && (0.02..=0.80).contains(&spec.seasoned_peer_fair_conversion_premium_rate)
        && (0.10..=10.0).contains(&spec.cumulative_free_float_turnover_since_listing)
        && (0.80..=5.0).contains(&spec.target_chip_settlement_turnover_threshold)
        && (3..=60).contains(&spec.expected_reversion_horizon_days);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-new listing golden-pit input is invalid".into(),
        ));
    }

    let sub_new_observed_conversion_premium_rate = (spec.sub_new_cb_market_price_yuan
        - spec.conversion_parity_100)
        / spec.conversion_parity_100;
    let seasoned_peer_fair_cb_price_yuan = (spec.conversion_parity_100
        * (1.0 + spec.seasoned_peer_fair_conversion_premium_rate))
        .max(spec.pure_bond_floor_yuan);
    let sub_new_valuation_discount_yuan =
        seasoned_peer_fair_cb_price_yuan - spec.sub_new_cb_market_price_yuan;
    let sub_new_valuation_discount_bps =
        10_000.0 * sub_new_valuation_discount_yuan / spec.sub_new_cb_market_price_yuan;
    let downside_cushion_to_bond_floor_pct = (spec.sub_new_cb_market_price_yuan
        - spec.pure_bond_floor_yuan)
        / spec.sub_new_cb_market_price_yuan;
    let chip_settlement_completion_ratio = (spec.cumulative_free_float_turnover_since_listing
        / spec.target_chip_settlement_turnover_threshold)
        .clamp(0.0, 1.0);
    let expected_period_return =
        (sub_new_valuation_discount_yuan / spec.sub_new_cb_market_price_yuan).max(0.0)
            * chip_settlement_completion_ratio;
    let expected_annualized_reversion_alpha =
        expected_period_return * (242.0 / spec.expected_reversion_horizon_days as f64);
    let is_golden_pit_entry_signal = sub_new_valuation_discount_bps >= 150.0
        && chip_settlement_completion_ratio >= 0.70
        && downside_cushion_to_bond_floor_pct <= 0.15;
    let report = CbSubNewListingGoldenPitReport {
        sub_new_observed_conversion_premium_rate,
        seasoned_peer_fair_cb_price_yuan,
        sub_new_valuation_discount_yuan,
        sub_new_valuation_discount_bps,
        downside_cushion_to_bond_floor_pct,
        chip_settlement_completion_ratio,
        expected_annualized_reversion_alpha,
        is_golden_pit_entry_signal,
    };
    let numeric_fields = [
        report.sub_new_observed_conversion_premium_rate,
        report.seasoned_peer_fair_cb_price_yuan,
        report.sub_new_valuation_discount_yuan,
        report.sub_new_valuation_discount_bps,
        report.downside_cushion_to_bond_floor_pct,
        report.chip_settlement_completion_ratio,
        report.expected_annualized_reversion_alpha,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-new listing golden-pit result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingPremiumDecaySpec {
    pub conversion_value_yuan: f64,
    pub current_cb_market_price_yuan: f64,
    pub seasoned_peer_fair_premium_rate: f64,
    pub days_until_conversion_period_entry: f64,
    pub premium_decay_half_life_days: f64,
    pub controlling_shareholder_remaining_lockup_days: f64,
    pub annualized_stock_volatility: f64,
}

impl CbSubNewListingPremiumDecaySpec {
    /// Bridge bounded parity, dirty quote, volatility and calendar days to entry.
    /// Entry is bounded to one through 180 days; peer premium, decay half-life
    /// and shareholder lockup are illustrative assumptions, not observed terms.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            conversion_value_yuan: bridge.parity_per_100.clamp(50.0, 220.0),
            current_cb_market_price_yuan: bridge.effective_dirty_price_per_100.clamp(80.0, 320.0),
            seasoned_peer_fair_premium_rate: 0.15,
            days_until_conversion_period_entry: (ctx.contract.spec.spec.conversion.window_start
                - ctx.contract.valuation_date)
                .clamp(1, 180) as f64,
            premium_decay_half_life_days: 45.0,
            controlling_shareholder_remaining_lockup_days: 90.0,
            annualized_stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility.clamp(0.15, 1.00)),
        };
        let _ = evaluate_cb_sub_new_listing_premium_decay_and_non_call_window(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubNewListingPremiumDecayReport {
    pub current_conversion_premium_rate: f64,
    pub excess_sub_new_scarcity_premium_rate: f64,
    pub theoretical_non_call_time_value_cushion_yuan: f64,
    pub thirty_day_retained_excess_premium_fraction: f64,
    pub expected_thirty_day_premium_compression_rate: f64,
    pub seasoned_peer_benchmark_price_yuan: f64,
    pub expected_price_at_conversion_entry_yuan: f64,
    pub is_lockup_protected_over_next_thirty_days: bool,
}

pub fn evaluate_cb_sub_new_listing_premium_decay_and_non_call_window(
    spec: &CbSubNewListingPremiumDecaySpec,
) -> Result<CbSubNewListingPremiumDecayReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.conversion_value_yuan,
        spec.current_cb_market_price_yuan,
        spec.seasoned_peer_fair_premium_rate,
        spec.days_until_conversion_period_entry,
        spec.premium_decay_half_life_days,
        spec.controlling_shareholder_remaining_lockup_days,
        spec.annualized_stock_volatility,
    ];
    let valid = all_finite(&finite_fields)
        && (50.0..=220.0).contains(&spec.conversion_value_yuan)
        && (80.0..=320.0).contains(&spec.current_cb_market_price_yuan)
        && spec.current_cb_market_price_yuan >= spec.conversion_value_yuan * 0.90
        && (0.0..=0.80).contains(&spec.seasoned_peer_fair_premium_rate)
        && (1.0..=180.0).contains(&spec.days_until_conversion_period_entry)
        && (10.0..=120.0).contains(&spec.premium_decay_half_life_days)
        && (0.0..=180.0).contains(&spec.controlling_shareholder_remaining_lockup_days)
        && (0.15..=1.00).contains(&spec.annualized_stock_volatility);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-new listing premium decay input is invalid".into(),
        ));
    }

    let current_conversion_premium_rate = (spec.current_cb_market_price_yuan
        - spec.conversion_value_yuan)
        / spec.conversion_value_yuan;
    let excess_sub_new_scarcity_premium_rate =
        (current_conversion_premium_rate - spec.seasoned_peer_fair_premium_rate).max(0.0);
    let non_call_protection_years = spec.days_until_conversion_period_entry / 365.0;
    let theoretical_non_call_time_value_cushion_yuan = spec.conversion_value_yuan
        * (0.40 * spec.annualized_stock_volatility * non_call_protection_years.sqrt());
    let decay_arg = -std::f64::consts::LN_2
        * (30.0_f64.min(spec.days_until_conversion_period_entry))
        / spec.premium_decay_half_life_days;
    let thirty_day_retained_excess_premium_fraction = decay_arg.exp();
    let expected_thirty_day_premium_compression_rate =
        excess_sub_new_scarcity_premium_rate * -decay_arg.exp_m1();
    let seasoned_peer_benchmark_price_yuan =
        spec.conversion_value_yuan * (1.0 + spec.seasoned_peer_fair_premium_rate);
    let entry_retained_excess_premium_fraction = (-std::f64::consts::LN_2
        * spec.days_until_conversion_period_entry
        / spec.premium_decay_half_life_days)
        .exp();
    let expected_price_at_conversion_entry_yuan = spec.conversion_value_yuan
        * (1.0
            + spec.seasoned_peer_fair_premium_rate
            + excess_sub_new_scarcity_premium_rate * entry_retained_excess_premium_fraction);
    let is_lockup_protected_over_next_thirty_days =
        spec.controlling_shareholder_remaining_lockup_days >= 30.0;
    let report = CbSubNewListingPremiumDecayReport {
        current_conversion_premium_rate,
        excess_sub_new_scarcity_premium_rate,
        theoretical_non_call_time_value_cushion_yuan,
        thirty_day_retained_excess_premium_fraction,
        expected_thirty_day_premium_compression_rate,
        seasoned_peer_benchmark_price_yuan,
        expected_price_at_conversion_entry_yuan,
        is_lockup_protected_over_next_thirty_days,
    };
    let numeric_fields = [
        report.current_conversion_premium_rate,
        report.excess_sub_new_scarcity_premium_rate,
        report.theoretical_non_call_time_value_cushion_yuan,
        report.thirty_day_retained_excess_premium_fraction,
        report.expected_thirty_day_premium_compression_rate,
        report.seasoned_peer_benchmark_price_yuan,
        report.expected_price_at_conversion_entry_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-new listing premium decay result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a fixed-FX offshore convertible bond issued by an HKEX-listed
/// H-share or red-chip issuer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHkexChapter28CrossBorderConvertibleSpec {
    pub note_par_usd: f64,
    pub contractual_fixed_fx_hkd_per_usd: f64,
    pub current_spot_fx_hkd_per_usd: f64,
    pub conversion_price_hkd: f64,
    pub h_share_spot_price_hkd: f64,
    pub existing_issued_shares_million: f64,
    pub general_mandate_available_ratio: f64,
    pub total_cb_issue_size_million_usd: f64,
}

impl CbHkexChapter28CrossBorderConvertibleSpec {
    /// Resolve note denomination, current conversion terms, and spot from the
    /// context, then validate the offshore FX and share-capacity inputs.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        contractual_fixed_fx_hkd_per_usd: f64,
        current_spot_fx_hkd_per_usd: f64,
        existing_issued_shares_million: f64,
        general_mandate_available_ratio: f64,
        total_cb_issue_size_million_usd: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let spec = Self {
            note_par_usd: ctx.contract.spec.spec.face_per_unit,
            contractual_fixed_fx_hkd_per_usd,
            current_spot_fx_hkd_per_usd,
            conversion_price_hkd: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            h_share_spot_price_hkd: ctx.market.spot,
            existing_issued_shares_million,
            general_mandate_available_ratio,
            total_cb_issue_size_million_usd,
        };
        validate_cb_hkex_chapter28_cross_border_convertible_spec(&spec)?;
        Ok(spec)
    }
}

/// Fixed-FX parity, share-capacity, and mandatory cash-settlement outputs for
/// an HKEX cross-border convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbHkexChapter28CrossBorderConvertibleReport {
    pub fixed_fx_conversion_ratio_shares_per_note: f64,
    pub spot_fx_translated_parity_per_100_usd: f64,
    pub unadjusted_fixed_fx_parity_per_100_usd: f64,
    pub fx_translation_basis_per_100_usd: f64,
    pub full_conversion_required_shares_million: f64,
    pub general_mandate_share_cap_million: f64,
    pub excess_shares_above_general_mandate_million: f64,
    pub mandatory_cash_settlement_share_fraction: f64,
    pub issuer_cash_settlement_liability_million_usd: f64,
    pub breaches_hkex_general_mandate_cap: bool,
}

fn validate_cb_hkex_chapter28_cross_border_convertible_spec(
    spec: &CbHkexChapter28CrossBorderConvertibleSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.note_par_usd,
        spec.contractual_fixed_fx_hkd_per_usd,
        spec.current_spot_fx_hkd_per_usd,
        spec.conversion_price_hkd,
        spec.h_share_spot_price_hkd,
        spec.existing_issued_shares_million,
        spec.general_mandate_available_ratio,
        spec.total_cb_issue_size_million_usd,
    ];
    let valid = all_finite(&finite)
        && spec.note_par_usd > 0.0
        && spec.contractual_fixed_fx_hkd_per_usd > 0.0
        && spec.current_spot_fx_hkd_per_usd > 0.0
        && spec.conversion_price_hkd > 0.0
        && spec.h_share_spot_price_hkd > 0.0
        && spec.existing_issued_shares_million > 0.0
        && (0.0..=0.20).contains(&spec.general_mandate_available_ratio)
        && spec.total_cb_issue_size_million_usd > 0.0;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid HKEX cross-border convertible input".into(),
        ));
    }
    Ok(())
}

/// Evaluate fixed-FX conversion parity and the HKEX general-mandate cash
/// election for excess conversion shares.
pub fn evaluate_cb_hkex_chapter28_cross_border_convertible(
    spec: &CbHkexChapter28CrossBorderConvertibleSpec,
) -> Result<CbHkexChapter28CrossBorderConvertibleReport, crate::errors::CcbError> {
    validate_cb_hkex_chapter28_cross_border_convertible_spec(spec)?;
    let fixed_fx_conversion_ratio_shares_per_note =
        spec.note_par_usd * spec.contractual_fixed_fx_hkd_per_usd / spec.conversion_price_hkd;
    let unadjusted_fixed_fx_parity_per_100_usd =
        100.0 * spec.h_share_spot_price_hkd / spec.conversion_price_hkd;
    let spot_fx_translated_parity_per_100_usd = unadjusted_fixed_fx_parity_per_100_usd
        * spec.contractual_fixed_fx_hkd_per_usd
        / spec.current_spot_fx_hkd_per_usd;
    let fx_translation_basis_per_100_usd =
        spot_fx_translated_parity_per_100_usd - unadjusted_fixed_fx_parity_per_100_usd;
    let full_conversion_required_shares_million = spec.total_cb_issue_size_million_usd
        * spec.contractual_fixed_fx_hkd_per_usd
        / spec.conversion_price_hkd;
    let general_mandate_share_cap_million =
        spec.general_mandate_available_ratio * spec.existing_issued_shares_million;
    let excess_shares_above_general_mandate_million =
        (full_conversion_required_shares_million - general_mandate_share_cap_million).max(0.0);
    let mandatory_cash_settlement_share_fraction =
        excess_shares_above_general_mandate_million / full_conversion_required_shares_million;
    let issuer_cash_settlement_liability_million_usd = excess_shares_above_general_mandate_million
        * spec.h_share_spot_price_hkd
        / spec.current_spot_fx_hkd_per_usd;
    let report = CbHkexChapter28CrossBorderConvertibleReport {
        fixed_fx_conversion_ratio_shares_per_note,
        spot_fx_translated_parity_per_100_usd,
        unadjusted_fixed_fx_parity_per_100_usd,
        fx_translation_basis_per_100_usd,
        full_conversion_required_shares_million,
        general_mandate_share_cap_million,
        excess_shares_above_general_mandate_million,
        mandatory_cash_settlement_share_fraction,
        issuer_cash_settlement_liability_million_usd,
        breaches_hkex_general_mandate_cap: excess_shares_above_general_mandate_million > 0.0,
    };
    let values = [
        report.fixed_fx_conversion_ratio_shares_per_note,
        report.spot_fx_translated_parity_per_100_usd,
        report.unadjusted_fixed_fx_parity_per_100_usd,
        report.fx_translation_basis_per_100_usd,
        report.full_conversion_required_shares_million,
        report.general_mandate_share_cap_million,
        report.excess_shares_above_general_mandate_million,
        report.mandatory_cash_settlement_share_fraction,
        report.issuer_cash_settlement_liability_million_usd,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "HKEX cross-border convertible result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNineMeasuresDelistingAndNeeqTransferSpec {
    pub is_trading_class_par_or_mcap_delisting: bool,
    pub pre_delisting_cb_price_yuan: f64,
    pub consolidation_period_daily_haircut_rate: f64,
    pub neeq_illiquidity_discount_rate: f64,
    pub issuer_senior_unsecured_recovery_rate: f64,
    pub guarantor_or_collateral_supplement_rate: f64,
    pub court_enforcement_years: f64,
    pub distressed_discount_rate: f64,
}

impl CbNineMeasuresDelistingAndNeeqTransferSpec {
    /// Bind the bridge price to the existing delisting and recovery scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        is_trading_class_par_or_mcap_delisting: bool,
        consolidation_period_daily_haircut_rate: f64,
        neeq_illiquidity_discount_rate: f64,
        issuer_senior_unsecured_recovery_rate: f64,
        guarantor_or_collateral_supplement_rate: f64,
        court_enforcement_years: f64,
        distressed_discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            is_trading_class_par_or_mcap_delisting,
            pre_delisting_cb_price_yuan: bridge.effective_dirty_price_per_100.clamp(15.0, 150.0),
            consolidation_period_daily_haircut_rate,
            neeq_illiquidity_discount_rate,
            issuer_senior_unsecured_recovery_rate,
            guarantor_or_collateral_supplement_rate,
            court_enforcement_years,
            distressed_discount_rate,
        };
        let _ = evaluate_cb_nine_measures_delisting_and_neeq_transfer_recovery(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNineMeasuresDelistingAndNeeqTransferReport {
    pub consolidation_trading_days_available: usize,
    pub expected_consolidation_exit_price_yuan: f64,
    pub total_claim_recovery_rate_with_enhancement: f64,
    pub discounted_court_recovery_present_value_yuan: f64,
    pub neeq_secondary_clearing_price_yuan: f64,
    pub hold_to_resolution_vs_neeq_sale_advantage_yuan: f64,
    pub skips_consolidation_period_directly_to_neeq: bool,
}

pub fn evaluate_cb_nine_measures_delisting_and_neeq_transfer_recovery(
    spec: &CbNineMeasuresDelistingAndNeeqTransferSpec,
) -> Result<CbNineMeasuresDelistingAndNeeqTransferReport, crate::errors::CcbError> {
    let valid = spec.pre_delisting_cb_price_yuan.is_finite()
        && (15.0..=150.0).contains(&spec.pre_delisting_cb_price_yuan)
        && spec.consolidation_period_daily_haircut_rate.is_finite()
        && (0.005..=0.15).contains(&spec.consolidation_period_daily_haircut_rate)
        && spec.neeq_illiquidity_discount_rate.is_finite()
        && (0.05..=0.70).contains(&spec.neeq_illiquidity_discount_rate)
        && spec.issuer_senior_unsecured_recovery_rate.is_finite()
        && (0.0..=1.0).contains(&spec.issuer_senior_unsecured_recovery_rate)
        && spec.guarantor_or_collateral_supplement_rate.is_finite()
        && (0.0..=1.0).contains(&spec.guarantor_or_collateral_supplement_rate)
        && spec.court_enforcement_years.is_finite()
        && (0.25..=6.0).contains(&spec.court_enforcement_years)
        && spec.distressed_discount_rate.is_finite()
        && (0.03..=0.40).contains(&spec.distressed_discount_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid Nine Measures delisting and NEEQ transfer market data".into(),
        ));
    }

    let skips_consolidation_period_directly_to_neeq = spec.is_trading_class_par_or_mcap_delisting;
    let consolidation_trading_days_available = if skips_consolidation_period_directly_to_neeq {
        0
    } else {
        15
    };
    let expected_consolidation_exit_price_yuan = if skips_consolidation_period_directly_to_neeq {
        spec.pre_delisting_cb_price_yuan * (1.0 - spec.neeq_illiquidity_discount_rate)
    } else {
        spec.pre_delisting_cb_price_yuan
            * (1.0 - spec.consolidation_period_daily_haircut_rate).powi(5)
    };
    let total_claim_recovery_rate_with_enhancement = (spec.issuer_senior_unsecured_recovery_rate
        + spec.guarantor_or_collateral_supplement_rate)
        .clamp(0.0, 1.0);
    let discounted_court_recovery_present_value_yuan = 100.0
        * total_claim_recovery_rate_with_enhancement
        * (-spec.distressed_discount_rate * spec.court_enforcement_years).exp();
    let neeq_secondary_clearing_price_yuan =
        discounted_court_recovery_present_value_yuan * (1.0 - spec.neeq_illiquidity_discount_rate);
    let hold_to_resolution_vs_neeq_sale_advantage_yuan =
        discounted_court_recovery_present_value_yuan - neeq_secondary_clearing_price_yuan;
    let report = CbNineMeasuresDelistingAndNeeqTransferReport {
        consolidation_trading_days_available,
        expected_consolidation_exit_price_yuan,
        total_claim_recovery_rate_with_enhancement,
        discounted_court_recovery_present_value_yuan,
        neeq_secondary_clearing_price_yuan,
        hold_to_resolution_vs_neeq_sale_advantage_yuan,
        skips_consolidation_period_directly_to_neeq,
    };
    let numeric_fields = [
        report.expected_consolidation_exit_price_yuan,
        report.total_claim_recovery_rate_with_enhancement,
        report.discounted_court_recovery_present_value_yuan,
        report.neeq_secondary_clearing_price_yuan,
        report.hold_to_resolution_vs_neeq_sale_advantage_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "Nine Measures delisting and NEEQ transfer result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Configuration for ETF creation/redemption PCF cash-substitution arbitrage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfPcfArbitrageSpec {
    pub etf_secondary_price: f64,
    pub etf_iopv_per_share: f64,
    pub creation_unit_shares: f64,
    pub physical_basket_weight: f64,
    pub allowable_cash_sub_weight: f64,
    pub mandatory_cash_sub_weight: f64,
    pub allowable_cash_sub_premium_rate: f64,
    pub allowable_sub_settlement_slippage: f64,
    pub physical_basket_one_way_cost_bps: f64,
    pub etf_secondary_one_way_cost_bps: f64,
    pub creation_redemption_fixed_fee_cny: f64,
}

/// Output of ETF PCF cash-substitution arbitrage analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbEtfPcfArbitrageReport {
    pub unit_secondary_notional_cny: f64,
    pub unit_iopv_notional_cny: f64,
    pub gross_premium_discount_rate: f64,
    pub unit_gross_spread_cny: f64,
    pub unit_cash_sub_deposit_lockup_cny: f64,
    pub unit_total_friction_cost_cny: f64,
    pub unit_net_arbitrage_pnl_cny: f64,
    pub net_arbitrage_yield_bps: f64,
    pub is_creation_arbitrage_profitable: bool,
    pub is_redemption_arbitrage_profitable: bool,
}

/// Evaluate ETF creation/redemption spread after PCF substitution and execution costs.
pub fn evaluate_cb_etf_pcf_cash_substitution_arbitrage(
    spec: &CbEtfPcfArbitrageSpec,
) -> Result<CbEtfPcfArbitrageReport, crate::errors::CcbError> {
    let finite = [
        spec.etf_secondary_price,
        spec.etf_iopv_per_share,
        spec.creation_unit_shares,
        spec.physical_basket_weight,
        spec.allowable_cash_sub_weight,
        spec.mandatory_cash_sub_weight,
        spec.allowable_cash_sub_premium_rate,
        spec.allowable_sub_settlement_slippage,
        spec.physical_basket_one_way_cost_bps,
        spec.etf_secondary_one_way_cost_bps,
        spec.creation_redemption_fixed_fee_cny,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || spec.etf_secondary_price <= 0.0
        || spec.etf_iopv_per_share <= 0.0
        || spec.creation_unit_shares <= 0.0
        || spec.physical_basket_weight < 0.0
        || spec.physical_basket_weight > 1.0
        || spec.allowable_cash_sub_weight < 0.0
        || spec.allowable_cash_sub_weight > 1.0
        || spec.mandatory_cash_sub_weight < 0.0
        || spec.mandatory_cash_sub_weight > 1.0
        || (spec.physical_basket_weight
            + spec.allowable_cash_sub_weight
            + spec.mandatory_cash_sub_weight
            - 1.0)
            .abs()
            > 1e-6
        || spec.allowable_cash_sub_premium_rate < 0.0
        || spec.allowable_cash_sub_premium_rate > 0.30
        || spec.allowable_sub_settlement_slippage < 0.0
        || spec.allowable_sub_settlement_slippage > 0.20
        || spec.physical_basket_one_way_cost_bps < 0.0
        || spec.physical_basket_one_way_cost_bps > 500.0
        || spec.etf_secondary_one_way_cost_bps < 0.0
        || spec.etf_secondary_one_way_cost_bps > 500.0
        || spec.creation_redemption_fixed_fee_cny < 0.0
    {
        return Err(crate::errors::CcbError::InvalidInput(
            "invalid convertible-bond ETF PCF arbitrage input".into(),
        ));
    }
    let unit_secondary_notional_cny = spec.etf_secondary_price * spec.creation_unit_shares;
    let unit_iopv_notional_cny = spec.etf_iopv_per_share * spec.creation_unit_shares;
    let gross_premium_discount_rate =
        (spec.etf_secondary_price - spec.etf_iopv_per_share) / spec.etf_iopv_per_share;
    let unit_gross_spread_cny = (unit_secondary_notional_cny - unit_iopv_notional_cny).abs();
    let unit_cash_sub_deposit_lockup_cny = unit_iopv_notional_cny
        * (spec.mandatory_cash_sub_weight
            + spec.allowable_cash_sub_weight * (1.0 + spec.allowable_cash_sub_premium_rate));
    let physical_leg_cost_cny = unit_iopv_notional_cny
        * spec.physical_basket_weight
        * (spec.physical_basket_one_way_cost_bps * 1e-4);
    let cash_sub_slippage_cost_cny = unit_iopv_notional_cny
        * spec.allowable_cash_sub_weight
        * spec.allowable_sub_settlement_slippage;
    let etf_leg_cost_cny =
        unit_secondary_notional_cny * (spec.etf_secondary_one_way_cost_bps * 1e-4);
    let unit_total_friction_cost_cny = physical_leg_cost_cny
        + cash_sub_slippage_cost_cny
        + etf_leg_cost_cny
        + spec.creation_redemption_fixed_fee_cny;
    let unit_net_arbitrage_pnl_cny = unit_gross_spread_cny - unit_total_friction_cost_cny;
    let net_arbitrage_yield_bps = (unit_net_arbitrage_pnl_cny / unit_iopv_notional_cny) * 10_000.0;
    let report = CbEtfPcfArbitrageReport {
        unit_secondary_notional_cny,
        unit_iopv_notional_cny,
        gross_premium_discount_rate,
        unit_gross_spread_cny,
        unit_cash_sub_deposit_lockup_cny,
        unit_total_friction_cost_cny,
        unit_net_arbitrage_pnl_cny,
        net_arbitrage_yield_bps,
        is_creation_arbitrage_profitable: gross_premium_discount_rate > 0.0
            && unit_net_arbitrage_pnl_cny > 0.0,
        is_redemption_arbitrage_profitable: gross_premium_discount_rate < 0.0
            && unit_net_arbitrage_pnl_cny > 0.0,
    };
    if ![
        report.unit_secondary_notional_cny,
        report.unit_iopv_notional_cny,
        report.gross_premium_discount_rate,
        report.unit_gross_spread_cny,
        report.unit_cash_sub_deposit_lockup_cny,
        report.unit_total_friction_cost_cny,
        report.unit_net_arbitrage_pnl_cny,
        report.net_arbitrage_yield_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidInput(
            "convertible-bond ETF PCF arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for pre-emptive convertible-bond allotment bridge financing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAllotmentBridgeFinancingSpec {
    pub underlying_stock_holding_market_value_yuan: f64,
    pub allotment_ratio_cb_par_per_stock_value: f64,
    pub own_capital_margin_ratio: f64,
    pub bridge_loan_annual_rate: f64,
    pub lockup_carry_days: usize,
    pub expected_debut_cb_price_per_100: f64,
    pub expected_stock_ex_rights_drop_pct: f64,
    pub transaction_fee_rate: f64,
}

impl CbAllotmentBridgeFinancingSpec {
    /// Use the effective dirty quote per 100 as the scenario's debut price.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        underlying_stock_holding_market_value_yuan: f64,
        allotment_ratio_cb_par_per_stock_value: f64,
        own_capital_margin_ratio: f64,
        bridge_loan_annual_rate: f64,
        lockup_carry_days: usize,
        expected_stock_ex_rights_drop_pct: f64,
        transaction_fee_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            underlying_stock_holding_market_value_yuan,
            allotment_ratio_cb_par_per_stock_value,
            own_capital_margin_ratio,
            bridge_loan_annual_rate,
            lockup_carry_days,
            expected_debut_cb_price_per_100: bridge.effective_dirty_price_per_100,
            expected_stock_ex_rights_drop_pct,
            transaction_fee_rate,
        };
        let _ = evaluate_cb_allotment_bridge_financing_and_breakeven(&candidate)?;
        Ok(candidate)
    }
}

/// Unit economics of allotment sizing, bridge interest, stock drag, and debut
/// price breakeven.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAllotmentBridgeFinancingReport {
    pub allotted_cb_par_yuan: f64,
    pub own_capital_deployed_yuan: f64,
    pub bridge_loan_principal_yuan: f64,
    pub bridge_interest_cost_yuan: f64,
    pub gross_cb_listing_gain_yuan: f64,
    pub stock_ex_rights_drag_yuan: f64,
    pub net_allotment_pnl_yuan: f64,
    pub return_on_own_capital_pct: f64,
    pub annualized_return_on_own_capital_pct: f64,
    pub breakeven_debut_cb_price_per_100: f64,
}

/// Evaluate pre-emptive allotment financing economics and listing breakeven.
pub fn evaluate_cb_allotment_bridge_financing_and_breakeven(
    spec: &CbAllotmentBridgeFinancingSpec,
) -> Result<CbAllotmentBridgeFinancingReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.underlying_stock_holding_market_value_yuan,
        spec.allotment_ratio_cb_par_per_stock_value,
        spec.own_capital_margin_ratio,
        spec.bridge_loan_annual_rate,
        spec.expected_debut_cb_price_per_100,
        spec.expected_stock_ex_rights_drop_pct,
        spec.transaction_fee_rate,
    ];
    let valid = all_finite(&finite_fields)
        && spec.underlying_stock_holding_market_value_yuan > 0.0
        && spec.allotment_ratio_cb_par_per_stock_value > 0.0
        && spec.allotment_ratio_cb_par_per_stock_value <= 0.50
        && spec.own_capital_margin_ratio > 0.0
        && spec.own_capital_margin_ratio <= 1.0
        && spec.bridge_loan_annual_rate >= 0.0
        && spec.bridge_loan_annual_rate <= 0.36
        && spec.lockup_carry_days > 0
        && spec.lockup_carry_days <= 90
        && spec.expected_debut_cb_price_per_100 > 0.0
        && spec.expected_stock_ex_rights_drop_pct >= 0.0
        && spec.expected_stock_ex_rights_drop_pct <= 0.30
        && spec.transaction_fee_rate >= 0.0
        && spec.transaction_fee_rate <= 0.02;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid allotment bridge-financing input".into(),
        ));
    }

    let allotted_cb_par_yuan = spec.underlying_stock_holding_market_value_yuan
        * spec.allotment_ratio_cb_par_per_stock_value;
    let own_capital_deployed_yuan = allotted_cb_par_yuan * spec.own_capital_margin_ratio;
    let bridge_loan_principal_yuan = allotted_cb_par_yuan - own_capital_deployed_yuan;
    let bridge_interest_cost_yuan = bridge_loan_principal_yuan
        * spec.bridge_loan_annual_rate
        * (spec.lockup_carry_days as f64 / 365.0);
    let debut_proceeds_net_of_fee_yuan = allotted_cb_par_yuan
        * (spec.expected_debut_cb_price_per_100 / 100.0)
        * (1.0 - spec.transaction_fee_rate);
    let gross_cb_listing_gain_yuan = debut_proceeds_net_of_fee_yuan - allotted_cb_par_yuan;
    let stock_ex_rights_drag_yuan =
        spec.underlying_stock_holding_market_value_yuan * spec.expected_stock_ex_rights_drop_pct;
    let net_allotment_pnl_yuan =
        gross_cb_listing_gain_yuan - bridge_interest_cost_yuan - stock_ex_rights_drag_yuan;
    let return_on_own_capital_pct = net_allotment_pnl_yuan / own_capital_deployed_yuan;
    let annualized_return_on_own_capital_pct =
        return_on_own_capital_pct * (365.0 / spec.lockup_carry_days as f64);
    let breakeven_debut_cb_price_per_100 = 100.0
        * (allotted_cb_par_yuan + bridge_interest_cost_yuan + stock_ex_rights_drag_yuan)
        / (allotted_cb_par_yuan * (1.0 - spec.transaction_fee_rate));
    let report = CbAllotmentBridgeFinancingReport {
        allotted_cb_par_yuan,
        own_capital_deployed_yuan,
        bridge_loan_principal_yuan,
        bridge_interest_cost_yuan,
        gross_cb_listing_gain_yuan,
        stock_ex_rights_drag_yuan,
        net_allotment_pnl_yuan,
        return_on_own_capital_pct,
        annualized_return_on_own_capital_pct,
        breakeven_debut_cb_price_per_100,
    };
    let outputs = [
        report.allotted_cb_par_yuan,
        report.own_capital_deployed_yuan,
        report.bridge_loan_principal_yuan,
        report.bridge_interest_cost_yuan,
        report.gross_cb_listing_gain_yuan,
        report.stock_ex_rights_drag_yuan,
        report.net_allotment_pnl_yuan,
        report.return_on_own_capital_pct,
        report.annualized_return_on_own_capital_pct,
        report.breakeven_debut_cb_price_per_100,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "allotment bridge-financing result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for Chinese convertible-bond online lottery and standby absorption
/// economics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbOnlineLotteryAndUnderwriterStandbySpec {
    pub total_issue_size_cny: f64,
    pub shareholder_placement_ratio: f64,
    pub online_participating_accounts: f64,
    pub average_subscribed_lots_per_account: f64,
    pub household_matrix_account_count: usize,
    pub expected_listing_clean_price: f64,
    pub retail_forfeiture_rate_of_online_pool: f64,
    pub underwriting_fee_rate_of_total_issue: f64,
}

impl CbOnlineLotteryAndUnderwriterStandbySpec {
    /// Bridge the effective clean quote, bounded to the listing-price scenario domain.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        total_issue_size_cny: f64,
        shareholder_placement_ratio: f64,
        online_participating_accounts: f64,
        average_subscribed_lots_per_account: f64,
        household_matrix_account_count: usize,
        retail_forfeiture_rate_of_online_pool: f64,
        underwriting_fee_rate_of_total_issue: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            total_issue_size_cny,
            shareholder_placement_ratio,
            online_participating_accounts,
            average_subscribed_lots_per_account,
            household_matrix_account_count,
            expected_listing_clean_price: bridge.effective_clean_price_per_100.clamp(70.0, 300.0),
            retail_forfeiture_rate_of_online_pool,
            underwriting_fee_rate_of_total_issue,
        };
        let _ = evaluate_cb_online_lottery_and_underwriter_standby(&spec)?;
        Ok(spec)
    }
}

/// Online lottery odds, household matrix outcomes, and standby underwriter
/// profit-and-loss report.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbOnlineLotteryAndUnderwriterStandbyReport {
    pub online_public_pool_cny: f64,
    pub online_public_pool_lots: f64,
    pub total_online_valid_subscription_lots: f64,
    pub per_lot_winning_rate: f64,
    pub single_full_account_winning_probability: f64,
    pub household_matrix_at_least_one_lot_probability: f64,
    pub household_expected_won_lots: f64,
    pub household_expected_listing_profit_cny: f64,
    pub forfeited_share_of_total_issue: f64,
    pub is_issuance_aborted_by_30pct_forfeiture: bool,
    pub underwriter_standby_absorbed_cny: f64,
    pub underwriter_net_fee_and_standby_pnl_cny: f64,
}

fn validate_cb_online_lottery_spec(
    spec: &CbOnlineLotteryAndUnderwriterStandbySpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.total_issue_size_cny,
        spec.shareholder_placement_ratio,
        spec.online_participating_accounts,
        spec.average_subscribed_lots_per_account,
        spec.expected_listing_clean_price,
        spec.retail_forfeiture_rate_of_online_pool,
        spec.underwriting_fee_rate_of_total_issue,
    ];
    let valid = all_finite(&finite)
        && spec.total_issue_size_cny > 0.0
        && (0.0..1.0).contains(&spec.shareholder_placement_ratio)
        && (1.0..=5.0e7).contains(&spec.online_participating_accounts)
        && spec.average_subscribed_lots_per_account > 0.0
        && spec.average_subscribed_lots_per_account <= 1000.0
        && (1..=100).contains(&spec.household_matrix_account_count)
        && spec.expected_listing_clean_price > 0.0
        && spec.expected_listing_clean_price <= 300.0
        && (0.0..=1.0).contains(&spec.retail_forfeiture_rate_of_online_pool)
        && (0.0..=0.10).contains(&spec.underwriting_fee_rate_of_total_issue);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB online lottery and underwriter standby inputs".into(),
        ));
    }
    Ok(())
}

/// Evaluate online lottery oversubscription, household matrix winning odds,
/// retail forfeiture, and underwriter standby absorption.
pub fn evaluate_cb_online_lottery_and_underwriter_standby(
    spec: &CbOnlineLotteryAndUnderwriterStandbySpec,
) -> Result<CbOnlineLotteryAndUnderwriterStandbyReport, crate::errors::CcbError> {
    validate_cb_online_lottery_spec(spec)?;
    let online_public_pool_cny =
        spec.total_issue_size_cny * (1.0 - spec.shareholder_placement_ratio);
    let online_public_pool_lots = online_public_pool_cny / 1000.0;
    let total_online_valid_subscription_lots =
        spec.online_participating_accounts * spec.average_subscribed_lots_per_account;
    let per_lot_winning_rate =
        (online_public_pool_lots / total_online_valid_subscription_lots).min(1.0);
    let single_full_account_winning_probability = (1000.0 * per_lot_winning_rate).min(1.0);
    let household_matrix_at_least_one_lot_probability = 1.0
        - (1.0 - single_full_account_winning_probability)
            .powf(spec.household_matrix_account_count as f64);
    let household_expected_won_lots =
        spec.household_matrix_account_count as f64 * 1000.0 * per_lot_winning_rate;
    let household_expected_listing_profit_cny =
        household_expected_won_lots * 10.0 * (spec.expected_listing_clean_price - 100.0);
    let forfeited_share_of_total_issue =
        spec.retail_forfeiture_rate_of_online_pool * (1.0 - spec.shareholder_placement_ratio);
    let is_issuance_aborted_by_30pct_forfeiture = forfeited_share_of_total_issue >= 0.30;
    let (underwriter_standby_absorbed_cny, underwriter_net_fee_and_standby_pnl_cny) =
        if is_issuance_aborted_by_30pct_forfeiture {
            (0.0, 0.0)
        } else {
            let standby = spec.retail_forfeiture_rate_of_online_pool * online_public_pool_cny;
            let pnl = spec.underwriting_fee_rate_of_total_issue * spec.total_issue_size_cny
                + standby * ((spec.expected_listing_clean_price - 100.0) / 100.0);
            (standby, pnl)
        };
    let report = CbOnlineLotteryAndUnderwriterStandbyReport {
        online_public_pool_cny,
        online_public_pool_lots,
        total_online_valid_subscription_lots,
        per_lot_winning_rate,
        single_full_account_winning_probability,
        household_matrix_at_least_one_lot_probability,
        household_expected_won_lots,
        household_expected_listing_profit_cny,
        forfeited_share_of_total_issue,
        is_issuance_aborted_by_30pct_forfeiture,
        underwriter_standby_absorbed_cny,
        underwriter_net_fee_and_standby_pnl_cny,
    };
    let values = [
        report.online_public_pool_cny,
        report.online_public_pool_lots,
        report.total_online_valid_subscription_lots,
        report.per_lot_winning_rate,
        report.single_full_account_winning_probability,
        report.household_matrix_at_least_one_lot_probability,
        report.household_expected_won_lots,
        report.household_expected_listing_profit_cny,
        report.forfeited_share_of_total_issue,
        report.underwriter_standby_absorbed_cny,
        report.underwriter_net_fee_and_standby_pnl_cny,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB online lottery and underwriter standby result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeAllotmentRoundingArbitrageSpec {
    pub is_shanghai_exchange_lot_settlement: bool,
    pub stock_spot_price_yuan: f64,
    pub allotment_yuan_per_share: f64,
    pub shanghai_fractional_lot_cutoff: f64,
    pub expected_cb_listing_net_gain_rate: f64,
    pub expected_stock_ex_rights_drop_pct: f64,
    pub stock_round_trip_fee_rate: f64,
    pub stock_board_lot_shares: usize,
}

impl CbExchangeAllotmentRoundingArbitrageSpec {
    /// Derive stock capital and expected listing gain from the validated bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        is_shanghai_exchange_lot_settlement: bool,
        allotment_yuan_per_share: f64,
        shanghai_fractional_lot_cutoff: f64,
        expected_stock_ex_rights_drop_pct: f64,
        stock_round_trip_fee_rate: f64,
        stock_board_lot_shares: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            is_shanghai_exchange_lot_settlement,
            stock_spot_price_yuan: ctx.market.spot,
            allotment_yuan_per_share,
            shanghai_fractional_lot_cutoff,
            expected_cb_listing_net_gain_rate: ((bridge.effective_dirty_price_per_100 - 100.0)
                / 100.0)
                .clamp(-0.50, 2.0),
            expected_stock_ex_rights_drop_pct,
            stock_round_trip_fee_rate,
            stock_board_lot_shares,
        };
        validate_cb_exchange_allotment_rounding_arbitrage_spec(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeAllotmentRoundingArbitrageReport {
    pub settlement_unit_par_yuan: f64,
    pub minimum_qualifying_shares: usize,
    pub required_stock_capital_yuan: f64,
    pub unrounded_entitlement_par_yuan: f64,
    pub actual_allotted_par_yuan: f64,
    pub effective_allotment_amplification_multiple: f64,
    pub expected_cb_allotment_profit_yuan: f64,
    pub expected_stock_hold_and_fee_loss_yuan: f64,
    pub net_single_account_arbitrage_pnl_yuan: f64,
    pub safety_cushion_breakeven_stock_drop_pct: f64,
}

fn validate_cb_exchange_allotment_rounding_arbitrage_spec(
    spec: &CbExchangeAllotmentRoundingArbitrageSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.stock_spot_price_yuan,
        spec.allotment_yuan_per_share,
        spec.shanghai_fractional_lot_cutoff,
        spec.expected_cb_listing_net_gain_rate,
        spec.expected_stock_ex_rights_drop_pct,
        spec.stock_round_trip_fee_rate,
    ];
    if !all_finite(&finite)
        || !(0.0..=2_000.0).contains(&spec.stock_spot_price_yuan)
        || spec.stock_spot_price_yuan <= 0.0
        || !(0.0..=100.0).contains(&spec.allotment_yuan_per_share)
        || spec.allotment_yuan_per_share <= 0.0
        || !(0.50..=0.90).contains(&spec.shanghai_fractional_lot_cutoff)
        || !(-0.50..=2.0).contains(&spec.expected_cb_listing_net_gain_rate)
        || !(0.0..=0.30).contains(&spec.expected_stock_ex_rights_drop_pct)
        || !(0.0..=0.02).contains(&spec.stock_round_trip_fee_rate)
        || (spec.stock_board_lot_shares != 100 && spec.stock_board_lot_shares != 200)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB exchange allotment rounding arbitrage inputs".into(),
        ));
    }
    Ok(())
}

pub fn evaluate_cb_exchange_allotment_rounding_arbitrage(
    spec: &CbExchangeAllotmentRoundingArbitrageSpec,
) -> Result<CbExchangeAllotmentRoundingArbitrageReport, crate::errors::CcbError> {
    validate_cb_exchange_allotment_rounding_arbitrage_spec(spec)?;
    let settlement_unit_par_yuan = if spec.is_shanghai_exchange_lot_settlement {
        1_000.0
    } else {
        100.0
    };
    let target_entitlement_par_yuan = if spec.is_shanghai_exchange_lot_settlement {
        settlement_unit_par_yuan * spec.shanghai_fractional_lot_cutoff
    } else {
        settlement_unit_par_yuan
    };
    let board_lot_shares = spec.stock_board_lot_shares as f64;
    let raw_lots = target_entitlement_par_yuan / (board_lot_shares * spec.allotment_yuan_per_share);
    let required_lots = (raw_lots - 1.0e-12).max(1.0).ceil();
    if !required_lots.is_finite() || required_lots < 1.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB allotment minimum lot calculation is non-finite".into(),
        ));
    }
    let required_lots_usize = required_lots as usize;
    if required_lots_usize == usize::MAX
        || required_lots_usize > usize::MAX / spec.stock_board_lot_shares
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB allotment minimum share count exceeds supported range".into(),
        ));
    }
    let minimum_qualifying_shares = required_lots_usize.max(1) * spec.stock_board_lot_shares;
    let required_stock_capital_yuan = minimum_qualifying_shares as f64 * spec.stock_spot_price_yuan;
    let unrounded_entitlement_par_yuan =
        minimum_qualifying_shares as f64 * spec.allotment_yuan_per_share;
    let q = unrounded_entitlement_par_yuan / settlement_unit_par_yuan;
    let q_floor = q.floor();
    let q_remainder = q - q_floor;
    let allotted_lots = if spec.is_shanghai_exchange_lot_settlement {
        q_floor
            + if q_remainder + 1.0e-12 >= spec.shanghai_fractional_lot_cutoff {
                1.0
            } else {
                0.0
            }
    } else {
        q_floor
    };
    let actual_allotted_par_yuan = settlement_unit_par_yuan * allotted_lots;
    let effective_allotment_amplification_multiple =
        actual_allotted_par_yuan / unrounded_entitlement_par_yuan;
    let expected_cb_allotment_profit_yuan =
        actual_allotted_par_yuan * spec.expected_cb_listing_net_gain_rate;
    let expected_stock_hold_and_fee_loss_yuan = required_stock_capital_yuan
        * (spec.expected_stock_ex_rights_drop_pct + spec.stock_round_trip_fee_rate);
    let net_single_account_arbitrage_pnl_yuan =
        expected_cb_allotment_profit_yuan - expected_stock_hold_and_fee_loss_yuan;
    let safety_cushion_breakeven_stock_drop_pct = (expected_cb_allotment_profit_yuan
        / required_stock_capital_yuan
        - spec.stock_round_trip_fee_rate)
        .max(0.0);
    let report = CbExchangeAllotmentRoundingArbitrageReport {
        settlement_unit_par_yuan,
        minimum_qualifying_shares,
        required_stock_capital_yuan,
        unrounded_entitlement_par_yuan,
        actual_allotted_par_yuan,
        effective_allotment_amplification_multiple,
        expected_cb_allotment_profit_yuan,
        expected_stock_hold_and_fee_loss_yuan,
        net_single_account_arbitrage_pnl_yuan,
        safety_cushion_breakeven_stock_drop_pct,
    };
    let numeric_fields = [
        report.settlement_unit_par_yuan,
        report.required_stock_capital_yuan,
        report.unrounded_entitlement_par_yuan,
        report.actual_allotted_par_yuan,
        report.effective_allotment_amplification_multiple,
        report.expected_cb_allotment_profit_yuan,
        report.expected_stock_hold_and_fee_loss_yuan,
        report.net_single_account_arbitrage_pnl_yuan,
        report.safety_cushion_breakeven_stock_drop_pct,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB exchange allotment rounding result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for an offshore QFII/RQFII cross-border convertible-bond carry
/// and TRS delta-hedge basis trade.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossBorderQfiiConnectArbitrageSpec {
    pub cb_dirty_price_per_100: f64,
    pub cb_coupon_rate_annual: f64,
    pub equity_delta_ratio: f64,
    pub underlying_stock_dividend_yield: f64,
    pub offshore_usd_funding_rate: f64,
    pub usd_cnh_fx_swap_points_annual_rate: f64,
    pub offshore_trs_short_borrow_spread_rate: f64,
    pub is_qfii_bond_tax_exempt_window_active: bool,
    pub expected_annual_gamma_scalping_yield: f64,
}

impl CbCrossBorderQfiiConnectArbitrageSpec {
    /// Resolve the per-100 dirty price and validate all offshore carry inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_coupon_rate_annual: f64,
        equity_delta_ratio: f64,
        underlying_stock_dividend_yield: f64,
        offshore_usd_funding_rate: f64,
        usd_cnh_fx_swap_points_annual_rate: f64,
        offshore_trs_short_borrow_spread_rate: f64,
        is_qfii_bond_tax_exempt_window_active: bool,
        expected_annual_gamma_scalping_yield: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            cb_coupon_rate_annual,
            equity_delta_ratio,
            underlying_stock_dividend_yield,
            offshore_usd_funding_rate,
            usd_cnh_fx_swap_points_annual_rate,
            offshore_trs_short_borrow_spread_rate,
            is_qfii_bond_tax_exempt_window_active,
            expected_annual_gamma_scalping_yield,
        };
        if !cb_cross_border_qfii_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "cross-border QFII/RQFII arbitrage input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Results for an offshore QFII/RQFII carry and FX-swapped TRS hedge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossBorderQfiiConnectArbitrageReport {
    pub implied_cny_swapped_funding_rate: f64,
    pub fx_swap_funding_advantage_bps: f64,
    pub effective_coupon_tax_rate: f64,
    pub after_tax_cb_coupon_carry_rate: f64,
    pub short_trs_dividend_and_borrow_drag_rate: f64,
    pub net_hedged_carry_before_gamma_rate: f64,
    pub total_expected_arbitrage_return_rate: f64,
    pub is_cross_border_arb_positive_carry: bool,
}

fn cb_cross_border_qfii_inputs_valid(spec: &CbCrossBorderQfiiConnectArbitrageSpec) -> bool {
    let finite_fields = [
        spec.cb_dirty_price_per_100,
        spec.cb_coupon_rate_annual,
        spec.equity_delta_ratio,
        spec.underlying_stock_dividend_yield,
        spec.offshore_usd_funding_rate,
        spec.usd_cnh_fx_swap_points_annual_rate,
        spec.offshore_trs_short_borrow_spread_rate,
        spec.expected_annual_gamma_scalping_yield,
    ];
    all_finite(&finite_fields)
        && spec.cb_dirty_price_per_100 > 0.0
        && spec.cb_dirty_price_per_100 <= 500.0
        && (0.0..=0.20).contains(&spec.cb_coupon_rate_annual)
        && (0.0..=1.0).contains(&spec.equity_delta_ratio)
        && (0.0..=0.25).contains(&spec.underlying_stock_dividend_yield)
        && (0.0..=0.25).contains(&spec.offshore_usd_funding_rate)
        && (-0.15..=0.15).contains(&spec.usd_cnh_fx_swap_points_annual_rate)
        && (0.0..=0.30).contains(&spec.offshore_trs_short_borrow_spread_rate)
        && (0.0..=1.0).contains(&spec.expected_annual_gamma_scalping_yield)
}

/// Evaluate FX-swapped CNY funding, coupon tax asymmetry, and offshore TRS
/// delta-hedge carry for a cross-border CB arbitrage.
pub fn evaluate_cb_cross_border_qfii_connect_arbitrage(
    spec: &CbCrossBorderQfiiConnectArbitrageSpec,
) -> Result<CbCrossBorderQfiiConnectArbitrageReport, crate::errors::CcbError> {
    if !cb_cross_border_qfii_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-border QFII/RQFII arbitrage input is invalid".into(),
        ));
    }
    let implied_cny_swapped_funding_rate =
        spec.offshore_usd_funding_rate + spec.usd_cnh_fx_swap_points_annual_rate;
    let fx_swap_funding_advantage_bps =
        (spec.offshore_usd_funding_rate - implied_cny_swapped_funding_rate) * 10_000.0;
    let effective_coupon_tax_rate = if spec.is_qfii_bond_tax_exempt_window_active {
        0.0
    } else {
        0.10 + 0.06 / 1.06
    };
    let after_tax_cb_coupon_carry_rate =
        100.0 * spec.cb_coupon_rate_annual * (1.0 - effective_coupon_tax_rate)
            / spec.cb_dirty_price_per_100;
    let short_trs_dividend_and_borrow_drag_rate = spec.equity_delta_ratio
        * (spec.offshore_trs_short_borrow_spread_rate + spec.underlying_stock_dividend_yield);
    let net_hedged_carry_before_gamma_rate = after_tax_cb_coupon_carry_rate
        - implied_cny_swapped_funding_rate
        - short_trs_dividend_and_borrow_drag_rate;
    let total_expected_arbitrage_return_rate =
        net_hedged_carry_before_gamma_rate + spec.expected_annual_gamma_scalping_yield;
    let report = CbCrossBorderQfiiConnectArbitrageReport {
        implied_cny_swapped_funding_rate,
        fx_swap_funding_advantage_bps,
        effective_coupon_tax_rate,
        after_tax_cb_coupon_carry_rate,
        short_trs_dividend_and_borrow_drag_rate,
        net_hedged_carry_before_gamma_rate,
        total_expected_arbitrage_return_rate,
        is_cross_border_arb_positive_carry: net_hedged_carry_before_gamma_rate > 0.0,
    };
    let numeric_fields = [
        report.implied_cny_swapped_funding_rate,
        report.fx_swap_funding_advantage_bps,
        report.effective_coupon_tax_rate,
        report.after_tax_cb_coupon_carry_rate,
        report.short_trs_dividend_and_borrow_drag_rate,
        report.net_hedged_carry_before_gamma_rate,
        report.total_expected_arbitrage_return_rate,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-border QFII/RQFII arbitrage result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// IC/IM beta-hedge, backwardation, margin funding, and CB convexity inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIndexFuturesBetaHedgedPortfolioSpec {
    pub cb_portfolio_weighted_delta: f64,
    pub cb_portfolio_weighted_gamma: f64,
    pub underlying_basket_beta_to_csi1000: f64,
    pub index_futures_annual_backwardation_rate: f64,
    pub cffex_futures_margin_ratio: f64,
    pub cash_collateral_yield_annual: f64,
    pub cb_portfolio_net_coupon_and_theta_carry: f64,
    pub realized_index_volatility_annual: f64,
    pub basket_vs_index_tracking_error_vol: f64,
}

impl CbIndexFuturesBetaHedgedPortfolioSpec {
    /// Use bounded report Greeks as portfolio proxies, or parity/dirty price
    /// for delta and zero gamma when no valuation report is available.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        underlying_basket_beta_to_csi1000: f64,
        index_futures_annual_backwardation_rate: f64,
        cffex_futures_margin_ratio: f64,
        cash_collateral_yield_annual: f64,
        cb_portfolio_net_coupon_and_theta_carry: f64,
        realized_index_volatility_annual: f64,
        basket_vs_index_tracking_error_vol: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        if ctx.valuation_report.is_some_and(|report| {
            !report.greeks.delta.is_finite() || !report.greeks.gamma.is_finite()
        }) {
            return Err(crate::errors::CcbError::InvalidSpec(
                "invalid cb index futures beta hedged portfolio spec".to_string(),
            ));
        }
        let spec = Self {
            cb_portfolio_weighted_delta: ctx.valuation_report.map_or_else(
                || (bridge.parity_per_100 / bridge.effective_dirty_price_per_100).clamp(0.05, 1.0),
                |report| report.greeks.delta.clamp(0.05, 1.0),
            ),
            cb_portfolio_weighted_gamma: ctx
                .valuation_report
                .map_or(0.0, |report| report.greeks.gamma.clamp(0.0, 5.0)),
            underlying_basket_beta_to_csi1000,
            index_futures_annual_backwardation_rate,
            cffex_futures_margin_ratio,
            cash_collateral_yield_annual,
            cb_portfolio_net_coupon_and_theta_carry,
            realized_index_volatility_annual,
            basket_vs_index_tracking_error_vol,
        };
        evaluate_cb_index_futures_beta_hedged_cb_portfolio_basis(&spec)?;
        Ok(spec)
    }
}

/// Capital-adjusted carry and residual basis risk of a short-index-futures hedge.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIndexFuturesBetaHedgedPortfolioReport {
    pub optimal_short_futures_notional_ratio: f64,
    pub required_cffex_futures_margin_weight: f64,
    pub deployable_cb_capital_efficiency_ratio: f64,
    pub annual_futures_backwardation_roll_drag: f64,
    pub expected_annual_gamma_convexity_harvest: f64,
    pub net_market_neutral_expected_return: f64,
    pub residual_basis_volatility_annual: f64,
    pub hedged_portfolio_information_ratio: f64,
}

/// Balance gamma harvest and net carry against futures roll drag, accounting
/// for posted-margin capital and basket/index tracking error.
pub fn evaluate_cb_index_futures_beta_hedged_cb_portfolio_basis(
    spec: &CbIndexFuturesBetaHedgedPortfolioSpec,
) -> Result<CbIndexFuturesBetaHedgedPortfolioReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.cb_portfolio_weighted_delta,
        spec.cb_portfolio_weighted_gamma,
        spec.underlying_basket_beta_to_csi1000,
        spec.index_futures_annual_backwardation_rate,
        spec.cffex_futures_margin_ratio,
        spec.cash_collateral_yield_annual,
        spec.cb_portfolio_net_coupon_and_theta_carry,
        spec.realized_index_volatility_annual,
        spec.basket_vs_index_tracking_error_vol,
    ];
    let valid = all_finite(&finite_fields)
        && (0.05..=1.0).contains(&spec.cb_portfolio_weighted_delta)
        && (0.0..=5.0).contains(&spec.cb_portfolio_weighted_gamma)
        && (0.20..=2.0).contains(&spec.underlying_basket_beta_to_csi1000)
        && (-0.10..=0.30).contains(&spec.index_futures_annual_backwardation_rate)
        && (0.08..=0.40).contains(&spec.cffex_futures_margin_ratio)
        && (0.0..=0.08).contains(&spec.cash_collateral_yield_annual)
        && (-0.15..=0.15).contains(&spec.cb_portfolio_net_coupon_and_theta_carry)
        && (0.05..=1.0).contains(&spec.realized_index_volatility_annual)
        && (0.005..=0.50).contains(&spec.basket_vs_index_tracking_error_vol);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb index futures beta hedged portfolio spec".to_string(),
        ));
    }

    let optimal_short_futures_notional_ratio =
        spec.cb_portfolio_weighted_delta * spec.underlying_basket_beta_to_csi1000;
    let required_cffex_futures_margin_weight =
        optimal_short_futures_notional_ratio * spec.cffex_futures_margin_ratio;
    let deployable_cb_capital_efficiency_ratio = 1.0 / (1.0 + required_cffex_futures_margin_weight);
    let annual_futures_backwardation_roll_drag =
        optimal_short_futures_notional_ratio * spec.index_futures_annual_backwardation_rate;
    let expected_annual_gamma_convexity_harvest = 0.5
        * spec.cb_portfolio_weighted_gamma
        * (spec.underlying_basket_beta_to_csi1000 * spec.realized_index_volatility_annual).powi(2);
    let net_market_neutral_expected_return = deployable_cb_capital_efficiency_ratio
        * (spec.cb_portfolio_net_coupon_and_theta_carry + expected_annual_gamma_convexity_harvest
            - annual_futures_backwardation_roll_drag
            + required_cffex_futures_margin_weight * spec.cash_collateral_yield_annual);
    let residual_basis_volatility_annual = deployable_cb_capital_efficiency_ratio
        * spec.cb_portfolio_weighted_delta
        * spec.basket_vs_index_tracking_error_vol;
    let hedged_portfolio_information_ratio =
        net_market_neutral_expected_return / residual_basis_volatility_annual.max(1e-4);
    let report = CbIndexFuturesBetaHedgedPortfolioReport {
        optimal_short_futures_notional_ratio,
        required_cffex_futures_margin_weight,
        deployable_cb_capital_efficiency_ratio,
        annual_futures_backwardation_roll_drag,
        expected_annual_gamma_convexity_harvest,
        net_market_neutral_expected_return,
        residual_basis_volatility_annual,
        hedged_portfolio_information_ratio,
    };
    if [
        report.optimal_short_futures_notional_ratio,
        report.required_cffex_futures_margin_weight,
        report.deployable_cb_capital_efficiency_ratio,
        report.annual_futures_backwardation_roll_drag,
        report.expected_annual_gamma_convexity_harvest,
        report.net_market_neutral_expected_return,
        report.residual_basis_volatility_annual,
        report.hedged_portfolio_information_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb index futures beta hedged portfolio spec".to_string(),
        ));
    }
    Ok(report)
}

/// Calibrated premium-spread OU parameters and execution-cost assumptions for
/// a dual-CB pair. This diagnostic does not estimate or test cointegration.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPairCointegrationStatArbSpec {
    pub leg_a_dirty_price_per_100: f64,
    pub leg_b_dirty_price_per_100: f64,
    pub leg_a_conversion_premium_rate: f64,
    pub leg_b_conversion_premium_rate: f64,
    pub leg_a_equity_delta: f64,
    pub leg_b_equity_delta: f64,
    pub cointegration_intercept_alpha: f64,
    pub cointegration_slope_beta: f64,
    pub ou_mean_reversion_speed_per_day: f64,
    pub ou_diffusion_volatility_per_day: f64,
    pub entry_z_score_threshold: f64,
    pub round_trip_pair_friction_bps: f64,
    pub short_leg_annualized_borrow_rate: f64,
}

impl CbPairCointegrationStatArbSpec {
    /// Resolve leg A from the effective quote and use reported delta when available.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx_leg_a: &CbAnalyticsContext<'_>,
        fallback_leg_a_equity_delta: f64,
        leg_b_dirty_price_per_100: f64,
        leg_b_conversion_premium_rate: f64,
        leg_b_equity_delta: f64,
        cointegration_intercept_alpha: f64,
        cointegration_slope_beta: f64,
        ou_mean_reversion_speed_per_day: f64,
        ou_diffusion_volatility_per_day: f64,
        entry_z_score_threshold: f64,
        round_trip_pair_friction_bps: f64,
        short_leg_annualized_borrow_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx_leg_a.validate()?;
        let bridge_a = evaluate_cb_unified_contract_analytics_bridge(ctx_leg_a)?;
        let leg_a_equity_delta = ctx_leg_a
            .valuation_report
            .map(|report| report.greeks.delta)
            .unwrap_or(fallback_leg_a_equity_delta);
        let spec = Self {
            leg_a_dirty_price_per_100: bridge_a.effective_dirty_price_per_100,
            leg_b_dirty_price_per_100,
            leg_a_conversion_premium_rate: bridge_a.conversion_premium_rate,
            leg_b_conversion_premium_rate,
            leg_a_equity_delta,
            leg_b_equity_delta,
            cointegration_intercept_alpha,
            cointegration_slope_beta,
            ou_mean_reversion_speed_per_day,
            ou_diffusion_volatility_per_day,
            entry_z_score_threshold,
            round_trip_pair_friction_bps,
            short_leg_annualized_borrow_rate,
        };
        let _ = evaluate_cb_pair_cointegration_stat_arb(&spec)?;
        Ok(spec)
    }
}

/// Half-life convergence diagnostics; direction is +1 for long A / short B,
/// -1 for short A / long B, and zero when either entry gate is not satisfied.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPairCointegrationStatArbReport {
    pub current_cointegration_spread_residual: f64,
    pub stationary_spread_std_dev: f64,
    pub current_spread_z_score: f64,
    pub ou_half_life_trading_days: f64,
    pub delta_neutral_leg_b_hedge_ratio: f64,
    pub expected_half_life_convergence_gross_return_bps: f64,
    pub expected_half_life_borrow_and_friction_drag_bps: f64,
    pub expected_half_life_net_stat_arb_edge_bps: f64,
    pub recommended_pair_trade_direction: i8,
}

fn cb_pair_cointegration_stat_arb_inputs_valid(spec: &CbPairCointegrationStatArbSpec) -> bool {
    let finite_fields = [
        spec.leg_a_dirty_price_per_100,
        spec.leg_b_dirty_price_per_100,
        spec.leg_a_conversion_premium_rate,
        spec.leg_b_conversion_premium_rate,
        spec.leg_a_equity_delta,
        spec.leg_b_equity_delta,
        spec.cointegration_intercept_alpha,
        spec.cointegration_slope_beta,
        spec.ou_mean_reversion_speed_per_day,
        spec.ou_diffusion_volatility_per_day,
        spec.entry_z_score_threshold,
        spec.round_trip_pair_friction_bps,
        spec.short_leg_annualized_borrow_rate,
    ];
    all_finite(&finite_fields)
        && spec.leg_a_dirty_price_per_100 > 0.0
        && spec.leg_a_dirty_price_per_100 <= 500.0
        && spec.leg_b_dirty_price_per_100 > 0.0
        && spec.leg_b_dirty_price_per_100 <= 500.0
        && (-0.20..=2.0).contains(&spec.leg_a_conversion_premium_rate)
        && (-0.20..=2.0).contains(&spec.leg_b_conversion_premium_rate)
        && spec.leg_a_equity_delta > 0.05
        && spec.leg_a_equity_delta <= 1.0
        && spec.leg_b_equity_delta > 0.05
        && spec.leg_b_equity_delta <= 1.0
        && (-0.50..=0.50).contains(&spec.cointegration_intercept_alpha)
        && spec.cointegration_slope_beta > 0.10
        && spec.cointegration_slope_beta <= 3.0
        && spec.ou_mean_reversion_speed_per_day > 0.01
        && spec.ou_mean_reversion_speed_per_day <= 2.0
        && spec.ou_diffusion_volatility_per_day > 0.001
        && spec.ou_diffusion_volatility_per_day <= 0.50
        && (0.50..=5.0).contains(&spec.entry_z_score_threshold)
        && (0.0..=200.0).contains(&spec.round_trip_pair_friction_bps)
        && (0.0..=0.30).contains(&spec.short_leg_annualized_borrow_rate)
}

/// Evaluate a stationary OU spread with a 242-trading-day borrow convention.
/// Borrow drag uses the supplied leg-B hedge weight for either trade direction;
/// borrow availability and issuer/sector basis risk are not modeled.
pub fn evaluate_cb_pair_cointegration_stat_arb(
    spec: &CbPairCointegrationStatArbSpec,
) -> Result<CbPairCointegrationStatArbReport, crate::errors::CcbError> {
    if !cb_pair_cointegration_stat_arb_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB pair cointegration stat-arb input is invalid".into(),
        ));
    }
    let current_cointegration_spread_residual = spec.leg_a_conversion_premium_rate
        - (spec.cointegration_intercept_alpha
            + spec.cointegration_slope_beta * spec.leg_b_conversion_premium_rate);
    let stationary_spread_std_dev =
        spec.ou_diffusion_volatility_per_day / (2.0 * spec.ou_mean_reversion_speed_per_day).sqrt();
    let current_spread_z_score = current_cointegration_spread_residual / stationary_spread_std_dev;
    let ou_half_life_trading_days = 2.0_f64.ln() / spec.ou_mean_reversion_speed_per_day;
    let delta_neutral_leg_b_hedge_ratio = (spec.leg_a_equity_delta
        * spec.leg_a_dirty_price_per_100)
        / (spec.leg_b_equity_delta * spec.leg_b_dirty_price_per_100);
    let expected_half_life_convergence_gross_return_bps =
        0.50 * current_cointegration_spread_residual.abs() * 10_000.0;
    let expected_half_life_borrow_and_friction_drag_bps = delta_neutral_leg_b_hedge_ratio
        * spec.short_leg_annualized_borrow_rate
        * (ou_half_life_trading_days / 242.0)
        * 10_000.0
        + spec.round_trip_pair_friction_bps;
    let expected_half_life_net_stat_arb_edge_bps = expected_half_life_convergence_gross_return_bps
        - expected_half_life_borrow_and_friction_drag_bps;
    let recommended_pair_trade_direction = if current_spread_z_score.abs()
        >= spec.entry_z_score_threshold
        && expected_half_life_net_stat_arb_edge_bps > 0.0
    {
        if current_spread_z_score < 0.0 { 1 } else { -1 }
    } else {
        0
    };
    let report = CbPairCointegrationStatArbReport {
        current_cointegration_spread_residual,
        stationary_spread_std_dev,
        current_spread_z_score,
        ou_half_life_trading_days,
        delta_neutral_leg_b_hedge_ratio,
        expected_half_life_convergence_gross_return_bps,
        expected_half_life_borrow_and_friction_drag_bps,
        expected_half_life_net_stat_arb_edge_bps,
        recommended_pair_trade_direction,
    };
    if [
        report.current_cointegration_spread_residual,
        report.stationary_spread_std_dev,
        report.current_spread_z_score,
        report.ou_half_life_trading_days,
        report.delta_neutral_leg_b_hedge_ratio,
        report.expected_half_life_convergence_gross_return_bps,
        report.expected_half_life_borrow_and_friction_drag_bps,
        report.expected_half_life_net_stat_arb_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB pair cointegration stat-arb result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Subscription-to-listing scenario inputs using a 242-trading-day year.
/// The gap and peer premium parameters are supplied assumptions, not exchange calendars.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubscriptionToListingGapAndBreakParSpec {
    pub subscription_day_stock_price_yuan: f64,
    pub initial_conversion_price_yuan: f64,
    pub lockup_gap_trading_days: usize,
    pub stock_annualized_drift_rate: f64,
    pub stock_annualized_volatility: f64,
    pub peer_atm_conversion_premium_rate: f64,
    pub peer_log_moneyness_convexity_slope: f64,
    pub first_day_flipper_selling_discount_rate: f64,
    pub pure_bond_floor_protection_per_100: f64,
}

impl CbSubscriptionToListingGapAndBreakParSpec {
    /// Use current resolved terms as subscription-day proxies and the engine's bond floor.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        lockup_gap_trading_days: usize,
        stock_annualized_drift_rate: f64,
        peer_atm_conversion_premium_rate: f64,
        peer_log_moneyness_convexity_slope: f64,
        first_day_flipper_selling_discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let initial_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let stock_annualized_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.30, |surface| surface.flat_volatility.clamp(0.06, 1.50));
        let spec = Self {
            subscription_day_stock_price_yuan: ctx.market.spot,
            initial_conversion_price_yuan,
            lockup_gap_trading_days,
            stock_annualized_drift_rate,
            stock_annualized_volatility,
            peer_atm_conversion_premium_rate,
            peer_log_moneyness_convexity_slope,
            first_day_flipper_selling_discount_rate,
            pure_bond_floor_protection_per_100: bridge.engine_bond_floor_per_100.clamp(70.0, 105.0),
        };
        let _ = evaluate_cb_subscription_to_listing_gap_and_break_par_risk(&spec)?;
        Ok(spec)
    }
}

/// Peer-curve price evaluated at expected parity, with an elasticity-proxy break-par tail.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubscriptionToListingGapAndBreakParReport {
    pub subscription_day_parity_per_100: f64,
    pub expected_listing_day_parity_per_100: f64,
    pub expected_listing_day_conversion_premium_rate: f64,
    pub expected_first_day_listing_price_per_100: f64,
    pub expected_first_day_net_return_rate: f64,
    pub effective_listing_price_gap_volatility: f64,
    pub break_par_critical_stock_price_yuan: f64,
    pub first_day_break_par_probability: f64,
    pub is_high_break_par_hazard_issuance: bool,
}

fn cb_subscription_to_listing_gap_inputs_valid(
    spec: &CbSubscriptionToListingGapAndBreakParSpec,
) -> bool {
    let finite_fields = [
        spec.subscription_day_stock_price_yuan,
        spec.initial_conversion_price_yuan,
        spec.stock_annualized_drift_rate,
        spec.stock_annualized_volatility,
        spec.peer_atm_conversion_premium_rate,
        spec.peer_log_moneyness_convexity_slope,
        spec.first_day_flipper_selling_discount_rate,
        spec.pure_bond_floor_protection_per_100,
    ];
    all_finite(&finite_fields)
        && spec.subscription_day_stock_price_yuan > 0.0
        && spec.subscription_day_stock_price_yuan <= 2_000.0
        && spec.initial_conversion_price_yuan > 0.0
        && spec.initial_conversion_price_yuan <= 2_000.0
        && (5..=40).contains(&spec.lockup_gap_trading_days)
        && (-0.50..=0.50).contains(&spec.stock_annualized_drift_rate)
        && spec.stock_annualized_volatility > 0.05
        && spec.stock_annualized_volatility <= 1.50
        && (-0.05..=0.60).contains(&spec.peer_atm_conversion_premium_rate)
        && (0.0..=0.80).contains(&spec.peer_log_moneyness_convexity_slope)
        && (0.0..=0.15).contains(&spec.first_day_flipper_selling_discount_rate)
        && (70.0..=105.0).contains(&spec.pure_bond_floor_protection_per_100)
}

/// Evaluate the prescribed lognormal gap scenario. The break threshold is exact
/// for the constant-elasticity proxy, not an inversion of the logarithmic peer curve;
/// the price at expected parity is not the expectation of a floored nonlinear payoff.
pub fn evaluate_cb_subscription_to_listing_gap_and_break_par(
    spec: &CbSubscriptionToListingGapAndBreakParSpec,
) -> Result<CbSubscriptionToListingGapAndBreakParReport, crate::errors::CcbError> {
    if !cb_subscription_to_listing_gap_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB subscription-to-listing gap and break-par input is invalid".into(),
        ));
    }
    let dt = (spec.lockup_gap_trading_days as f64) / 242.0;
    let subscription_day_parity_per_100 =
        100.0 * (spec.subscription_day_stock_price_yuan / spec.initial_conversion_price_yuan);
    let expected_listing_day_parity_per_100 =
        subscription_day_parity_per_100 * (spec.stock_annualized_drift_rate * dt).exp();
    let expected_listing_day_conversion_premium_rate = (spec.peer_atm_conversion_premium_rate
        + spec.peer_log_moneyness_convexity_slope
            * (100.0 / expected_listing_day_parity_per_100).ln()
        - spec.first_day_flipper_selling_discount_rate)
        .max(-0.05);
    let expected_first_day_listing_price_per_100 = (expected_listing_day_parity_per_100
        * (1.0 + expected_listing_day_conversion_premium_rate))
        .max(spec.pure_bond_floor_protection_per_100);
    let expected_first_day_net_return_rate =
        (expected_first_day_listing_price_per_100 - 100.0) / 100.0;
    let elasticity = (1.0 - spec.peer_log_moneyness_convexity_slope).max(0.15);
    let effective_listing_price_gap_volatility =
        elasticity * spec.stock_annualized_volatility * dt.sqrt();
    let atm_net_multiple = (1.0 + spec.peer_atm_conversion_premium_rate
        - spec.first_day_flipper_selling_discount_rate)
        .max(0.50);
    let break_par_critical_stock_price_yuan =
        spec.initial_conversion_price_yuan * (-atm_net_multiple.ln() / elasticity).exp();
    let first_day_break_par_probability = if spec.pure_bond_floor_protection_per_100 >= 100.0 {
        0.0
    } else {
        let d_break =
            ((break_par_critical_stock_price_yuan / spec.subscription_day_stock_price_yuan).ln()
                - (spec.stock_annualized_drift_rate
                    - 0.5 * spec.stock_annualized_volatility * spec.stock_annualized_volatility)
                    * dt)
                / (spec.stock_annualized_volatility * dt.sqrt());
        ql_math::norm_cdf(d_break).clamp(0.0, 1.0)
    };
    let is_high_break_par_hazard_issuance = first_day_break_par_probability >= 0.25;
    let report = CbSubscriptionToListingGapAndBreakParReport {
        subscription_day_parity_per_100,
        expected_listing_day_parity_per_100,
        expected_listing_day_conversion_premium_rate,
        expected_first_day_listing_price_per_100,
        expected_first_day_net_return_rate,
        effective_listing_price_gap_volatility,
        break_par_critical_stock_price_yuan,
        first_day_break_par_probability,
        is_high_break_par_hazard_issuance,
    };
    if [
        report.subscription_day_parity_per_100,
        report.expected_listing_day_parity_per_100,
        report.expected_listing_day_conversion_premium_rate,
        report.expected_first_day_listing_price_per_100,
        report.expected_first_day_net_return_rate,
        report.effective_listing_price_gap_volatility,
        report.break_par_critical_stock_price_yuan,
        report.first_day_break_par_probability,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB subscription-to-listing gap and break-par result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Descriptive alias retaining the original subscription-gap evaluator API.
pub use self::evaluate_cb_subscription_to_listing_gap_and_break_par as evaluate_cb_subscription_to_listing_gap_and_break_par_risk;

/// One-yuan closing-price countdown and conversion-versus-recovery scenario.
/// The dirty quote is validated context, not a third exit alternative.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStockParDelistingCountdownAndConversionExitSpec {
    pub current_stock_price_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_price_yuan: f64,
    pub consecutive_sub_one_yuan_days: usize,
    pub stock_daily_limit_up_rate: f64,
    pub stock_annualized_volatility: f64,
    pub t1_converted_stock_exit_slippage_rate: f64,
    pub neeq_distressed_debt_present_value_per_100: f64,
}

impl CbStockParDelistingCountdownAndConversionExitSpec {
    /// Bridge bounded stock, dirty-price, conversion-price, and volatility inputs.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        consecutive_sub_one_yuan_days: usize,
        stock_daily_limit_up_rate: f64,
        t1_converted_stock_exit_slippage_rate: f64,
        neeq_distressed_debt_present_value_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let stock_annualized_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.50, |surface| surface.flat_volatility.clamp(0.05, 2.0));
        let spec = Self {
            current_stock_price_yuan: ctx.market.spot.clamp(0.05, 2.0),
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(10.0, 200.0),
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date)
                .clamp(1.0, 500.0),
            consecutive_sub_one_yuan_days,
            stock_daily_limit_up_rate,
            stock_annualized_volatility,
            t1_converted_stock_exit_slippage_rate,
            neeq_distressed_debt_present_value_per_100,
        };
        let _ = evaluate_cb_stock_par_delisting_countdown_and_conversion_exit(&spec)?;
        Ok(spec)
    }
}

/// Continuous-price escape bound and two-alternative pre-halt value comparison.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStockParDelistingCountdownAndConversionExitReport {
    pub remaining_trading_days_to_day20: usize,
    pub limit_up_escape_floor_stock_price_yuan: f64,
    pub max_reachable_stock_price_by_day20_yuan: f64,
    pub is_face_value_delisting_mathematically_locked: bool,
    pub is_agm_downward_reset_blocked_by_time_or_par: bool,
    pub risk_neutral_escape_above_par_probability: f64,
    pub current_conversion_parity_per_100: f64,
    pub net_emergency_conversion_exit_value_per_100: f64,
    pub optimal_pre_halt_exit_floor_per_100: f64,
    pub should_convert_and_sell_stock_before_halt: bool,
}

fn cb_stock_par_delisting_countdown_inputs_valid(
    spec: &CbStockParDelistingCountdownAndConversionExitSpec,
) -> bool {
    [
        spec.current_stock_price_yuan,
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_price_yuan,
        spec.stock_daily_limit_up_rate,
        spec.stock_annualized_volatility,
        spec.t1_converted_stock_exit_slippage_rate,
        spec.neeq_distressed_debt_present_value_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.05..=2.0).contains(&spec.current_stock_price_yuan)
        && (10.0..=200.0).contains(&spec.current_cb_dirty_price_per_100)
        && (1.0..=500.0).contains(&spec.current_conversion_price_yuan)
        && (1..=20).contains(&spec.consecutive_sub_one_yuan_days)
        && (0.05..=0.20).contains(&spec.stock_daily_limit_up_rate)
        && (0.05..=2.0).contains(&spec.stock_annualized_volatility)
        && (0.0..=0.30).contains(&spec.t1_converted_stock_exit_slippage_rate)
        && (0.0..=100.0).contains(&spec.neeq_distressed_debt_present_value_per_100)
}

/// Evaluate the specified capped-growth bound and zero-drift terminal-lognormal
/// probability proxy, not a first-passage probability or an execution guarantee.
/// Conversion timing, price ticks, suspensions, and recovery enforceability are
/// caller responsibilities; the value comparison remains defined on day twenty.
pub fn evaluate_cb_stock_par_delisting_countdown_and_conversion_exit(
    spec: &CbStockParDelistingCountdownAndConversionExitSpec,
) -> Result<CbStockParDelistingCountdownAndConversionExitReport, crate::errors::CcbError> {
    if !cb_stock_par_delisting_countdown_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB stock par delisting countdown input is invalid".into(),
        ));
    }
    let remaining_trading_days_to_day20 =
        20usize.saturating_sub(spec.consecutive_sub_one_yuan_days);
    let rem_f64 = remaining_trading_days_to_day20 as f64;
    let limit_up_escape_floor_stock_price_yuan =
        (1.0 + spec.stock_daily_limit_up_rate).powf(-rem_f64);
    let max_reachable_stock_price_by_day20_yuan =
        spec.current_stock_price_yuan * (1.0 + spec.stock_daily_limit_up_rate).powf(rem_f64);
    let is_face_value_delisting_mathematically_locked =
        max_reachable_stock_price_by_day20_yuan < 1.0 - 1e-12;
    let is_agm_downward_reset_blocked_by_time_or_par = remaining_trading_days_to_day20 < 11
        || spec.current_stock_price_yuan < 1.0
        || spec.current_conversion_price_yuan <= 1.0;
    let risk_neutral_escape_above_par_probability = if spec.current_stock_price_yuan >= 1.0 {
        1.0
    } else if is_face_value_delisting_mathematically_locked || remaining_trading_days_to_day20 == 0
    {
        0.0
    } else {
        let dt = rem_f64 / 242.0;
        let z_esc = (spec.current_stock_price_yuan.ln()
            - 0.5 * spec.stock_annualized_volatility * spec.stock_annualized_volatility * dt)
            / (spec.stock_annualized_volatility * dt.sqrt());
        ql_math::norm_cdf(z_esc).clamp(0.0, 1.0)
    };
    let current_conversion_parity_per_100 =
        (100.0 / spec.current_conversion_price_yuan) * spec.current_stock_price_yuan;
    let net_emergency_conversion_exit_value_per_100 =
        current_conversion_parity_per_100 * (1.0 - spec.t1_converted_stock_exit_slippage_rate);
    let optimal_pre_halt_exit_floor_per_100 = net_emergency_conversion_exit_value_per_100
        .max(spec.neeq_distressed_debt_present_value_per_100);
    let should_convert_and_sell_stock_before_halt = net_emergency_conversion_exit_value_per_100
        > spec.neeq_distressed_debt_present_value_per_100;
    let report = CbStockParDelistingCountdownAndConversionExitReport {
        remaining_trading_days_to_day20,
        limit_up_escape_floor_stock_price_yuan,
        max_reachable_stock_price_by_day20_yuan,
        is_face_value_delisting_mathematically_locked,
        is_agm_downward_reset_blocked_by_time_or_par,
        risk_neutral_escape_above_par_probability,
        current_conversion_parity_per_100,
        net_emergency_conversion_exit_value_per_100,
        optimal_pre_halt_exit_floor_per_100,
        should_convert_and_sell_stock_before_halt,
    };
    if [
        report.limit_up_escape_floor_stock_price_yuan,
        report.max_reachable_stock_price_by_day20_yuan,
        report.risk_neutral_escape_above_par_probability,
        report.current_conversion_parity_per_100,
        report.net_emergency_conversion_exit_value_per_100,
        report.optimal_pre_halt_exit_floor_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB stock par delisting countdown result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Shareholder subscription, online abandonment, syndicate allocation, and
/// supplied broker funding/capital assumptions for a standby underwriting deal.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSyndicateStandbyAndBrokerCapitalSpec {
    pub total_issue_par_million_yuan: f64,
    pub realized_shareholder_subscription_ratio: f64,
    pub online_retail_forfeiture_rate_of_online_pool: f64,
    pub gross_underwriting_and_sponsor_fee_rate: f64,
    pub lead_sponsor_syndicate_allocation_share: f64,
    pub lead_sponsor_max_standby_limit_million_yuan: f64,
    pub expected_disposal_clean_price_per_100: f64,
    pub inventory_disposal_trading_days: usize,
    pub broker_funding_cost_annual: f64,
    pub broker_specific_risk_capital_charge_rate: f64,
}

impl CbSyndicateStandbyAndBrokerCapitalSpec {
    /// Bridge the resolved-principal proxy and effective clean disposal quote.
    /// Supply issue-level par directly when the per-unit state is not appropriate.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        realized_shareholder_subscription_ratio: f64,
        online_retail_forfeiture_rate_of_online_pool: f64,
        gross_underwriting_and_sponsor_fee_rate: f64,
        lead_sponsor_syndicate_allocation_share: f64,
        lead_sponsor_max_standby_limit_million_yuan: f64,
        inventory_disposal_trading_days: usize,
        broker_funding_cost_annual: f64,
        broker_specific_risk_capital_charge_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            total_issue_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(50.0, 50_000.0),
            realized_shareholder_subscription_ratio,
            online_retail_forfeiture_rate_of_online_pool,
            gross_underwriting_and_sponsor_fee_rate,
            lead_sponsor_syndicate_allocation_share,
            lead_sponsor_max_standby_limit_million_yuan,
            expected_disposal_clean_price_per_100: (bridge.effective_dirty_price_per_100
                - bridge.accrued_interest_per_100.max(0.0))
            .clamp(60.0, 200.0),
            inventory_disposal_trading_days,
            broker_funding_cost_annual,
            broker_specific_risk_capital_charge_rate,
        };
        evaluate_cb_syndicate_standby_and_broker_capital(&spec)?;
        Ok(spec)
    }
}

/// Issue-abort status and lead-sponsor deal P&L divided by a standalone capital
/// charge. RAROC is a deal return, not an annualized or full regulatory measure.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSyndicateStandbyAndBrokerCapitalReport {
    pub online_public_pool_par_million_yuan: f64,
    pub forfeited_share_of_total_issue: f64,
    pub is_issuance_aborted_by_30pct_forfeiture: bool,
    pub total_syndicate_standby_par_million_yuan: f64,
    pub lead_sponsor_standby_par_million_yuan: f64,
    pub breaches_lead_sponsor_internal_standby_limit: bool,
    pub lead_sponsor_gross_fee_million_yuan: f64,
    pub lead_sponsor_standby_trading_and_carry_pnl_million_yuan: f64,
    pub lead_sponsor_net_underwriting_pnl_million_yuan: f64,
    pub lead_sponsor_specific_risk_capital_charge_million_yuan: f64,
    pub lead_sponsor_underwriting_raroc: f64,
}

/// Apply the inclusive 30% abort cliff; otherwise price standby inventory at
/// par, split both fees and exposure, and impose a one-percent deal capital floor.
pub fn evaluate_cb_syndicate_standby_and_broker_capital(
    spec: &CbSyndicateStandbyAndBrokerCapitalSpec,
) -> Result<CbSyndicateStandbyAndBrokerCapitalReport, crate::errors::CcbError> {
    let valid = [
        spec.total_issue_par_million_yuan,
        spec.realized_shareholder_subscription_ratio,
        spec.online_retail_forfeiture_rate_of_online_pool,
        spec.gross_underwriting_and_sponsor_fee_rate,
        spec.lead_sponsor_syndicate_allocation_share,
        spec.lead_sponsor_max_standby_limit_million_yuan,
        spec.expected_disposal_clean_price_per_100,
        spec.broker_funding_cost_annual,
        spec.broker_specific_risk_capital_charge_rate,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=50_000.0).contains(&spec.total_issue_par_million_yuan)
        && (0.0..=0.99).contains(&spec.realized_shareholder_subscription_ratio)
        && (0.0..=1.0).contains(&spec.online_retail_forfeiture_rate_of_online_pool)
        && (0.001..=0.08).contains(&spec.gross_underwriting_and_sponsor_fee_rate)
        && (0.10..=1.0).contains(&spec.lead_sponsor_syndicate_allocation_share)
        && (10.0..=20_000.0).contains(&spec.lead_sponsor_max_standby_limit_million_yuan)
        && (70.0..=200.0).contains(&spec.expected_disposal_clean_price_per_100)
        && (1..=242).contains(&spec.inventory_disposal_trading_days)
        && (0.005..=0.15).contains(&spec.broker_funding_cost_annual)
        && (0.05..=0.50).contains(&spec.broker_specific_risk_capital_charge_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb syndicate standby and broker capital spec".into(),
        ));
    }
    let online_public_pool_par_million_yuan =
        spec.total_issue_par_million_yuan * (1.0 - spec.realized_shareholder_subscription_ratio);
    let forfeited_share_of_total_issue = (1.0 - spec.realized_shareholder_subscription_ratio)
        * spec.online_retail_forfeiture_rate_of_online_pool;
    let is_issuance_aborted_by_30pct_forfeiture = forfeited_share_of_total_issue >= 0.30;
    let report = if is_issuance_aborted_by_30pct_forfeiture {
        CbSyndicateStandbyAndBrokerCapitalReport {
            online_public_pool_par_million_yuan,
            forfeited_share_of_total_issue,
            is_issuance_aborted_by_30pct_forfeiture: true,
            total_syndicate_standby_par_million_yuan: 0.0,
            lead_sponsor_standby_par_million_yuan: 0.0,
            breaches_lead_sponsor_internal_standby_limit: false,
            lead_sponsor_gross_fee_million_yuan: 0.0,
            lead_sponsor_standby_trading_and_carry_pnl_million_yuan: 0.0,
            lead_sponsor_net_underwriting_pnl_million_yuan: 0.0,
            lead_sponsor_specific_risk_capital_charge_million_yuan: 0.0,
            lead_sponsor_underwriting_raroc: 0.0,
        }
    } else {
        let total_syndicate_standby_par_million_yuan =
            spec.total_issue_par_million_yuan * forfeited_share_of_total_issue;
        let lead_sponsor_standby_par_million_yuan =
            total_syndicate_standby_par_million_yuan * spec.lead_sponsor_syndicate_allocation_share;
        let breaches_lead_sponsor_internal_standby_limit = lead_sponsor_standby_par_million_yuan
            > spec.lead_sponsor_max_standby_limit_million_yuan;
        let lead_sponsor_gross_fee_million_yuan = spec.total_issue_par_million_yuan
            * spec.gross_underwriting_and_sponsor_fee_rate
            * spec.lead_sponsor_syndicate_allocation_share;
        let holding_years = spec.inventory_disposal_trading_days as f64 / 242.0;
        let standby_price_return = (spec.expected_disposal_clean_price_per_100 - 100.0) / 100.0;
        let standby_carry_cost = spec.broker_funding_cost_annual * holding_years;
        let lead_sponsor_standby_trading_and_carry_pnl_million_yuan =
            lead_sponsor_standby_par_million_yuan * (standby_price_return - standby_carry_cost);
        let lead_sponsor_net_underwriting_pnl_million_yuan = lead_sponsor_gross_fee_million_yuan
            + lead_sponsor_standby_trading_and_carry_pnl_million_yuan;
        let minimum_deal_capital_floor =
            0.01 * spec.total_issue_par_million_yuan * spec.lead_sponsor_syndicate_allocation_share;
        let lead_sponsor_specific_risk_capital_charge_million_yuan =
            (lead_sponsor_standby_par_million_yuan * spec.broker_specific_risk_capital_charge_rate)
                .max(minimum_deal_capital_floor);
        let lead_sponsor_underwriting_raroc = lead_sponsor_net_underwriting_pnl_million_yuan
            / lead_sponsor_specific_risk_capital_charge_million_yuan;
        CbSyndicateStandbyAndBrokerCapitalReport {
            online_public_pool_par_million_yuan,
            forfeited_share_of_total_issue,
            is_issuance_aborted_by_30pct_forfeiture,
            total_syndicate_standby_par_million_yuan,
            lead_sponsor_standby_par_million_yuan,
            breaches_lead_sponsor_internal_standby_limit,
            lead_sponsor_gross_fee_million_yuan,
            lead_sponsor_standby_trading_and_carry_pnl_million_yuan,
            lead_sponsor_net_underwriting_pnl_million_yuan,
            lead_sponsor_specific_risk_capital_charge_million_yuan,
            lead_sponsor_underwriting_raroc,
        }
    };
    if [
        report.online_public_pool_par_million_yuan,
        report.forfeited_share_of_total_issue,
        report.total_syndicate_standby_par_million_yuan,
        report.lead_sponsor_standby_par_million_yuan,
        report.lead_sponsor_gross_fee_million_yuan,
        report.lead_sponsor_standby_trading_and_carry_pnl_million_yuan,
        report.lead_sponsor_net_underwriting_pnl_million_yuan,
        report.lead_sponsor_specific_risk_capital_charge_million_yuan,
        report.lead_sponsor_underwriting_raroc,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb syndicate standby and broker capital spec".into(),
        ));
    }
    Ok(report)
}

/// A/H dual anchors with supplied FX, investor-specific dividend taxes, and a
/// historical half-life convergence scenario; not an executable arbitrage.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketDualListedAhConversionParitySpec {
    pub cb_market_price_per_100: f64,
    pub onshore_a_share_spot_yuan: f64,
    pub offshore_h_share_spot_hkd: f64,
    pub hkd_to_cny_exchange_rate: f64,
    pub conversion_price_yuan: f64,
    pub historical_equilibrium_ah_premium_ratio: f64,
    pub southbound_connect_dividend_tax_rate: f64,
    pub onshore_a_share_dividend_tax_rate: f64,
    pub annual_dividend_yield_on_h_share: f64,
    pub ah_convergence_speed_half_life_years: f64,
    pub evaluation_horizon_years: f64,
}

impl CbCrossMarketDualListedAhConversionParitySpec {
    /// Use the effective dirty quote, market spot, and current conversion price.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        offshore_h_share_spot_hkd: f64,
        hkd_to_cny_exchange_rate: f64,
        historical_equilibrium_ah_premium_ratio: f64,
        southbound_connect_dividend_tax_rate: f64,
        onshore_a_share_dividend_tax_rate: f64,
        annual_dividend_yield_on_h_share: f64,
        ah_convergence_speed_half_life_years: f64,
        evaluation_horizon_years: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            cb_market_price_per_100: bridge.effective_dirty_price_per_100,
            onshore_a_share_spot_yuan: ctx.market.spot,
            offshore_h_share_spot_hkd,
            hkd_to_cny_exchange_rate,
            conversion_price_yuan,
            historical_equilibrium_ah_premium_ratio,
            southbound_connect_dividend_tax_rate,
            onshore_a_share_dividend_tax_rate,
            annual_dividend_yield_on_h_share,
            ah_convergence_speed_half_life_years,
            evaluation_horizon_years,
        };
        let _ = evaluate_cb_cross_market_dual_listed_ah_conversion_parity(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketDualListedAhConversionParityReport {
    pub h_share_spot_in_cny_yuan: f64,
    pub observed_ah_premium_ratio: f64,
    pub tax_adjusted_equilibrium_ah_premium_floor: f64,
    pub excess_ah_valuation_premium_ratio: f64,
    pub onshore_a_share_conversion_parity_per_100: f64,
    pub offshore_h_share_implied_parity_per_100: f64,
    pub nominal_a_share_conversion_premium_ratio: f64,
    pub look_through_h_share_conversion_premium_ratio: f64,
    pub expected_post_convergence_ah_premium_ratio: f64,
    pub ah_convergence_adjusted_parity_per_100: f64,
    pub cb_vs_h_share_carry_adjusted_edge_bps: f64,
    pub is_cb_cheaper_than_h_share_on_convergence_adjusted_basis: bool,
}

/// Compare A-share conversion value with an FX-converted H-share look-through
/// anchor. The tax floor assumes equal gross dividends across the two classes;
/// the horizon return is simple annualized parity return, not a CB cash-flow IRR.
pub fn evaluate_cb_cross_market_dual_listed_ah_conversion_parity(
    spec: &CbCrossMarketDualListedAhConversionParitySpec,
) -> Result<CbCrossMarketDualListedAhConversionParityReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.cb_market_price_per_100,
        spec.onshore_a_share_spot_yuan,
        spec.offshore_h_share_spot_hkd,
        spec.hkd_to_cny_exchange_rate,
        spec.conversion_price_yuan,
        spec.historical_equilibrium_ah_premium_ratio,
        spec.southbound_connect_dividend_tax_rate,
        spec.onshore_a_share_dividend_tax_rate,
        spec.annual_dividend_yield_on_h_share,
        spec.ah_convergence_speed_half_life_years,
        spec.evaluation_horizon_years,
    ];
    let valid = all_finite(&finite_fields)
        && (50.0..=500.0).contains(&spec.cb_market_price_per_100)
        && (0.5..=1_000.0).contains(&spec.onshore_a_share_spot_yuan)
        && (0.5..=1_000.0).contains(&spec.offshore_h_share_spot_hkd)
        && (0.50..=1.50).contains(&spec.hkd_to_cny_exchange_rate)
        && (0.5..=1_000.0).contains(&spec.conversion_price_yuan)
        && (-0.30..=3.00).contains(&spec.historical_equilibrium_ah_premium_ratio)
        && (0.0..=0.35).contains(&spec.southbound_connect_dividend_tax_rate)
        && (0.0..=0.35).contains(&spec.onshore_a_share_dividend_tax_rate)
        && spec.onshore_a_share_dividend_tax_rate <= spec.southbound_connect_dividend_tax_rate
        && (0.0..=0.25).contains(&spec.annual_dividend_yield_on_h_share)
        && (0.10..=10.0).contains(&spec.ah_convergence_speed_half_life_years)
        && (0.05..=6.0).contains(&spec.evaluation_horizon_years);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb cross-market dual-listed ah conversion parity spec".to_string(),
        ));
    }
    let h_share_spot_in_cny_yuan = spec.offshore_h_share_spot_hkd * spec.hkd_to_cny_exchange_rate;
    let observed_ah_premium_ratio = spec.onshore_a_share_spot_yuan / h_share_spot_in_cny_yuan - 1.0;
    let tax_adjusted_equilibrium_ah_premium_floor = (1.0 - spec.onshore_a_share_dividend_tax_rate)
        / (1.0 - spec.southbound_connect_dividend_tax_rate).max(0.01)
        - 1.0;
    let anchor_ah_premium = spec
        .historical_equilibrium_ah_premium_ratio
        .max(tax_adjusted_equilibrium_ah_premium_floor);
    let excess_ah_valuation_premium_ratio = observed_ah_premium_ratio - anchor_ah_premium;
    let conversion_ratio = 100.0 / spec.conversion_price_yuan;
    let onshore_a_share_conversion_parity_per_100 =
        conversion_ratio * spec.onshore_a_share_spot_yuan;
    let offshore_h_share_implied_parity_per_100 = conversion_ratio * h_share_spot_in_cny_yuan;
    let nominal_a_share_conversion_premium_ratio =
        spec.cb_market_price_per_100 / onshore_a_share_conversion_parity_per_100 - 1.0;
    let look_through_h_share_conversion_premium_ratio =
        spec.cb_market_price_per_100 / offshore_h_share_implied_parity_per_100 - 1.0;
    let retain_factor =
        0.5_f64.powf(spec.evaluation_horizon_years / spec.ah_convergence_speed_half_life_years);
    let expected_post_convergence_ah_premium_ratio =
        anchor_ah_premium + retain_factor * excess_ah_valuation_premium_ratio;
    let ah_convergence_adjusted_parity_per_100 = offshore_h_share_implied_parity_per_100
        * (1.0 + expected_post_convergence_ah_premium_ratio);
    let after_tax_h_dividend_carry =
        spec.annual_dividend_yield_on_h_share * (1.0 - spec.southbound_connect_dividend_tax_rate);
    let annualized_convergence_parity_return =
        (ah_convergence_adjusted_parity_per_100 / spec.cb_market_price_per_100 - 1.0)
            / spec.evaluation_horizon_years;
    let cb_vs_h_share_carry_adjusted_edge_bps =
        10_000.0 * (annualized_convergence_parity_return - after_tax_h_dividend_carry);
    let is_cb_cheaper_than_h_share_on_convergence_adjusted_basis =
        ah_convergence_adjusted_parity_per_100 >= spec.cb_market_price_per_100
            && cb_vs_h_share_carry_adjusted_edge_bps > 0.0;
    let report = CbCrossMarketDualListedAhConversionParityReport {
        h_share_spot_in_cny_yuan,
        observed_ah_premium_ratio,
        tax_adjusted_equilibrium_ah_premium_floor,
        excess_ah_valuation_premium_ratio,
        onshore_a_share_conversion_parity_per_100,
        offshore_h_share_implied_parity_per_100,
        nominal_a_share_conversion_premium_ratio,
        look_through_h_share_conversion_premium_ratio,
        expected_post_convergence_ah_premium_ratio,
        ah_convergence_adjusted_parity_per_100,
        cb_vs_h_share_carry_adjusted_edge_bps,
        is_cb_cheaper_than_h_share_on_convergence_adjusted_basis,
    };
    if [
        report.h_share_spot_in_cny_yuan,
        report.observed_ah_premium_ratio,
        report.tax_adjusted_equilibrium_ah_premium_floor,
        report.excess_ah_valuation_premium_ratio,
        report.onshore_a_share_conversion_parity_per_100,
        report.offshore_h_share_implied_parity_per_100,
        report.nominal_a_share_conversion_premium_ratio,
        report.look_through_h_share_conversion_premium_ratio,
        report.expected_post_convergence_ah_premium_ratio,
        report.ah_convergence_adjusted_parity_per_100,
        report.cb_vs_h_share_carry_adjusted_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb cross-market dual-listed ah conversion parity spec".to_string(),
        ));
    }
    Ok(report)
}

/// Cross-market parity and hedge-cost scenario with supplied FX, borrow and beta.
/// A/H shares are not assumed interchangeable; no dividend-tax cash flows are modeled.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAhDualListedPremiumParityAndSouthboundHedgeSpec {
    pub a_share_spot_price_cny: f64,
    pub h_share_spot_price_hkd: f64,
    pub hkd_to_cny_spot_fx: f64,
    pub cb_conversion_price_cny: f64,
    pub cb_dirty_price_per_100: f64,
    pub cb_equity_delta: f64,
    pub a_share_sec_lending_rate_annual: f64,
    pub h_share_stock_borrow_rate_annual: f64,
    pub cny_hkd_fx_hedging_cost_annual: f64,
    pub expected_ah_premium_compression_pct: f64,
    pub ah_cross_market_hedge_beta: f64,
}

impl CbAhDualListedPremiumParityAndSouthboundHedgeSpec {
    /// Resolve A-share spot, current conversion price and the per-100 dirty quote.
    /// H-share/FX observations, normalized CB delta and hedge assumptions are
    /// supplied explicitly; bridge outputs are validated without clamping.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        h_share_spot_price_hkd: f64,
        hkd_to_cny_spot_fx: f64,
        cb_equity_delta: f64,
        a_share_sec_lending_rate_annual: f64,
        h_share_stock_borrow_rate_annual: f64,
        cny_hkd_fx_hedging_cost_annual: f64,
        expected_ah_premium_compression_pct: f64,
        ah_cross_market_hedge_beta: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            a_share_spot_price_cny: ctx.market.spot,
            h_share_spot_price_hkd,
            hkd_to_cny_spot_fx,
            cb_conversion_price_cny: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            cb_equity_delta,
            a_share_sec_lending_rate_annual,
            h_share_stock_borrow_rate_annual,
            cny_hkd_fx_hedging_cost_annual,
            expected_ah_premium_compression_pct,
            ah_cross_market_hedge_beta,
        };
        evaluate_cb_ah_dual_listed_premium_parity_and_southbound_hedge(&candidate)?;
        Ok(candidate)
    }
}

/// Per-100 comparative hedge advantage, not a total-return or arbitrage guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbAhDualListedPremiumParityAndSouthboundHedgeReport {
    pub h_share_cny_equivalent_spot_price: f64,
    pub ah_price_premium_ratio: f64,
    pub a_share_conversion_parity_per_100: f64,
    pub h_share_look_through_parity_per_100: f64,
    pub ah_embedded_parity_wedge_per_100: f64,
    pub domestic_a_share_conversion_premium_rate: f64,
    pub h_share_look_through_conversion_premium_rate: f64,
    pub annual_a_share_short_hedge_cost_per_100: f64,
    pub annual_h_share_cross_hedge_cost_per_100: f64,
    pub annual_borrow_cost_saving_via_h_share_per_100: f64,
    pub expected_ah_convergence_basis_drag_per_100: f64,
    pub net_h_share_vs_a_share_hedge_advantage_per_100: f64,
    pub prefers_h_share_short_over_a_share_lending: bool,
}

/// Apply the prescribed positive-wedge basis drag and strict hedge-preference test.
pub fn evaluate_cb_ah_dual_listed_premium_parity_and_southbound_hedge(
    spec: &CbAhDualListedPremiumParityAndSouthboundHedgeSpec,
) -> Result<CbAhDualListedPremiumParityAndSouthboundHedgeReport, crate::errors::CcbError> {
    let valid = [
        spec.a_share_spot_price_cny,
        spec.h_share_spot_price_hkd,
        spec.hkd_to_cny_spot_fx,
        spec.cb_conversion_price_cny,
        spec.cb_dirty_price_per_100,
        spec.cb_equity_delta,
        spec.a_share_sec_lending_rate_annual,
        spec.h_share_stock_borrow_rate_annual,
        spec.cny_hkd_fx_hedging_cost_annual,
        spec.expected_ah_premium_compression_pct,
        spec.ah_cross_market_hedge_beta,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=500.0).contains(&spec.a_share_spot_price_cny)
        && (1.0..=500.0).contains(&spec.h_share_spot_price_hkd)
        && (0.70..=1.20).contains(&spec.hkd_to_cny_spot_fx)
        && (1.0..=500.0).contains(&spec.cb_conversion_price_cny)
        && (60.0..=400.0).contains(&spec.cb_dirty_price_per_100)
        && (0.05..=1.00).contains(&spec.cb_equity_delta)
        && (0.0..=0.30).contains(&spec.a_share_sec_lending_rate_annual)
        && (0.0..=0.20).contains(&spec.h_share_stock_borrow_rate_annual)
        && (-0.05..=0.10).contains(&spec.cny_hkd_fx_hedging_cost_annual)
        && (-0.30..=0.50).contains(&spec.expected_ah_premium_compression_pct)
        && (0.30..=1.50).contains(&spec.ah_cross_market_hedge_beta);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb ah dual listed premium parity and southbound hedge spec".into(),
        ));
    }
    let h_share_cny_equivalent_spot_price = spec.h_share_spot_price_hkd * spec.hkd_to_cny_spot_fx;
    let ah_price_premium_ratio = (spec.a_share_spot_price_cny - h_share_cny_equivalent_spot_price)
        / h_share_cny_equivalent_spot_price;
    let a_share_conversion_parity_per_100 =
        (100.0 / spec.cb_conversion_price_cny) * spec.a_share_spot_price_cny;
    let h_share_look_through_parity_per_100 =
        (100.0 / spec.cb_conversion_price_cny) * h_share_cny_equivalent_spot_price;
    let ah_embedded_parity_wedge_per_100 =
        a_share_conversion_parity_per_100 - h_share_look_through_parity_per_100;
    let domestic_a_share_conversion_premium_rate = (spec.cb_dirty_price_per_100
        - a_share_conversion_parity_per_100)
        / a_share_conversion_parity_per_100;
    let h_share_look_through_conversion_premium_rate = (spec.cb_dirty_price_per_100
        - h_share_look_through_parity_per_100)
        / h_share_look_through_parity_per_100;
    let delta_hedged_equity_notional_per_100 =
        spec.cb_equity_delta * a_share_conversion_parity_per_100;
    let annual_a_share_short_hedge_cost_per_100 =
        delta_hedged_equity_notional_per_100 * spec.a_share_sec_lending_rate_annual;
    let h_share_hedge_notional_per_100 =
        delta_hedged_equity_notional_per_100 * spec.ah_cross_market_hedge_beta;
    let annual_h_share_cross_hedge_cost_per_100 = h_share_hedge_notional_per_100
        * (spec.h_share_stock_borrow_rate_annual + spec.cny_hkd_fx_hedging_cost_annual);
    let annual_borrow_cost_saving_via_h_share_per_100 =
        annual_a_share_short_hedge_cost_per_100 - annual_h_share_cross_hedge_cost_per_100;
    let expected_ah_convergence_basis_drag_per_100 = spec.cb_equity_delta
        * ah_embedded_parity_wedge_per_100.max(0.0)
        * spec.expected_ah_premium_compression_pct;
    let net_h_share_vs_a_share_hedge_advantage_per_100 =
        annual_borrow_cost_saving_via_h_share_per_100 - expected_ah_convergence_basis_drag_per_100;
    let prefers_h_share_short_over_a_share_lending =
        net_h_share_vs_a_share_hedge_advantage_per_100 > 0.0;
    let report = CbAhDualListedPremiumParityAndSouthboundHedgeReport {
        h_share_cny_equivalent_spot_price,
        ah_price_premium_ratio,
        a_share_conversion_parity_per_100,
        h_share_look_through_parity_per_100,
        ah_embedded_parity_wedge_per_100,
        domestic_a_share_conversion_premium_rate,
        h_share_look_through_conversion_premium_rate,
        annual_a_share_short_hedge_cost_per_100,
        annual_h_share_cross_hedge_cost_per_100,
        annual_borrow_cost_saving_via_h_share_per_100,
        expected_ah_convergence_basis_drag_per_100,
        net_h_share_vs_a_share_hedge_advantage_per_100,
        prefers_h_share_short_over_a_share_lending,
    };
    if [
        report.h_share_cny_equivalent_spot_price,
        report.ah_price_premium_ratio,
        report.a_share_conversion_parity_per_100,
        report.h_share_look_through_parity_per_100,
        report.ah_embedded_parity_wedge_per_100,
        report.domestic_a_share_conversion_premium_rate,
        report.h_share_look_through_conversion_premium_rate,
        report.annual_a_share_short_hedge_cost_per_100,
        report.annual_h_share_cross_hedge_cost_per_100,
        report.annual_borrow_cost_saving_via_h_share_per_100,
        report.expected_ah_convergence_basis_drag_per_100,
        report.net_h_share_vs_a_share_hedge_advantage_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb ah dual listed premium parity and southbound hedge spec".into(),
        ));
    }
    Ok(report)
}

/// Post-call residual-float scenario with a supplied trading-halt lead and redline.
/// This is an endpoint screen, not an exchange calendar or a legal eligibility engine.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingSpec {
    pub pre_call_notice_outstanding_par_yuan: f64,
    pub statutory_min_float_delisting_threshold_yuan: f64,
    pub spot_price: f64,
    pub conversion_price: f64,
    pub cb_market_clean_price: f64,
    pub call_redemption_price_with_accrued_yuan: f64,
    pub total_notice_to_redemption_record_days: usize,
    pub conversion_only_trading_halt_lead_days: usize,
    pub daily_rational_conversion_attrition_rate: f64,
    pub halt_window_broker_reminder_conversion_rate: f64,
    pub retail_zombie_unconverted_floor_ratio: f64,
    pub speculative_intraday_turnover_multiple: f64,
}

impl CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        statutory_min_float_delisting_threshold_yuan: f64,
        call_redemption_price_with_accrued_yuan: f64,
        total_notice_to_redemption_record_days: usize,
        conversion_only_trading_halt_lead_days: usize,
        daily_rational_conversion_attrition_rate: f64,
        halt_window_broker_reminder_conversion_rate: f64,
        retail_zombie_unconverted_floor_ratio: f64,
        speculative_intraday_turnover_multiple: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            pre_call_notice_outstanding_par_yuan: (ctx.contract.state.outstanding_principal
                * 1_000_000.0)
                .max(1_000_000.0),
            statutory_min_float_delisting_threshold_yuan,
            spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            cb_market_clean_price: bridge.effective_clean_price_per_100.max(1.0),
            call_redemption_price_with_accrued_yuan,
            total_notice_to_redemption_record_days,
            conversion_only_trading_halt_lead_days,
            daily_rational_conversion_attrition_rate,
            halt_window_broker_reminder_conversion_rate,
            retail_zombie_unconverted_floor_ratio,
            speculative_intraday_turnover_multiple,
        };
        evaluate_cb_post_call_notice_unconverted_residual_squeeze_and_delisting(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingReport {
    pub conversion_parity: f64,
    pub call_notice_premium_over_parity_pct: f64,
    pub active_trading_window_days: usize,
    pub projected_outstanding_par_at_t_minus_3_yuan: f64,
    pub projected_final_unconverted_par_at_t0_yuan: f64,
    pub final_unconverted_residual_ratio: f64,
    pub per_bond_unconverted_forfeiture_loss_yuan: f64,
    pub per_bond_unconverted_forfeiture_loss_pct: f64,
    pub aggregate_retail_zombie_wealth_destruction_yuan: f64,
    pub issuer_cash_redemption_outlay_yuan: f64,
    pub doomsday_wheel_float_squeeze_amplification: f64,
    pub triggers_early_30m_float_halt_before_t_minus_3: bool,
}

/// Apply daily active-window attrition and one aggregate reminder capture rate.
/// Forfeiture uses the better of clean price and parity; the float screen is strict.
pub fn evaluate_cb_post_call_notice_unconverted_residual_squeeze_and_delisting(
    spec: &CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingSpec,
) -> Result<CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb post call notice unconverted residual squeeze and delisting spec"
                .to_string(),
        )
    };
    if [
        spec.pre_call_notice_outstanding_par_yuan,
        spec.statutory_min_float_delisting_threshold_yuan,
        spec.spot_price,
        spec.conversion_price,
        spec.cb_market_clean_price,
        spec.call_redemption_price_with_accrued_yuan,
        spec.daily_rational_conversion_attrition_rate,
        spec.halt_window_broker_reminder_conversion_rate,
        spec.retail_zombie_unconverted_floor_ratio,
        spec.speculative_intraday_turnover_multiple,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.pre_call_notice_outstanding_par_yuan <= 0.0
        || spec.statutory_min_float_delisting_threshold_yuan <= 0.0
        || spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.cb_market_clean_price <= 0.0
        || spec.call_redemption_price_with_accrued_yuan < 100.0
        || !(4..=120).contains(&spec.total_notice_to_redemption_record_days)
        || spec.conversion_only_trading_halt_lead_days == 0
        || spec.conversion_only_trading_halt_lead_days
            >= spec.total_notice_to_redemption_record_days
        || spec.daily_rational_conversion_attrition_rate <= 0.0
        || spec.daily_rational_conversion_attrition_rate >= 1.0
        || !(0.0..1.0).contains(&spec.halt_window_broker_reminder_conversion_rate)
        || !(0.0..=0.50).contains(&spec.retail_zombie_unconverted_floor_ratio)
        || !(0.0..=50.0).contains(&spec.speculative_intraday_turnover_multiple)
    {
        return Err(invalid());
    }
    let active_trading_window_days =
        spec.total_notice_to_redemption_record_days - spec.conversion_only_trading_halt_lead_days;
    let conversion_parity = 100.0 / spec.conversion_price * spec.spot_price;
    let call_notice_premium_over_parity_pct =
        (spec.cb_market_clean_price - conversion_parity) / conversion_parity * 100.0;
    let survival = (1.0 - spec.daily_rational_conversion_attrition_rate)
        .powi(active_trading_window_days as i32);
    let residual_at_halt = spec.retail_zombie_unconverted_floor_ratio
        + (1.0 - spec.retail_zombie_unconverted_floor_ratio) * survival;
    let projected_outstanding_par_at_t_minus_3_yuan =
        spec.pre_call_notice_outstanding_par_yuan * residual_at_halt;
    let final_unconverted_residual_ratio = spec.retail_zombie_unconverted_floor_ratio
        + (1.0 - spec.retail_zombie_unconverted_floor_ratio)
            * survival
            * (1.0 - spec.halt_window_broker_reminder_conversion_rate);
    let projected_final_unconverted_par_at_t0_yuan =
        spec.pre_call_notice_outstanding_par_yuan * final_unconverted_residual_ratio;
    let reference_exit_value = conversion_parity.max(spec.cb_market_clean_price);
    let per_bond_unconverted_forfeiture_loss_yuan =
        (reference_exit_value - spec.call_redemption_price_with_accrued_yuan).max(0.0);
    let per_bond_unconverted_forfeiture_loss_pct =
        per_bond_unconverted_forfeiture_loss_yuan / reference_exit_value * 100.0;
    let aggregate_retail_zombie_wealth_destruction_yuan = projected_final_unconverted_par_at_t0_yuan
        / 100.0
        * per_bond_unconverted_forfeiture_loss_yuan;
    let issuer_cash_redemption_outlay_yuan = projected_final_unconverted_par_at_t0_yuan / 100.0
        * spec.call_redemption_price_with_accrued_yuan;
    let doomsday_wheel_float_squeeze_amplification =
        spec.speculative_intraday_turnover_multiple / residual_at_halt.max(0.01);
    let triggers_early_30m_float_halt_before_t_minus_3 = projected_outstanding_par_at_t_minus_3_yuan
        < spec.statutory_min_float_delisting_threshold_yuan;
    let report = CbPostCallNoticeUnconvertedResidualSqueezeAndDelistingReport {
        conversion_parity,
        call_notice_premium_over_parity_pct,
        active_trading_window_days,
        projected_outstanding_par_at_t_minus_3_yuan,
        projected_final_unconverted_par_at_t0_yuan,
        final_unconverted_residual_ratio,
        per_bond_unconverted_forfeiture_loss_yuan,
        per_bond_unconverted_forfeiture_loss_pct,
        aggregate_retail_zombie_wealth_destruction_yuan,
        issuer_cash_redemption_outlay_yuan,
        doomsday_wheel_float_squeeze_amplification,
        triggers_early_30m_float_halt_before_t_minus_3,
    };
    if [
        report.conversion_parity,
        report.call_notice_premium_over_parity_pct,
        report.projected_outstanding_par_at_t_minus_3_yuan,
        report.projected_final_unconverted_par_at_t0_yuan,
        report.final_unconverted_residual_ratio,
        report.per_bond_unconverted_forfeiture_loss_yuan,
        report.per_bond_unconverted_forfeiture_loss_pct,
        report.aggregate_retail_zombie_wealth_destruction_yuan,
        report.issuer_cash_redemption_outlay_yuan,
        report.doomsday_wheel_float_squeeze_amplification,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Offline institutional placement assumptions, including valid product accounts
/// and issue-specific earnest deposits. This does not determine eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInquiryBookbuildingOfflineInstitutionalAllocationSpec {
    pub total_issue_size_yuan: f64,
    pub shareholder_preferential_placement_ratio: f64,
    pub offline_tranche_share_of_residual: f64,
    pub total_valid_offline_institutional_demand_yuan: f64,
    pub subscriber_valid_account_count: usize,
    pub per_account_subscription_notional_yuan: f64,
    pub per_account_earnest_deposit_yuan: f64,
    pub deposit_freeze_days: usize,
    pub annualized_repo_funding_rate: f64,
    pub expected_debut_listing_price: f64,
    pub settlement_to_listing_holding_days: usize,
}

impl CbInquiryBookbuildingOfflineInstitutionalAllocationSpec {
    /// Use resolved principal in the analytics' million-yuan convention as an
    /// issue-size proxy, converted to yuan, and the bridge quote as debut price.
    /// Allocation, deposit and holding assumptions remain explicit; no clamping.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        shareholder_preferential_placement_ratio: f64,
        offline_tranche_share_of_residual: f64,
        total_valid_offline_institutional_demand_yuan: f64,
        subscriber_valid_account_count: usize,
        per_account_subscription_notional_yuan: f64,
        per_account_earnest_deposit_yuan: f64,
        deposit_freeze_days: usize,
        annualized_repo_funding_rate: f64,
        settlement_to_listing_holding_days: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            total_issue_size_yuan: ctx.contract.state.outstanding_principal * 1_000_000.0,
            shareholder_preferential_placement_ratio,
            offline_tranche_share_of_residual,
            total_valid_offline_institutional_demand_yuan,
            subscriber_valid_account_count,
            per_account_subscription_notional_yuan,
            per_account_earnest_deposit_yuan,
            deposit_freeze_days,
            annualized_repo_funding_rate,
            expected_debut_listing_price: bridge.effective_dirty_price_per_100,
            settlement_to_listing_holding_days,
        };
        evaluate_cb_inquiry_bookbuilding_offline_institutional_allocation(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInquiryBookbuildingOfflineInstitutionalAllocationReport {
    pub offline_tranche_pool_yuan: f64,
    pub pro_rata_offline_allocation_rate: f64,
    pub subscriber_total_demand_yuan: f64,
    pub subscriber_allocated_par_yuan: f64,
    pub total_earnest_deposit_frozen_yuan: f64,
    pub deposit_freeze_interest_cost_yuan: f64,
    pub allocated_par_holding_carry_cost_yuan: f64,
    pub gross_debut_listing_profit_yuan: f64,
    pub net_institutional_allotment_profit_yuan: f64,
    pub annualized_return_on_earnest_deposit_pct: f64,
    pub earnest_deposit_exceeds_allocated_par: bool,
}

/// Pro-rata allocation and simple ACT/365 deposit/holding funding economics.
/// The annualized return uses the larger of deposit and allotted par (at least
/// one yuan), not necessarily the deposit alone. No rounding or fees are inferred.
pub fn evaluate_cb_inquiry_bookbuilding_offline_institutional_allocation(
    spec: &CbInquiryBookbuildingOfflineInstitutionalAllocationSpec,
) -> Result<CbInquiryBookbuildingOfflineInstitutionalAllocationReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb inquiry bookbuilding offline institutional allocation spec".to_string(),
        )
    };
    if [
        spec.total_issue_size_yuan,
        spec.shareholder_preferential_placement_ratio,
        spec.offline_tranche_share_of_residual,
        spec.total_valid_offline_institutional_demand_yuan,
        spec.per_account_subscription_notional_yuan,
        spec.per_account_earnest_deposit_yuan,
        spec.annualized_repo_funding_rate,
        spec.expected_debut_listing_price,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.total_issue_size_yuan <= 0.0
        || !(0.0..=0.95).contains(&spec.shareholder_preferential_placement_ratio)
        || spec.offline_tranche_share_of_residual <= 0.0
        || spec.offline_tranche_share_of_residual >= 1.0
        || spec.total_valid_offline_institutional_demand_yuan <= 0.0
        || !(1..=500).contains(&spec.subscriber_valid_account_count)
        || spec.per_account_subscription_notional_yuan <= 0.0
        || spec.per_account_earnest_deposit_yuan < 0.0
        || spec.subscriber_valid_account_count as f64 * spec.per_account_subscription_notional_yuan
            > spec.total_valid_offline_institutional_demand_yuan
        || !(1..=14).contains(&spec.deposit_freeze_days)
        || !(0.0..=0.25).contains(&spec.annualized_repo_funding_rate)
        || spec.expected_debut_listing_price <= 0.0
        || !(5..=60).contains(&spec.settlement_to_listing_holding_days)
    {
        return Err(invalid());
    }
    let offline_tranche_pool_yuan = spec.total_issue_size_yuan
        * (1.0 - spec.shareholder_preferential_placement_ratio)
        * spec.offline_tranche_share_of_residual;
    let pro_rata_offline_allocation_rate =
        (offline_tranche_pool_yuan / spec.total_valid_offline_institutional_demand_yuan).min(1.0);
    let subscriber_total_demand_yuan =
        spec.subscriber_valid_account_count as f64 * spec.per_account_subscription_notional_yuan;
    let subscriber_allocated_par_yuan =
        subscriber_total_demand_yuan * pro_rata_offline_allocation_rate;
    let total_earnest_deposit_frozen_yuan =
        spec.subscriber_valid_account_count as f64 * spec.per_account_earnest_deposit_yuan;
    let deposit_freeze_interest_cost_yuan = total_earnest_deposit_frozen_yuan
        * spec.annualized_repo_funding_rate
        * (spec.deposit_freeze_days as f64 / 365.0);
    let allocated_par_holding_carry_cost_yuan = subscriber_allocated_par_yuan
        * spec.annualized_repo_funding_rate
        * (spec.settlement_to_listing_holding_days as f64 / 365.0);
    let gross_debut_listing_profit_yuan =
        subscriber_allocated_par_yuan * ((spec.expected_debut_listing_price - 100.0) / 100.0);
    let net_institutional_allotment_profit_yuan = gross_debut_listing_profit_yuan
        - deposit_freeze_interest_cost_yuan
        - allocated_par_holding_carry_cost_yuan;
    let cap_base = total_earnest_deposit_frozen_yuan
        .max(subscriber_allocated_par_yuan)
        .max(1.0);
    let cycle_days = (spec.deposit_freeze_days + spec.settlement_to_listing_holding_days) as f64;
    let annualized_return_on_earnest_deposit_pct =
        net_institutional_allotment_profit_yuan / cap_base * (365.0 / cycle_days) * 100.0;
    let earnest_deposit_exceeds_allocated_par =
        total_earnest_deposit_frozen_yuan > subscriber_allocated_par_yuan;
    let report = CbInquiryBookbuildingOfflineInstitutionalAllocationReport {
        offline_tranche_pool_yuan,
        pro_rata_offline_allocation_rate,
        subscriber_total_demand_yuan,
        subscriber_allocated_par_yuan,
        total_earnest_deposit_frozen_yuan,
        deposit_freeze_interest_cost_yuan,
        allocated_par_holding_carry_cost_yuan,
        gross_debut_listing_profit_yuan,
        net_institutional_allotment_profit_yuan,
        annualized_return_on_earnest_deposit_pct,
        earnest_deposit_exceeds_allocated_par,
    };
    if [
        report.offline_tranche_pool_yuan,
        report.pro_rata_offline_allocation_rate,
        report.subscriber_total_demand_yuan,
        report.subscriber_allocated_par_yuan,
        report.total_earnest_deposit_frozen_yuan,
        report.deposit_freeze_interest_cost_yuan,
        report.allocated_par_holding_carry_cost_yuan,
        report.gross_debut_listing_profit_yuan,
        report.net_institutional_allotment_profit_yuan,
        report.annualized_return_on_earnest_deposit_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Pre-conversion lockup scenario with an externally determined holiday shift.
/// Conversion eligibility, calendars and hedge availability are not inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub trading_days_to_scheduled_conversion_start: usize,
    pub holiday_postponement_calendar_days: usize,
    pub expected_day1_conversion_rush_fraction_of_par: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub stock_average_daily_turnover_million_yuan: f64,
    pub stock_annualized_volatility: f64,
    pub hedge_and_funding_carry_rate_annual: f64,
    pub day1_conversion_selling_impact_coeff: f64,
}

impl CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeSpec {
    /// Bridge the quote, spot, resolved conversion price and million-yuan par.
    /// Use the market's flat volatility, or 30% when absent. Dates, turnover,
    /// rush and costs remain explicit, and out-of-domain candidates are rejected.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        trading_days_to_scheduled_conversion_start: usize,
        holiday_postponement_calendar_days: usize,
        expected_day1_conversion_rush_fraction_of_par: f64,
        stock_average_daily_turnover_million_yuan: f64,
        hedge_and_funding_carry_rate_annual: f64,
        day1_conversion_selling_impact_coeff: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_stock_price_yuan: ctx.market.spot,
            conversion_price_yuan: ctx.contract.state.conversion_price,
            trading_days_to_scheduled_conversion_start,
            holiday_postponement_calendar_days,
            expected_day1_conversion_rush_fraction_of_par,
            outstanding_cb_par_million_yuan: ctx.contract.state.outstanding_principal,
            stock_average_daily_turnover_million_yuan,
            stock_annualized_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility),
            hedge_and_funding_carry_rate_annual,
            day1_conversion_selling_impact_coeff,
        };
        evaluate_cb_convertible_lockup_start_holiday_shift_and_pre_conversion_squeeze(&candidate)?;
        Ok(candidate)
    }
}

/// Scarcity/discount diagnostics; gap risk is separate from hedged scenario PnL.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeReport {
    pub current_conversion_parity_per_100: f64,
    pub current_conversion_premium_rate: f64,
    pub effective_lockup_and_t1_horizon_years: f64,
    pub vulnerable_lockup_scarcity_premium_per_100: f64,
    pub pre_conversion_discount_spread_per_100: f64,
    pub expected_day1_converted_stock_selling_million_yuan: f64,
    pub expected_day1_t1_selling_slippage_rate: f64,
    pub lockup_wait_carry_cost_per_100: f64,
    pub holiday_shifted_one_sigma_gap_risk_per_100: f64,
    pub net_hedged_pre_conversion_arb_pnl_per_100: f64,
    pub triggers_pre_conversion_premium_collapse_warning: bool,
    pub is_pre_conversion_discount_ambush_profitable: bool,
}

/// Combine trading-day lockup/T+1 carry with calendar-day holiday postponement.
/// Positive modeled hedged PnL is not a guarantee of executable arbitrage.
pub fn evaluate_cb_convertible_lockup_start_holiday_shift_and_pre_conversion_squeeze(
    spec: &CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeSpec,
) -> Result<
    CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB convertible lockup holiday shift and pre-conversion squeeze input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.current_cb_dirty_price_per_100,
        spec.current_stock_price_yuan,
        spec.conversion_price_yuan,
        spec.expected_day1_conversion_rush_fraction_of_par,
        spec.outstanding_cb_par_million_yuan,
        spec.stock_average_daily_turnover_million_yuan,
        spec.stock_annualized_volatility,
        spec.hedge_and_funding_carry_rate_annual,
        spec.day1_conversion_selling_impact_coeff,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (80.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (1.0..=500.0).contains(&spec.current_stock_price_yuan)
        && (1.0..=500.0).contains(&spec.conversion_price_yuan)
        && (1..=30).contains(&spec.trading_days_to_scheduled_conversion_start)
        && (0..=10).contains(&spec.holiday_postponement_calendar_days)
        && (0.0..=0.60).contains(&spec.expected_day1_conversion_rush_fraction_of_par)
        && (30.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (5.0..=50_000.0).contains(&spec.stock_average_daily_turnover_million_yuan)
        && (0.05..=1.50).contains(&spec.stock_annualized_volatility)
        && (0.0..=0.30).contains(&spec.hedge_and_funding_carry_rate_annual)
        && (0.0..=0.30).contains(&spec.day1_conversion_selling_impact_coeff);
    if !valid {
        return Err(invalid());
    }
    let current_conversion_parity_per_100 =
        100.0 * spec.current_stock_price_yuan / spec.conversion_price_yuan;
    let current_conversion_premium_rate =
        spec.current_cb_dirty_price_per_100 / current_conversion_parity_per_100 - 1.0;
    let effective_lockup_and_t1_horizon_years =
        (spec.trading_days_to_scheduled_conversion_start as f64 + 1.0) / 242.0
            + spec.holiday_postponement_calendar_days as f64 / 365.0;
    let vulnerable_lockup_scarcity_premium_per_100 =
        (spec.current_cb_dirty_price_per_100 - current_conversion_parity_per_100).max(0.0);
    let pre_conversion_discount_spread_per_100 =
        (current_conversion_parity_per_100 - spec.current_cb_dirty_price_per_100).max(0.0);
    let expected_day1_converted_stock_selling_million_yuan = spec.outstanding_cb_par_million_yuan
        * (current_conversion_parity_per_100 / 100.0)
        * spec.expected_day1_conversion_rush_fraction_of_par;
    let expected_day1_t1_selling_slippage_rate = (spec.day1_conversion_selling_impact_coeff
        * (expected_day1_converted_stock_selling_million_yuan
            / spec.stock_average_daily_turnover_million_yuan)
            .sqrt())
    .min(0.25);
    let lockup_wait_carry_cost_per_100 = spec.current_cb_dirty_price_per_100
        * spec.hedge_and_funding_carry_rate_annual
        * effective_lockup_and_t1_horizon_years;
    let holiday_shifted_one_sigma_gap_risk_per_100 = current_conversion_parity_per_100
        * spec.stock_annualized_volatility
        * effective_lockup_and_t1_horizon_years.sqrt();
    let net_hedged_pre_conversion_arb_pnl_per_100 = pre_conversion_discount_spread_per_100
        - current_conversion_parity_per_100 * expected_day1_t1_selling_slippage_rate
        - lockup_wait_carry_cost_per_100;
    let triggers_pre_conversion_premium_collapse_warning = current_conversion_parity_per_100
        >= 120.0
        && current_conversion_premium_rate >= 0.15
        && spec.trading_days_to_scheduled_conversion_start <= 10;
    let is_pre_conversion_discount_ambush_profitable = pre_conversion_discount_spread_per_100 > 0.0
        && net_hedged_pre_conversion_arb_pnl_per_100 > 0.0;
    let report = CbConvertibleLockupStartHolidayShiftAndPreConversionSqueezeReport {
        current_conversion_parity_per_100,
        current_conversion_premium_rate,
        effective_lockup_and_t1_horizon_years,
        vulnerable_lockup_scarcity_premium_per_100,
        pre_conversion_discount_spread_per_100,
        expected_day1_converted_stock_selling_million_yuan,
        expected_day1_t1_selling_slippage_rate,
        lockup_wait_carry_cost_per_100,
        holiday_shifted_one_sigma_gap_risk_per_100,
        net_hedged_pre_conversion_arb_pnl_per_100,
        triggers_pre_conversion_premium_collapse_warning,
        is_pre_conversion_discount_ambush_profitable,
    };
    if [
        report.current_conversion_parity_per_100,
        report.current_conversion_premium_rate,
        report.effective_lockup_and_t1_horizon_years,
        report.vulnerable_lockup_scarcity_premium_per_100,
        report.pre_conversion_discount_spread_per_100,
        report.expected_day1_converted_stock_selling_million_yuan,
        report.expected_day1_t1_selling_slippage_rate,
        report.lockup_wait_carry_cost_per_100,
        report.holiday_shifted_one_sigma_gap_risk_per_100,
        report.net_hedged_pre_conversion_arb_pnl_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Stylized snowball knock-in dehedging and small/mid-cap CB resonance inputs.
/// Pool/depth notionals are yuan; CB prices and parity are per 100 face.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSnowballKnockInDeltaHedgeAndCbGammaResonanceSpec {
    pub cb_dirty_price: f64,
    pub pure_bond_value: f64,
    pub parity_value: f64,
    pub cb_effective_delta: f64,
    pub cb_effective_gamma: f64,
    pub underlying_index_beta: f64,
    pub index_distance_to_snowball_ki_pct: f64,
    pub snowball_ki_pool_notional_cny: f64,
    pub pre_ki_snowball_delta: f64,
    pub post_ki_snowball_delta: f64,
    pub futures_market_depth_cny: f64,
    pub baseline_futures_backwardation_annual_bps: f64,
    pub basis_unwind_pass_through_to_cb_bps: f64,
}

impl CbSnowballKnockInDeltaHedgeAndCbGammaResonanceSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_effective_delta: f64,
        cb_effective_gamma: f64,
        underlying_index_beta: f64,
        index_distance_to_snowball_ki_pct: f64,
        snowball_ki_pool_notional_cny: f64,
        pre_ki_snowball_delta: f64,
        post_ki_snowball_delta: f64,
        futures_market_depth_cny: f64,
        baseline_futures_backwardation_annual_bps: f64,
        basis_unwind_pass_through_to_cb_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            cb_dirty_price: bridge.effective_dirty_price_per_100,
            pure_bond_value: bridge.engine_bond_floor_per_100,
            parity_value: bridge.parity_per_100,
            cb_effective_delta,
            cb_effective_gamma,
            underlying_index_beta,
            index_distance_to_snowball_ki_pct,
            snowball_ki_pool_notional_cny,
            pre_ki_snowball_delta,
            post_ki_snowball_delta,
            futures_market_depth_cny,
            baseline_futures_backwardation_annual_bps,
            basis_unwind_pass_through_to_cb_bps,
        };
        let _ = evaluate_cb_snowball_knock_in_delta_hedge_and_cb_gamma_resonance(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSnowballKnockInDeltaHedgeAndCbGammaResonanceReport {
    pub barrier_proximity_activation_weight: f64,
    pub forced_futures_dehedging_flow_cny: f64,
    pub futures_to_depth_imbalance_ratio: f64,
    pub induced_index_spot_shock_pct: f64,
    pub widened_futures_backwardation_annual_bps: f64,
    pub cb_delta_gamma_fundamental_drop_cny: f64,
    pub cb_basis_arbitrage_unwind_discount_cny: f64,
    pub bond_floor_buffered_post_resonance_cb_price: f64,
    pub net_cb_drawdown_pct: f64,
    pub snowball_ki_resonance_cascading: bool,
}

/// Apply the prescribed logistic activation, capped spot shock and bond-floor
/// buffer. This scenario proxy does not reconstruct actual IC/IM hedge books.
pub fn evaluate_cb_snowball_knock_in_delta_hedge_and_cb_gamma_resonance(
    spec: &CbSnowballKnockInDeltaHedgeAndCbGammaResonanceSpec,
) -> Result<CbSnowballKnockInDeltaHedgeAndCbGammaResonanceReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB snowball knock-in delta hedge and CB gamma resonance input is invalid".into(),
        )
    };
    let valid = [
        spec.cb_dirty_price,
        spec.pure_bond_value,
        spec.parity_value,
        spec.cb_effective_delta,
        spec.cb_effective_gamma,
        spec.underlying_index_beta,
        spec.index_distance_to_snowball_ki_pct,
        spec.snowball_ki_pool_notional_cny,
        spec.pre_ki_snowball_delta,
        spec.post_ki_snowball_delta,
        spec.futures_market_depth_cny,
        spec.baseline_futures_backwardation_annual_bps,
        spec.basis_unwind_pass_through_to_cb_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.cb_dirty_price > 0.0
        && spec.pure_bond_value > 0.0
        && spec.pure_bond_value <= spec.cb_dirty_price * 1.5
        && spec.parity_value > 0.0
        && (0.0..=1.0).contains(&spec.cb_effective_delta)
        && (0.0..=1.0).contains(&spec.cb_effective_gamma)
        && spec.underlying_index_beta > 0.0
        && spec.underlying_index_beta <= 3.0
        && (-0.25..=0.30).contains(&spec.index_distance_to_snowball_ki_pct)
        && spec.snowball_ki_pool_notional_cny >= 0.0
        && (1.0..=2.5).contains(&spec.pre_ki_snowball_delta)
        && (0.8..=1.2).contains(&spec.post_ki_snowball_delta)
        && spec.post_ki_snowball_delta <= spec.pre_ki_snowball_delta
        && spec.futures_market_depth_cny > 0.0
        && (-500.0..=3000.0).contains(&spec.baseline_futures_backwardation_annual_bps)
        && (0.0..=1000.0).contains(&spec.basis_unwind_pass_through_to_cb_bps);
    if !valid {
        return Err(invalid());
    }
    let barrier_proximity_activation_weight = 1.0
        / (1.0
            + (spec.index_distance_to_snowball_ki_pct / 0.015)
                .clamp(-20.0, 20.0)
                .exp());
    let delta_cliff_drop = (spec.pre_ki_snowball_delta - spec.post_ki_snowball_delta).max(0.0);
    let forced_futures_dehedging_flow_cny =
        spec.snowball_ki_pool_notional_cny * delta_cliff_drop * barrier_proximity_activation_weight;
    let futures_to_depth_imbalance_ratio =
        forced_futures_dehedging_flow_cny / spec.futures_market_depth_cny;
    let induced_index_spot_shock_pct =
        -(0.035 * futures_to_depth_imbalance_ratio.powf(0.85)).min(0.15);
    let widened_futures_backwardation_annual_bps =
        spec.baseline_futures_backwardation_annual_bps + 450.0 * futures_to_depth_imbalance_ratio;
    let underlying_stock_shock_pct = induced_index_spot_shock_pct * spec.underlying_index_beta;
    let delta_parity = spec.parity_value * underlying_stock_shock_pct;
    let cb_delta_gamma_fundamental_drop_cny = -(spec.cb_effective_delta * delta_parity
        + 0.5 * spec.cb_effective_gamma * delta_parity.powi(2))
    .min(0.0);
    let backwardation_widening_bps =
        widened_futures_backwardation_annual_bps - spec.baseline_futures_backwardation_annual_bps;
    let cb_basis_arbitrage_unwind_discount_cny = spec.cb_dirty_price
        * (backwardation_widening_bps / 100.0)
        * (spec.basis_unwind_pass_through_to_cb_bps / 10_000.0);
    let unbuffered_price = spec.cb_dirty_price
        - cb_delta_gamma_fundamental_drop_cny
        - cb_basis_arbitrage_unwind_discount_cny;
    let bond_floor_buffered_post_resonance_cb_price =
        unbuffered_price.max(spec.pure_bond_value * 0.96);
    let net_cb_drawdown_pct = ((spec.cb_dirty_price - bond_floor_buffered_post_resonance_cb_price)
        / spec.cb_dirty_price)
        .max(0.0);
    let snowball_ki_resonance_cascading = barrier_proximity_activation_weight >= 0.50
        && futures_to_depth_imbalance_ratio >= 0.35
        && net_cb_drawdown_pct >= 0.03;
    let report = CbSnowballKnockInDeltaHedgeAndCbGammaResonanceReport {
        barrier_proximity_activation_weight,
        forced_futures_dehedging_flow_cny,
        futures_to_depth_imbalance_ratio,
        induced_index_spot_shock_pct,
        widened_futures_backwardation_annual_bps,
        cb_delta_gamma_fundamental_drop_cny,
        cb_basis_arbitrage_unwind_discount_cny,
        bond_floor_buffered_post_resonance_cb_price,
        net_cb_drawdown_pct,
        snowball_ki_resonance_cascading,
    };
    if [
        report.barrier_proximity_activation_weight,
        report.forced_futures_dehedging_flow_cny,
        report.futures_to_depth_imbalance_ratio,
        report.induced_index_spot_shock_pct,
        report.widened_futures_backwardation_annual_bps,
        report.cb_delta_gamma_fundamental_drop_cny,
        report.cb_basis_arbitrage_unwind_discount_cny,
        report.bond_floor_buffered_post_resonance_cb_price,
        report.net_cb_drawdown_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied issuance-abort, refund-rate and subscriber funding assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbT4CapitalVerificationAbortAndRefundInterestCompensationSpec {
    pub total_planned_issue_par_million_yuan: f64,
    pub shareholder_preemptive_placement_ratio: f64,
    pub online_investor_forfeiture_ratio_of_public_pool: f64,
    pub offline_institutional_forfeiture_ratio_of_public_pool: f64,
    pub material_adverse_event_halt_before_t4: bool,
    pub pboc_demand_deposit_refund_rate_annual: f64,
    pub subscriber_repo_funding_cost_annual: f64,
    pub shareholder_refund_freeze_calendar_days: usize,
    pub online_winner_refund_freeze_calendar_days: usize,
    pub preemptive_shareholder_stock_holding_million_yuan: f64,
    pub realized_ex_rights_stock_drop_pct: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbT4CapitalVerificationAbortAndRefundInterestCompensationReport {
    pub total_forfeited_par_million_yuan: f64,
    pub total_forfeiture_ratio_of_issue: f64,
    pub is_aborted_by_30pct_forfeiture_redline: bool,
    pub is_issuance_aborted_at_t4: bool,
    pub total_paid_in_principal_refunded_million_yuan: f64,
    pub statutory_pboc_refund_interest_paid_million_yuan: f64,
    pub online_winner_net_funding_spread_loss_per_1000_yuan: f64,
    pub preemptive_shareholder_uncompensated_total_loss_million_yuan: f64,
}

/// Apply the supplied thirty-percent total-issue threshold and ACT/365 refunds.
pub fn evaluate_cb_t4_capital_verification_abort_and_refund_interest_compensation(
    spec: &CbT4CapitalVerificationAbortAndRefundInterestCompensationSpec,
) -> Result<CbT4CapitalVerificationAbortAndRefundInterestCompensationReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB T+4 capital verification abort and refund interest compensation input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.total_planned_issue_par_million_yuan,
        spec.shareholder_preemptive_placement_ratio,
        spec.online_investor_forfeiture_ratio_of_public_pool,
        spec.offline_institutional_forfeiture_ratio_of_public_pool,
        spec.pboc_demand_deposit_refund_rate_annual,
        spec.subscriber_repo_funding_cost_annual,
        spec.preemptive_shareholder_stock_holding_million_yuan,
        spec.realized_ex_rights_stock_drop_pct,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=50_000.0).contains(&spec.total_planned_issue_par_million_yuan)
        && (0.0..=0.95).contains(&spec.shareholder_preemptive_placement_ratio)
        && (0.0..=1.0).contains(&spec.online_investor_forfeiture_ratio_of_public_pool)
        && (0.0..=1.0).contains(&spec.offline_institutional_forfeiture_ratio_of_public_pool)
        && spec.online_investor_forfeiture_ratio_of_public_pool
            + spec.offline_institutional_forfeiture_ratio_of_public_pool
            <= 1.0
        && (0.0005..=0.02).contains(&spec.pboc_demand_deposit_refund_rate_annual)
        && (0.005..=0.15).contains(&spec.subscriber_repo_funding_cost_annual)
        && (3..=15).contains(&spec.shareholder_refund_freeze_calendar_days)
        && (1..=10).contains(&spec.online_winner_refund_freeze_calendar_days)
        && (10.0..=100_000.0).contains(&spec.preemptive_shareholder_stock_holding_million_yuan)
        && (0.0..=0.25).contains(&spec.realized_ex_rights_stock_drop_pct);
    if !valid {
        return Err(invalid());
    }
    let public_pool_ratio = 1.0 - spec.shareholder_preemptive_placement_ratio;
    let combined_public_forfeiture_ratio = spec.online_investor_forfeiture_ratio_of_public_pool
        + spec.offline_institutional_forfeiture_ratio_of_public_pool;
    let total_forfeiture_ratio_of_issue = public_pool_ratio * combined_public_forfeiture_ratio;
    let total_forfeited_par_million_yuan =
        spec.total_planned_issue_par_million_yuan * total_forfeiture_ratio_of_issue;
    let is_aborted_by_30pct_forfeiture_redline = total_forfeiture_ratio_of_issue >= 0.30;
    let is_issuance_aborted_at_t4 =
        is_aborted_by_30pct_forfeiture_redline || spec.material_adverse_event_halt_before_t4;
    let shareholder_paid_in_million =
        spec.total_planned_issue_par_million_yuan * spec.shareholder_preemptive_placement_ratio;
    let public_paid_in_million = spec.total_planned_issue_par_million_yuan
        * public_pool_ratio
        * (1.0 - combined_public_forfeiture_ratio);
    let total_paid_in_principal_refunded_million_yuan = if is_issuance_aborted_at_t4 {
        shareholder_paid_in_million + public_paid_in_million
    } else {
        0.0
    };
    let statutory_pboc_refund_interest_paid_million_yuan = if is_issuance_aborted_at_t4 {
        shareholder_paid_in_million
            * spec.pboc_demand_deposit_refund_rate_annual
            * (spec.shareholder_refund_freeze_calendar_days as f64 / 365.0)
            + public_paid_in_million
                * spec.pboc_demand_deposit_refund_rate_annual
                * (spec.online_winner_refund_freeze_calendar_days as f64 / 365.0)
    } else {
        0.0
    };
    let net_carry_spread_rate = (spec.subscriber_repo_funding_cost_annual
        - spec.pboc_demand_deposit_refund_rate_annual)
        .max(0.0);
    let online_winner_net_funding_spread_loss_per_1000_yuan = if is_issuance_aborted_at_t4 {
        1_000.0
            * net_carry_spread_rate
            * (spec.online_winner_refund_freeze_calendar_days as f64 / 365.0)
    } else {
        0.0
    };
    let shareholder_funding_drag_million = shareholder_paid_in_million
        * net_carry_spread_rate
        * (spec.shareholder_refund_freeze_calendar_days as f64 / 365.0);
    let preemptive_shareholder_uncompensated_total_loss_million_yuan = if is_issuance_aborted_at_t4
    {
        spec.preemptive_shareholder_stock_holding_million_yuan
            * spec.realized_ex_rights_stock_drop_pct
            + shareholder_funding_drag_million
    } else {
        0.0
    };
    let report = CbT4CapitalVerificationAbortAndRefundInterestCompensationReport {
        total_forfeited_par_million_yuan,
        total_forfeiture_ratio_of_issue,
        is_aborted_by_30pct_forfeiture_redline,
        is_issuance_aborted_at_t4,
        total_paid_in_principal_refunded_million_yuan,
        statutory_pboc_refund_interest_paid_million_yuan,
        online_winner_net_funding_spread_loss_per_1000_yuan,
        preemptive_shareholder_uncompensated_total_loss_million_yuan,
    };
    if ![
        report.total_forfeited_par_million_yuan,
        report.total_forfeiture_ratio_of_issue,
        report.total_paid_in_principal_refunded_million_yuan,
        report.statutory_pboc_refund_interest_paid_million_yuan,
        report.online_winner_net_funding_spread_loss_per_1000_yuan,
        report.preemptive_shareholder_uncompensated_total_loss_million_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Dual subscription codes are merged in the supplied per-price-unit lot convention.
/// Transfer timing and execution benefits are scenario inputs, not settlement eligibility rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketCustodyTransferAndDualCodeSubscriptionSpec {
    pub priority_allotment_code_lots: f64,
    pub public_online_subscription_code_lots: f64,
    pub expected_cb_listing_or_spot_price_yuan: f64,
    pub transit_freeze_trading_days: usize,
    pub effective_cb_delta: f64,
    pub daily_underlying_stock_volatility: f64,
    pub annualized_financing_rate: f64,
    pub flat_custody_transfer_fee_yuan: f64,
    pub proportional_transfer_fee_bps: f64,
    pub target_seat_execution_price_improvement_bps: f64,
}

impl CbCrossMarketCustodyTransferAndDualCodeSubscriptionSpec {
    /// Bind the bridge price and daily volatility to the supplied transfer scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        priority_allotment_code_lots: f64,
        public_online_subscription_code_lots: f64,
        transit_freeze_trading_days: usize,
        effective_cb_delta: f64,
        annualized_financing_rate: f64,
        flat_custody_transfer_fee_yuan: f64,
        proportional_transfer_fee_bps: f64,
        target_seat_execution_price_improvement_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let daily_vol = (ctx
            .market
            .equity_surface
            .as_ref()
            .map(|s| s.flat_volatility)
            .unwrap_or(0.30)
            / 244.0_f64.sqrt())
        .clamp(0.005, 0.10);
        let spec = Self {
            priority_allotment_code_lots,
            public_online_subscription_code_lots,
            expected_cb_listing_or_spot_price_yuan: bridge
                .effective_dirty_price_per_100
                .clamp(70.0, 400.0),
            transit_freeze_trading_days,
            effective_cb_delta,
            daily_underlying_stock_volatility: daily_vol,
            annualized_financing_rate,
            flat_custody_transfer_fee_yuan,
            proportional_transfer_fee_bps,
            target_seat_execution_price_improvement_bps,
        };
        let _ = evaluate_cb_cross_market_custody_transfer_and_dual_code_subscription(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossMarketCustodyTransferAndDualCodeSubscriptionReport {
    pub merged_listed_cb_total_lots: f64,
    pub merged_market_value_yuan: f64,
    pub total_custody_transfer_fee_yuan: f64,
    pub transit_freeze_financing_cost_yuan: f64,
    pub transit_freeze_99pct_unhedged_gap_risk_yuan: f64,
    pub target_seat_execution_benefit_yuan: f64,
    pub net_custody_transfer_economic_gain_yuan: f64,
    pub net_custody_transfer_gain_bps: f64,
    pub custody_transfer_economically_justified: bool,
}

pub fn evaluate_cb_cross_market_custody_transfer_and_dual_code_subscription(
    spec: &CbCrossMarketCustodyTransferAndDualCodeSubscriptionSpec,
) -> Result<CbCrossMarketCustodyTransferAndDualCodeSubscriptionReport, crate::errors::CcbError> {
    let valid = [
        spec.priority_allotment_code_lots,
        spec.public_online_subscription_code_lots,
        spec.expected_cb_listing_or_spot_price_yuan,
        spec.effective_cb_delta,
        spec.daily_underlying_stock_volatility,
        spec.annualized_financing_rate,
        spec.flat_custody_transfer_fee_yuan,
        spec.proportional_transfer_fee_bps,
        spec.target_seat_execution_price_improvement_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.0..=50_000_000.0).contains(&spec.priority_allotment_code_lots)
        && (0.0..=50_000_000.0).contains(&spec.public_online_subscription_code_lots)
        && spec.priority_allotment_code_lots + spec.public_online_subscription_code_lots >= 1.0
        && (70.0..=400.0).contains(&spec.expected_cb_listing_or_spot_price_yuan)
        && (1..=5).contains(&spec.transit_freeze_trading_days)
        && (0.05..=1.0).contains(&spec.effective_cb_delta)
        && (0.005..=0.10).contains(&spec.daily_underlying_stock_volatility)
        && (0.0..=0.20).contains(&spec.annualized_financing_rate)
        && (0.0..=5000.0).contains(&spec.flat_custody_transfer_fee_yuan)
        && (0.0..=50.0).contains(&spec.proportional_transfer_fee_bps)
        && (0.0..=300.0).contains(&spec.target_seat_execution_price_improvement_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb cross market custody transfer and dual code subscription inputs".into(),
        ));
    }
    let merged_listed_cb_total_lots =
        spec.priority_allotment_code_lots + spec.public_online_subscription_code_lots;
    let merged_market_value_yuan =
        merged_listed_cb_total_lots * spec.expected_cb_listing_or_spot_price_yuan;
    let total_custody_transfer_fee_yuan = spec.flat_custody_transfer_fee_yuan
        + merged_market_value_yuan * (spec.proportional_transfer_fee_bps / 10_000.0);
    let transit_freeze_financing_cost_yuan = merged_market_value_yuan
        * spec.annualized_financing_rate
        * ((spec.transit_freeze_trading_days as f64) / 244.0);
    let transit_freeze_99pct_unhedged_gap_risk_yuan = merged_market_value_yuan
        * spec.effective_cb_delta
        * spec.daily_underlying_stock_volatility
        * (spec.transit_freeze_trading_days as f64).sqrt()
        * 2.3263478740408408;
    let target_seat_execution_benefit_yuan =
        merged_market_value_yuan * (spec.target_seat_execution_price_improvement_bps / 10_000.0);
    let net_custody_transfer_economic_gain_yuan = target_seat_execution_benefit_yuan
        - total_custody_transfer_fee_yuan
        - transit_freeze_financing_cost_yuan
        - 0.15 * transit_freeze_99pct_unhedged_gap_risk_yuan;
    let net_custody_transfer_gain_bps =
        (net_custody_transfer_economic_gain_yuan / merged_market_value_yuan) * 10_000.0;
    let custody_transfer_economically_justified = net_custody_transfer_economic_gain_yuan > 0.0;
    let report = CbCrossMarketCustodyTransferAndDualCodeSubscriptionReport {
        merged_listed_cb_total_lots,
        merged_market_value_yuan,
        total_custody_transfer_fee_yuan,
        transit_freeze_financing_cost_yuan,
        transit_freeze_99pct_unhedged_gap_risk_yuan,
        target_seat_execution_benefit_yuan,
        net_custody_transfer_economic_gain_yuan,
        net_custody_transfer_gain_bps,
        custody_transfer_economically_justified,
    };
    if [
        report.merged_listed_cb_total_lots,
        report.merged_market_value_yuan,
        report.total_custody_transfer_fee_yuan,
        report.transit_freeze_financing_cost_yuan,
        report.transit_freeze_99pct_unhedged_gap_risk_yuan,
        report.target_seat_execution_benefit_yuan,
        report.net_custody_transfer_economic_gain_yuan,
        report.net_custody_transfer_gain_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb cross market custody transfer and dual code subscription report".into(),
        ));
    }
    Ok(report)
}

/// Supplied T+1 registration/entitlement convention and calendar-gap scenario.
/// Actual conversion suspensions and record-date eligibility are external inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapSpec {
    pub cum_dividend_stock_price_yuan: f64,
    pub cum_dividend_conversion_price_yuan: f64,
    pub cash_dividend_per_share_yuan: f64,
    pub bonus_and_transfer_shares_per_share: f64,
    pub dividend_withholding_tax_rate: f64,
    pub calendar_days_between_t_and_t1_listing: usize,
    pub daily_stock_volatility: f64,
    pub t1_execution_slippage_ratio: f64,
    pub risk_aversion_gap_penalty_coeff: f64,
}

impl CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cash_dividend_per_share_yuan: f64,
        bonus_and_transfer_shares_per_share: f64,
        dividend_withholding_tax_rate: f64,
        calendar_days_between_t_and_t1_listing: usize,
        t1_execution_slippage_ratio: f64,
        risk_aversion_gap_penalty_coeff: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cum_dividend_stock_price_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let cum_dividend_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(0.50, 500.0);
        let daily_stock_volatility = (ctx
            .market
            .equity_surface
            .as_ref()
            .map(|s| s.flat_volatility)
            .unwrap_or(0.30)
            / 252.0_f64.sqrt())
        .clamp(0.005, 0.15);
        Ok(Self {
            cum_dividend_stock_price_yuan,
            cum_dividend_conversion_price_yuan,
            cash_dividend_per_share_yuan,
            bonus_and_transfer_shares_per_share,
            dividend_withholding_tax_rate,
            calendar_days_between_t_and_t1_listing,
            daily_stock_volatility,
            t1_execution_slippage_ratio,
            risk_aversion_gap_penalty_coeff,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapReport {
    pub theoretical_ex_dividend_stock_price_yuan: f64,
    pub adjusted_ex_dividend_conversion_price_yuan: f64,
    pub cum_conversion_shares_per_100_par: f64,
    pub ex_conversion_shares_per_100_par: f64,
    pub convert_on_t_minus_1_cum_rights_proceeds_100: f64,
    pub convert_on_record_date_t_trap_proceeds_100: f64,
    pub convert_on_ex_date_t_plus_1_proceeds_100: f64,
    pub record_date_t_conversion_dividend_trap_loss_100: f64,
    pub t_minus_1_vs_ex_date_tax_and_rounding_spread_100: f64,
    pub t1_holiday_overnight_volatility_penalty_100: f64,
    pub risk_adjusted_optimal_conversion_proceeds_100: f64,
    pub is_record_date_t_conversion_strictly_dominated_trap: bool,
}

/// Compare pre-record, record-date and ex-date conversion proceeds, with a
/// square-root calendar-gap volatility penalty; fractional shares are retained.
pub fn evaluate_cb_conversion_shares_t1_listing_calendar_and_holiday_ex_dividend_trap(
    spec: &CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapSpec,
) -> Result<
    CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapReport,
    crate::errors::CcbError,
> {
    let valid = [
        (spec.cum_dividend_stock_price_yuan, 1.0, 500.0),
        (spec.cum_dividend_conversion_price_yuan, 0.50, 500.0),
        (spec.cash_dividend_per_share_yuan, 0.0, 50.0),
        (spec.bonus_and_transfer_shares_per_share, 0.0, 3.0),
        (spec.dividend_withholding_tax_rate, 0.0, 0.30),
        (spec.daily_stock_volatility, 0.005, 0.15),
        (spec.t1_execution_slippage_ratio, 0.0, 0.05),
        (spec.risk_aversion_gap_penalty_coeff, 0.0, 5.0),
    ]
    .iter()
    .all(|(value, lo, hi)| value.is_finite() && (lo..=hi).contains(&value))
        && spec.cash_dividend_per_share_yuan < spec.cum_dividend_stock_price_yuan * 0.50
        && spec.cash_dividend_per_share_yuan < spec.cum_dividend_conversion_price_yuan * 0.80
        && spec.cash_dividend_per_share_yuan + spec.bonus_and_transfer_shares_per_share > 0.0
        && (1..=12).contains(&spec.calendar_days_between_t_and_t1_listing);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb conversion shares T+1 listing calendar and holiday ex-dividend trap inputs"
                .into(),
        ));
    }
    let theoretical_ex_dividend_stock_price_yuan = (spec.cum_dividend_stock_price_yuan
        - spec.cash_dividend_per_share_yuan)
        / (1.0 + spec.bonus_and_transfer_shares_per_share);
    let adjusted_ex_dividend_conversion_price_yuan = ((spec.cum_dividend_conversion_price_yuan
        - spec.cash_dividend_per_share_yuan)
        / (1.0 + spec.bonus_and_transfer_shares_per_share))
        .max(0.01);
    let cum_conversion_shares_per_100_par = 100.0 / spec.cum_dividend_conversion_price_yuan;
    let ex_conversion_shares_per_100_par = 100.0 / adjusted_ex_dividend_conversion_price_yuan;
    let after_tax_dividend_per_share =
        spec.cash_dividend_per_share_yuan * (1.0 - spec.dividend_withholding_tax_rate);
    let convert_on_t_minus_1_cum_rights_proceeds_100 = cum_conversion_shares_per_100_par
        * ((1.0 + spec.bonus_and_transfer_shares_per_share)
            * theoretical_ex_dividend_stock_price_yuan
            * (1.0 - spec.t1_execution_slippage_ratio)
            + after_tax_dividend_per_share);
    let convert_on_record_date_t_trap_proceeds_100 = cum_conversion_shares_per_100_par
        * theoretical_ex_dividend_stock_price_yuan
        * (1.0 - spec.t1_execution_slippage_ratio);
    let convert_on_ex_date_t_plus_1_proceeds_100 = ex_conversion_shares_per_100_par
        * theoretical_ex_dividend_stock_price_yuan
        * (1.0 - spec.t1_execution_slippage_ratio);
    let record_date_t_conversion_dividend_trap_loss_100 = convert_on_ex_date_t_plus_1_proceeds_100
        .max(convert_on_t_minus_1_cum_rights_proceeds_100)
        - convert_on_record_date_t_trap_proceeds_100;
    let t_minus_1_vs_ex_date_tax_and_rounding_spread_100 =
        convert_on_ex_date_t_plus_1_proceeds_100 - convert_on_t_minus_1_cum_rights_proceeds_100;
    let t1_holiday_overnight_volatility_penalty_100 = spec.risk_aversion_gap_penalty_coeff
        * spec.daily_stock_volatility
        * (spec.calendar_days_between_t_and_t1_listing as f64).sqrt()
        * convert_on_ex_date_t_plus_1_proceeds_100;
    let risk_adjusted_optimal_conversion_proceeds_100 = (convert_on_ex_date_t_plus_1_proceeds_100
        .max(convert_on_t_minus_1_cum_rights_proceeds_100)
        - t1_holiday_overnight_volatility_penalty_100)
        .max(0.0);
    let is_record_date_t_conversion_strictly_dominated_trap =
        record_date_t_conversion_dividend_trap_loss_100 > 1e-6;
    let report = CbConversionSharesT1ListingCalendarAndHolidayExDividendTrapReport {
        theoretical_ex_dividend_stock_price_yuan,
        adjusted_ex_dividend_conversion_price_yuan,
        cum_conversion_shares_per_100_par,
        ex_conversion_shares_per_100_par,
        convert_on_t_minus_1_cum_rights_proceeds_100,
        convert_on_record_date_t_trap_proceeds_100,
        convert_on_ex_date_t_plus_1_proceeds_100,
        record_date_t_conversion_dividend_trap_loss_100,
        t_minus_1_vs_ex_date_tax_and_rounding_spread_100,
        t1_holiday_overnight_volatility_penalty_100,
        risk_adjusted_optimal_conversion_proceeds_100,
        is_record_date_t_conversion_strictly_dominated_trap,
    };
    if [
        report.theoretical_ex_dividend_stock_price_yuan,
        report.adjusted_ex_dividend_conversion_price_yuan,
        report.cum_conversion_shares_per_100_par,
        report.ex_conversion_shares_per_100_par,
        report.convert_on_t_minus_1_cum_rights_proceeds_100,
        report.convert_on_record_date_t_trap_proceeds_100,
        report.convert_on_ex_date_t_plus_1_proceeds_100,
        report.record_date_t_conversion_dividend_trap_loss_100,
        report.t_minus_1_vs_ex_date_tax_and_rounding_spread_100,
        report.t1_holiday_overnight_volatility_penalty_100,
        report.risk_adjusted_optimal_conversion_proceeds_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb conversion shares T+1 listing calendar and holiday ex-dividend trap report".into(),
        ));
    }
    Ok(report)
}

/// Supplied direct-custody and synthetic cross-border CB arbitrage cost scenarios.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingSpec {
    pub cb_notional_million_yuan: f64,
    pub cb_delta_hedge_ratio: f64,
    pub expected_gross_cb_gamma_and_carry_annual_rate: f64,
    pub annual_cb_coupon_yield_rate: f64,
    pub treaty_coupon_withholding_tax_rate: f64,
    pub onshore_stock_borrow_annual_fee_rate: f64,
    pub qfii_custody_and_clearing_annual_fee_rate: f64,
    pub usd_sofr_funding_annual_rate: f64,
    pub fx_cnh_usd_forward_points_annualized_carry_rate: f64,
    pub trs_onshore_broker_annual_financing_spread_rate: f64,
    pub trs_initial_margin_ratio: f64,
    pub trs_usd_margin_interest_rebate_rate: f64,
}

impl CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_delta_hedge_ratio: f64,
        expected_gross_cb_gamma_and_carry_annual_rate: f64,
        treaty_coupon_withholding_tax_rate: f64,
        onshore_stock_borrow_annual_fee_rate: f64,
        qfii_custody_and_clearing_annual_fee_rate: f64,
        usd_sofr_funding_annual_rate: f64,
        fx_cnh_usd_forward_points_annualized_carry_rate: f64,
        trs_onshore_broker_annual_financing_spread_rate: f64,
        trs_initial_margin_ratio: f64,
        trs_usd_margin_interest_rebate_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_notional_million_yuan =
            (ctx.contract.state.outstanding_principal * 0.15).clamp(5.0, 5_000.0);
        let annual_cb_coupon_yield_rate = ctx
            .contract
            .coupons
            .last()
            .and_then(|coupon| coupon.rate)
            .unwrap_or(0.015)
            .clamp(0.0, 0.08);
        Ok(Self {
            cb_notional_million_yuan,
            cb_delta_hedge_ratio,
            expected_gross_cb_gamma_and_carry_annual_rate,
            annual_cb_coupon_yield_rate,
            treaty_coupon_withholding_tax_rate,
            onshore_stock_borrow_annual_fee_rate,
            qfii_custody_and_clearing_annual_fee_rate,
            usd_sofr_funding_annual_rate,
            fx_cnh_usd_forward_points_annualized_carry_rate,
            trs_onshore_broker_annual_financing_spread_rate,
            trs_initial_margin_ratio,
            trs_usd_margin_interest_rebate_rate,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingReport {
    pub annual_withholding_tax_drag_rate: f64,
    pub annual_delta_hedge_borrow_cost_rate: f64,
    pub qfii_funded_all_in_annual_cost_rate: f64,
    pub qfii_fx_hedged_net_annual_return_on_notional: f64,
    pub trs_all_in_annual_cost_rate: f64,
    pub trs_net_annual_return_on_notional: f64,
    pub trs_posted_initial_margin_million_yuan_equiv: f64,
    pub trs_leveraged_return_on_margin_capital: f64,
    pub trs_vs_qfii_capital_efficiency_pickup_rate: f64,
    pub expected_annual_trs_net_profit_million_yuan: f64,
    pub is_cross_border_trs_capital_accretive_over_qfii: bool,
}

/// Compare supplied QFII custody/FX costs with a TRS funded on posted margin.
/// Tax, eligibility and financing parameters are scenarios, not regulatory determinations.
pub fn evaluate_cb_qfii_and_swap_connect_cross_border_total_return_swap_hedging(
    spec: &CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingSpec,
) -> Result<CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingReport, crate::errors::CcbError> {
    let domains = [
        (spec.cb_notional_million_yuan, 5.0, 10_000.0),
        (spec.cb_delta_hedge_ratio, 0.0, 1.0),
        (
            spec.expected_gross_cb_gamma_and_carry_annual_rate,
            -0.10,
            0.40,
        ),
        (spec.annual_cb_coupon_yield_rate, 0.0, 0.08),
        (spec.treaty_coupon_withholding_tax_rate, 0.0, 0.20),
        (spec.onshore_stock_borrow_annual_fee_rate, 0.0, 0.25),
        (spec.qfii_custody_and_clearing_annual_fee_rate, 0.0, 0.02),
        (spec.usd_sofr_funding_annual_rate, 0.0, 0.10),
        (
            spec.fx_cnh_usd_forward_points_annualized_carry_rate,
            -0.08,
            0.08,
        ),
        (
            spec.trs_onshore_broker_annual_financing_spread_rate,
            0.002,
            0.10,
        ),
        (spec.trs_initial_margin_ratio, 0.10, 0.50),
        (
            spec.trs_usd_margin_interest_rebate_rate,
            0.0,
            spec.usd_sofr_funding_annual_rate,
        ),
    ];
    if domains
        .iter()
        .any(|&(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-border CB hedge inputs are outside their finite domains".into(),
        ));
    }
    let annual_withholding_tax_drag_rate =
        spec.annual_cb_coupon_yield_rate * spec.treaty_coupon_withholding_tax_rate;
    let annual_delta_hedge_borrow_cost_rate =
        spec.cb_delta_hedge_ratio * spec.onshore_stock_borrow_annual_fee_rate;
    let qfii_funded_all_in_annual_cost_rate = spec.usd_sofr_funding_annual_rate
        - spec.fx_cnh_usd_forward_points_annualized_carry_rate
        + spec.qfii_custody_and_clearing_annual_fee_rate
        + annual_withholding_tax_drag_rate
        + annual_delta_hedge_borrow_cost_rate;
    let qfii_fx_hedged_net_annual_return_on_notional =
        spec.expected_gross_cb_gamma_and_carry_annual_rate - qfii_funded_all_in_annual_cost_rate;
    let trs_margin_funding_drag_rate = spec.trs_initial_margin_ratio
        * (spec.usd_sofr_funding_annual_rate - spec.trs_usd_margin_interest_rebate_rate);
    let trs_all_in_annual_cost_rate = spec.trs_onshore_broker_annual_financing_spread_rate
        + annual_withholding_tax_drag_rate
        + annual_delta_hedge_borrow_cost_rate
        + trs_margin_funding_drag_rate;
    let trs_net_annual_return_on_notional =
        spec.expected_gross_cb_gamma_and_carry_annual_rate - trs_all_in_annual_cost_rate;
    let trs_posted_initial_margin_million_yuan_equiv =
        spec.cb_notional_million_yuan * spec.trs_initial_margin_ratio;
    let trs_leveraged_return_on_margin_capital =
        trs_net_annual_return_on_notional / spec.trs_initial_margin_ratio;
    let trs_vs_qfii_capital_efficiency_pickup_rate =
        trs_leveraged_return_on_margin_capital - qfii_fx_hedged_net_annual_return_on_notional;
    let expected_annual_trs_net_profit_million_yuan =
        spec.cb_notional_million_yuan * trs_net_annual_return_on_notional;
    let is_cross_border_trs_capital_accretive_over_qfii = trs_leveraged_return_on_margin_capital
        > qfii_fx_hedged_net_annual_return_on_notional
        && trs_net_annual_return_on_notional > 0.0;
    let report = CbQFIIAndSwapConnectCrossBorderTotalReturnSwapHedgingReport {
        annual_withholding_tax_drag_rate,
        annual_delta_hedge_borrow_cost_rate,
        qfii_funded_all_in_annual_cost_rate,
        qfii_fx_hedged_net_annual_return_on_notional,
        trs_all_in_annual_cost_rate,
        trs_net_annual_return_on_notional,
        trs_posted_initial_margin_million_yuan_equiv,
        trs_leveraged_return_on_margin_capital,
        trs_vs_qfii_capital_efficiency_pickup_rate,
        expected_annual_trs_net_profit_million_yuan,
        is_cross_border_trs_capital_accretive_over_qfii,
    };
    if [
        report.annual_withholding_tax_drag_rate,
        report.annual_delta_hedge_borrow_cost_rate,
        report.qfii_funded_all_in_annual_cost_rate,
        report.qfii_fx_hedged_net_annual_return_on_notional,
        report.trs_all_in_annual_cost_rate,
        report.trs_net_annual_return_on_notional,
        report.trs_posted_initial_margin_million_yuan_equiv,
        report.trs_leveraged_return_on_margin_capital,
        report.trs_vs_qfii_capital_efficiency_pickup_rate,
        report.expected_annual_trs_net_profit_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "cross-border CB hedge result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// BSE/NEEQ liquidity and conditional transfer-board re-rating scenario.
/// Daily price limits and investor eligibility motivate the inputs, but are not
/// simulated as path-dependent trading constraints by this closed-form model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossListingBseAndNneeqTransferBoardConvertibleValuationSpec {
    pub pure_bond_floor_per_100: f64,
    pub pre_transfer_stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub remaining_maturity_years: f64,
    pub risk_free_rate: f64,
    pub bse_stock_annual_volatility: f64,
    pub bse_illiquidity_option_haircut_ratio: f64,
    pub transfer_board_approval_probability: f64,
    pub transfer_board_equity_valuation_rerating_multiple: f64,
    pub post_transfer_illiquidity_haircut_ratio: f64,
    pub bse_daily_turnover_million_yuan: f64,
    pub main_board_peer_daily_turnover_million_yuan: f64,
}

impl CbCrossListingBseAndNneeqTransferBoardConvertibleValuationSpec {
    /// Derive the floor, prices, maturity, zero rate and flat equity volatility.
    /// Use the established 30% volatility fallback when no surface is supplied.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        bse_illiquidity_option_haircut_ratio: f64,
        transfer_board_approval_probability: f64,
        transfer_board_equity_valuation_rerating_multiple: f64,
        post_transfer_illiquidity_haircut_ratio: f64,
        bse_daily_turnover_million_yuan: f64,
        main_board_peer_daily_turnover_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let pure_bond_floor_per_100 = bridge.engine_bond_floor_per_100.clamp(60.0, 130.0);
        let pre_transfer_stock_price_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let remaining_maturity_years = bridge.remaining_maturity_years.clamp(0.25, 6.0);
        let risk_free_rate = ctx
            .market
            .discount_view(crate::market::CurveExtrapolation::FlatForward)
            .zero_rate(remaining_maturity_years)?
            .clamp(0.005, 0.08);
        let bse_stock_annual_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.30, |surface| surface.flat_volatility)
            .clamp(0.10, 1.50);
        Ok(Self {
            pure_bond_floor_per_100,
            pre_transfer_stock_price_yuan,
            conversion_price_yuan,
            remaining_maturity_years,
            risk_free_rate,
            bse_stock_annual_volatility,
            bse_illiquidity_option_haircut_ratio,
            transfer_board_approval_probability,
            transfer_board_equity_valuation_rerating_multiple,
            post_transfer_illiquidity_haircut_ratio,
            bse_daily_turnover_million_yuan,
            main_board_peer_daily_turnover_million_yuan,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossListingBseAndNneeqTransferBoardConvertibleValuationReport {
    pub pre_transfer_conversion_parity_per_100: f64,
    pub post_transfer_expected_parity_per_100: f64,
    pub standalone_bse_unhaircut_option_value_per_100: f64,
    pub standalone_bse_liquidity_adjusted_cb_value_per_100: f64,
    pub post_transfer_conditional_cb_value_per_100: f64,
    pub probability_weighted_transfer_board_cb_value_per_100: f64,
    pub embedded_transfer_board_rerating_option_uplift_per_100: f64,
    pub bse_vs_main_board_turnover_ratio: f64,
    pub bse_illiquidity_discount_per_100: f64,
    pub effective_probability_weighted_equity_delta: f64,
    pub is_transfer_board_option_dominant_driver: bool,
}

/// Price the two parity-call states and their supplied approval-probability mix.
/// The reported delta is the specified state-weighted parity delta, without an
/// additional conversion-ratio or re-rating chain-rule multiplier.
pub fn evaluate_cb_cross_listing_bse_and_nneeq_transfer_board_convertible_valuation(
    spec: &CbCrossListingBseAndNneeqTransferBoardConvertibleValuationSpec,
) -> Result<CbCrossListingBseAndNneeqTransferBoardConvertibleValuationReport, crate::errors::CcbError>
{
    let domains = [
        (spec.pure_bond_floor_per_100, 50.0, 140.0),
        (spec.pre_transfer_stock_price_yuan, 1.0, 500.0),
        (spec.conversion_price_yuan, 1.0, 500.0),
        (spec.remaining_maturity_years, 0.10, 6.0),
        (spec.risk_free_rate, 0.0, 0.10),
        (spec.bse_stock_annual_volatility, 0.10, 1.50),
        (spec.bse_illiquidity_option_haircut_ratio, 0.02, 0.50),
        (spec.transfer_board_approval_probability, 0.0, 1.0),
        (
            spec.transfer_board_equity_valuation_rerating_multiple,
            1.0,
            3.0,
        ),
        (
            spec.post_transfer_illiquidity_haircut_ratio,
            0.0,
            spec.bse_illiquidity_option_haircut_ratio,
        ),
        (spec.bse_daily_turnover_million_yuan, 0.5, 5_000.0),
        (
            spec.main_board_peer_daily_turnover_million_yuan,
            spec.bse_daily_turnover_million_yuan,
            50_000.0,
        ),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB BSE/NEEQ transfer-board convertible valuation specification".into(),
        ));
    }
    let conversion_ratio = 100.0 / spec.conversion_price_yuan;
    let pre_transfer_conversion_parity_per_100 =
        conversion_ratio * spec.pre_transfer_stock_price_yuan;
    let post_transfer_stock_price_yuan =
        spec.pre_transfer_stock_price_yuan * spec.transfer_board_equity_valuation_rerating_multiple;
    let post_transfer_expected_parity_per_100 = conversion_ratio * post_transfer_stock_price_yuan;
    let t = spec.remaining_maturity_years;
    let sigma = spec.bse_stock_annual_volatility;
    let width = sigma * t.sqrt();
    let d1 = |parity: f64| {
        ((parity / spec.pure_bond_floor_per_100).ln()
            + (spec.risk_free_rate + 0.5 * sigma * sigma) * t)
            / width
    };
    let call = |parity: f64| {
        (parity * ql_math::norm_cdf(d1(parity))
            - spec.pure_bond_floor_per_100
                * (-spec.risk_free_rate * t).exp()
                * ql_math::norm_cdf(d1(parity) - width))
        .max(0.0)
    };
    let standalone_bse_unhaircut_option_value_per_100 =
        call(pre_transfer_conversion_parity_per_100);
    let bse_illiquidity_discount_per_100 =
        standalone_bse_unhaircut_option_value_per_100 * spec.bse_illiquidity_option_haircut_ratio;
    let standalone_bse_liquidity_adjusted_cb_value_per_100 = spec.pure_bond_floor_per_100
        + standalone_bse_unhaircut_option_value_per_100
            * (1.0 - spec.bse_illiquidity_option_haircut_ratio);
    let post_transfer_option_value_per_100 = call(post_transfer_expected_parity_per_100)
        * (1.0 - spec.post_transfer_illiquidity_haircut_ratio);
    let post_transfer_conditional_cb_value_per_100 =
        spec.pure_bond_floor_per_100 + post_transfer_option_value_per_100;
    let probability_weighted_transfer_board_cb_value_per_100 = (1.0
        - spec.transfer_board_approval_probability)
        * standalone_bse_liquidity_adjusted_cb_value_per_100
        + spec.transfer_board_approval_probability * post_transfer_conditional_cb_value_per_100;
    let embedded_transfer_board_rerating_option_uplift_per_100 =
        (probability_weighted_transfer_board_cb_value_per_100
            - standalone_bse_liquidity_adjusted_cb_value_per_100)
            .max(0.0);
    let bse_vs_main_board_turnover_ratio =
        spec.bse_daily_turnover_million_yuan / spec.main_board_peer_daily_turnover_million_yuan;
    let delta_bse = (1.0 - spec.bse_illiquidity_option_haircut_ratio)
        * ql_math::norm_cdf(d1(pre_transfer_conversion_parity_per_100));
    let delta_post = (1.0 - spec.post_transfer_illiquidity_haircut_ratio)
        * ql_math::norm_cdf(d1(post_transfer_expected_parity_per_100));
    let effective_probability_weighted_equity_delta =
        (1.0 - spec.transfer_board_approval_probability) * delta_bse
            + spec.transfer_board_approval_probability * delta_post;
    let is_transfer_board_option_dominant_driver =
        embedded_transfer_board_rerating_option_uplift_per_100 > bse_illiquidity_discount_per_100;
    let report = CbCrossListingBseAndNneeqTransferBoardConvertibleValuationReport {
        pre_transfer_conversion_parity_per_100,
        post_transfer_expected_parity_per_100,
        standalone_bse_unhaircut_option_value_per_100,
        standalone_bse_liquidity_adjusted_cb_value_per_100,
        post_transfer_conditional_cb_value_per_100,
        probability_weighted_transfer_board_cb_value_per_100,
        embedded_transfer_board_rerating_option_uplift_per_100,
        bse_vs_main_board_turnover_ratio,
        bse_illiquidity_discount_per_100,
        effective_probability_weighted_equity_delta,
        is_transfer_board_option_dominant_driver,
    };
    if [
        report.pre_transfer_conversion_parity_per_100,
        report.post_transfer_expected_parity_per_100,
        report.standalone_bse_unhaircut_option_value_per_100,
        report.standalone_bse_liquidity_adjusted_cb_value_per_100,
        report.post_transfer_conditional_cb_value_per_100,
        report.probability_weighted_transfer_board_cb_value_per_100,
        report.embedded_transfer_board_rerating_option_uplift_per_100,
        report.bse_vs_main_board_turnover_ratio,
        report.bse_illiquidity_discount_per_100,
        report.effective_probability_weighted_equity_delta,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB BSE/NEEQ transfer-board convertible valuation result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Supplied maturity cash-settlement and conversion-only-window scenario.
/// Window length, tax convention and cash lag are explicit, not calendar rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementSpec {
    pub gross_maturity_redemption_price_per_100: f64,
    pub final_year_stated_coupon_per_100: f64,
    pub last_trading_day_clean_quote_per_100: f64,
    pub last_trading_day_accrued_interest_per_100: f64,
    pub stock_price_on_last_trading_day_yuan: f64,
    pub conversion_price_yuan: f64,
    pub stock_annual_volatility: f64,
    pub conversion_only_window_trading_days: usize,
    pub csdc_cash_settlement_lag_calendar_days: usize,
    pub annual_money_market_funding_rate: f64,
    pub is_taxed_on_full_redemption_premium_above_par: bool,
}

impl CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementSpec {
    /// Bridge clean quote, accrual, spot, conversion price and flat volatility
    /// (30% when the market snapshot has no equity surface).
    /// Redemption, withholding and settlement assumptions remain caller-supplied.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        gross_maturity_redemption_price_per_100: f64,
        final_year_stated_coupon_per_100: f64,
        conversion_only_window_trading_days: usize,
        csdc_cash_settlement_lag_calendar_days: usize,
        annual_money_market_funding_rate: f64,
        is_taxed_on_full_redemption_premium_above_par: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let last_trading_day_clean_quote_per_100 =
            bridge.effective_clean_price_per_100.clamp(95.0, 150.0);
        let last_trading_day_accrued_interest_per_100 =
            bridge.accrued_interest_per_100.clamp(0.0, 5.0);
        let stock_price_on_last_trading_day_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let stock_annual_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map(|surface| surface.flat_volatility)
            .unwrap_or(0.30)
            .clamp(0.10, 1.50);
        Ok(Self {
            gross_maturity_redemption_price_per_100,
            final_year_stated_coupon_per_100,
            last_trading_day_clean_quote_per_100,
            last_trading_day_accrued_interest_per_100,
            stock_price_on_last_trading_day_yuan,
            conversion_price_yuan,
            stock_annual_volatility,
            conversion_only_window_trading_days,
            csdc_cash_settlement_lag_calendar_days,
            annual_money_market_funding_rate,
            is_taxed_on_full_redemption_premium_above_par,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementReport {
    pub last_trading_day_dirty_quote_per_100: f64,
    pub retail_withholding_tax_per_100: f64,
    pub retail_net_maturity_cash_payout_per_100: f64,
    pub institutional_gross_maturity_cash_payout_per_100: f64,
    pub institutional_funding_lag_cost_per_100: f64,
    pub conversion_parity_on_last_trading_day_per_100: f64,
    pub embedded_3day_conversion_window_call_option_per_100: f64,
    pub institutional_total_hold_to_maturity_value_per_100: f64,
    pub institutional_arbitrage_spread_over_last_dirty_quote_per_100: f64,
    pub retail_sell_on_last_trading_day_advantage_per_100: f64,
    pub should_retail_exit_before_t_minus_3_trading_stop: bool,
}

/// Compare dirty proceeds with the supplied hold-value proxy. Both investor
/// classes use the same gross-redemption-strike European call and funding cost;
/// the retail difference is withholding, not an independently optimized option.
pub fn evaluate_cb_maturity_principal_and_final_coupon_t_minus_3_delisting_settlement(
    spec: &CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementSpec,
) -> Result<
    CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementReport,
    crate::errors::CcbError,
> {
    let domains = [
        (spec.gross_maturity_redemption_price_per_100, 103.0, 130.0),
        (spec.final_year_stated_coupon_per_100, 1.0, 6.0),
        (spec.last_trading_day_clean_quote_per_100, 95.0, 150.0),
        (spec.last_trading_day_accrued_interest_per_100, 0.0, 5.0),
        (spec.stock_price_on_last_trading_day_yuan, 1.0, 500.0),
        (spec.conversion_price_yuan, 1.0, 500.0),
        (spec.stock_annual_volatility, 0.10, 1.50),
        (spec.annual_money_market_funding_rate, 0.005, 0.10),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
        || spec.final_year_stated_coupon_per_100
            > spec.gross_maturity_redemption_price_per_100 - 100.0
        || !(1..=5).contains(&spec.conversion_only_window_trading_days)
        || !(1..=10).contains(&spec.csdc_cash_settlement_lag_calendar_days)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB maturity principal and final coupon settlement specification".into(),
        ));
    }
    let last_trading_day_dirty_quote_per_100 =
        spec.last_trading_day_clean_quote_per_100 + spec.last_trading_day_accrued_interest_per_100;
    let taxable_base_per_100 = if spec.is_taxed_on_full_redemption_premium_above_par {
        (spec.gross_maturity_redemption_price_per_100 - 100.0).max(0.0)
    } else {
        spec.final_year_stated_coupon_per_100
    };
    let retail_withholding_tax_per_100 = 0.20 * taxable_base_per_100;
    let retail_net_maturity_cash_payout_per_100 =
        spec.gross_maturity_redemption_price_per_100 - retail_withholding_tax_per_100;
    let institutional_gross_maturity_cash_payout_per_100 =
        spec.gross_maturity_redemption_price_per_100;
    let institutional_funding_lag_cost_per_100 = last_trading_day_dirty_quote_per_100
        * spec.annual_money_market_funding_rate
        * (spec.csdc_cash_settlement_lag_calendar_days as f64 / 365.0);
    let conversion_parity_on_last_trading_day_per_100 =
        (100.0 / spec.conversion_price_yuan) * spec.stock_price_on_last_trading_day_yuan;
    let tau = spec.conversion_only_window_trading_days as f64 / 242.0;
    let r = spec.annual_money_market_funding_rate;
    let sigma = spec.stock_annual_volatility;
    let sigma_sqrt_tau = sigma * tau.sqrt();
    let parity = conversion_parity_on_last_trading_day_per_100;
    let strike = spec.gross_maturity_redemption_price_per_100;
    let d1 = ((parity / strike).ln() + (r + 0.5 * sigma * sigma) * tau) / sigma_sqrt_tau;
    let d2 = d1 - sigma_sqrt_tau;
    let embedded_3day_conversion_window_call_option_per_100 = (parity * ql_math::norm_cdf(d1)
        - strike * (-r * tau).exp() * ql_math::norm_cdf(d2))
    .max(0.0);
    let institutional_total_hold_to_maturity_value_per_100 =
        institutional_gross_maturity_cash_payout_per_100 - institutional_funding_lag_cost_per_100
            + embedded_3day_conversion_window_call_option_per_100;
    let institutional_arbitrage_spread_over_last_dirty_quote_per_100 =
        institutional_total_hold_to_maturity_value_per_100 - last_trading_day_dirty_quote_per_100;
    let retail_hold_value_per_100 = retail_net_maturity_cash_payout_per_100
        - institutional_funding_lag_cost_per_100
        + embedded_3day_conversion_window_call_option_per_100;
    let retail_sell_on_last_trading_day_advantage_per_100 =
        last_trading_day_dirty_quote_per_100 - retail_hold_value_per_100;
    let should_retail_exit_before_t_minus_3_trading_stop =
        retail_sell_on_last_trading_day_advantage_per_100 > 0.0;
    let report = CbMaturityPrincipalAndFinalCouponTMinus3DelistingSettlementReport {
        last_trading_day_dirty_quote_per_100,
        retail_withholding_tax_per_100,
        retail_net_maturity_cash_payout_per_100,
        institutional_gross_maturity_cash_payout_per_100,
        institutional_funding_lag_cost_per_100,
        conversion_parity_on_last_trading_day_per_100,
        embedded_3day_conversion_window_call_option_per_100,
        institutional_total_hold_to_maturity_value_per_100,
        institutional_arbitrage_spread_over_last_dirty_quote_per_100,
        retail_sell_on_last_trading_day_advantage_per_100,
        should_retail_exit_before_t_minus_3_trading_stop,
    };
    if [
        report.last_trading_day_dirty_quote_per_100,
        report.retail_withholding_tax_per_100,
        report.retail_net_maturity_cash_payout_per_100,
        report.institutional_gross_maturity_cash_payout_per_100,
        report.institutional_funding_lag_cost_per_100,
        report.conversion_parity_on_last_trading_day_per_100,
        report.embedded_3day_conversion_window_call_option_per_100,
        report.institutional_total_hold_to_maturity_value_per_100,
        report.institutional_arbitrage_spread_over_last_dirty_quote_per_100,
        report.retail_sell_on_last_trading_day_advantage_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB maturity principal and final coupon settlement result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Institutional inquiry and strategic-lockup scenario. Clearing compression
/// and illiquidity coefficients are supplied proxies, not calibrated rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStarMarketInstitutionalInquiryBookbuildingAndStrategicLockupAllocationSpec {
    pub total_offering_par_million_yuan: f64,
    pub strategic_investor_tranche_share: f64,
    pub bookbuilding_oversubscription_multiple: f64,
    pub inquiry_floor_ytm_annual: f64,
    pub inquiry_ceiling_ytm_annual: f64,
    pub initial_conversion_parity_per_100: f64,
    pub peer_unrestricted_fair_cb_price_per_100: f64,
    pub strategic_lockup_months: f64,
    pub underlying_stock_annual_volatility: f64,
    pub institutional_funding_cost_annual: f64,
}

impl CbStarMarketInstitutionalInquiryBookbuildingAndStrategicLockupAllocationSpec {
    /// Bridge bounded parity, dirty value, volatility and a funding-rate proxy.
    /// Offering size, tranche, inquiry range, demand and lockup are illustrative
    /// defaults, not inferred issuance terms or a market-wide peer valuation.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let risk_free_rate = ctx
            .market
            .discount_view(crate::market::CurveExtrapolation::FlatForward)
            .zero_rate(1.0)?;
        let spec = Self {
            total_offering_par_million_yuan: 1_000.0,
            strategic_investor_tranche_share: 0.20,
            bookbuilding_oversubscription_multiple: 5.0,
            inquiry_floor_ytm_annual: 0.01,
            inquiry_ceiling_ytm_annual: 0.03,
            initial_conversion_parity_per_100: bridge.parity_per_100.clamp(50.0, 160.0),
            peer_unrestricted_fair_cb_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(85.0, 200.0),
            strategic_lockup_months: 12.0,
            underlying_stock_annual_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility.clamp(0.10, 1.20)),
            institutional_funding_cost_annual: (risk_free_rate + 0.015).clamp(0.01, 0.12),
        };
        let _ =
            evaluate_cb_star_market_institutional_inquiry_bookbuilding_and_strategic_lockup_allocation(
                &spec,
            )?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStarMarketInstitutionalInquiryBookbuildingAndStrategicLockupAllocationReport {
    pub strategic_tranche_par_million_yuan: f64,
    pub marginal_clearing_ytm_annual: f64,
    pub coupon_saving_vs_ceiling_bps: f64,
    pub lockup_horizon_years: f64,
    pub strategic_lockup_illiquidity_discount_per_100: f64,
    pub lockup_adjusted_economic_value_per_100: f64,
    pub lockup_period_net_carry_per_100: f64,
    pub expected_strategic_investor_net_return_pct: f64,
    pub is_strategic_allocation_positive_ev: bool,
}

/// Compute marginal YTM and the supplied lockup/carry proxy. Initial parity is
/// validated context; the return field is a fraction despite its historical name.
pub fn evaluate_cb_star_market_institutional_inquiry_bookbuilding_and_strategic_lockup_allocation(
    spec: &CbStarMarketInstitutionalInquiryBookbuildingAndStrategicLockupAllocationSpec,
) -> Result<
    CbStarMarketInstitutionalInquiryBookbuildingAndStrategicLockupAllocationReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB STAR market institutional inquiry bookbuilding input is invalid".into(),
        )
    };
    let valid = [
        spec.total_offering_par_million_yuan,
        spec.strategic_investor_tranche_share,
        spec.bookbuilding_oversubscription_multiple,
        spec.inquiry_floor_ytm_annual,
        spec.inquiry_ceiling_ytm_annual,
        spec.initial_conversion_parity_per_100,
        spec.peer_unrestricted_fair_cb_price_per_100,
        spec.strategic_lockup_months,
        spec.underlying_stock_annual_volatility,
        spec.institutional_funding_cost_annual,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (50.0..=30_000.0).contains(&spec.total_offering_par_million_yuan)
        && (0.05..=0.80).contains(&spec.strategic_investor_tranche_share)
        && (0.5..=200.0).contains(&spec.bookbuilding_oversubscription_multiple)
        && (0.001..=0.06).contains(&spec.inquiry_floor_ytm_annual)
        && (spec.inquiry_floor_ytm_annual..=0.08).contains(&spec.inquiry_ceiling_ytm_annual)
        && (50.0..=160.0).contains(&spec.initial_conversion_parity_per_100)
        && (85.0..=200.0).contains(&spec.peer_unrestricted_fair_cb_price_per_100)
        && (3.0..=36.0).contains(&spec.strategic_lockup_months)
        && (0.10..=1.20).contains(&spec.underlying_stock_annual_volatility)
        && (0.01..=0.12).contains(&spec.institutional_funding_cost_annual);
    if !valid {
        return Err(invalid());
    }

    let strategic_tranche_par_million_yuan =
        spec.total_offering_par_million_yuan * spec.strategic_investor_tranche_share;
    let compression_weight = (1.0
        - (-0.35 * (spec.bookbuilding_oversubscription_multiple - 1.0).max(0.0)).exp())
    .clamp(0.0, 1.0);
    let marginal_clearing_ytm_annual = spec.inquiry_ceiling_ytm_annual
        - compression_weight * (spec.inquiry_ceiling_ytm_annual - spec.inquiry_floor_ytm_annual);
    let coupon_saving_vs_ceiling_bps =
        10_000.0 * (spec.inquiry_ceiling_ytm_annual - marginal_clearing_ytm_annual);

    let lockup_horizon_years = spec.strategic_lockup_months / 12.0;
    let time_value_over_par = (spec.peer_unrestricted_fair_cb_price_per_100 - 100.0).max(0.0);
    let strategic_lockup_illiquidity_discount_per_100 = time_value_over_par
        * (1.0
            - (-0.40 * spec.underlying_stock_annual_volatility * lockup_horizon_years.sqrt())
                .exp());
    let lockup_adjusted_economic_value_per_100 = spec.peer_unrestricted_fair_cb_price_per_100
        - strategic_lockup_illiquidity_discount_per_100;
    let lockup_period_net_carry_per_100 = 100.0
        * (marginal_clearing_ytm_annual - spec.institutional_funding_cost_annual)
        * lockup_horizon_years;
    let expected_strategic_investor_net_return_pct =
        (lockup_adjusted_economic_value_per_100 - 100.0 + lockup_period_net_carry_per_100) / 100.0;
    let is_strategic_allocation_positive_ev = spec.bookbuilding_oversubscription_multiple >= 1.0
        && expected_strategic_investor_net_return_pct > 0.02;

    let report = CbStarMarketInstitutionalInquiryBookbuildingAndStrategicLockupAllocationReport {
        strategic_tranche_par_million_yuan,
        marginal_clearing_ytm_annual,
        coupon_saving_vs_ceiling_bps,
        lockup_horizon_years,
        strategic_lockup_illiquidity_discount_per_100,
        lockup_adjusted_economic_value_per_100,
        lockup_period_net_carry_per_100,
        expected_strategic_investor_net_return_pct,
        is_strategic_allocation_positive_ev,
    };
    if ![
        report.strategic_tranche_par_million_yuan,
        report.marginal_clearing_ytm_annual,
        report.coupon_saving_vs_ceiling_bps,
        report.lockup_horizon_years,
        report.strategic_lockup_illiquidity_discount_per_100,
        report.lockup_adjusted_economic_value_per_100,
        report.lockup_period_net_carry_per_100,
        report.expected_strategic_investor_net_return_pct,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Single-issue concentration and parametric desk-risk scenario. The cap and
/// capital-charge coefficients are supplied conventions, not a regulatory opinion.
/// Net capital is validated context; this proxy imposes no net-capital ratio cap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSponsorUnderwriterMarketMakingInventoryLimitAndProprietaryVarCapSpec {
    pub broker_net_capital_million_yuan: f64,
    pub broker_held_cb_par_million_yuan: f64,
    pub total_issue_outstanding_par_million_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub regulatory_single_issue_holding_cap_ratio: f64,
    pub cb_daily_return_volatility: f64,
    pub desk_ten_day_99pct_var_limit_million_yuan: f64,
    pub csrc_specific_risk_capital_charge_rate: f64,
    pub concentration_breach_penalty_capital_multiplier: f64,
    pub secondary_market_daily_turnover_million_yuan: f64,
}

impl CbSponsorUnderwriterMarketMakingInventoryLimitAndProprietaryVarCapSpec {
    /// Bridge the effective dirty quote and a bounded equity-to-CB volatility
    /// proxy. Aggregate capital, inventory, limits and turnover remain explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        broker_net_capital_million_yuan: f64,
        broker_held_cb_par_million_yuan: f64,
        total_issue_outstanding_par_million_yuan: f64,
        regulatory_single_issue_holding_cap_ratio: f64,
        desk_ten_day_99pct_var_limit_million_yuan: f64,
        csrc_specific_risk_capital_charge_rate: f64,
        concentration_breach_penalty_capital_multiplier: f64,
        secondary_market_daily_turnover_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let annual_vol = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.28, |s| s.flat_volatility.clamp(0.08, 1.20));
        let candidate = Self {
            broker_net_capital_million_yuan,
            broker_held_cb_par_million_yuan,
            total_issue_outstanding_par_million_yuan,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            regulatory_single_issue_holding_cap_ratio,
            cb_daily_return_volatility: (annual_vol * 0.55 / 242.0_f64.sqrt()).clamp(0.003, 0.08),
            desk_ten_day_99pct_var_limit_million_yuan,
            csrc_specific_risk_capital_charge_rate,
            concentration_breach_penalty_capital_multiplier,
            secondary_market_daily_turnover_million_yuan,
        };
        let _ =
            evaluate_cb_sponsor_underwriter_market_making_inventory_limit_and_proprietary_var_cap(
                &candidate,
            )?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSponsorUnderwriterMarketMakingInventoryLimitAndProprietaryVarCapReport {
    pub broker_cb_market_value_million_yuan: f64,
    pub single_issue_par_concentration_ratio: f64,
    pub breaches_single_issue_concentration_redline: bool,
    pub ten_day_99pct_parametric_var_million_yuan: f64,
    pub breaches_desk_var_limit: bool,
    pub effective_regulatory_risk_capital_deduction_million_yuan: f64,
    pub mandatory_par_reduction_to_comply_million_yuan: f64,
    pub forced_de_risking_liquidation_to_adv_ratio: f64,
    pub requires_immediate_quarter_end_inventory_shedding: bool,
}

/// Apply strict concentration/VaR breaches and the tighter of both inventory
/// ceilings. Shedding is a breach flag, not a calendar-aware execution forecast.
pub fn evaluate_cb_sponsor_underwriter_market_making_inventory_limit_and_proprietary_var_cap(
    spec: &CbSponsorUnderwriterMarketMakingInventoryLimitAndProprietaryVarCapSpec,
) -> Result<
    CbSponsorUnderwriterMarketMakingInventoryLimitAndProprietaryVarCapReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB sponsor underwriter market-making inventory limit and VaR cap input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.broker_net_capital_million_yuan,
        spec.broker_held_cb_par_million_yuan,
        spec.total_issue_outstanding_par_million_yuan,
        spec.current_cb_dirty_price_per_100,
        spec.regulatory_single_issue_holding_cap_ratio,
        spec.cb_daily_return_volatility,
        spec.desk_ten_day_99pct_var_limit_million_yuan,
        spec.csrc_specific_risk_capital_charge_rate,
        spec.concentration_breach_penalty_capital_multiplier,
        spec.secondary_market_daily_turnover_million_yuan,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (1_000.0..=500_000.0).contains(&spec.broker_net_capital_million_yuan)
        && (1.0..=10_000.0).contains(&spec.broker_held_cb_par_million_yuan)
        && (spec.broker_held_cb_par_million_yuan..=50_000.0)
            .contains(&spec.total_issue_outstanding_par_million_yuan)
        && (60.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (0.05..=0.35).contains(&spec.regulatory_single_issue_holding_cap_ratio)
        && (0.002..=0.10).contains(&spec.cb_daily_return_volatility)
        && (1.0..=5_000.0).contains(&spec.desk_ten_day_99pct_var_limit_million_yuan)
        && (0.02..=0.50).contains(&spec.csrc_specific_risk_capital_charge_rate)
        && (1.10..=3.00).contains(&spec.concentration_breach_penalty_capital_multiplier)
        && (1.0..=20_000.0).contains(&spec.secondary_market_daily_turnover_million_yuan);
    if !valid {
        return Err(invalid());
    }

    let broker_cb_market_value_million_yuan =
        spec.broker_held_cb_par_million_yuan * (spec.current_cb_dirty_price_per_100 / 100.0);
    let single_issue_par_concentration_ratio =
        spec.broker_held_cb_par_million_yuan / spec.total_issue_outstanding_par_million_yuan;
    let breaches_single_issue_concentration_redline =
        single_issue_par_concentration_ratio > spec.regulatory_single_issue_holding_cap_ratio;

    let z_99_ten_day = 2.3263478740408408 * 10.0_f64.sqrt();
    let ten_day_99pct_parametric_var_million_yuan =
        broker_cb_market_value_million_yuan * spec.cb_daily_return_volatility * z_99_ten_day;
    let breaches_desk_var_limit =
        ten_day_99pct_parametric_var_million_yuan > spec.desk_ten_day_99pct_var_limit_million_yuan;

    let penalty_mult = if breaches_single_issue_concentration_redline {
        spec.concentration_breach_penalty_capital_multiplier
    } else {
        1.0
    };
    let effective_regulatory_risk_capital_deduction_million_yuan =
        broker_cb_market_value_million_yuan
            * spec.csrc_specific_risk_capital_charge_rate
            * penalty_mult;

    let max_par_by_concentration = spec.total_issue_outstanding_par_million_yuan
        * spec.regulatory_single_issue_holding_cap_ratio;
    let max_mv_by_var = spec.desk_ten_day_99pct_var_limit_million_yuan
        / (spec.cb_daily_return_volatility * z_99_ten_day);
    let max_par_by_var = max_mv_by_var / (spec.current_cb_dirty_price_per_100 / 100.0);
    let compliant_max_par = max_par_by_concentration.min(max_par_by_var);

    let mandatory_par_reduction_to_comply_million_yuan =
        (spec.broker_held_cb_par_million_yuan - compliant_max_par).max(0.0);
    let forced_liquidation_mv_million_yuan = mandatory_par_reduction_to_comply_million_yuan
        * (spec.current_cb_dirty_price_per_100 / 100.0);
    let forced_de_risking_liquidation_to_adv_ratio =
        forced_liquidation_mv_million_yuan / spec.secondary_market_daily_turnover_million_yuan;
    let requires_immediate_quarter_end_inventory_shedding =
        breaches_single_issue_concentration_redline || breaches_desk_var_limit;

    let report = CbSponsorUnderwriterMarketMakingInventoryLimitAndProprietaryVarCapReport {
        broker_cb_market_value_million_yuan,
        single_issue_par_concentration_ratio,
        breaches_single_issue_concentration_redline,
        ten_day_99pct_parametric_var_million_yuan,
        breaches_desk_var_limit,
        effective_regulatory_risk_capital_deduction_million_yuan,
        mandatory_par_reduction_to_comply_million_yuan,
        forced_de_risking_liquidation_to_adv_ratio,
        requires_immediate_quarter_end_inventory_shedding,
    };
    if ![
        report.broker_cb_market_value_million_yuan,
        report.single_issue_par_concentration_ratio,
        report.ten_day_99pct_parametric_var_million_yuan,
        report.effective_regulatory_risk_capital_deduction_million_yuan,
        report.mandatory_par_reduction_to_comply_million_yuan,
        report.forced_de_risking_liquidation_to_adv_ratio,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// CCS/CDS-stripped offshore-versus-onshore scenario, with prices and parity per
/// 100 par. Yields and spreads are annual decimals; the floor is a bounded proxy,
/// not a cash-flow-replicating cross-currency swap valuation.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParitySpec {
    pub onshore_rmb_cb_dirty_price_per_100: f64,
    pub onshore_rmb_cb_pure_bond_floor_per_100: f64,
    pub onshore_rmb_cb_parity_per_100: f64,
    pub offshore_euro_cb_dirty_price_per_100: f64,
    pub offshore_euro_cb_parity_per_100: f64,
    pub offshore_foreign_currency_ytm_annual: f64,
    pub ccs_fx_hedging_basis_pickup_annual: f64,
    pub offshore_issuer_cds_spread_annual: f64,
    pub onshore_funding_benchmark_yield_annual: f64,
    pub remaining_maturity_years: f64,
    pub cross_border_qdii_or_trs_channel_cost_annual: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParityReport {
    pub fx_hedged_rmb_equivalent_offshore_ytm_annual: f64,
    pub cds_stripped_synthetic_asset_swap_spread_bps: f64,
    pub offshore_ccs_hedged_synthetic_bond_floor_per_100: f64,
    pub onshore_implied_embedded_option_cost_per_100: f64,
    pub offshore_implied_embedded_option_cost_per_100: f64,
    pub parity_normalized_option_cheapness_edge_per_100: f64,
    pub net_cross_border_synthetic_arbitrage_carry_bps: f64,
    pub is_offshore_euro_cb_synthetically_cheaper: bool,
}

/// Compare nonnegative option-cost residuals after parity normalization. Positive
/// modeled carry is not guaranteed arbitrage or evidence of channel eligibility.
pub fn evaluate_cb_convertible_bond_cross_currency_swap_and_offshore_euro_cb_synthetic_parity(
    spec: &CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParitySpec,
) -> Result<
    CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParityReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB cross-currency swap and offshore Euro-CB synthetic parity input is invalid".into(),
        )
    };
    let valid = [
        spec.onshore_rmb_cb_dirty_price_per_100,
        spec.onshore_rmb_cb_pure_bond_floor_per_100,
        spec.onshore_rmb_cb_parity_per_100,
        spec.offshore_euro_cb_dirty_price_per_100,
        spec.offshore_euro_cb_parity_per_100,
        spec.offshore_foreign_currency_ytm_annual,
        spec.ccs_fx_hedging_basis_pickup_annual,
        spec.offshore_issuer_cds_spread_annual,
        spec.onshore_funding_benchmark_yield_annual,
        spec.remaining_maturity_years,
        spec.cross_border_qdii_or_trs_channel_cost_annual,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (70.0..=300.0).contains(&spec.onshore_rmb_cb_dirty_price_per_100)
        && (60.0..=130.0).contains(&spec.onshore_rmb_cb_pure_bond_floor_per_100)
        && (30.0..=280.0).contains(&spec.onshore_rmb_cb_parity_per_100)
        && (60.0..=280.0).contains(&spec.offshore_euro_cb_dirty_price_per_100)
        && (30.0..=280.0).contains(&spec.offshore_euro_cb_parity_per_100)
        && (-0.05..=0.25).contains(&spec.offshore_foreign_currency_ytm_annual)
        && (-0.08..=0.08).contains(&spec.ccs_fx_hedging_basis_pickup_annual)
        && (0.002..=0.15).contains(&spec.offshore_issuer_cds_spread_annual)
        && (0.01..=0.08).contains(&spec.onshore_funding_benchmark_yield_annual)
        && (0.25..=6.0).contains(&spec.remaining_maturity_years)
        && (0.0..=0.06).contains(&spec.cross_border_qdii_or_trs_channel_cost_annual);
    if !valid {
        return Err(invalid());
    }

    let fx_hedged_rmb_equivalent_offshore_ytm_annual =
        spec.offshore_foreign_currency_ytm_annual + spec.ccs_fx_hedging_basis_pickup_annual;
    let cds_stripped_synthetic_asset_swap_spread_bps = 10_000.0
        * (fx_hedged_rmb_equivalent_offshore_ytm_annual
            - spec.offshore_issuer_cds_spread_annual
            - spec.onshore_funding_benchmark_yield_annual
            - spec.cross_border_qdii_or_trs_channel_cost_annual);

    let effective_offshore_discount_rate = (spec.onshore_funding_benchmark_yield_annual
        + spec.offshore_issuer_cds_spread_annual
        - spec.ccs_fx_hedging_basis_pickup_annual)
        .max(0.001);
    let offshore_ccs_hedged_synthetic_bond_floor_per_100 = 100.0
        * (-(effective_offshore_discount_rate
            - spec.offshore_foreign_currency_ytm_annual.max(0.0))
            * spec.remaining_maturity_years)
            .exp()
            .clamp(0.55, 1.25);

    let onshore_implied_embedded_option_cost_per_100 = (spec.onshore_rmb_cb_dirty_price_per_100
        - spec.onshore_rmb_cb_pure_bond_floor_per_100)
        .max(0.0);
    let offshore_implied_embedded_option_cost_per_100 = (spec.offshore_euro_cb_dirty_price_per_100
        - offshore_ccs_hedged_synthetic_bond_floor_per_100)
        .max(0.0);

    let onshore_option_to_parity =
        onshore_implied_embedded_option_cost_per_100 / spec.onshore_rmb_cb_parity_per_100;
    let offshore_option_to_parity =
        offshore_implied_embedded_option_cost_per_100 / spec.offshore_euro_cb_parity_per_100;
    let parity_normalized_option_cheapness_edge_per_100 =
        100.0 * (onshore_option_to_parity - offshore_option_to_parity);

    let net_cross_border_synthetic_arbitrage_carry_bps =
        cds_stripped_synthetic_asset_swap_spread_bps
            + (parity_normalized_option_cheapness_edge_per_100 / spec.remaining_maturity_years)
                * 100.0;
    let is_offshore_euro_cb_synthetically_cheaper = parity_normalized_option_cheapness_edge_per_100
        > 0.0
        && net_cross_border_synthetic_arbitrage_carry_bps > 25.0;

    let report = CbConvertibleBondCrossCurrencySwapAndOffshoreEuroCbSyntheticParityReport {
        fx_hedged_rmb_equivalent_offshore_ytm_annual,
        cds_stripped_synthetic_asset_swap_spread_bps,
        offshore_ccs_hedged_synthetic_bond_floor_per_100,
        onshore_implied_embedded_option_cost_per_100,
        offshore_implied_embedded_option_cost_per_100,
        parity_normalized_option_cheapness_edge_per_100,
        net_cross_border_synthetic_arbitrage_carry_bps,
        is_offshore_euro_cb_synthetically_cheaper,
    };
    if ![
        report.fx_hedged_rmb_equivalent_offshore_ytm_annual,
        report.cds_stripped_synthetic_asset_swap_spread_bps,
        report.offshore_ccs_hedged_synthetic_bond_floor_per_100,
        report.onshore_implied_embedded_option_cost_per_100,
        report.offshore_implied_embedded_option_cost_per_100,
        report.parity_normalized_option_cheapness_edge_per_100,
        report.net_cross_border_synthetic_arbitrage_carry_bps,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Paid-in subscription and standby inventory scenario, with a configurable
/// abort floor and a 30/365-year capital holding cost. Fees and capital haircuts
/// are supplied assumptions, not a determination of regulatory compliance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbLeadUnderwriterStandbyCommitmentAndSyndicateForfeitureWaterfallSpec {
    pub total_issue_par_million_yuan: f64,
    pub shareholder_placement_takeup_share: f64,
    pub online_retail_forfeiture_rate: f64,
    pub offline_institutional_forfeiture_rate: f64,
    pub online_share_of_public_tranche: f64,
    pub statutory_abort_subscription_floor_ratio: f64,
    pub base_underwriting_fee_rate: f64,
    pub standby_absorption_fee_rate: f64,
    pub expected_listing_clean_price_per_100: f64,
    pub brokerage_net_capital_deduction_ratio: f64,
    pub annualized_net_capital_cost_rate: f64,
}

impl CbLeadUnderwriterStandbyCommitmentAndSyndicateForfeitureWaterfallSpec {
    /// Use bounded outstanding principal and the effective clean quote as
    /// scenario proxies. The principal mapping is not an aggregate-issue unit
    /// conversion; supply actual million-yuan issue size in a direct spec.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        shareholder_placement_takeup_share: f64,
        online_retail_forfeiture_rate: f64,
        offline_institutional_forfeiture_rate: f64,
        online_share_of_public_tranche: f64,
        statutory_abort_subscription_floor_ratio: f64,
        base_underwriting_fee_rate: f64,
        standby_absorption_fee_rate: f64,
        brokerage_net_capital_deduction_ratio: f64,
        annualized_net_capital_cost_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            total_issue_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 100_000.0),
            shareholder_placement_takeup_share,
            online_retail_forfeiture_rate,
            offline_institutional_forfeiture_rate,
            online_share_of_public_tranche,
            statutory_abort_subscription_floor_ratio,
            base_underwriting_fee_rate,
            standby_absorption_fee_rate,
            expected_listing_clean_price_per_100: bridge
                .effective_clean_price_per_100
                .clamp(70.0, 200.0),
            brokerage_net_capital_deduction_ratio,
            annualized_net_capital_cost_rate,
        };
        evaluate_cb_lead_underwriter_standby_commitment_and_syndicate_forfeiture_waterfall(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbLeadUnderwriterStandbyCommitmentAndSyndicateForfeitureWaterfallReport {
    pub shareholder_paid_in_par_million_yuan: f64,
    pub online_forfeited_par_million_yuan: f64,
    pub offline_forfeited_par_million_yuan: f64,
    pub total_forfeited_par_million_yuan: f64,
    pub net_investor_paid_in_subscription_ratio: f64,
    pub triggers_statutory_offering_abort: bool,
    pub underwriter_standby_absorbed_par_million_yuan: f64,
    pub total_underwriting_and_standby_fee_million_yuan: f64,
    pub standby_inventory_listing_mtm_pnl_million_yuan: f64,
    pub regulatory_net_capital_deduction_million_yuan: f64,
    pub net_underwriter_economic_profit_million_yuan: f64,
}

/// Apply the investor-paid abort test before standby absorption. Aborted
/// offerings retain forfeiture diagnostics but have zero underwriter economics.
pub fn evaluate_cb_lead_underwriter_standby_commitment_and_syndicate_forfeiture_waterfall(
    spec: &CbLeadUnderwriterStandbyCommitmentAndSyndicateForfeitureWaterfallSpec,
) -> Result<
    CbLeadUnderwriterStandbyCommitmentAndSyndicateForfeitureWaterfallReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB lead-underwriter standby commitment and syndicate forfeiture input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.total_issue_par_million_yuan,
        spec.shareholder_placement_takeup_share,
        spec.online_retail_forfeiture_rate,
        spec.offline_institutional_forfeiture_rate,
        spec.online_share_of_public_tranche,
        spec.statutory_abort_subscription_floor_ratio,
        spec.base_underwriting_fee_rate,
        spec.standby_absorption_fee_rate,
        spec.expected_listing_clean_price_per_100,
        spec.brokerage_net_capital_deduction_ratio,
        spec.annualized_net_capital_cost_rate,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (10.0..=100_000.0).contains(&spec.total_issue_par_million_yuan)
        && (0.0..=1.0).contains(&spec.shareholder_placement_takeup_share)
        && (0.0..=0.50).contains(&spec.online_retail_forfeiture_rate)
        && (0.0..=0.30).contains(&spec.offline_institutional_forfeiture_rate)
        && (0.0..=1.0).contains(&spec.online_share_of_public_tranche)
        && (0.50..=0.90).contains(&spec.statutory_abort_subscription_floor_ratio)
        && (0.0..=0.05).contains(&spec.base_underwriting_fee_rate)
        && (0.0..=0.08).contains(&spec.standby_absorption_fee_rate)
        && (70.0..=200.0).contains(&spec.expected_listing_clean_price_per_100)
        && (0.05..=1.00).contains(&spec.brokerage_net_capital_deduction_ratio)
        && (0.0..=0.25).contains(&spec.annualized_net_capital_cost_rate);
    if !valid {
        return Err(invalid());
    }

    let shareholder_paid_in_par_million_yuan =
        spec.total_issue_par_million_yuan * spec.shareholder_placement_takeup_share;
    let public_tranche_par =
        spec.total_issue_par_million_yuan * (1.0 - spec.shareholder_placement_takeup_share);
    let online_tranche_par = public_tranche_par * spec.online_share_of_public_tranche;
    let offline_tranche_par = public_tranche_par * (1.0 - spec.online_share_of_public_tranche);
    let online_forfeited_par_million_yuan = online_tranche_par * spec.online_retail_forfeiture_rate;
    let offline_forfeited_par_million_yuan =
        offline_tranche_par * spec.offline_institutional_forfeiture_rate;
    let total_forfeited_par_million_yuan =
        online_forfeited_par_million_yuan + offline_forfeited_par_million_yuan;
    let net_investor_paid_in_subscription_ratio = ((spec.total_issue_par_million_yuan
        - total_forfeited_par_million_yuan)
        / spec.total_issue_par_million_yuan)
        .clamp(0.0, 1.0);
    let triggers_statutory_offering_abort = net_investor_paid_in_subscription_ratio
        < spec.statutory_abort_subscription_floor_ratio - 1e-12;

    let (
        underwriter_standby_absorbed_par_million_yuan,
        total_underwriting_and_standby_fee_million_yuan,
        standby_inventory_listing_mtm_pnl_million_yuan,
        regulatory_net_capital_deduction_million_yuan,
        net_underwriter_economic_profit_million_yuan,
    ) = if triggers_statutory_offering_abort {
        (0.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let absorbed = total_forfeited_par_million_yuan;
        let fee = spec.total_issue_par_million_yuan * spec.base_underwriting_fee_rate
            + absorbed * spec.standby_absorption_fee_rate;
        let mtm_pnl = absorbed * ((spec.expected_listing_clean_price_per_100 - 100.0) / 100.0);
        let cap_deduction = absorbed
            * (spec.expected_listing_clean_price_per_100 / 100.0)
            * spec.brokerage_net_capital_deduction_ratio;
        let cap_cost = cap_deduction * spec.annualized_net_capital_cost_rate * (30.0 / 365.0);
        let net_profit = fee + mtm_pnl - cap_cost;
        (absorbed, fee, mtm_pnl, cap_deduction, net_profit)
    };

    let report = CbLeadUnderwriterStandbyCommitmentAndSyndicateForfeitureWaterfallReport {
        shareholder_paid_in_par_million_yuan,
        online_forfeited_par_million_yuan,
        offline_forfeited_par_million_yuan,
        total_forfeited_par_million_yuan,
        net_investor_paid_in_subscription_ratio,
        triggers_statutory_offering_abort,
        underwriter_standby_absorbed_par_million_yuan,
        total_underwriting_and_standby_fee_million_yuan,
        standby_inventory_listing_mtm_pnl_million_yuan,
        regulatory_net_capital_deduction_million_yuan,
        net_underwriter_economic_profit_million_yuan,
    };
    if ![
        report.shareholder_paid_in_par_million_yuan,
        report.online_forfeited_par_million_yuan,
        report.offline_forfeited_par_million_yuan,
        report.total_forfeited_par_million_yuan,
        report.net_investor_paid_in_subscription_ratio,
        report.underwriter_standby_absorbed_par_million_yuan,
        report.total_underwriting_and_standby_fee_million_yuan,
        report.standby_inventory_listing_mtm_pnl_million_yuan,
        report.regulatory_net_capital_deduction_million_yuan,
        report.net_underwriter_economic_profit_million_yuan,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Direct custody versus synthetic exposure under supplied financing, tax and
/// hedge-cost assumptions. No jurisdictional tax eligibility is inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisSpec {
    pub target_cb_notional_million_yuan: f64,
    pub expected_annual_cb_total_return_rate: f64,
    pub annual_cb_coupon_yield_rate: f64,
    pub qfii_effective_coupon_tax_rate: f64,
    pub qfii_custody_and_fx_hedge_drag_rate: f64,
    pub trs_initial_margin_ratio: f64,
    pub trs_broker_financing_rate_annual: f64,
    pub trs_balance_sheet_quota_fee_rate: f64,
    pub trs_synthetic_coupon_tax_passthrough_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisReport {
    pub qfii_net_annual_return_on_notional_rate: f64,
    pub qfii_net_annual_profit_million_yuan: f64,
    pub trs_posted_margin_collateral_million_yuan: f64,
    pub trs_total_all_in_drag_rate_on_notional: f64,
    pub trs_net_annual_profit_million_yuan: f64,
    pub trs_return_on_posted_margin_rate: f64,
    pub trs_vs_qfii_notional_basis_advantage_bps: f64,
    pub trs_capital_efficiency_roe_uplift: f64,
}

/// Finance only the uncollateralized fraction. Quota fees and coupon withholding
/// apply to notional; ROE uses posted margin and does not model future margin calls.
pub fn evaluate_cb_qfii_rqfii_total_return_swap_cross_border_margin_and_withholding_basis(
    spec: &CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisSpec,
) -> Result<
    CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB QFII/RQFII versus cross-border TRS margin and withholding basis input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.target_cb_notional_million_yuan,
        spec.expected_annual_cb_total_return_rate,
        spec.annual_cb_coupon_yield_rate,
        spec.qfii_effective_coupon_tax_rate,
        spec.qfii_custody_and_fx_hedge_drag_rate,
        spec.trs_initial_margin_ratio,
        spec.trs_broker_financing_rate_annual,
        spec.trs_balance_sheet_quota_fee_rate,
        spec.trs_synthetic_coupon_tax_passthrough_rate,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (1.0..=50_000.0).contains(&spec.target_cb_notional_million_yuan)
        && (-0.30..=0.60).contains(&spec.expected_annual_cb_total_return_rate)
        && (0.0..=0.08).contains(&spec.annual_cb_coupon_yield_rate)
        && (0.0..=0.20).contains(&spec.qfii_effective_coupon_tax_rate)
        && (-0.05..=0.08).contains(&spec.qfii_custody_and_fx_hedge_drag_rate)
        && (0.10..=1.00).contains(&spec.trs_initial_margin_ratio)
        && (0.0..=0.15).contains(&spec.trs_broker_financing_rate_annual)
        && (0.0..=0.05).contains(&spec.trs_balance_sheet_quota_fee_rate)
        && (0.0..=0.20).contains(&spec.trs_synthetic_coupon_tax_passthrough_rate);
    if !valid {
        return Err(invalid());
    }

    let qfii_coupon_tax_drag =
        spec.annual_cb_coupon_yield_rate * spec.qfii_effective_coupon_tax_rate;
    let qfii_net_annual_return_on_notional_rate = spec.expected_annual_cb_total_return_rate
        - qfii_coupon_tax_drag
        - spec.qfii_custody_and_fx_hedge_drag_rate;
    let qfii_net_annual_profit_million_yuan =
        spec.target_cb_notional_million_yuan * qfii_net_annual_return_on_notional_rate;
    let trs_posted_margin_collateral_million_yuan =
        spec.target_cb_notional_million_yuan * spec.trs_initial_margin_ratio;
    let trs_financed_fraction = 1.0 - spec.trs_initial_margin_ratio;
    let trs_total_all_in_drag_rate_on_notional = trs_financed_fraction
        * spec.trs_broker_financing_rate_annual
        + spec.trs_balance_sheet_quota_fee_rate
        + spec.annual_cb_coupon_yield_rate * spec.trs_synthetic_coupon_tax_passthrough_rate;
    let trs_net_rate_on_notional =
        spec.expected_annual_cb_total_return_rate - trs_total_all_in_drag_rate_on_notional;
    let trs_net_annual_profit_million_yuan =
        spec.target_cb_notional_million_yuan * trs_net_rate_on_notional;
    let trs_return_on_posted_margin_rate =
        trs_net_annual_profit_million_yuan / trs_posted_margin_collateral_million_yuan;
    let trs_vs_qfii_notional_basis_advantage_bps =
        10_000.0 * (trs_net_rate_on_notional - qfii_net_annual_return_on_notional_rate);
    let trs_capital_efficiency_roe_uplift =
        trs_return_on_posted_margin_rate - qfii_net_annual_return_on_notional_rate;

    let report = CbQfiiRqfiiTotalReturnSwapCrossBorderMarginAndWithholdingBasisReport {
        qfii_net_annual_return_on_notional_rate,
        qfii_net_annual_profit_million_yuan,
        trs_posted_margin_collateral_million_yuan,
        trs_total_all_in_drag_rate_on_notional,
        trs_net_annual_profit_million_yuan,
        trs_return_on_posted_margin_rate,
        trs_vs_qfii_notional_basis_advantage_bps,
        trs_capital_efficiency_roe_uplift,
    };
    if ![
        report.qfii_net_annual_return_on_notional_rate,
        report.qfii_net_annual_profit_million_yuan,
        report.trs_posted_margin_collateral_million_yuan,
        report.trs_total_all_in_drag_rate_on_notional,
        report.trs_net_annual_profit_million_yuan,
        report.trs_return_on_posted_margin_rate,
        report.trs_vs_qfii_notional_basis_advantage_bps,
        report.trs_capital_efficiency_roe_uplift,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Scenario inputs for synchronized stock/CB delisting and discounted board
/// recovery. Trigger flags, continuation probability and recovery are supplied
/// assumptions, not a determination of listing-rule applicability.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoverySpec {
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub consecutive_days_below_one_yuan: usize,
    pub daily_sub_one_yuan_continuation_prob: f64,
    pub triggers_financial_or_audit_delisting: bool,
    pub statutory_stock_par_floor_yuan: f64,
    pub expected_neeq_delisting_board_recovery_per_100: f64,
    pub neeq_transfer_illiquidity_discount_rate: f64,
}

impl CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoverySpec {
    /// Use the resolved conversion price (floored at one yuan) and unified dirty
    /// price (bounded to 15..=150); leave observed stock spot unaltered.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        consecutive_days_below_one_yuan: usize,
        daily_sub_one_yuan_continuation_prob: f64,
        triggers_financial_or_audit_delisting: bool,
        statutory_stock_par_floor_yuan: f64,
        expected_neeq_delisting_board_recovery_per_100: f64,
        neeq_transfer_illiquidity_discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        if !conversion_price.is_finite() || conversion_price <= 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB face-value and financial delisting trigger and cross-asset recovery input is invalid"
                    .into(),
            ));
        }
        let spec = Self {
            current_stock_price_yuan: ctx.market.spot,
            current_conversion_price_yuan: conversion_price.max(1.0),
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(15.0, 150.0),
            consecutive_days_below_one_yuan,
            daily_sub_one_yuan_continuation_prob,
            triggers_financial_or_audit_delisting,
            statutory_stock_par_floor_yuan,
            expected_neeq_delisting_board_recovery_per_100,
            neeq_transfer_illiquidity_discount_rate,
        };
        evaluate_cb_face_value_and_financial_delisting_trigger_and_cross_asset_recovery(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoveryReport {
    pub remaining_days_to_face_value_delisting: usize,
    pub face_value_delisting_trigger_probability: f64,
    pub total_mandatory_delisting_probability: f64,
    pub delisting_consolidation_trading_days: usize,
    pub max_parity_at_par_floor_reset_per_100: f64,
    pub is_reset_debt_to_equity_rescue_paralyzed: bool,
    pub net_neeq_delisting_board_value_per_100: f64,
    pub probability_weighted_expected_cb_value_per_100: f64,
    pub expected_delisting_drawdown_pct: f64,
}

/// Evaluate the specified 20-close face-value trigger, 0/15-day consolidation
/// convention and par-floor rescue constraint. Recovery and capped continuation
/// value are scenario marks, not executable NEEQ STAQ/NET transfer prices.
pub fn evaluate_cb_face_value_and_financial_delisting_trigger_and_cross_asset_recovery(
    spec: &CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoverySpec,
) -> Result<
    CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoveryReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB face-value and financial delisting trigger and cross-asset recovery input is invalid"
                .into(),
        )
    };
    if [
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.current_cb_dirty_price_per_100,
        spec.daily_sub_one_yuan_continuation_prob,
        spec.statutory_stock_par_floor_yuan,
        spec.expected_neeq_delisting_board_recovery_per_100,
        spec.neeq_transfer_illiquidity_discount_rate,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.current_stock_price_yuan <= 0.05
        || spec.current_stock_price_yuan > 50.0
        || !(1.0..=200.0).contains(&spec.current_conversion_price_yuan)
        || spec.current_cb_dirty_price_per_100 <= 10.0
        || spec.current_cb_dirty_price_per_100 > 150.0
        || spec.consecutive_days_below_one_yuan > 20
        || !(0.0..=1.0).contains(&spec.daily_sub_one_yuan_continuation_prob)
        || !(0.10..=1.0).contains(&spec.statutory_stock_par_floor_yuan)
        || !(5.0..=95.0).contains(&spec.expected_neeq_delisting_board_recovery_per_100)
        || !(0.0..=0.60).contains(&spec.neeq_transfer_illiquidity_discount_rate)
    {
        return Err(invalid());
    }
    let remaining_days_to_face_value_delisting =
        20usize.saturating_sub(spec.consecutive_days_below_one_yuan);
    let face_value_delisting_trigger_probability = if spec.consecutive_days_below_one_yuan >= 20 {
        1.0
    } else if spec.current_stock_price_yuan >= 1.0 && spec.consecutive_days_below_one_yuan == 0 {
        spec.daily_sub_one_yuan_continuation_prob.powi(20)
    } else {
        spec.daily_sub_one_yuan_continuation_prob
            .powi(remaining_days_to_face_value_delisting as i32)
    };
    let total_mandatory_delisting_probability = if spec.triggers_financial_or_audit_delisting {
        1.0
    } else {
        face_value_delisting_trigger_probability.clamp(0.0, 1.0)
    };
    let delisting_consolidation_trading_days = if spec.consecutive_days_below_one_yuan >= 20 {
        0
    } else if spec.triggers_financial_or_audit_delisting {
        15
    } else {
        0
    };
    let effective_reset_floor = spec
        .statutory_stock_par_floor_yuan
        .min(spec.current_conversion_price_yuan);
    let max_parity_at_par_floor_reset_per_100 =
        (100.0 / effective_reset_floor) * spec.current_stock_price_yuan;
    let is_reset_debt_to_equity_rescue_paralyzed =
        max_parity_at_par_floor_reset_per_100 < 100.0 - 1e-12;
    let net_neeq_delisting_board_value_per_100 = spec
        .expected_neeq_delisting_board_recovery_per_100
        * (1.0 - spec.neeq_transfer_illiquidity_discount_rate);
    let surviving_continuation_value = max_parity_at_par_floor_reset_per_100
        .max(spec.current_cb_dirty_price_per_100)
        .min(115.0);
    let probability_weighted_expected_cb_value_per_100 = total_mandatory_delisting_probability
        * net_neeq_delisting_board_value_per_100
        + (1.0 - total_mandatory_delisting_probability) * surviving_continuation_value;
    let expected_delisting_drawdown_pct = ((spec.current_cb_dirty_price_per_100
        - probability_weighted_expected_cb_value_per_100)
        / spec.current_cb_dirty_price_per_100)
        .max(0.0);
    let report = CbFaceValueAndFinancialDelistingTriggerAndCrossAssetRecoveryReport {
        remaining_days_to_face_value_delisting,
        face_value_delisting_trigger_probability,
        total_mandatory_delisting_probability,
        delisting_consolidation_trading_days,
        max_parity_at_par_floor_reset_per_100,
        is_reset_debt_to_equity_rescue_paralyzed,
        net_neeq_delisting_board_value_per_100,
        probability_weighted_expected_cb_value_per_100,
        expected_delisting_drawdown_pct,
    };
    if [
        report.face_value_delisting_trigger_probability,
        report.total_mandatory_delisting_probability,
        report.max_parity_at_par_floor_reset_per_100,
        report.net_neeq_delisting_board_value_per_100,
        report.probability_weighted_expected_cb_value_per_100,
        report.expected_delisting_drawdown_pct,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Fixed-FX conversion parity and survival-weighted bank support for an offshore CB.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec {
    pub offshore_cb_price_100_usd: f64,
    pub underlying_share_spot_local_ccy: f64,
    pub conversion_price_local_ccy: f64,
    pub contractual_fixed_fx_local_per_usd: f64,
    pub current_spot_fx_local_per_usd: f64,
    pub remaining_years: f64,
    pub standalone_unenhanced_bond_floor_100_usd: f64,
    pub sblc_bank_enhanced_bond_floor_100_usd: f64,
    pub sblc_bank_default_probability_annual: f64,
    pub fx_forward_hedge_cost_annual_rate: f64,
}

impl CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        contractual_fixed_fx_local_per_usd: f64,
        current_spot_fx_local_per_usd: f64,
        standalone_unenhanced_bond_floor_100_usd: f64,
        sblc_bank_enhanced_bond_floor_100_usd: f64,
        sblc_bank_default_probability_annual: f64,
        fx_forward_hedge_cost_annual_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            offshore_cb_price_100_usd: bridge.effective_dirty_price_per_100,
            underlying_share_spot_local_ccy: ctx.market.spot,
            conversion_price_local_ccy: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            contractual_fixed_fx_local_per_usd,
            current_spot_fx_local_per_usd,
            remaining_years: bridge.remaining_maturity_years.clamp(0.05, 10.0),
            standalone_unenhanced_bond_floor_100_usd,
            sblc_bank_enhanced_bond_floor_100_usd,
            sblc_bank_default_probability_annual,
            fx_forward_hedge_cost_annual_rate,
        };
        evaluate_cb_cross_currency_offshore_usd_cnh_convertible_fixed_fx_parity_and_sblc(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcReport {
    pub fixed_fx_conversion_ratio_per_100_usd: f64,
    pub unadjusted_fixed_fx_parity_100_usd: f64,
    pub spot_fx_mark_to_market_parity_100_usd: f64,
    pub fixed_vs_spot_fx_quanto_basis_100_usd: f64,
    pub survival_weighted_sblc_bond_floor_100_usd: f64,
    pub sblc_credit_enhancement_uplift_100_usd: f64,
    pub fx_hedged_effective_conversion_parity_100_usd: f64,
    pub cross_currency_conversion_premium_rate: f64,
    pub net_offshore_parity_arbitrage_edge_100_usd: f64,
}

pub fn evaluate_cb_cross_currency_offshore_usd_cnh_convertible_fixed_fx_parity_and_sblc(
    spec: &CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcSpec,
) -> Result<
    CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "offshore fixed-FX parity and bank support inputs or results are invalid".into(),
        )
    };
    if [
        spec.offshore_cb_price_100_usd,
        spec.underlying_share_spot_local_ccy,
        spec.conversion_price_local_ccy,
        spec.contractual_fixed_fx_local_per_usd,
        spec.current_spot_fx_local_per_usd,
        spec.remaining_years,
        spec.standalone_unenhanced_bond_floor_100_usd,
        spec.sblc_bank_enhanced_bond_floor_100_usd,
        spec.sblc_bank_default_probability_annual,
        spec.fx_forward_hedge_cost_annual_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.offshore_cb_price_100_usd <= 0.0
        || spec.underlying_share_spot_local_ccy <= 0.0
        || spec.conversion_price_local_ccy <= 0.0
        || spec.contractual_fixed_fx_local_per_usd <= 0.0
        || spec.current_spot_fx_local_per_usd <= 0.0
        || !(0.0..=10.0).contains(&spec.remaining_years)
        || spec.remaining_years <= 0.0
        || spec.standalone_unenhanced_bond_floor_100_usd <= 0.0
        || spec.sblc_bank_enhanced_bond_floor_100_usd
            < spec.standalone_unenhanced_bond_floor_100_usd
        || !(0.0..=0.20).contains(&spec.sblc_bank_default_probability_annual)
        || !(-0.20..0.20).contains(&spec.fx_forward_hedge_cost_annual_rate)
    {
        return Err(invalid());
    }

    let fixed_fx_conversion_ratio_per_100_usd =
        (100.0 * spec.contractual_fixed_fx_local_per_usd) / spec.conversion_price_local_ccy;
    let unadjusted_fixed_fx_parity_100_usd =
        (100.0 * spec.underlying_share_spot_local_ccy) / spec.conversion_price_local_ccy;
    let spot_fx_mark_to_market_parity_100_usd = unadjusted_fixed_fx_parity_100_usd
        * (spec.contractual_fixed_fx_local_per_usd / spec.current_spot_fx_local_per_usd);
    let fixed_vs_spot_fx_quanto_basis_100_usd =
        spot_fx_mark_to_market_parity_100_usd - unadjusted_fixed_fx_parity_100_usd;
    let bank_survival_prob =
        (-spec.sblc_bank_default_probability_annual * spec.remaining_years).exp();
    let survival_weighted_sblc_bond_floor_100_usd = bank_survival_prob
        * spec.sblc_bank_enhanced_bond_floor_100_usd
        + (1.0 - bank_survival_prob) * spec.standalone_unenhanced_bond_floor_100_usd;
    let sblc_credit_enhancement_uplift_100_usd =
        survival_weighted_sblc_bond_floor_100_usd - spec.standalone_unenhanced_bond_floor_100_usd;
    let fx_hedged_effective_conversion_parity_100_usd = spot_fx_mark_to_market_parity_100_usd
        * (-spec.fx_forward_hedge_cost_annual_rate * spec.remaining_years).exp();
    let cross_currency_conversion_premium_rate =
        spec.offshore_cb_price_100_usd / spot_fx_mark_to_market_parity_100_usd - 1.0;
    let net_offshore_parity_arbitrage_edge_100_usd = fx_hedged_effective_conversion_parity_100_usd
        .max(survival_weighted_sblc_bond_floor_100_usd)
        - spec.offshore_cb_price_100_usd;
    let report = CbCrossCurrencyOffshoreUsdCnhConvertibleFixedFxParityAndSblcReport {
        fixed_fx_conversion_ratio_per_100_usd,
        unadjusted_fixed_fx_parity_100_usd,
        spot_fx_mark_to_market_parity_100_usd,
        fixed_vs_spot_fx_quanto_basis_100_usd,
        survival_weighted_sblc_bond_floor_100_usd,
        sblc_credit_enhancement_uplift_100_usd,
        fx_hedged_effective_conversion_parity_100_usd,
        cross_currency_conversion_premium_rate,
        net_offshore_parity_arbitrage_edge_100_usd,
    };
    if [
        report.fixed_fx_conversion_ratio_per_100_usd,
        report.unadjusted_fixed_fx_parity_100_usd,
        report.spot_fx_mark_to_market_parity_100_usd,
        report.fixed_vs_spot_fx_quanto_basis_100_usd,
        report.survival_weighted_sblc_bond_floor_100_usd,
        report.sblc_credit_enhancement_uplift_100_usd,
        report.fx_hedged_effective_conversion_parity_100_usd,
        report.cross_currency_conversion_premium_rate,
        report.net_offshore_parity_arbitrage_edge_100_usd,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Exit-value scenario for custodial confirmation delays and NEEQ auction tiers.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierSpec {
    pub last_exchange_cb_dirty_price_per_100: f64,
    pub delisting_to_neeq_transition_calendar_days: usize,
    pub neeq_weekly_call_auction_sessions: usize,
    pub holder_on_time_custodial_confirmation_prob: f64,
    pub unconfirmed_account_delay_calendar_days: usize,
    pub funding_and_opportunity_cost_annual_rate: f64,
    pub base_five_session_neeq_liquidity_haircut: f64,
    pub session_scarcity_haircut_addon_per_missing_day: f64,
    pub estimated_default_claim_recovery_per_100: f64,
}

impl CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        delisting_to_neeq_transition_calendar_days: usize,
        neeq_weekly_call_auction_sessions: usize,
        holder_on_time_custodial_confirmation_prob: f64,
        unconfirmed_account_delay_calendar_days: usize,
        funding_and_opportunity_cost_annual_rate: f64,
        base_five_session_neeq_liquidity_haircut: f64,
        session_scarcity_haircut_addon_per_missing_day: f64,
        estimated_default_claim_recovery_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            last_exchange_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(15.0, 150.0),
            delisting_to_neeq_transition_calendar_days,
            neeq_weekly_call_auction_sessions,
            holder_on_time_custodial_confirmation_prob,
            unconfirmed_account_delay_calendar_days,
            funding_and_opportunity_cost_annual_rate,
            base_five_session_neeq_liquidity_haircut,
            session_scarcity_haircut_addon_per_missing_day,
            estimated_default_claim_recovery_per_100,
        };
        let _ =
            evaluate_cb_post_delisting_neeq_custodial_confirmation_and_call_auction_tier(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierReport {
    pub effective_neeq_call_auction_illiquidity_haircut: f64,
    pub confirmed_holder_lockup_years: f64,
    pub unconfirmed_holder_total_lockup_years: f64,
    pub neeq_resumption_clearing_price_per_100: f64,
    pub confirmed_holder_present_value_per_100: f64,
    pub unconfirmed_holder_present_value_per_100: f64,
    pub custodial_confirmation_delay_penalty_per_100: f64,
    pub probability_weighted_exit_present_value_per_100: f64,
    pub optimal_to_sell_before_exchange_delisting: bool,
}

pub fn evaluate_cb_post_delisting_neeq_custodial_confirmation_and_call_auction_tier(
    spec: &CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierSpec,
) -> Result<CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierReport, crate::errors::CcbError>
{
    if [
        spec.last_exchange_cb_dirty_price_per_100,
        spec.holder_on_time_custodial_confirmation_prob,
        spec.funding_and_opportunity_cost_annual_rate,
        spec.base_five_session_neeq_liquidity_haircut,
        spec.session_scarcity_haircut_addon_per_missing_day,
        spec.estimated_default_claim_recovery_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(15.0..=150.0).contains(&spec.last_exchange_cb_dirty_price_per_100)
        || !(15..=180).contains(&spec.delisting_to_neeq_transition_calendar_days)
        || !(1..=5).contains(&spec.neeq_weekly_call_auction_sessions)
        || !(0.10..=1.0).contains(&spec.holder_on_time_custodial_confirmation_prob)
        || !(10..=365).contains(&spec.unconfirmed_account_delay_calendar_days)
        || !(0.02..=0.30).contains(&spec.funding_and_opportunity_cost_annual_rate)
        || !(0.05..=0.50).contains(&spec.base_five_session_neeq_liquidity_haircut)
        || !(0.01..=0.12).contains(&spec.session_scarcity_haircut_addon_per_missing_day)
        || !(5.0..=100.0).contains(&spec.estimated_default_claim_recovery_per_100)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid post-delisting custodial confirmation and call-auction tier inputs".into(),
        ));
    }
    let effective_neeq_call_auction_illiquidity_haircut = (spec
        .base_five_session_neeq_liquidity_haircut
        + (5 - spec.neeq_weekly_call_auction_sessions) as f64
            * spec.session_scarcity_haircut_addon_per_missing_day)
        .clamp(0.05, 0.85);
    let confirmed_holder_lockup_years =
        spec.delisting_to_neeq_transition_calendar_days as f64 / 365.0;
    let unconfirmed_holder_total_lockup_years = (spec.delisting_to_neeq_transition_calendar_days
        + spec.unconfirmed_account_delay_calendar_days)
        as f64
        / 365.0;
    let neeq_resumption_clearing_price_per_100 = spec
        .estimated_default_claim_recovery_per_100
        .max(spec.last_exchange_cb_dirty_price_per_100)
        * (1.0 - effective_neeq_call_auction_illiquidity_haircut);
    let confirmed_holder_present_value_per_100 = neeq_resumption_clearing_price_per_100
        * (-spec.funding_and_opportunity_cost_annual_rate * confirmed_holder_lockup_years).exp();
    let unconfirmed_holder_present_value_per_100 = neeq_resumption_clearing_price_per_100
        * (-spec.funding_and_opportunity_cost_annual_rate * unconfirmed_holder_total_lockup_years)
            .exp();
    let custodial_confirmation_delay_penalty_per_100 =
        confirmed_holder_present_value_per_100 - unconfirmed_holder_present_value_per_100;
    let probability_weighted_exit_present_value_per_100 =
        spec.holder_on_time_custodial_confirmation_prob * confirmed_holder_present_value_per_100
            + (1.0 - spec.holder_on_time_custodial_confirmation_prob)
                * unconfirmed_holder_present_value_per_100;
    let optimal_to_sell_before_exchange_delisting =
        spec.last_exchange_cb_dirty_price_per_100 > probability_weighted_exit_present_value_per_100;
    Ok(
        CbPostDelistingNeeqCustodialConfirmationAndCallAuctionTierReport {
            effective_neeq_call_auction_illiquidity_haircut,
            confirmed_holder_lockup_years,
            unconfirmed_holder_total_lockup_years,
            neeq_resumption_clearing_price_per_100,
            confirmed_holder_present_value_per_100,
            unconfirmed_holder_present_value_per_100,
            custodial_confirmation_delay_penalty_per_100,
            probability_weighted_exit_present_value_per_100,
            optimal_to_sell_before_exchange_delisting,
        },
    )
}
