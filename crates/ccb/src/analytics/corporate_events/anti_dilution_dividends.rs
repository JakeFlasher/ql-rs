//! Corporate-action anti-dilution adjustments, cash and stock dividends, bonus shares, rounding drift, BPS floor-lock dividend bypasses, and equity-incentive vesting analytics.

use super::{action_price, cash_products, price_difference, share_change_price};
use crate::analytics::common::{all_finite, validated_bridge};
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use ql_math::scaled_math::mul_ratio;
use serde::{Deserialize, Serialize};

fn dividend_price(price: f64, dividends: &[f64], bonus: f64) -> (f64, f64) {
    action_price(price, dividends, bonus, 0.0, 1.0, 0.0)
}

// Split factors cancel. Subtracting separately rounded parities can change
// the sign for a small cash distribution.
fn cash_parity_change(spot: f64, price: f64, cash: f64) -> f64 {
    mul_ratio(mul_ratio(100.0, spot - price, price), cash, price - cash)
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
        validated_bridge(ctx)?;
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

    let spot = spec.cum_rights_spot_price;
    let price = spec.initial_conversion_price;
    let cash = spec.cash_dividend_per_share;
    let adjust = |level| {
        action_price(
            level,
            &[cash],
            spec.bonus_or_split_share_rate,
            spec.new_share_issuance_rate,
            1.0,
            spec.new_share_issue_price,
        )
    };
    let cum_rights_parity_100 = mul_ratio(100.0, spot, price);
    let theoretical_ex_rights_spot_price = adjust(spot).0;
    let (raw, rounded) = adjust(price);
    let unrounded_adjusted_conversion_price = raw.max(spec.stock_par_floor_price);
    let rounded_adjusted_conversion_price = rounded.max(spec.stock_par_floor_price);
    let ex_rights_parity_unrounded_100 = mul_ratio(
        100.0,
        theoretical_ex_rights_spot_price,
        unrounded_adjusted_conversion_price,
    );
    let ex_rights_parity_rounded_100 = mul_ratio(
        100.0,
        theoretical_ex_rights_spot_price,
        rounded_adjusted_conversion_price,
    );
    let structural_dividend_parity_jump_100 =
        if spec.new_share_issuance_rate == 0.0 && raw >= spec.stock_par_floor_price {
            cash_parity_change(spot, price, cash)
        } else {
            ex_rights_parity_unrounded_100 - cum_rights_parity_100
        };
    let total_ex_rights_parity_gain_100 = ex_rights_parity_rounded_100 - cum_rights_parity_100;
    let two_decimal_rounding_parity_gain_100 =
        total_ex_rights_parity_gain_100 - structural_dividend_parity_jump_100;
    let total_ex_rights_parity_jump_bps = mul_ratio(
        10_000.0,
        total_ex_rights_parity_gain_100,
        cum_rights_parity_100,
    );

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
        validated_bridge(ctx)?;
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
        spec.current_conversion_price <= active_reset_legal_floor;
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
        mul_ratio(100.0, spec.stock_spot_price, spec.current_conversion_price);
    let post_active_reset_conversion_parity_100 = mul_ratio(
        100.0,
        spec.stock_spot_price,
        post_active_reset_effective_conversion_price,
    );
    let ex_dividend_spot_price = spec.stock_spot_price - spec.upcoming_cash_dividend_per_share;
    let post_dividend_passive_reset_conversion_parity_100 = mul_ratio(
        100.0,
        ex_dividend_spot_price,
        post_dividend_passive_reset_conversion_price,
    );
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
    let parity_passive_shift_100 = cash_parity_change(
        spec.pre_ex_stock_price_yuan,
        spec.pre_ex_conversion_price_yuan,
        spec.cash_dividend_per_share_yuan,
    );
    let post_ex_parity_100 = pre_ex_parity_100 + parity_passive_shift_100;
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
    let does_cash_dividend_boost_itm_parity = spec.cash_dividend_per_share_yuan > 0.0
        && spec.pre_ex_stock_price_yuan > spec.pre_ex_conversion_price_yuan;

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
        validated_bridge(ctx)?;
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
        validated_bridge(ctx)?;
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
    let (theoretical_unrounded_conversion_price_yuan, rounded) = share_change_price(
        spec.pre_grant_conversion_price_yuan,
        spec.incentive_new_shares_granted_million,
        spec.pre_grant_total_shares_million,
        spec.incentive_grant_price_yuan,
    );
    let theoretical_rounded_conversion_price_yuan = rounded.max(0.01);
    let theoretical_conversion_price_drop_yuan = price_difference(
        spec.pre_grant_conversion_price_yuan,
        theoretical_rounded_conversion_price_yuan,
    )
    .max(0.0);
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
        let bridge = validated_bridge(ctx)?;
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
    let (unrounded_formula_conversion_price_yuan, rounded_formula_conversion_price_yuan) =
        dividend_price(
            spec.pre_action_conversion_price_yuan,
            &[spec.cash_dividend_per_share_yuan],
            spec.bonus_and_transfer_shares_per_share,
        );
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
        validated_bridge(ctx)?;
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
    let total_annual_dividend_per_share: f64 = spec.scheduled_sub_dividends_per_share.iter().sum();
    let reset = |price, cash: &[f64]| {
        dividend_price(price, cash, 0.0)
            .1
            .max(spec.conversion_price_floor)
    };
    let single_annual_lump_sum_conversion_price = reset(
        spec.initial_conversion_price,
        &spec.scheduled_sub_dividends_per_share,
    );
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
        p_curr = reset(p_curr, &[d_k]);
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
    let bonus = spec.bonus_and_transfer_shares_per_share;
    let price = spec.initial_conversion_price_yuan;
    let (exact_unrounded_conversion_price_yuan, rounded) = dividend_price(
        price,
        &[
            spec.cash_dividend_per_share_yuan,
            spec.prior_carried_over_unadjusted_deduction_yuan,
        ],
        bonus,
    );
    let reduction = (d_eff + bonus * price) / (1.0 + bonus);
    let relative_unrounded_adjustment_fraction = reduction / price;
    let threshold = spec.minimum_adjustment_threshold_fraction;
    // Compare D + n P with threshold * P * (1+n) before either division.
    let adjustment_deferred_by_threshold = cash_products([
        [spec.cash_dividend_per_share_yuan, 1.0, 1.0],
        [spec.prior_carried_over_unadjusted_deduction_yuan, 1.0, 1.0],
        [bonus, price, 1.0],
        [-threshold, price, 1.0],
        [-threshold, price, bonus],
    ]) < 0.0;
    let (
        effective_rounded_conversion_price_yuan,
        newly_carried_over_deduction_yuan,
        single_cycle_rounding_error_yuan,
    ) = if adjustment_deferred_by_threshold {
        (spec.initial_conversion_price_yuan, reduction, 0.0)
    } else {
        (
            rounded,
            0.0,
            rounded - exact_unrounded_conversion_price_yuan,
        )
    };
    let cumulative_multi_year_rounding_drift_yuan =
        single_cycle_rounding_error_yuan * spec.remaining_dividend_cycles_to_maturity as f64;
    let pre_ex_date_conversion_ratio = 100.0 / spec.initial_conversion_price_yuan;
    let post_ex_date_conversion_ratio = 100.0 / effective_rounded_conversion_price_yuan;
    let ex_dividend_stock_reference_price_yuan = dividend_price(
        spec.pre_ex_date_stock_price_yuan,
        &[spec.cash_dividend_per_share_yuan],
        bonus,
    )
    .1;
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
    let (raw, rounded) = dividend_price(
        spec.pre_dividend_conversion_price_yuan,
        &[spec.proposed_cash_dividend_per_share_yuan],
        0.0,
    );
    let theoretical_unrounded_ex_dividend_conversion_price_yuan = raw.max(1.0);
    let cent_rounded_ex_dividend_conversion_price_yuan = rounded.max(1.0);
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
    let bonus = (spec.bonus_shares_per_ten_shares
        + spec.capital_reserve_transfer_shares_per_ten_shares)
        / 10.0;
    let total_expansion_factor_one_plus_n = 1.0 + bonus;
    let adjust = |level| dividend_price(level, &[spec.cash_dividend_per_share_yuan], bonus);
    let (exact_unrounded_post_ex_conversion_price_yuan, rounded) =
        adjust(spec.pre_ex_conversion_price_yuan);
    let prospectus_rounded_post_ex_conversion_price_yuan = rounded.max(1.0);
    let conversion_price_rounding_error_fen = 100.0
        * (prospectus_rounded_post_ex_conversion_price_yuan
            - exact_unrounded_post_ex_conversion_price_yuan);
    let quoted_ex_rights_stock_reference_price_yuan =
        adjust(spec.cum_rights_stock_close_price_yuan).1;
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
        validated_bridge(ctx)?;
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
/// conversion-price floor. The KPI diagnostic allows a 1e-9 yuan tolerance.
/// Diluted EPS assumes conversion without an interest add-back.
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
    let (raw, rounded) = share_change_price(
        spec.current_conversion_price_yuan,
        total_event_shares,
        spec.pre_vesting_total_shares_million,
        spec.incentive_grant_or_exercise_price_yuan,
    );
    let unrounded_adjusted_conversion_price_yuan = raw.min(spec.current_conversion_price_yuan);
    let raw_conversion_price_reduction_yuan =
        (spec.current_conversion_price_yuan - spec.incentive_grant_or_exercise_price_yuan).max(0.0)
            * cumulative_share_expansion_rate_k
            / (1.0 + cumulative_share_expansion_rate_k);
    let candidate = rounded.max(1.0);
    let triggers_immediate_one_cent_adjustment =
        price_difference(spec.current_conversion_price_yuan, candidate) >= 0.01;
    let effective_post_event_conversion_price_yuan = if triggers_immediate_one_cent_adjustment {
        candidate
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
