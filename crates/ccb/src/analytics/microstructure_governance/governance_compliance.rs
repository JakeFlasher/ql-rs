use crate::analytics::common::all_finite;
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingResolutionGameSpec {
    pub market_cb_price_yuan: f64,
    pub accrued_interest_yuan: f64,
    pub attending_par_fraction_of_outstanding: f64,
    pub dissenting_par_fraction_of_outstanding: f64,
    pub required_affirmative_share_of_attending: f64,
    pub negotiated_reset_cb_valuation_yuan: f64,
    pub probability_issuer_concedes_via_reset: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingResolutionGameReport {
    pub dissenting_share_of_attending_par: f64,
    pub affirmative_share_of_attending_par: f64,
    pub is_exemption_resolution_vetoed: bool,
    pub statutory_creditor_claim_repayment_yuan: f64,
    pub par_repayment_arbitrage_spread_yuan: f64,
    pub reset_concession_upside_spread_yuan: f64,
    pub expected_event_driven_payoff_yuan: f64,
}

pub fn evaluate_cb_bondholder_meeting_resolution_and_capital_reduction_claim(
    spec: &CbBondholderMeetingResolutionGameSpec,
) -> Result<CbBondholderMeetingResolutionGameReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.market_cb_price_yuan,
        spec.accrued_interest_yuan,
        spec.attending_par_fraction_of_outstanding,
        spec.dissenting_par_fraction_of_outstanding,
        spec.required_affirmative_share_of_attending,
        spec.negotiated_reset_cb_valuation_yuan,
        spec.probability_issuer_concedes_via_reset,
    ];
    let valid = all_finite(&finite_fields)
        && (60.0..=115.0).contains(&spec.market_cb_price_yuan)
        && (0.0..=5.0).contains(&spec.accrued_interest_yuan)
        && (0.10..=1.0).contains(&spec.attending_par_fraction_of_outstanding)
        && (0.0..=spec.attending_par_fraction_of_outstanding)
            .contains(&spec.dissenting_par_fraction_of_outstanding)
        && (0.50..=0.75).contains(&spec.required_affirmative_share_of_attending)
        && (spec.market_cb_price_yuan..=135.0).contains(&spec.negotiated_reset_cb_valuation_yuan)
        && (0.0..=1.0).contains(&spec.probability_issuer_concedes_via_reset);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bondholder meeting resolution game input is invalid".into(),
        ));
    }

    let dissenting_share_of_attending_par =
        spec.dissenting_par_fraction_of_outstanding / spec.attending_par_fraction_of_outstanding;
    let affirmative_share_of_attending_par = 1.0 - dissenting_share_of_attending_par;
    let is_exemption_resolution_vetoed =
        affirmative_share_of_attending_par < spec.required_affirmative_share_of_attending;
    let statutory_creditor_claim_repayment_yuan = 100.0 + spec.accrued_interest_yuan;
    let par_repayment_arbitrage_spread_yuan =
        (statutory_creditor_claim_repayment_yuan - spec.market_cb_price_yuan).max(0.0);
    let reset_concession_upside_spread_yuan =
        (spec.negotiated_reset_cb_valuation_yuan - spec.market_cb_price_yuan).max(0.0);
    let expected_event_driven_payoff_yuan = if is_exemption_resolution_vetoed {
        spec.probability_issuer_concedes_via_reset * reset_concession_upside_spread_yuan
            + (1.0 - spec.probability_issuer_concedes_via_reset)
                * par_repayment_arbitrage_spread_yuan
    } else {
        0.0
    };
    let report = CbBondholderMeetingResolutionGameReport {
        dissenting_share_of_attending_par,
        affirmative_share_of_attending_par,
        is_exemption_resolution_vetoed,
        statutory_creditor_claim_repayment_yuan,
        par_repayment_arbitrage_spread_yuan,
        reset_concession_upside_spread_yuan,
        expected_event_driven_payoff_yuan,
    };
    let numeric_fields = [
        report.dissenting_share_of_attending_par,
        report.affirmative_share_of_attending_par,
        report.statutory_creditor_claim_repayment_yuan,
        report.par_repayment_arbitrage_spread_yuan,
        report.reset_concession_upside_spread_yuan,
        report.expected_event_driven_payoff_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bondholder meeting resolution game result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsiderShortSwingLockupAndBlockTradeSpec {
    pub total_issuance_par_million_yuan: f64,
    pub insider_placement_subscription_ratio: f64,
    pub listing_months_elapsed: f64,
    pub secondary_market_cb_price_yuan: f64,
    pub block_trade_negotiated_discount_rate: f64,
    pub insider_pledge_financing_annual_rate: f64,
    pub planned_exit_fraction_at_unlock: f64,
    pub average_daily_secondary_turnover_million_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsiderShortSwingLockupAndBlockTradeReport {
    pub insider_subscribed_par_million_yuan: f64,
    pub remaining_short_swing_lockup_months: f64,
    pub is_short_swing_disgorgement_active: bool,
    pub insider_lockup_carrying_cost_per_note_yuan: f64,
    pub insider_net_placement_profit_per_note_yuan: f64,
    pub unlock_overhang_market_value_million_yuan: f64,
    pub block_trade_clearing_price_yuan: f64,
    pub overhang_to_daily_turnover_multiple: f64,
}

pub fn evaluate_cb_insider_short_swing_lockup_and_block_trade_clearing(
    spec: &CbInsiderShortSwingLockupAndBlockTradeSpec,
) -> Result<CbInsiderShortSwingLockupAndBlockTradeReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.total_issuance_par_million_yuan,
        spec.insider_placement_subscription_ratio,
        spec.listing_months_elapsed,
        spec.secondary_market_cb_price_yuan,
        spec.block_trade_negotiated_discount_rate,
        spec.insider_pledge_financing_annual_rate,
        spec.planned_exit_fraction_at_unlock,
        spec.average_daily_secondary_turnover_million_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (50.0..=50_000.0).contains(&spec.total_issuance_par_million_yuan)
        && (0.05..=0.90).contains(&spec.insider_placement_subscription_ratio)
        && (0.0..=24.0).contains(&spec.listing_months_elapsed)
        && (80.0..=300.0).contains(&spec.secondary_market_cb_price_yuan)
        && (0.0..=0.10).contains(&spec.block_trade_negotiated_discount_rate)
        && (0.01..=0.12).contains(&spec.insider_pledge_financing_annual_rate)
        && (0.05..=1.0).contains(&spec.planned_exit_fraction_at_unlock)
        && (5.0..=10_000.0).contains(&spec.average_daily_secondary_turnover_million_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB insider short-swing lockup input is invalid".into(),
        ));
    }

    let insider_subscribed_par_million_yuan =
        spec.total_issuance_par_million_yuan * spec.insider_placement_subscription_ratio;
    let remaining_short_swing_lockup_months = (6.0 - spec.listing_months_elapsed).max(0.0);
    let is_short_swing_disgorgement_active = spec.listing_months_elapsed < 6.0;
    let effective_holding_years = spec.listing_months_elapsed.max(6.0) / 12.0;
    let insider_lockup_carrying_cost_per_note_yuan =
        100.0 * spec.insider_pledge_financing_annual_rate * effective_holding_years;
    let block_trade_clearing_price_yuan =
        spec.secondary_market_cb_price_yuan * (1.0 - spec.block_trade_negotiated_discount_rate);
    let insider_net_placement_profit_per_note_yuan =
        block_trade_clearing_price_yuan - 100.0 - insider_lockup_carrying_cost_per_note_yuan;
    let unlock_overhang_market_value_million_yuan = insider_subscribed_par_million_yuan
        * spec.planned_exit_fraction_at_unlock
        * (spec.secondary_market_cb_price_yuan / 100.0);
    let overhang_to_daily_turnover_multiple = unlock_overhang_market_value_million_yuan
        / spec.average_daily_secondary_turnover_million_yuan;
    let report = CbInsiderShortSwingLockupAndBlockTradeReport {
        insider_subscribed_par_million_yuan,
        remaining_short_swing_lockup_months,
        is_short_swing_disgorgement_active,
        insider_lockup_carrying_cost_per_note_yuan,
        insider_net_placement_profit_per_note_yuan,
        unlock_overhang_market_value_million_yuan,
        block_trade_clearing_price_yuan,
        overhang_to_daily_turnover_multiple,
    };
    let numeric_fields = [
        report.insider_subscribed_par_million_yuan,
        report.remaining_short_swing_lockup_months,
        report.insider_lockup_carrying_cost_per_note_yuan,
        report.insider_net_placement_profit_per_note_yuan,
        report.unlock_overhang_market_value_million_yuan,
        report.block_trade_clearing_price_yuan,
        report.overhang_to_daily_turnover_multiple,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB insider short-swing lockup result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a fixed 180-calendar-day, cross-instrument matching scenario.
/// The caller supplies the matched volume and eligible purchase observations;
/// this is not a transaction-ledger matcher or a legal-compliance determination.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbArticle44CrossInstrumentDisgorgementSpec {
    pub cb_purchase_dirty_price_per_100: f64,
    pub conversion_price_yuan: f64,
    pub recent_stock_purchase_price_yuan: f64,
    pub planned_stock_or_converted_sale_price_yuan: f64,
    pub matched_transaction_shares: f64,
    pub cb_days_since_last_purchase: usize,
    pub stock_days_since_last_purchase: usize,
    pub interim_dividend_and_coupon_per_share_yuan: f64,
    pub insider_holding_carry_rate_annual: f64,
}

impl CbArticle44CrossInstrumentDisgorgementSpec {
    /// Use the effective dirty quote as the purchase-price scenario and the
    /// current conversion price and stock spot as the sale scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        recent_stock_purchase_price_yuan: f64,
        matched_transaction_shares: f64,
        cb_days_since_last_purchase: usize,
        stock_days_since_last_purchase: usize,
        interim_dividend_and_coupon_per_share_yuan: f64,
        insider_holding_carry_rate_annual: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            cb_purchase_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            conversion_price_yuan,
            recent_stock_purchase_price_yuan,
            planned_stock_or_converted_sale_price_yuan: ctx.market.spot,
            matched_transaction_shares,
            cb_days_since_last_purchase,
            stock_days_since_last_purchase,
            interim_dividend_and_coupon_per_share_yuan,
            insider_holding_carry_rate_annual,
        };
        let _ = evaluate_cb_article44_cross_instrument_short_swing_disgorgement(&spec)?;
        Ok(spec)
    }
}

/// Matched gains and the carry trade-off under the supplied exemption scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbArticle44CrossInstrumentDisgorgementReport {
    pub cb_implied_acquisition_cost_per_share_yuan: f64,
    pub statutory_lowest_matched_buy_price_yuan: f64,
    pub remaining_lockup_wait_calendar_days: usize,
    pub is_conversion_sale_exempt_from_art44: bool,
    pub disgorgement_spread_per_share_yuan: f64,
    pub statutory_disgorgement_penalty_yuan: f64,
    pub gross_pre_disgorgement_gain_yuan: f64,
    pub net_retained_profit_if_sold_today_yuan: f64,
    pub carry_cost_to_wait_until_exempt_yuan: f64,
    pub should_defer_sale_until_lockup_expiry: bool,
}

fn cb_article44_disgorgement_inputs_valid(
    spec: &CbArticle44CrossInstrumentDisgorgementSpec,
) -> bool {
    let finite_fields = [
        spec.cb_purchase_dirty_price_per_100,
        spec.conversion_price_yuan,
        spec.recent_stock_purchase_price_yuan,
        spec.planned_stock_or_converted_sale_price_yuan,
        spec.matched_transaction_shares,
        spec.interim_dividend_and_coupon_per_share_yuan,
        spec.insider_holding_carry_rate_annual,
    ];
    all_finite(&finite_fields)
        && spec.cb_purchase_dirty_price_per_100 > 0.0
        && spec.cb_purchase_dirty_price_per_100 <= 500.0
        && spec.conversion_price_yuan > 0.0
        && spec.conversion_price_yuan <= 2_000.0
        && spec.recent_stock_purchase_price_yuan > 0.0
        && spec.recent_stock_purchase_price_yuan <= 2_000.0
        && spec.planned_stock_or_converted_sale_price_yuan > 0.0
        && spec.planned_stock_or_converted_sale_price_yuan <= 2_000.0
        && spec.matched_transaction_shares > 0.0
        && spec.matched_transaction_shares <= 1_000_000_000.0
        && spec.cb_days_since_last_purchase <= 3_650
        && spec.stock_days_since_last_purchase <= 3_650
        && (0.0..=100.0).contains(&spec.interim_dividend_and_coupon_per_share_yuan)
        && (0.0..=0.25).contains(&spec.insider_holding_carry_rate_annual)
}

/// Evaluate lowest eligible purchase pairing without restarting the holding
/// clock on conversion. Exemption here means only the specified 180-day model;
/// calendar-month rules, investor status, and other sale restrictions are external.
pub fn evaluate_cb_article44_cross_instrument_disgorgement(
    spec: &CbArticle44CrossInstrumentDisgorgementSpec,
) -> Result<CbArticle44CrossInstrumentDisgorgementReport, crate::errors::CcbError> {
    if !cb_article44_disgorgement_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB Article 44 cross-instrument disgorgement input is invalid".into(),
        ));
    }
    let cb_implied_acquisition_cost_per_share_yuan =
        spec.cb_purchase_dirty_price_per_100 * (spec.conversion_price_yuan / 100.0);
    let statutory_lowest_matched_buy_price_yuan = match (
        spec.cb_days_since_last_purchase < 180,
        spec.stock_days_since_last_purchase < 180,
    ) {
        (true, true) | (false, false) => {
            cb_implied_acquisition_cost_per_share_yuan.min(spec.recent_stock_purchase_price_yuan)
        }
        (true, false) => cb_implied_acquisition_cost_per_share_yuan,
        (false, true) => spec.recent_stock_purchase_price_yuan,
    };
    let remaining_lockup_wait_calendar_days = 180usize
        .saturating_sub(spec.cb_days_since_last_purchase)
        .max(180usize.saturating_sub(spec.stock_days_since_last_purchase));
    let is_conversion_sale_exempt_from_art44 = remaining_lockup_wait_calendar_days == 0;
    let disgorgement_spread_per_share_yuan = if is_conversion_sale_exempt_from_art44 {
        0.0
    } else {
        (spec.planned_stock_or_converted_sale_price_yuan - statutory_lowest_matched_buy_price_yuan
            + spec.interim_dividend_and_coupon_per_share_yuan)
            .max(0.0)
    };
    let statutory_disgorgement_penalty_yuan =
        spec.matched_transaction_shares * disgorgement_spread_per_share_yuan;
    let gross_pre_disgorgement_gain_yuan = spec.matched_transaction_shares
        * (spec.planned_stock_or_converted_sale_price_yuan
            - cb_implied_acquisition_cost_per_share_yuan
            + spec.interim_dividend_and_coupon_per_share_yuan)
            .max(0.0);
    let net_retained_profit_if_sold_today_yuan =
        (gross_pre_disgorgement_gain_yuan - statutory_disgorgement_penalty_yuan).max(0.0);
    let carry_cost_to_wait_until_exempt_yuan = spec.matched_transaction_shares
        * cb_implied_acquisition_cost_per_share_yuan
        * spec.insider_holding_carry_rate_annual
        * (remaining_lockup_wait_calendar_days as f64 / 365.0);
    let should_defer_sale_until_lockup_expiry = !is_conversion_sale_exempt_from_art44
        && statutory_disgorgement_penalty_yuan > carry_cost_to_wait_until_exempt_yuan;
    let report = CbArticle44CrossInstrumentDisgorgementReport {
        cb_implied_acquisition_cost_per_share_yuan,
        statutory_lowest_matched_buy_price_yuan,
        remaining_lockup_wait_calendar_days,
        is_conversion_sale_exempt_from_art44,
        disgorgement_spread_per_share_yuan,
        statutory_disgorgement_penalty_yuan,
        gross_pre_disgorgement_gain_yuan,
        net_retained_profit_if_sold_today_yuan,
        carry_cost_to_wait_until_exempt_yuan,
        should_defer_sale_until_lockup_expiry,
    };
    if [
        report.cb_implied_acquisition_cost_per_share_yuan,
        report.statutory_lowest_matched_buy_price_yuan,
        report.disgorgement_spread_per_share_yuan,
        report.statutory_disgorgement_penalty_yuan,
        report.gross_pre_disgorgement_gain_yuan,
        report.net_retained_profit_if_sold_today_yuan,
        report.carry_cost_to_wait_until_exempt_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB Article 44 cross-instrument disgorgement result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Descriptive alias retaining the original cross-instrument evaluator API.
pub use self::evaluate_cb_article44_cross_instrument_disgorgement as evaluate_cb_article44_cross_instrument_short_swing_disgorgement;

/// Non-affiliated attendance and a conditional issuer reset-concession scenario.
/// Holding ratios are fractions of total outstanding par, not eligible par.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingVotingGameSpec {
    pub total_outstanding_par_million_yuan: f64,
    pub affiliated_insider_holding_ratio: f64,
    pub institutional_non_affiliated_holding_ratio: f64,
    pub institutional_attendance_rate: f64,
    pub retail_attendance_rate: f64,
    pub institutional_base_affirmative_vote_share: f64,
    pub retail_affirmative_vote_share: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub additional_put_price_per_100: f64,
    pub issuer_sweetener_post_reset_cb_value_per_100: f64,
}

impl CbBondholderMeetingVotingGameSpec {
    /// Bridge `current_cb_dirty_price_per_100` from `CbAnalyticsContext`.
    /// Preserve raw quotes for existing callers; the evaluator enforces their
    /// price domain. All explicit voting-scenario inputs are validated here.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        total_outstanding_par_million_yuan: f64,
        affiliated_insider_holding_ratio: f64,
        institutional_non_affiliated_holding_ratio: f64,
        institutional_attendance_rate: f64,
        retail_attendance_rate: f64,
        institutional_base_affirmative_vote_share: f64,
        retail_affirmative_vote_share: f64,
        additional_put_price_per_100: f64,
        issuer_sweetener_post_reset_cb_value_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            total_outstanding_par_million_yuan,
            affiliated_insider_holding_ratio,
            institutional_non_affiliated_holding_ratio,
            institutional_attendance_rate,
            retail_attendance_rate,
            institutional_base_affirmative_vote_share,
            retail_affirmative_vote_share,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            additional_put_price_per_100,
            issuer_sweetener_post_reset_cb_value_per_100,
        };
        let validation_spec = Self {
            current_cb_dirty_price_per_100: spec.current_cb_dirty_price_per_100.clamp(50.0, 300.0),
            ..spec
        };
        let _ = evaluate_cb_bondholder_meeting_voting_game(&validation_spec)?;
        Ok(spec)
    }
}

/// Eligible par excludes insiders; passage uses only attending eligible par.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingVotingGameReport {
    pub eligible_non_affiliated_par_million_yuan: f64,
    pub attending_institutional_par_million_yuan: f64,
    pub attending_retail_par_million_yuan: f64,
    pub total_attending_voting_par_million_yuan: f64,
    pub institutional_voting_power_share_of_attending: f64,
    pub base_affirmative_vote_share_of_attending: f64,
    pub passes_over_50pct_without_sweetener: bool,
    pub additional_put_spread_over_market_per_100: f64,
    pub sweetener_reset_gain_over_put_per_100: f64,
    pub passes_with_issuer_reset_sweetener: bool,
}

/// Apply a strict attending-par majority and an all-institutional sweetener pivot.
/// This scenario does not determine legal quorum, put entitlement, or reset approval.
pub fn evaluate_cb_bondholder_meeting_voting_game(
    spec: &CbBondholderMeetingVotingGameSpec,
) -> Result<CbBondholderMeetingVotingGameReport, crate::errors::CcbError> {
    let valid = [
        spec.total_outstanding_par_million_yuan,
        spec.affiliated_insider_holding_ratio,
        spec.institutional_non_affiliated_holding_ratio,
        spec.institutional_attendance_rate,
        spec.retail_attendance_rate,
        spec.institutional_base_affirmative_vote_share,
        spec.retail_affirmative_vote_share,
        spec.current_cb_dirty_price_per_100,
        spec.additional_put_price_per_100,
        spec.issuer_sweetener_post_reset_cb_value_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (10.0..=50_000.0).contains(&spec.total_outstanding_par_million_yuan)
        && (0.0..=0.80).contains(&spec.affiliated_insider_holding_ratio)
        && (0.05..=0.90).contains(&spec.institutional_non_affiliated_holding_ratio)
        && spec.affiliated_insider_holding_ratio + spec.institutional_non_affiliated_holding_ratio
            <= 0.99
        && (0.10..=1.0).contains(&spec.institutional_attendance_rate)
        && (0.0..=0.80).contains(&spec.retail_attendance_rate)
        && (0.0..=1.0).contains(&spec.institutional_base_affirmative_vote_share)
        && (0.0..=1.0).contains(&spec.retail_affirmative_vote_share)
        && (50.0..=300.0).contains(&spec.current_cb_dirty_price_per_100)
        && (98.0..=110.0).contains(&spec.additional_put_price_per_100)
        && (70.0..=300.0).contains(&spec.issuer_sweetener_post_reset_cb_value_per_100);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb bondholder meeting voting game spec".to_string(),
        ));
    }

    let retail_non_affiliated_holding_ratio = 1.0
        - spec.affiliated_insider_holding_ratio
        - spec.institutional_non_affiliated_holding_ratio;
    let eligible_non_affiliated_par_million_yuan =
        spec.total_outstanding_par_million_yuan * (1.0 - spec.affiliated_insider_holding_ratio);
    let attending_institutional_par_million_yuan = spec.total_outstanding_par_million_yuan
        * spec.institutional_non_affiliated_holding_ratio
        * spec.institutional_attendance_rate;
    let attending_retail_par_million_yuan = spec.total_outstanding_par_million_yuan
        * retail_non_affiliated_holding_ratio
        * spec.retail_attendance_rate;
    let total_attending_voting_par_million_yuan =
        attending_institutional_par_million_yuan + attending_retail_par_million_yuan;
    let institutional_voting_power_share_of_attending =
        attending_institutional_par_million_yuan / total_attending_voting_par_million_yuan;
    let affirmative_par_base = attending_institutional_par_million_yuan
        * spec.institutional_base_affirmative_vote_share
        + attending_retail_par_million_yuan * spec.retail_affirmative_vote_share;
    let base_affirmative_vote_share_of_attending =
        affirmative_par_base / total_attending_voting_par_million_yuan;
    let passes_over_50pct_without_sweetener = base_affirmative_vote_share_of_attending > 0.50;
    let additional_put_spread_over_market_per_100 =
        (spec.additional_put_price_per_100 - spec.current_cb_dirty_price_per_100).max(0.0);
    let sweetener_reset_gain_over_put_per_100 = spec.issuer_sweetener_post_reset_cb_value_per_100
        - spec
            .additional_put_price_per_100
            .max(spec.current_cb_dirty_price_per_100);
    let passes_with_issuer_reset_sweetener = passes_over_50pct_without_sweetener
        || (sweetener_reset_gain_over_put_per_100 > 0.0
            && (institutional_voting_power_share_of_attending
                + (1.0 - institutional_voting_power_share_of_attending)
                    * spec.retail_affirmative_vote_share)
                > 0.50);
    if [
        eligible_non_affiliated_par_million_yuan,
        attending_institutional_par_million_yuan,
        attending_retail_par_million_yuan,
        total_attending_voting_par_million_yuan,
        institutional_voting_power_share_of_attending,
        base_affirmative_vote_share_of_attending,
        additional_put_spread_over_market_per_100,
        sweetener_reset_gain_over_put_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb bondholder meeting voting game spec".to_string(),
        ));
    }
    Ok(CbBondholderMeetingVotingGameReport {
        eligible_non_affiliated_par_million_yuan,
        attending_institutional_par_million_yuan,
        attending_retail_par_million_yuan,
        total_attending_voting_par_million_yuan,
        institutional_voting_power_share_of_attending,
        base_affirmative_vote_share_of_attending,
        passes_over_50pct_without_sweetener,
        additional_put_spread_over_market_per_100,
        sweetener_reset_gain_over_put_per_100,
        passes_with_issuer_reset_sweetener,
    })
}

/// Controller exit scenario with ten-percent disclosure steps and two trading
/// days of freeze per step. Tax rates and equity-sale eligibility are inputs,
/// not determinations of regulatory or tax treatment.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderSwingTradeTaxAndLockupCostSpec {
    pub total_issue_par_million_yuan: f64,
    pub controller_subscribed_share_of_issue: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub planned_daily_auction_sell_par_million_yuan: f64,
    pub step_announcement_and_freeze_price_decay_rate: f64,
    pub cb_block_trade_exit_discount_rate: f64,
    pub cb_transfer_gain_effective_tax_rate: f64,
    pub controller_subscription_funding_rate_annual: f64,
    pub is_equity_reduction_blocked_by_2024_csrc_rules: bool,
}

impl CbControllingShareholderSwingTradeTaxAndLockupCostSpec {
    /// Clamp resolved million-yuan principal and bridge dirty price/parity to
    /// the scenario domain, then validate all caller-supplied assumptions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        controller_subscribed_share_of_issue: f64,
        planned_daily_auction_sell_par_million_yuan: f64,
        step_announcement_and_freeze_price_decay_rate: f64,
        cb_block_trade_exit_discount_rate: f64,
        cb_transfer_gain_effective_tax_rate: f64,
        controller_subscription_funding_rate_annual: f64,
        is_equity_reduction_blocked_by_2024_csrc_rules: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            total_issue_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(50.0, 50_000.0),
            controller_subscribed_share_of_issue,
            current_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(100.0, 350.0),
            current_conversion_parity_per_100: bridge.parity_per_100.clamp(50.0, 350.0),
            planned_daily_auction_sell_par_million_yuan,
            step_announcement_and_freeze_price_decay_rate,
            cb_block_trade_exit_discount_rate,
            cb_transfer_gain_effective_tax_rate,
            controller_subscription_funding_rate_annual,
            is_equity_reduction_blocked_by_2024_csrc_rules,
        };
        let _ = evaluate_cb_controlling_shareholder_swing_trade_tax_and_lockup_cost(&candidate)?;
        Ok(candidate)
    }
}

/// After-tax scenario profits. Channels are auction (1), block trade (2), and
/// conversion/equity sale (3); blocked conversion is never a selectable channel.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderSwingTradeTaxAndLockupCostReport {
    pub controller_subscribed_par_million_yuan: f64,
    pub ten_pct_disclosure_steps_triggered: usize,
    pub mandatory_step_freeze_trading_days: usize,
    pub total_auction_exit_calendar_trading_days: f64,
    pub auction_realized_average_price_per_100: f64,
    pub net_after_tax_auction_exit_profit_million_yuan: f64,
    pub net_after_tax_block_trade_exit_profit_million_yuan: f64,
    pub realizable_conversion_equity_exit_profit_million_yuan: f64,
    pub optimal_controller_exit_channel: u8,
}

/// Apply the terminal-step tolerance, simple half-year funding plus auction
/// carry, par execution floors, and strict profit comparisons for channel ties.
pub fn evaluate_cb_controlling_shareholder_swing_trade_tax_and_lockup_cost(
    spec: &CbControllingShareholderSwingTradeTaxAndLockupCostSpec,
) -> Result<CbControllingShareholderSwingTradeTaxAndLockupCostReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB controlling shareholder swing trade tax and lockup input is invalid".into(),
        )
    };
    let valid = [
        spec.total_issue_par_million_yuan,
        spec.controller_subscribed_share_of_issue,
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.planned_daily_auction_sell_par_million_yuan,
        spec.step_announcement_and_freeze_price_decay_rate,
        spec.cb_block_trade_exit_discount_rate,
        spec.cb_transfer_gain_effective_tax_rate,
        spec.controller_subscription_funding_rate_annual,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=50_000.0).contains(&spec.total_issue_par_million_yuan)
        && (0.10..=0.85).contains(&spec.controller_subscribed_share_of_issue)
        && (100.0..=350.0).contains(&spec.current_cb_dirty_price_per_100)
        && (50.0..=350.0).contains(&spec.current_conversion_parity_per_100)
        && (1.0..=5_000.0).contains(&spec.planned_daily_auction_sell_par_million_yuan)
        && (0.0..=0.05).contains(&spec.step_announcement_and_freeze_price_decay_rate)
        && (0.005..=0.15).contains(&spec.cb_block_trade_exit_discount_rate)
        && (0.0..=0.35).contains(&spec.cb_transfer_gain_effective_tax_rate)
        && (0.0..=0.20).contains(&spec.controller_subscription_funding_rate_annual);
    if !valid {
        return Err(invalid());
    }
    let controller_subscribed_par_million_yuan =
        spec.total_issue_par_million_yuan * spec.controller_subscribed_share_of_issue;
    let ten_pct_disclosure_steps_triggered =
        (((spec.controller_subscribed_share_of_issue - 1e-9).max(0.0)) / 0.10).floor() as usize;
    let mandatory_step_freeze_trading_days = 2 * ten_pct_disclosure_steps_triggered;
    let active_selling_days =
        controller_subscribed_par_million_yuan / spec.planned_daily_auction_sell_par_million_yuan;
    let total_auction_exit_calendar_trading_days =
        active_selling_days + (mandatory_step_freeze_trading_days as f64);
    let carry_auction_per_100 = 100.0
        * spec.controller_subscription_funding_rate_annual
        * (0.50 + total_auction_exit_calendar_trading_days / 242.0);
    let carry_block_per_100 = 100.0 * spec.controller_subscription_funding_rate_annual * 0.50;
    let decay_mult = (1.0
        - 0.5
            * (ten_pct_disclosure_steps_triggered as f64)
            * spec.step_announcement_and_freeze_price_decay_rate)
        .max(0.70);
    let auction_realized_average_price_per_100 =
        (spec.current_cb_dirty_price_per_100 * decay_mult).max(100.0);
    let net_after_tax_auction_exit_profit_million_yuan = (controller_subscribed_par_million_yuan
        / 100.0)
        * ((auction_realized_average_price_per_100 - 100.0)
            * (1.0 - spec.cb_transfer_gain_effective_tax_rate)
            - carry_auction_per_100);
    let block_price_per_100 = (spec.current_cb_dirty_price_per_100
        * (1.0 - spec.cb_block_trade_exit_discount_rate))
        .max(100.0);
    let net_after_tax_block_trade_exit_profit_million_yuan = (controller_subscribed_par_million_yuan
        / 100.0)
        * ((block_price_per_100 - 100.0) * (1.0 - spec.cb_transfer_gain_effective_tax_rate)
            - carry_block_per_100);
    let realizable_conversion_equity_exit_profit_million_yuan =
        if spec.is_equity_reduction_blocked_by_2024_csrc_rules {
            0.0
        } else {
            (controller_subscribed_par_million_yuan / 100.0)
                * ((spec.current_conversion_parity_per_100 - 100.0).max(0.0)
                    * (1.0 - spec.cb_transfer_gain_effective_tax_rate)
                    - carry_block_per_100)
        };
    let optimal_controller_exit_channel = if !spec.is_equity_reduction_blocked_by_2024_csrc_rules
        && realizable_conversion_equity_exit_profit_million_yuan
            > net_after_tax_auction_exit_profit_million_yuan
                .max(net_after_tax_block_trade_exit_profit_million_yuan)
    {
        3
    } else if net_after_tax_block_trade_exit_profit_million_yuan
        > net_after_tax_auction_exit_profit_million_yuan
    {
        2
    } else {
        1
    };
    let report = CbControllingShareholderSwingTradeTaxAndLockupCostReport {
        controller_subscribed_par_million_yuan,
        ten_pct_disclosure_steps_triggered,
        mandatory_step_freeze_trading_days,
        total_auction_exit_calendar_trading_days,
        auction_realized_average_price_per_100,
        net_after_tax_auction_exit_profit_million_yuan,
        net_after_tax_block_trade_exit_profit_million_yuan,
        realizable_conversion_equity_exit_profit_million_yuan,
        optimal_controller_exit_channel,
    };
    if [
        report.controller_subscribed_par_million_yuan,
        report.total_auction_exit_calendar_trading_days,
        report.auction_realized_average_price_per_100,
        report.net_after_tax_auction_exit_profit_million_yuan,
        report.net_after_tax_block_trade_exit_profit_million_yuan,
        report.realizable_conversion_equity_exit_profit_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied aggregate cross-instrument matching scenario, not a legal determination.
/// The stake and 180-day gates are model assumptions, not a complete insider test.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementSpec {
    pub insider_or_major_shareholder_equity_stake_fraction: f64,
    pub cb_lots_purchased_within_6m: f64,
    pub lowest_cb_purchase_price_per_100_yuan: f64,
    pub effective_conversion_price_yuan: f64,
    pub stock_shares_purchased_within_6m: f64,
    pub lowest_stock_purchase_price_yuan: f64,
    pub proposed_cb_lots_sold_now: f64,
    pub proposed_cb_sale_price_per_100_yuan: f64,
    pub proposed_stock_shares_sold_now: f64,
    pub proposed_stock_sale_price_yuan: f64,
    pub days_elapsed_since_last_qualifying_purchase: usize,
    pub holding_cost_annualized_rate: f64,
    pub expected_stock_volatility_annualized: f64,
}

impl CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        insider_or_major_shareholder_equity_stake_fraction: f64,
        cb_lots_purchased_within_6m: f64,
        lowest_cb_purchase_price_per_100_yuan: f64,
        stock_shares_purchased_within_6m: f64,
        lowest_stock_purchase_price_yuan: f64,
        proposed_cb_lots_sold_now: f64,
        proposed_stock_shares_sold_now: f64,
        days_elapsed_since_last_qualifying_purchase: usize,
        holding_cost_annualized_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let effective_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let vol = ctx
            .market
            .equity_surface
            .as_ref()
            .map(|s| s.flat_volatility)
            .unwrap_or(0.30)
            .clamp(0.05, 1.50);
        let spec = Self {
            insider_or_major_shareholder_equity_stake_fraction,
            cb_lots_purchased_within_6m,
            lowest_cb_purchase_price_per_100_yuan,
            effective_conversion_price_yuan,
            stock_shares_purchased_within_6m,
            lowest_stock_purchase_price_yuan,
            proposed_cb_lots_sold_now,
            proposed_cb_sale_price_per_100_yuan: bridge
                .effective_dirty_price_per_100
                .clamp(70.0, 500.0),
            proposed_stock_shares_sold_now,
            proposed_stock_sale_price_yuan: ctx.market.spot.clamp(1.0, 500.0),
            days_elapsed_since_last_qualifying_purchase,
            holding_cost_annualized_rate,
            expected_stock_volatility_annualized: vol,
        };
        let _ =
            evaluate_cb_securities_law_art44_short_swing_two_way_lockup_and_disgorgement(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementReport {
    pub subject_to_article_44_short_swing_rule: bool,
    pub remaining_lockup_calendar_days: usize,
    pub cb_purchase_equivalent_shares: f64,
    pub cb_purchase_implied_cost_per_share_yuan: f64,
    pub cb_sale_equivalent_shares: f64,
    pub cb_sale_implied_price_per_share_yuan: f64,
    pub matched_short_swing_equivalent_shares: f64,
    pub statutory_lowest_buy_price_per_share_yuan: f64,
    pub statutory_highest_sell_price_per_share_yuan: f64,
    pub gross_disgorgement_clawback_yuan: f64,
    pub conversion_only_exempt_from_short_swing: bool,
    pub lockup_carry_and_unhedged_vol_cost_yuan: f64,
    pub optimal_to_defer_sale_until_lockup_expiry: bool,
}

pub fn evaluate_cb_securities_law_art44_short_swing_two_way_lockup_and_disgorgement(
    spec: &CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementSpec,
) -> Result<CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementReport, crate::errors::CcbError>
{
    let valid = [
        spec.insider_or_major_shareholder_equity_stake_fraction,
        spec.cb_lots_purchased_within_6m,
        spec.lowest_cb_purchase_price_per_100_yuan,
        spec.effective_conversion_price_yuan,
        spec.stock_shares_purchased_within_6m,
        spec.lowest_stock_purchase_price_yuan,
        spec.proposed_cb_lots_sold_now,
        spec.proposed_cb_sale_price_per_100_yuan,
        spec.proposed_stock_shares_sold_now,
        spec.proposed_stock_sale_price_yuan,
        spec.holding_cost_annualized_rate,
        spec.expected_stock_volatility_annualized,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.0..=0.90).contains(&spec.insider_or_major_shareholder_equity_stake_fraction)
        && (0.0..=50_000_000.0).contains(&spec.cb_lots_purchased_within_6m)
        && (70.0..=400.0).contains(&spec.lowest_cb_purchase_price_per_100_yuan)
        && (1.0..=500.0).contains(&spec.effective_conversion_price_yuan)
        && (0.0..=500_000_000.0).contains(&spec.stock_shares_purchased_within_6m)
        && (1.0..=500.0).contains(&spec.lowest_stock_purchase_price_yuan)
        && (0.0..=50_000_000.0).contains(&spec.proposed_cb_lots_sold_now)
        && (70.0..=500.0).contains(&spec.proposed_cb_sale_price_per_100_yuan)
        && (0.0..=500_000_000.0).contains(&spec.proposed_stock_shares_sold_now)
        && (1.0..=500.0).contains(&spec.proposed_stock_sale_price_yuan)
        && spec.cb_lots_purchased_within_6m + spec.stock_shares_purchased_within_6m > 0.0
        && spec.proposed_cb_lots_sold_now + spec.proposed_stock_shares_sold_now > 0.0
        && spec.days_elapsed_since_last_qualifying_purchase <= 365
        && (0.0..=0.25).contains(&spec.holding_cost_annualized_rate)
        && (0.05..=1.50).contains(&spec.expected_stock_volatility_annualized);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb securities law art44 short swing two way lockup and disgorgement inputs"
                .into(),
        ));
    }
    let subject_to_article_44_short_swing_rule =
        spec.insider_or_major_shareholder_equity_stake_fraction >= 0.05
            && spec.days_elapsed_since_last_qualifying_purchase < 180;
    let remaining_lockup_calendar_days =
        180usize.saturating_sub(spec.days_elapsed_since_last_qualifying_purchase);
    let r_lot = 100.0 / spec.effective_conversion_price_yuan;
    let cb_purchase_equivalent_shares = spec.cb_lots_purchased_within_6m * r_lot;
    let cb_purchase_implied_cost_per_share_yuan =
        spec.lowest_cb_purchase_price_per_100_yuan / r_lot;
    let cb_sale_equivalent_shares = spec.proposed_cb_lots_sold_now * r_lot;
    let cb_sale_implied_price_per_share_yuan = spec.proposed_cb_sale_price_per_100_yuan / r_lot;
    let q_buy = cb_purchase_equivalent_shares + spec.stock_shares_purchased_within_6m;
    let q_sell = cb_sale_equivalent_shares + spec.proposed_stock_shares_sold_now;
    let matched_short_swing_equivalent_shares = if subject_to_article_44_short_swing_rule {
        q_buy.min(q_sell)
    } else {
        0.0
    };
    let statutory_lowest_buy_price_per_share_yuan =
        if spec.cb_lots_purchased_within_6m > 0.0 && spec.stock_shares_purchased_within_6m > 0.0 {
            cb_purchase_implied_cost_per_share_yuan.min(spec.lowest_stock_purchase_price_yuan)
        } else if spec.cb_lots_purchased_within_6m > 0.0 {
            cb_purchase_implied_cost_per_share_yuan
        } else {
            spec.lowest_stock_purchase_price_yuan
        };
    let statutory_highest_sell_price_per_share_yuan =
        if spec.proposed_cb_lots_sold_now > 0.0 && spec.proposed_stock_shares_sold_now > 0.0 {
            cb_sale_implied_price_per_share_yuan.max(spec.proposed_stock_sale_price_yuan)
        } else if spec.proposed_cb_lots_sold_now > 0.0 {
            cb_sale_implied_price_per_share_yuan
        } else {
            spec.proposed_stock_sale_price_yuan
        };
    let gross_disgorgement_clawback_yuan = matched_short_swing_equivalent_shares
        * (statutory_highest_sell_price_per_share_yuan - statutory_lowest_buy_price_per_share_yuan)
            .max(0.0);
    let conversion_only_exempt_from_short_swing = true;
    let v_sale = spec.proposed_cb_lots_sold_now * spec.proposed_cb_sale_price_per_100_yuan
        + spec.proposed_stock_shares_sold_now * spec.proposed_stock_sale_price_yuan;
    let tau_rem = remaining_lockup_calendar_days as f64 / 365.0;
    let lockup_carry_and_unhedged_vol_cost_yuan = v_sale
        * (spec.holding_cost_annualized_rate * tau_rem
            + 0.25 * spec.expected_stock_volatility_annualized * tau_rem.sqrt());
    let optimal_to_defer_sale_until_lockup_expiry = subject_to_article_44_short_swing_rule
        && gross_disgorgement_clawback_yuan > lockup_carry_and_unhedged_vol_cost_yuan;
    let report = CbSecuritiesLawArt44ShortSwingTwoWayLockupAndDisgorgementReport {
        subject_to_article_44_short_swing_rule,
        remaining_lockup_calendar_days,
        cb_purchase_equivalent_shares,
        cb_purchase_implied_cost_per_share_yuan,
        cb_sale_equivalent_shares,
        cb_sale_implied_price_per_share_yuan,
        matched_short_swing_equivalent_shares,
        statutory_lowest_buy_price_per_share_yuan,
        statutory_highest_sell_price_per_share_yuan,
        gross_disgorgement_clawback_yuan,
        conversion_only_exempt_from_short_swing,
        lockup_carry_and_unhedged_vol_cost_yuan,
        optimal_to_defer_sale_until_lockup_expiry,
    };
    if ![
        report.cb_purchase_equivalent_shares,
        report.cb_purchase_implied_cost_per_share_yuan,
        report.cb_sale_equivalent_shares,
        report.cb_sale_implied_price_per_share_yuan,
        report.matched_short_swing_equivalent_shares,
        report.statutory_lowest_buy_price_per_share_yuan,
        report.statutory_highest_sell_price_per_share_yuan,
        report.gross_disgorgement_clawback_yuan,
        report.lockup_carry_and_unhedged_vol_cost_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb securities law art44 short swing two way lockup and disgorgement report"
                .into(),
        ));
    }
    Ok(report)
}

/// Collateral-release compensation and a supplied present-vote supermajority rule.
/// Voting thresholds and holder eligibility are scenario inputs, not legal determinations.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingCollateralReleaseAndConsentFeeSpec {
    pub total_outstanding_cb_principal_million_yuan: f64,
    pub affiliated_non_voting_principal_fraction: f64,
    pub expected_non_affiliated_turnout_fraction: f64,
    pub required_affirmative_vote_of_present_fraction: f64,
    pub secured_bond_floor_per_100_yuan: f64,
    pub post_release_unsecured_bond_floor_per_100_yuan: f64,
    pub cb_bond_floor_sensitivity_weight: f64,
    pub offered_cash_consent_fee_per_100_yuan: f64,
    pub offered_concessional_reset_option_gain_per_100_yuan: f64,
    pub institutional_coalition_holding_million_yuan: f64,
}

impl CbBondholderMeetingCollateralReleaseAndConsentFeeSpec {
    /// Derive bounded collateral floors and principal from the immutable bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        affiliated_non_voting_principal_fraction: f64,
        expected_non_affiliated_turnout_fraction: f64,
        required_affirmative_vote_of_present_fraction: f64,
        post_release_unsecured_bond_floor_haircut_fraction: f64,
        cb_bond_floor_sensitivity_weight: f64,
        offered_cash_consent_fee_per_100_yuan: f64,
        offered_concessional_reset_option_gain_per_100_yuan: f64,
        institutional_coalition_holding_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        if !post_release_unsecured_bond_floor_haircut_fraction.is_finite()
            || !(0.01..=0.60).contains(&post_release_unsecured_bond_floor_haircut_fraction)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "invalid cb bondholder meeting collateral release and consent fee inputs".into(),
            ));
        }
        let secured_floor = (bridge.effective_dirty_price_per_100 * 0.85).clamp(50.0, 120.0);
        let unsecured_floor =
            (secured_floor * (1.0 - post_release_unsecured_bond_floor_haircut_fraction)).max(20.0);
        let spec = Self {
            total_outstanding_cb_principal_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(20.0, 50_000.0),
            affiliated_non_voting_principal_fraction,
            expected_non_affiliated_turnout_fraction,
            required_affirmative_vote_of_present_fraction,
            secured_bond_floor_per_100_yuan: secured_floor,
            post_release_unsecured_bond_floor_per_100_yuan: unsecured_floor,
            cb_bond_floor_sensitivity_weight,
            offered_cash_consent_fee_per_100_yuan,
            offered_concessional_reset_option_gain_per_100_yuan,
            institutional_coalition_holding_million_yuan,
        };
        let _ = evaluate_cb_bondholder_meeting_collateral_release_and_consent_fee(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingCollateralReleaseAndConsentFeeReport {
    pub eligible_non_affiliated_principal_million_yuan: f64,
    pub expected_present_voting_principal_million_yuan: f64,
    pub minimum_blocking_veto_principal_million_yuan: f64,
    pub coalition_holds_blocking_veto_power: bool,
    pub credit_floor_haircut_per_100_yuan: f64,
    pub expected_cb_price_drop_from_collateral_release_yuan: f64,
    pub total_offered_compensation_per_100_yuan: f64,
    pub break_even_consent_fee_per_100_yuan: f64,
    pub net_holder_value_change_per_100_yuan: f64,
    pub rational_to_vote_in_favor: bool,
}

/// Evaluate the specified blocking coalition and cash/reset compensation trade-off.
pub fn evaluate_cb_bondholder_meeting_collateral_release_and_consent_fee(
    spec: &CbBondholderMeetingCollateralReleaseAndConsentFeeSpec,
) -> Result<CbBondholderMeetingCollateralReleaseAndConsentFeeReport, crate::errors::CcbError> {
    let valid = [
        spec.total_outstanding_cb_principal_million_yuan,
        spec.affiliated_non_voting_principal_fraction,
        spec.expected_non_affiliated_turnout_fraction,
        spec.required_affirmative_vote_of_present_fraction,
        spec.secured_bond_floor_per_100_yuan,
        spec.post_release_unsecured_bond_floor_per_100_yuan,
        spec.cb_bond_floor_sensitivity_weight,
        spec.offered_cash_consent_fee_per_100_yuan,
        spec.offered_concessional_reset_option_gain_per_100_yuan,
        spec.institutional_coalition_holding_million_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (20.0..=50_000.0).contains(&spec.total_outstanding_cb_principal_million_yuan)
        && (0.0..=0.80).contains(&spec.affiliated_non_voting_principal_fraction)
        && (0.10..=1.0).contains(&spec.expected_non_affiliated_turnout_fraction)
        && (0.50..=0.90).contains(&spec.required_affirmative_vote_of_present_fraction)
        && (40.0..=130.0).contains(&spec.secured_bond_floor_per_100_yuan)
        && (15.0..=spec.secured_bond_floor_per_100_yuan)
            .contains(&spec.post_release_unsecured_bond_floor_per_100_yuan)
        && (0.10..=1.0).contains(&spec.cb_bond_floor_sensitivity_weight)
        && (0.0..=30.0).contains(&spec.offered_cash_consent_fee_per_100_yuan)
        && (0.0..=40.0).contains(&spec.offered_concessional_reset_option_gain_per_100_yuan)
        && (0.0..=spec.total_outstanding_cb_principal_million_yuan)
            .contains(&spec.institutional_coalition_holding_million_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb bondholder meeting collateral release and consent fee inputs".into(),
        ));
    }
    let eligible_non_affiliated_principal_million_yuan = spec
        .total_outstanding_cb_principal_million_yuan
        * (1.0 - spec.affiliated_non_voting_principal_fraction);
    let expected_present_voting_principal_million_yuan =
        eligible_non_affiliated_principal_million_yuan
            * spec.expected_non_affiliated_turnout_fraction;
    let minimum_blocking_veto_principal_million_yuan =
        expected_present_voting_principal_million_yuan
            * (1.0 - spec.required_affirmative_vote_of_present_fraction)
            + 1e-6;
    let coalition_holds_blocking_veto_power = spec.institutional_coalition_holding_million_yuan
        >= minimum_blocking_veto_principal_million_yuan;
    let credit_floor_haircut_per_100_yuan =
        spec.secured_bond_floor_per_100_yuan - spec.post_release_unsecured_bond_floor_per_100_yuan;
    let expected_cb_price_drop_from_collateral_release_yuan =
        credit_floor_haircut_per_100_yuan * spec.cb_bond_floor_sensitivity_weight;
    let total_offered_compensation_per_100_yuan = spec.offered_cash_consent_fee_per_100_yuan
        + spec.offered_concessional_reset_option_gain_per_100_yuan;
    let break_even_consent_fee_per_100_yuan = (expected_cb_price_drop_from_collateral_release_yuan
        - spec.offered_concessional_reset_option_gain_per_100_yuan)
        .max(0.0);
    let net_holder_value_change_per_100_yuan = total_offered_compensation_per_100_yuan
        - expected_cb_price_drop_from_collateral_release_yuan;
    let rational_to_vote_in_favor = net_holder_value_change_per_100_yuan >= 0.0;
    let report = CbBondholderMeetingCollateralReleaseAndConsentFeeReport {
        eligible_non_affiliated_principal_million_yuan,
        expected_present_voting_principal_million_yuan,
        minimum_blocking_veto_principal_million_yuan,
        coalition_holds_blocking_veto_power,
        credit_floor_haircut_per_100_yuan,
        expected_cb_price_drop_from_collateral_release_yuan,
        total_offered_compensation_per_100_yuan,
        break_even_consent_fee_per_100_yuan,
        net_holder_value_change_per_100_yuan,
        rational_to_vote_in_favor,
    };
    if [
        report.eligible_non_affiliated_principal_million_yuan,
        report.expected_present_voting_principal_million_yuan,
        report.minimum_blocking_veto_principal_million_yuan,
        report.credit_floor_haircut_per_100_yuan,
        report.expected_cb_price_drop_from_collateral_release_yuan,
        report.total_offered_compensation_per_100_yuan,
        report.break_even_consent_fee_per_100_yuan,
        report.net_holder_value_change_per_100_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb bondholder meeting collateral release and consent fee report".into(),
        ));
    }
    Ok(report)
}

/// Short-term allotment funding and listing-exit assumptions in million yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreListingShareholderEquityBridgeLoanAndBlockExitSpec {
    pub priority_allotment_par_million_yuan: f64,
    pub bridge_loan_funded_fraction: f64,
    pub bridge_loan_daily_interest_bps: f64,
    pub bridge_upfront_arrangement_fee_bps: f64,
    pub calendar_days_from_subscription_to_listing: usize,
    pub theoretical_unconstrained_listing_price_yuan: f64,
    pub secondary_market_depth_million_yuan_per_100bps: f64,
    pub negotiated_block_trade_discount_bps: f64,
    pub fraction_exited_via_block_trade: f64,
}

impl CbPreListingShareholderEquityBridgeLoanAndBlockExitSpec {
    /// Bind allotment size and listing-price precedence while retaining the
    /// existing funded-fraction, daily-bps and market-depth scenario schema.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        bridge_loan_funded_fraction: f64,
        bridge_loan_daily_interest_bps: f64,
        bridge_upfront_arrangement_fee_bps: f64,
        calendar_days_from_subscription_to_listing: usize,
        secondary_market_depth_million_yuan_per_100bps: f64,
        negotiated_block_trade_discount_bps: f64,
        fraction_exited_via_block_trade: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let priority_allotment_par_million_yuan =
            (ctx.contract.state.outstanding_principal * 0.30).clamp(5.0, 10_000.0);
        let theoretical_unconstrained_listing_price_yuan =
            bridge.effective_dirty_price_per_100.clamp(95.0, 200.0);
        let spec = Self {
            priority_allotment_par_million_yuan,
            bridge_loan_funded_fraction,
            bridge_loan_daily_interest_bps,
            bridge_upfront_arrangement_fee_bps,
            calendar_days_from_subscription_to_listing,
            theoretical_unconstrained_listing_price_yuan,
            secondary_market_depth_million_yuan_per_100bps,
            negotiated_block_trade_discount_bps,
            fraction_exited_via_block_trade,
        };
        evaluate_cb_pre_listing_shareholder_equity_bridge_loan_and_block_exit(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreListingShareholderEquityBridgeLoanAndBlockExitReport {
    pub bridge_loan_principal_million_yuan: f64,
    pub total_bridge_financing_cost_million_yuan: f64,
    pub break_even_cb_listing_price_yuan: f64,
    pub secondary_auction_sold_par_million_yuan: f64,
    pub secondary_auction_market_impact_bps: f64,
    pub realized_secondary_exit_price_yuan: f64,
    pub realized_block_trade_exit_price_yuan: f64,
    pub blended_realized_exit_price_yuan: f64,
    pub net_allotment_profit_after_bridge_cost_million_yuan: f64,
    pub return_on_own_equity_capital_bps: f64,
    pub optimal_block_exit_share_fraction: f64,
}

/// Evaluate simple-interest carry, capped auction impact, and a negotiated block exit.
/// The reported optimum is the supplied linear-impact stationary-share proxy.
pub fn evaluate_cb_pre_listing_shareholder_equity_bridge_loan_and_block_exit(
    spec: &CbPreListingShareholderEquityBridgeLoanAndBlockExitSpec,
) -> Result<CbPreListingShareholderEquityBridgeLoanAndBlockExitReport, crate::errors::CcbError> {
    let valid = [
        spec.priority_allotment_par_million_yuan,
        spec.bridge_loan_funded_fraction,
        spec.bridge_loan_daily_interest_bps,
        spec.bridge_upfront_arrangement_fee_bps,
        spec.theoretical_unconstrained_listing_price_yuan,
        spec.secondary_market_depth_million_yuan_per_100bps,
        spec.negotiated_block_trade_discount_bps,
        spec.fraction_exited_via_block_trade,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (5.0..=10_000.0).contains(&spec.priority_allotment_par_million_yuan)
        && (0.0..=0.95).contains(&spec.bridge_loan_funded_fraction)
        && (0.5..=30.0).contains(&spec.bridge_loan_daily_interest_bps)
        && (0.0..=200.0).contains(&spec.bridge_upfront_arrangement_fee_bps)
        && (7..=60).contains(&spec.calendar_days_from_subscription_to_listing)
        && (95.0..=200.0).contains(&spec.theoretical_unconstrained_listing_price_yuan)
        && (5.0..=5000.0).contains(&spec.secondary_market_depth_million_yuan_per_100bps)
        && (10.0..=500.0).contains(&spec.negotiated_block_trade_discount_bps)
        && (0.0..=1.0).contains(&spec.fraction_exited_via_block_trade);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb pre listing shareholder equity bridge loan and block exit inputs".into(),
        ));
    }
    let bridge_loan_principal_million_yuan =
        spec.priority_allotment_par_million_yuan * spec.bridge_loan_funded_fraction;
    let e_own = spec.priority_allotment_par_million_yuan * (1.0 - spec.bridge_loan_funded_fraction);
    let f_bridge = (spec.bridge_upfront_arrangement_fee_bps
        + spec.bridge_loan_daily_interest_bps
            * (spec.calendar_days_from_subscription_to_listing as f64))
        / 10_000.0;
    let total_bridge_financing_cost_million_yuan = bridge_loan_principal_million_yuan * f_bridge;
    let break_even_cb_listing_price_yuan = 100.0
        * (1.0
            + total_bridge_financing_cost_million_yuan / spec.priority_allotment_par_million_yuan);
    let secondary_auction_sold_par_million_yuan =
        spec.priority_allotment_par_million_yuan * (1.0 - spec.fraction_exited_via_block_trade);
    let secondary_auction_market_impact_bps = ((secondary_auction_sold_par_million_yuan
        / spec.secondary_market_depth_million_yuan_per_100bps)
        * 100.0)
        .min(1000.0);
    let realized_secondary_exit_price_yuan = spec.theoretical_unconstrained_listing_price_yuan
        * (1.0 - secondary_auction_market_impact_bps / 10_000.0);
    let realized_block_trade_exit_price_yuan = spec.theoretical_unconstrained_listing_price_yuan
        * (1.0 - spec.negotiated_block_trade_discount_bps / 10_000.0);
    let blended_realized_exit_price_yuan = (1.0 - spec.fraction_exited_via_block_trade)
        * realized_secondary_exit_price_yuan
        + spec.fraction_exited_via_block_trade * realized_block_trade_exit_price_yuan;
    let v_gross =
        spec.priority_allotment_par_million_yuan * (blended_realized_exit_price_yuan / 100.0);
    let net_allotment_profit_after_bridge_cost_million_yuan = v_gross
        - spec.priority_allotment_par_million_yuan
        - total_bridge_financing_cost_million_yuan;
    let return_on_own_equity_capital_bps =
        (net_allotment_profit_after_bridge_cost_million_yuan / e_own.max(1e-6)) * 10_000.0;
    let s_star = (spec.negotiated_block_trade_discount_bps
        * spec.secondary_market_depth_million_yuan_per_100bps)
        / 200.0;
    let optimal_block_exit_share_fraction =
        (1.0 - s_star / spec.priority_allotment_par_million_yuan).clamp(0.0, 1.0);
    let report = CbPreListingShareholderEquityBridgeLoanAndBlockExitReport {
        bridge_loan_principal_million_yuan,
        total_bridge_financing_cost_million_yuan,
        break_even_cb_listing_price_yuan,
        secondary_auction_sold_par_million_yuan,
        secondary_auction_market_impact_bps,
        realized_secondary_exit_price_yuan,
        realized_block_trade_exit_price_yuan,
        blended_realized_exit_price_yuan,
        net_allotment_profit_after_bridge_cost_million_yuan,
        return_on_own_equity_capital_bps,
        optimal_block_exit_share_fraction,
    };
    if [
        report.bridge_loan_principal_million_yuan,
        report.total_bridge_financing_cost_million_yuan,
        report.break_even_cb_listing_price_yuan,
        report.secondary_auction_sold_par_million_yuan,
        report.secondary_auction_market_impact_bps,
        report.realized_secondary_exit_price_yuan,
        report.realized_block_trade_exit_price_yuan,
        report.blended_realized_exit_price_yuan,
        report.net_allotment_profit_after_bridge_cost_million_yuan,
        report.return_on_own_equity_capital_bps,
        report.optimal_block_exit_share_fraction,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb pre listing shareholder equity bridge loan and block exit report".into(),
        ));
    }
    Ok(report)
}

/// Meeting and waiver scenario with affiliated holders excluded from voting.
/// Quorum, consent economics and fallback payout are supplied assumptions, not
/// a legal determination that a particular meeting or resolution is effective.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub affiliated_holder_par_fraction: f64,
    pub institutional_non_affiliated_par_fraction: f64,
    pub institutional_attendance_rate: f64,
    pub baseline_retail_attendance_rate: f64,
    pub proxy_solicitation_retail_turnout_boost: f64,
    pub consent_fee_per_100_yuan: f64,
    pub baseline_institutional_yes_rate: f64,
    pub consent_fee_yes_sensitivity_per_yuan: f64,
    pub retail_yes_rate: f64,
    pub statutory_quorum_voting_par_ratio: f64,
    pub post_waiver_continuation_value_per_100: f64,
    pub put_fallback_payout_per_100: f64,
}

impl CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverSpec {
    /// Use bounded principal and dirty value as scenario proxies. The principal
    /// mapping is not a conversion of per-unit face into aggregate million yuan.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        affiliated_holder_par_fraction: f64,
        institutional_non_affiliated_par_fraction: f64,
        institutional_attendance_rate: f64,
        baseline_retail_attendance_rate: f64,
        proxy_solicitation_retail_turnout_boost: f64,
        consent_fee_per_100_yuan: f64,
        baseline_institutional_yes_rate: f64,
        consent_fee_yes_sensitivity_per_yuan: f64,
        retail_yes_rate: f64,
        statutory_quorum_voting_par_ratio: f64,
        put_fallback_payout_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 100_000.0),
            affiliated_holder_par_fraction,
            institutional_non_affiliated_par_fraction,
            institutional_attendance_rate,
            baseline_retail_attendance_rate,
            proxy_solicitation_retail_turnout_boost,
            consent_fee_per_100_yuan,
            baseline_institutional_yes_rate,
            consent_fee_yes_sensitivity_per_yuan,
            retail_yes_rate,
            statutory_quorum_voting_par_ratio,
            post_waiver_continuation_value_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(50.0, 250.0),
            put_fallback_payout_per_100,
        };
        evaluate_cb_bondholder_meeting_quorum_proxy_solicitation_and_covenant_waiver(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverReport {
    pub eligible_non_affiliated_voting_par_million_yuan: f64,
    pub attending_voting_par_million_yuan: f64,
    pub attending_quorum_ratio: f64,
    pub satisfies_meeting_quorum: bool,
    pub affirmative_voting_par_million_yuan: f64,
    pub affirmative_share_of_attending_par: f64,
    pub resolution_passes_two_thirds_supermajority: bool,
    pub issuer_total_consent_fee_cost_million_yuan: f64,
    pub resolved_bondholder_value_per_100: f64,
}

/// Apply the eligible-par quorum and two-thirds attending-par resolution tests.
/// Successful consent fees are charged only on affirmative par; the resolved
/// value is the prescribed continuation-plus-fee scenario, not a holder average.
pub fn evaluate_cb_bondholder_meeting_quorum_proxy_solicitation_and_covenant_waiver(
    spec: &CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverSpec,
) -> Result<
    CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB bondholder meeting quorum, proxy solicitation, and covenant waiver input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.outstanding_cb_par_million_yuan,
        spec.affiliated_holder_par_fraction,
        spec.institutional_non_affiliated_par_fraction,
        spec.institutional_attendance_rate,
        spec.baseline_retail_attendance_rate,
        spec.proxy_solicitation_retail_turnout_boost,
        spec.consent_fee_per_100_yuan,
        spec.baseline_institutional_yes_rate,
        spec.consent_fee_yes_sensitivity_per_yuan,
        spec.retail_yes_rate,
        spec.statutory_quorum_voting_par_ratio,
        spec.post_waiver_continuation_value_per_100,
        spec.put_fallback_payout_per_100,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (10.0..=100_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (0.0..=0.80).contains(&spec.affiliated_holder_par_fraction)
        && (0.0..=1.0).contains(&spec.institutional_non_affiliated_par_fraction)
        && spec.affiliated_holder_par_fraction + spec.institutional_non_affiliated_par_fraction
            <= 1.0 + 1e-12
        && spec.institutional_attendance_rate > 0.0
        && spec.institutional_attendance_rate <= 1.0
        && (0.0..=1.0).contains(&spec.baseline_retail_attendance_rate)
        && (0.0..=0.60).contains(&spec.proxy_solicitation_retail_turnout_boost)
        && (0.0..=5.0).contains(&spec.consent_fee_per_100_yuan)
        && (0.0..=1.0).contains(&spec.baseline_institutional_yes_rate)
        && (0.0..=0.30).contains(&spec.consent_fee_yes_sensitivity_per_yuan)
        && (0.0..=1.0).contains(&spec.retail_yes_rate)
        && (0.30..=0.80).contains(&spec.statutory_quorum_voting_par_ratio)
        && (50.0..=250.0).contains(&spec.post_waiver_continuation_value_per_100)
        && (95.0..=115.0).contains(&spec.put_fallback_payout_per_100);
    if !valid {
        return Err(invalid());
    }

    let retail_non_affiliated_par_fraction = (1.0
        - spec.affiliated_holder_par_fraction
        - spec.institutional_non_affiliated_par_fraction)
        .max(0.0);
    let eligible_non_affiliated_voting_par_million_yuan =
        spec.outstanding_cb_par_million_yuan * (1.0 - spec.affiliated_holder_par_fraction);
    let effective_retail_attendance_rate = (spec.baseline_retail_attendance_rate
        + spec.proxy_solicitation_retail_turnout_boost)
        .clamp(0.0, 1.0);
    let inst_attending_par = spec.outstanding_cb_par_million_yuan
        * spec.institutional_non_affiliated_par_fraction
        * spec.institutional_attendance_rate;
    let retail_attending_par = spec.outstanding_cb_par_million_yuan
        * retail_non_affiliated_par_fraction
        * effective_retail_attendance_rate;
    let attending_voting_par_million_yuan = inst_attending_par + retail_attending_par;
    let attending_quorum_ratio = (attending_voting_par_million_yuan
        / eligible_non_affiliated_voting_par_million_yuan)
        .clamp(0.0, 1.0);
    let satisfies_meeting_quorum =
        attending_quorum_ratio >= spec.statutory_quorum_voting_par_ratio - 1e-12;

    let effective_inst_yes_rate = (spec.baseline_institutional_yes_rate
        + spec.consent_fee_per_100_yuan * spec.consent_fee_yes_sensitivity_per_yuan)
        .clamp(0.0, 1.0);
    let affirmative_voting_par_million_yuan =
        inst_attending_par * effective_inst_yes_rate + retail_attending_par * spec.retail_yes_rate;
    let affirmative_share_of_attending_par = if attending_voting_par_million_yuan > 1e-12 {
        (affirmative_voting_par_million_yuan / attending_voting_par_million_yuan).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let resolution_passes_two_thirds_supermajority =
        satisfies_meeting_quorum && affirmative_share_of_attending_par >= (2.0 / 3.0) - 1e-12;
    let issuer_total_consent_fee_cost_million_yuan = if resolution_passes_two_thirds_supermajority {
        affirmative_voting_par_million_yuan * (spec.consent_fee_per_100_yuan / 100.0)
    } else {
        0.0
    };
    let resolved_bondholder_value_per_100 = if resolution_passes_two_thirds_supermajority {
        spec.post_waiver_continuation_value_per_100 + spec.consent_fee_per_100_yuan
    } else {
        spec.put_fallback_payout_per_100
    };

    let report = CbBondholderMeetingQuorumProxySolicitationAndCovenantWaiverReport {
        eligible_non_affiliated_voting_par_million_yuan,
        attending_voting_par_million_yuan,
        attending_quorum_ratio,
        satisfies_meeting_quorum,
        affirmative_voting_par_million_yuan,
        affirmative_share_of_attending_par,
        resolution_passes_two_thirds_supermajority,
        issuer_total_consent_fee_cost_million_yuan,
        resolved_bondholder_value_per_100,
    };
    if ![
        report.eligible_non_affiliated_voting_par_million_yuan,
        report.attending_voting_par_million_yuan,
        report.attending_quorum_ratio,
        report.affirmative_voting_par_million_yuan,
        report.affirmative_share_of_attending_par,
        report.issuer_total_consent_fee_cost_million_yuan,
        report.resolved_bondholder_value_per_100,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied governance and inquiry probabilities, not inferred exchange rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalSpec {
    pub pre_proposal_cb_price_per_100: f64,
    pub post_proposal_euphoria_cb_price_per_100: f64,
    pub controller_recent_unlock_or_pledge_flag: bool,
    pub proposed_reset_depth_fraction_of_max: f64,
    pub pre_inquiry_cb_turnover_multiple: f64,
    pub base_inquiry_letter_issuance_prob: f64,
    pub conditional_withdrawal_or_veto_prob_given_inquiry: f64,
    pub baseline_agm_veto_prob_without_inquiry: f64,
    pub withdrawal_governance_discount_per_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalReport {
    pub governance_controversy_intensity_score: f64,
    pub effective_inquiry_letter_probability: f64,
    pub unconditional_proposal_failure_probability: f64,
    pub unconditional_proposal_passage_probability: f64,
    pub price_if_proposal_withdrawn_or_vetoed_per_100: f64,
    pub inquiry_triggered_drawdown_from_euphoria_per_100: f64,
    pub probability_weighted_expected_cb_price_per_100: f64,
    pub expected_return_from_euphoria_entry_pct: f64,
}

pub fn evaluate_cb_exchange_regulatory_inquiry_letter_and_clause_proposal_withdrawal(
    spec: &CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalSpec,
) -> Result<
    CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalReport,
    crate::errors::CcbError,
> {
    if [
        spec.pre_proposal_cb_price_per_100,
        spec.post_proposal_euphoria_cb_price_per_100,
        spec.proposed_reset_depth_fraction_of_max,
        spec.pre_inquiry_cb_turnover_multiple,
        spec.base_inquiry_letter_issuance_prob,
        spec.conditional_withdrawal_or_veto_prob_given_inquiry,
        spec.baseline_agm_veto_prob_without_inquiry,
        spec.withdrawal_governance_discount_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(70.0..=250.0).contains(&spec.pre_proposal_cb_price_per_100)
        || spec.post_proposal_euphoria_cb_price_per_100 < spec.pre_proposal_cb_price_per_100
        || spec.post_proposal_euphoria_cb_price_per_100 > 350.0
        || !(0.0..=1.0).contains(&spec.proposed_reset_depth_fraction_of_max)
        || !(0.1..=30.0).contains(&spec.pre_inquiry_cb_turnover_multiple)
        || !(0.01..=0.90).contains(&spec.base_inquiry_letter_issuance_prob)
        || !(0.10..=0.98).contains(&spec.conditional_withdrawal_or_veto_prob_given_inquiry)
        || !(0.01..=0.50).contains(&spec.baseline_agm_veto_prob_without_inquiry)
        || !(0.0..=15.0).contains(&spec.withdrawal_governance_discount_per_100)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid regulatory inquiry and clause proposal withdrawal inputs".into(),
        ));
    }
    let unlock_flag = if spec.controller_recent_unlock_or_pledge_flag {
        1.0
    } else {
        0.0
    };
    let governance_controversy_intensity_score = 0.40 * unlock_flag
        + 0.35 * spec.proposed_reset_depth_fraction_of_max
        + 0.25 * (spec.pre_inquiry_cb_turnover_multiple / 5.0).min(1.0);
    let effective_inquiry_letter_probability = (spec.base_inquiry_letter_issuance_prob
        * (1.0 + governance_controversy_intensity_score))
        .clamp(0.01, 0.99);
    let unconditional_proposal_failure_probability = effective_inquiry_letter_probability
        * spec.conditional_withdrawal_or_veto_prob_given_inquiry
        + (1.0 - effective_inquiry_letter_probability)
            * spec.baseline_agm_veto_prob_without_inquiry;
    let unconditional_proposal_passage_probability =
        1.0 - unconditional_proposal_failure_probability;
    let price_if_proposal_withdrawn_or_vetoed_per_100 = (spec.pre_proposal_cb_price_per_100
        - spec.withdrawal_governance_discount_per_100)
        .max(50.0);
    let inquiry_triggered_drawdown_from_euphoria_per_100 = spec
        .post_proposal_euphoria_cb_price_per_100
        - price_if_proposal_withdrawn_or_vetoed_per_100;
    let probability_weighted_expected_cb_price_per_100 = unconditional_proposal_passage_probability
        * spec.post_proposal_euphoria_cb_price_per_100
        + unconditional_proposal_failure_probability
            * price_if_proposal_withdrawn_or_vetoed_per_100;
    let expected_return_from_euphoria_entry_pct = probability_weighted_expected_cb_price_per_100
        / spec.post_proposal_euphoria_cb_price_per_100
        - 1.0;
    Ok(
        CbExchangeRegulatoryInquiryLetterAndClauseProposalWithdrawalReport {
            governance_controversy_intensity_score,
            effective_inquiry_letter_probability,
            unconditional_proposal_failure_probability,
            unconditional_proposal_passage_probability,
            price_if_proposal_withdrawn_or_vetoed_per_100,
            inquiry_triggered_drawdown_from_euphoria_per_100,
            probability_weighted_expected_cb_price_per_100,
            expected_return_from_euphoria_entry_pct,
        },
    )
}
