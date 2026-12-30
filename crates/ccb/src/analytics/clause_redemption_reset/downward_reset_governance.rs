//! Multi-stage downward-reset games, shareholder dilution and EGM/SOE veto governance, non-reset commitment freezes, reset propensity, board proposal leakage, dual-anchor ratchets, and board-level resets.

use crate::analytics::CbAnalyticsContext;
use crate::analytics::common::{all_finite, cash_products, validated_bridge};
use ql_math::scaled_math::{log_ratio, mul_ratio};
use serde::{Deserialize, Serialize};

const RESET_SUPERMAJORITY: f64 = 2. / 3.;

// Abstentions are part of eligible attendance. A recused block contributes
// to neither side, so its exclusion must leave minority support unchanged.
fn reset_vote(insider: f64, support: f64, minority: f64, approval: f64) -> (f64, bool) {
    if insider == 0. || support == approval {
        return (approval, approval >= RESET_SUPERMAJORITY);
    }
    let w = ql_ad::ScaledJetCoeff::from_f64;
    let share =
        ((w(insider) * support + w(minority) * approval) / (w(insider) + w(minority))).to_f64();
    let passes = if (share - RESET_SUPERMAJORITY).abs() <= 2. * f64::EPSILON {
        // Compare 3 * yes with 2 * eligible attendance before the division.
        cash_products([
            [3., insider, support],
            [3., minority, approval],
            [-2., insider, 1.],
            [-2., minority, 1.],
        ]) >= 0.
    } else {
        share > RESET_SUPERMAJORITY
    };
    (share, passes)
}

fn minority_attendance(stake: f64, turnout: f64) -> f64 {
    cash_products([[turnout, 1.], [-turnout, stake]])
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDownwardResetEventStageSpec {
    pub spot_price: f64,
    pub current_conversion_price: f64,
    pub sma20_price: f64,
    pub prev_1d_avg_price: f64,
    pub audited_bps_floor: f64,
    pub pure_bond_floor_100: f64,
    pub pre_proposal_cb_price_100: f64,
    pub post_floor_reset_theoretical_cb_price_100: f64,
    pub symbolic_partial_reset_cb_price_100: f64,
    pub rejected_reset_post_vote_cb_price_100: f64,
    pub controlling_shareholder_equity_stake: f64,
    pub controlling_shareholder_holds_cb_on_record_date: bool,
    /// Eligible minority attendance, including abstentions and excluding recused holders.
    pub minority_shareholder_turnout_rate: f64,
    pub minority_approval_rate_given_turnout: f64,
    pub conditional_floor_reset_prob_given_approval: f64,
}

impl CbDownwardResetEventStageSpec {
    /// Build an illustrative reset scenario from observed spot, conversion price,
    /// dirty price and bond floor. Spot proxies both historical averages; the
    /// one-yuan book-value floor, voting assumptions and parity-based outcome
    /// prices are scenario assumptions, not inferred contractual event terms.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let floor_parity = 100.0 * ctx.market.spot / ctx.market.spot.max(1.0);
        let uplift = (floor_parity - bridge.parity_per_100).max(1.0);
        let spec = Self {
            spot_price: ctx.market.spot,
            current_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            sma20_price: ctx.market.spot,
            prev_1d_avg_price: ctx.market.spot,
            audited_bps_floor: 1.0,
            pure_bond_floor_100: bridge.engine_bond_floor_per_100,
            pre_proposal_cb_price_100: bridge.effective_dirty_price_per_100,
            post_floor_reset_theoretical_cb_price_100: bridge.effective_dirty_price_per_100
                + uplift,
            symbolic_partial_reset_cb_price_100: bridge.effective_dirty_price_per_100
                + 0.5 * uplift,
            rejected_reset_post_vote_cb_price_100: bridge.engine_bond_floor_per_100,
            controlling_shareholder_equity_stake: 0.30,
            controlling_shareholder_holds_cb_on_record_date: false,
            minority_shareholder_turnout_rate: 0.50,
            minority_approval_rate_given_turnout: 0.70,
            conditional_floor_reset_prob_given_approval: 0.70,
        };
        evaluate_cb_downward_reset_three_stage_game(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDownwardResetEventStageReport {
    pub statutory_reset_floor_conversion_price: f64,
    pub pre_reset_parity_100: f64,
    pub floor_reset_parity_100: f64,
    pub parity_uplift_if_floor_reset_100: f64,
    pub eligible_yes_vote_share_at_meeting: f64,
    /// Inclusive vote decision before rounding the displayed percentage.
    pub passes_two_thirds_supermajority: bool,
    pub effective_shareholder_approval_probability: f64,
    pub expected_post_vote_cb_price_100: f64,
    pub expected_event_return_bps: f64,
    pub recusal_veto_downside_shock_100: f64,
}

pub fn evaluate_cb_downward_reset_three_stage_game(
    spec: &CbDownwardResetEventStageSpec,
) -> Result<CbDownwardResetEventStageReport, crate::errors::CcbError> {
    let numeric_inputs = [
        spec.spot_price,
        spec.current_conversion_price,
        spec.sma20_price,
        spec.prev_1d_avg_price,
        spec.audited_bps_floor,
        spec.pure_bond_floor_100,
        spec.pre_proposal_cb_price_100,
        spec.post_floor_reset_theoretical_cb_price_100,
        spec.symbolic_partial_reset_cb_price_100,
        spec.rejected_reset_post_vote_cb_price_100,
        spec.controlling_shareholder_equity_stake,
        spec.minority_shareholder_turnout_rate,
        spec.minority_approval_rate_given_turnout,
        spec.conditional_floor_reset_prob_given_approval,
    ];
    if !all_finite(&numeric_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "downward-reset event inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.current_conversion_price <= spec.spot_price
        || spec.sma20_price <= 0.0
        || spec.prev_1d_avg_price <= 0.0
        || spec.audited_bps_floor <= 0.0
        || spec.pure_bond_floor_100 <= 0.0
        || spec.pre_proposal_cb_price_100 < spec.pure_bond_floor_100
        || spec.post_floor_reset_theoretical_cb_price_100 <= spec.pre_proposal_cb_price_100
        || spec.symbolic_partial_reset_cb_price_100 < spec.pure_bond_floor_100
        || spec.symbolic_partial_reset_cb_price_100 > spec.post_floor_reset_theoretical_cb_price_100
        || spec.rejected_reset_post_vote_cb_price_100 < spec.pure_bond_floor_100
        || spec.rejected_reset_post_vote_cb_price_100 > spec.pre_proposal_cb_price_100
        || spec.controlling_shareholder_equity_stake <= 0.0
        || spec.controlling_shareholder_equity_stake > 0.90
        || spec.minority_shareholder_turnout_rate <= 0.0
        || spec.minority_shareholder_turnout_rate > 1.0
        || !(0.0..=1.0).contains(&spec.minority_approval_rate_given_turnout)
        || !(0.0..=1.0).contains(&spec.conditional_floor_reset_prob_given_approval)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "downward-reset event inputs are outside their domains".into(),
        ));
    }

    let statutory_reset_floor_conversion_price = spec
        .sma20_price
        .max(spec.prev_1d_avg_price)
        .max(spec.audited_bps_floor)
        .max(1.0);
    let pre_reset_parity_100 = mul_ratio(100., spec.spot_price, spec.current_conversion_price);
    let floor_reset_parity_100 = mul_ratio(
        100.,
        spec.spot_price,
        statutory_reset_floor_conversion_price,
    );
    let parity_uplift_if_floor_reset_100 = mul_ratio(
        floor_reset_parity_100,
        (spec.current_conversion_price - statutory_reset_floor_conversion_price).max(0.),
        spec.current_conversion_price,
    );
    let minority_present = minority_attendance(
        spec.controlling_shareholder_equity_stake,
        spec.minority_shareholder_turnout_rate,
    );
    let (eligible_yes_vote_share_at_meeting, passes_two_thirds_supermajority) = reset_vote(
        if spec.controlling_shareholder_holds_cb_on_record_date {
            0.
        } else {
            spec.controlling_shareholder_equity_stake
        },
        1.,
        minority_present,
        spec.minority_approval_rate_given_turnout,
    );
    let vote_margin = eligible_yes_vote_share_at_meeting - RESET_SUPERMAJORITY;
    let effective_shareholder_approval_probability = 1.0 / (1.0 + (-18.0 * vote_margin).exp());
    let price = spec.pre_proposal_cb_price_100;
    let reset = spec.conditional_floor_reset_prob_given_approval;
    let approval = effective_shareholder_approval_probability;
    let recusal_veto_downside_shock_100 = price - spec.rejected_reset_post_vote_cb_price_100;
    let approved_gain = reset * (spec.post_floor_reset_theoretical_cb_price_100 - price)
        + (1. - reset) * (spec.symbolic_partial_reset_cb_price_100 - price);
    let expected_gain =
        approval * approved_gain - (1. - approval) * recusal_veto_downside_shock_100;
    let expected_post_vote_cb_price_100 = price + expected_gain;
    let expected_event_return_bps = mul_ratio(10_000., expected_gain, price);
    let report = CbDownwardResetEventStageReport {
        statutory_reset_floor_conversion_price,
        pre_reset_parity_100,
        floor_reset_parity_100,
        parity_uplift_if_floor_reset_100,
        eligible_yes_vote_share_at_meeting,
        passes_two_thirds_supermajority,
        effective_shareholder_approval_probability,
        expected_post_vote_cb_price_100,
        expected_event_return_bps,
        recusal_veto_downside_shock_100,
    };
    if [
        report.statutory_reset_floor_conversion_price,
        report.pre_reset_parity_100,
        report.floor_reset_parity_100,
        report.parity_uplift_if_floor_reset_100,
        report.eligible_yes_vote_share_at_meeting,
        report.effective_shareholder_approval_probability,
        report.expected_post_vote_cb_price_100,
        report.expected_event_return_bps,
        report.recusal_veto_downside_shock_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "downward-reset event result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbResetShareholderWealthTransferSpec {
    pub pre_conversion_total_shares_million: f64,
    pub stock_spot_price: f64,
    pub cb_outstanding_principal_million_cny: f64,
    pub current_conversion_price: f64,
    pub proposed_reset_conversion_price: f64,
    pub legal_floor_conversion_price: f64,
    pub pre_reset_cb_theoretical_price_100: f64,
    pub post_reset_cb_theoretical_price_100: f64,
    pub controlling_shareholder_equity_stake_ratio: f64,
    pub controlling_shareholder_cb_holding_ratio: f64,
}

impl CbResetShareholderWealthTransferSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_conversion_total_shares_million: f64,
        cb_outstanding_principal_million_cny: f64,
        proposed_reset_conversion_price: f64,
        legal_floor_conversion_price: f64,
        pre_reset_cb_theoretical_price_100: f64,
        post_reset_cb_theoretical_price_100: f64,
        controlling_shareholder_equity_stake_ratio: f64,
        controlling_shareholder_cb_holding_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let spec = Self {
            stock_spot_price: ctx.market.spot,
            pre_conversion_total_shares_million,
            cb_outstanding_principal_million_cny,
            current_conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            proposed_reset_conversion_price,
            legal_floor_conversion_price,
            pre_reset_cb_theoretical_price_100,
            post_reset_cb_theoretical_price_100,
            controlling_shareholder_equity_stake_ratio,
            controlling_shareholder_cb_holding_ratio,
        };
        evaluate_cb_reset_shareholder_dilution_and_wealth_transfer(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbResetShareholderWealthTransferReport {
    pub shares_from_conversion_before_reset_million: f64,
    pub shares_from_conversion_after_reset_million: f64,
    pub incremental_new_conversion_shares_million: f64,
    pub fully_diluted_old_shareholder_ownership_before_reset: f64,
    pub fully_diluted_old_shareholder_ownership_after_reset: f64,
    pub additional_ownership_dilution_ratio: f64,
    pub cb_holder_aggregate_wealth_gain_million_cny: f64,
    pub implied_post_reset_ex_dilution_stock_price: f64,
    pub controlling_shareholder_net_wealth_change_million_cny: f64,
    pub reset_room_utilization_ratio: f64,
}

pub fn evaluate_cb_reset_shareholder_dilution_and_wealth_transfer(
    spec: &CbResetShareholderWealthTransferSpec,
) -> Result<CbResetShareholderWealthTransferReport, crate::errors::CcbError> {
    if !spec.pre_conversion_total_shares_million.is_finite()
        || spec.pre_conversion_total_shares_million <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-conversion shares must be finite and positive".into(),
        ));
    }
    if !spec.stock_spot_price.is_finite() || spec.stock_spot_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "stock spot price must be finite and positive".into(),
        ));
    }
    if !spec.cb_outstanding_principal_million_cny.is_finite()
        || spec.cb_outstanding_principal_million_cny <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond principal must be finite and positive".into(),
        ));
    }
    if !spec.current_conversion_price.is_finite() || spec.current_conversion_price <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "current conversion price must be finite and positive".into(),
        ));
    }
    if !spec.proposed_reset_conversion_price.is_finite()
        || spec.proposed_reset_conversion_price <= 0.0
        || spec.proposed_reset_conversion_price > spec.current_conversion_price
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "proposed reset conversion price must be positive and no greater than current price"
                .into(),
        ));
    }
    if !spec.legal_floor_conversion_price.is_finite()
        || spec.legal_floor_conversion_price <= 0.0
        || spec.legal_floor_conversion_price > spec.proposed_reset_conversion_price
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "legal floor conversion price must be positive and no greater than reset price".into(),
        ));
    }
    if !spec.pre_reset_cb_theoretical_price_100.is_finite()
        || spec.pre_reset_cb_theoretical_price_100 <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-reset bond theoretical price must be finite and positive".into(),
        ));
    }
    if !spec.post_reset_cb_theoretical_price_100.is_finite()
        || spec.post_reset_cb_theoretical_price_100 < spec.pre_reset_cb_theoretical_price_100
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "post-reset bond theoretical price must be finite and no lower than pre-reset price"
                .into(),
        ));
    }
    if !spec.controlling_shareholder_equity_stake_ratio.is_finite()
        || !(0.0..=0.90).contains(&spec.controlling_shareholder_equity_stake_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "controlling shareholder equity stake must be finite and in [0, 0.90]".into(),
        ));
    }
    if !spec.controlling_shareholder_cb_holding_ratio.is_finite()
        || !(0.0..=0.90).contains(&spec.controlling_shareholder_cb_holding_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "controlling shareholder bond holding must be finite and in [0, 0.90]".into(),
        ));
    }

    let shares_from_conversion_before_reset_million =
        spec.cb_outstanding_principal_million_cny / spec.current_conversion_price;
    let shares_from_conversion_after_reset_million =
        spec.cb_outstanding_principal_million_cny / spec.proposed_reset_conversion_price;
    let existing = spec.pre_conversion_total_shares_million;
    let (incremental_new_conversion_shares_million, additional_ownership_dilution_ratio) =
        super::reset_increments(
            existing,
            shares_from_conversion_before_reset_million,
            shares_from_conversion_after_reset_million,
            spec.current_conversion_price,
            spec.proposed_reset_conversion_price,
        );
    let w = ql_ad::ScaledJetCoeff::from_f64;
    let ownership = |shares| (w(existing) / (w(existing) + w(shares))).to_f64();
    let fully_diluted_old_shareholder_ownership_before_reset =
        ownership(shares_from_conversion_before_reset_million);
    let fully_diluted_old_shareholder_ownership_after_reset =
        ownership(shares_from_conversion_after_reset_million);
    let cb_holder_aggregate_wealth_gain_million_cny = mul_ratio(
        spec.cb_outstanding_principal_million_cny,
        spec.post_reset_cb_theoretical_price_100 - spec.pre_reset_cb_theoretical_price_100,
        100.,
    );
    let implied_post_reset_ex_dilution_stock_price =
        (spec.stock_spot_price - cb_holder_aggregate_wealth_gain_million_cny / existing).max(0.);
    let controlling_shareholder_net_wealth_change_million_cny = (spec
        .controlling_shareholder_cb_holding_ratio
        - spec.controlling_shareholder_equity_stake_ratio)
        * cb_holder_aggregate_wealth_gain_million_cny;
    let reset_room_utilization_ratio = super::reset_depth(
        spec.current_conversion_price,
        spec.proposed_reset_conversion_price,
        spec.legal_floor_conversion_price,
    );
    let report = CbResetShareholderWealthTransferReport {
        shares_from_conversion_before_reset_million,
        shares_from_conversion_after_reset_million,
        incremental_new_conversion_shares_million,
        fully_diluted_old_shareholder_ownership_before_reset,
        fully_diluted_old_shareholder_ownership_after_reset,
        additional_ownership_dilution_ratio,
        cb_holder_aggregate_wealth_gain_million_cny,
        implied_post_reset_ex_dilution_stock_price,
        controlling_shareholder_net_wealth_change_million_cny,
        reset_room_utilization_ratio,
    };
    if [
        report.shares_from_conversion_before_reset_million,
        report.shares_from_conversion_after_reset_million,
        report.incremental_new_conversion_shares_million,
        report.fully_diluted_old_shareholder_ownership_before_reset,
        report.fully_diluted_old_shareholder_ownership_after_reset,
        report.additional_ownership_dilution_ratio,
        report.cb_holder_aggregate_wealth_gain_million_cny,
        report.implied_post_reset_ex_dilution_stock_price,
        report.controlling_shareholder_net_wealth_change_million_cny,
        report.reset_room_utilization_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "reset dilution and wealth-transfer result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNonResetCommitmentWindowSpec {
    pub cb_market_dirty_price_100: f64,
    pub pure_bond_floor_100: f64,
    pub vanilla_conversion_option_value_100: f64,
    pub unrestricted_reset_option_value_100: f64,
    pub original_commitment_duration_trading_days: usize,
    pub remaining_commitment_trading_days: usize,
    pub post_unlock_reset_trigger_days_already_accumulated: usize,
    pub required_reset_trigger_days: usize,
    pub board_post_expiry_reset_propensity_probability: f64,
    pub discount_rate: f64,
}

impl CbNonResetCommitmentWindowSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        unrestricted_reset_option_value_100: f64,
        original_commitment_duration_trading_days: usize,
        remaining_commitment_trading_days: usize,
        post_unlock_reset_trigger_days_already_accumulated: usize,
        required_reset_trigger_days: usize,
        board_post_expiry_reset_propensity_probability: f64,
        discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let spec = Self {
            cb_market_dirty_price_100: bridge.effective_dirty_price_per_100,
            pure_bond_floor_100: bridge.engine_bond_floor_per_100.clamp(0.01, 130.0),
            vanilla_conversion_option_value_100: bridge.engine_equity_option_value_per_100.max(0.0),
            unrestricted_reset_option_value_100,
            original_commitment_duration_trading_days,
            remaining_commitment_trading_days,
            post_unlock_reset_trigger_days_already_accumulated,
            required_reset_trigger_days,
            board_post_expiry_reset_propensity_probability,
            discount_rate,
        };
        let _ = evaluate_cb_non_reset_commitment_freeze_and_expiry_rebound(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNonResetCommitmentWindowReport {
    pub remaining_commitment_years: f64,
    pub additional_qualifying_days_after_commitment_expiry: usize,
    pub total_years_until_earliest_reset_board_proposal: f64,
    pub commitment_elapsed_progress_ratio: f64,
    pub frozen_reset_option_present_value_100: f64,
    pub commitment_freeze_valuation_penalty_100: f64,
    pub model_cb_fair_value_under_commitment_100: f64,
    pub model_cb_fair_value_if_reset_proposed_at_expiry_100: f64,
    pub expiry_unlock_expected_rebound_100: f64,
    pub downside_cushion_to_ex_reset_fair_value_100: f64,
}

pub fn evaluate_cb_non_reset_commitment_freeze_and_expiry_rebound(
    spec: &CbNonResetCommitmentWindowSpec,
) -> Result<CbNonResetCommitmentWindowReport, crate::errors::CcbError> {
    if !spec.cb_market_dirty_price_100.is_finite() || spec.cb_market_dirty_price_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB market dirty price must be finite and positive".into(),
        ));
    }
    if !spec.pure_bond_floor_100.is_finite()
        || spec.pure_bond_floor_100 <= 0.0
        || spec.pure_bond_floor_100 > 130.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pure bond floor must be finite, positive, and at most 130".into(),
        ));
    }
    if !spec.vanilla_conversion_option_value_100.is_finite()
        || spec.vanilla_conversion_option_value_100 < 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "vanilla conversion option value must be finite and non-negative".into(),
        ));
    }
    if !spec.unrestricted_reset_option_value_100.is_finite()
        || spec.unrestricted_reset_option_value_100 < 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "unrestricted reset option value must be finite and non-negative".into(),
        ));
    }
    if !(10..=252).contains(&spec.original_commitment_duration_trading_days) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "original commitment duration must be in [10, 252] trading days".into(),
        ));
    }
    if spec.remaining_commitment_trading_days > spec.original_commitment_duration_trading_days {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "remaining commitment duration cannot exceed original duration".into(),
        ));
    }
    if spec.post_unlock_reset_trigger_days_already_accumulated > 15 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "post-unlock accumulated trigger days must be at most 15".into(),
        ));
    }
    if !(10..=20).contains(&spec.required_reset_trigger_days) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "required reset trigger days must be in [10, 20]".into(),
        ));
    }
    if !spec
        .board_post_expiry_reset_propensity_probability
        .is_finite()
        || !(0.0..=1.0).contains(&spec.board_post_expiry_reset_propensity_probability)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "post-expiry reset propensity must be finite and in [0, 1]".into(),
        ));
    }
    if !spec.discount_rate.is_finite() || !(0.0..=0.20).contains(&spec.discount_rate) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "discount rate must be finite and in [0, 0.20]".into(),
        ));
    }

    let remaining_commitment_years = spec.remaining_commitment_trading_days as f64 / 252.0;
    let additional_qualifying_days_after_commitment_expiry = spec
        .required_reset_trigger_days
        .saturating_sub(spec.post_unlock_reset_trigger_days_already_accumulated);
    let total_years_until_earliest_reset_board_proposal = (spec.remaining_commitment_trading_days
        + additional_qualifying_days_after_commitment_expiry)
        as f64
        / 252.0;
    let commitment_elapsed_progress_ratio = 1.0
        - spec.remaining_commitment_trading_days as f64
            / spec.original_commitment_duration_trading_days as f64;
    let frozen_reset_option_present_value_100 = spec.unrestricted_reset_option_value_100
        * spec.board_post_expiry_reset_propensity_probability
        * (-(spec.discount_rate + 0.35) * total_years_until_earliest_reset_board_proposal).exp();
    let commitment_freeze_valuation_penalty_100 =
        (spec.unrestricted_reset_option_value_100 - frozen_reset_option_present_value_100).max(0.0);
    let ex_reset = spec.pure_bond_floor_100 + spec.vanilla_conversion_option_value_100;
    let model_cb_fair_value_under_commitment_100 = ex_reset + frozen_reset_option_present_value_100;
    let model_cb_fair_value_if_reset_proposed_at_expiry_100 =
        ex_reset + spec.unrestricted_reset_option_value_100;
    let downside_cushion_to_ex_reset_fair_value_100 = spec.cb_market_dirty_price_100 - ex_reset;
    let expiry_unlock_expected_rebound_100 = spec.unrestricted_reset_option_value_100
        * spec.board_post_expiry_reset_propensity_probability
        - downside_cushion_to_ex_reset_fair_value_100;

    let report = CbNonResetCommitmentWindowReport {
        remaining_commitment_years,
        additional_qualifying_days_after_commitment_expiry,
        total_years_until_earliest_reset_board_proposal,
        commitment_elapsed_progress_ratio,
        frozen_reset_option_present_value_100,
        commitment_freeze_valuation_penalty_100,
        model_cb_fair_value_under_commitment_100,
        model_cb_fair_value_if_reset_proposed_at_expiry_100,
        expiry_unlock_expected_rebound_100,
        downside_cushion_to_ex_reset_fair_value_100,
    };
    if [
        report.remaining_commitment_years,
        report.total_years_until_earliest_reset_board_proposal,
        report.commitment_elapsed_progress_ratio,
        report.frozen_reset_option_present_value_100,
        report.commitment_freeze_valuation_penalty_100,
        report.model_cb_fair_value_under_commitment_100,
        report.model_cb_fair_value_if_reset_proposed_at_expiry_100,
        report.expiry_unlock_expected_rebound_100,
        report.downside_cushion_to_ex_reset_fair_value_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-reset commitment result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStateOwnedFinancialResetVetoSpec {
    pub stock_spot_price: f64,
    pub current_conversion_price: f64,
    pub audited_bps: f64,
    pub state_owned_historical_cost_floor_price: f64,
    pub expected_annual_dividend_per_share: f64,
    pub remaining_maturity_years: f64,
    pub forced_call_trigger_ratio: f64,
    pub is_state_owned_or_financial_issuer: bool,
}

impl CbStateOwnedFinancialResetVetoSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        audited_bps: f64,
        state_owned_historical_cost_floor_price: f64,
        expected_annual_dividend_per_share: f64,
        forced_call_trigger_ratio: f64,
        is_state_owned_or_financial_issuer: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        validated_bridge(ctx)?;
        let current_conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let remaining_maturity_years =
            ((ctx.contract.spec.spec.maturity_date - ctx.contract.valuation_date) as f64 / 365.0)
                .clamp(0.01, 6.0);
        let spec = Self {
            stock_spot_price: ctx.market.spot,
            current_conversion_price,
            audited_bps,
            state_owned_historical_cost_floor_price,
            expected_annual_dividend_per_share,
            remaining_maturity_years,
            forced_call_trigger_ratio,
            is_state_owned_or_financial_issuer,
        };
        let _ = evaluate_cb_state_owned_financial_reset_veto_and_passive_conversion(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStateOwnedFinancialResetVetoReport {
    pub effective_institutional_reset_floor_price: f64,
    pub is_active_reset_vetoed_by_institutional_floor: bool,
    pub max_permissible_active_reset_price: f64,
    pub remaining_full_dividend_cycles: f64,
    pub cumulative_passive_dividend_deduction: f64,
    pub projected_terminal_passive_conversion_price: f64,
    pub current_forced_call_trigger_stock_price: f64,
    pub projected_terminal_forced_call_trigger_stock_price: f64,
    pub required_stock_cagr_without_passive_dividend_reset: f64,
    pub required_stock_cagr_with_passive_dividend_reset: f64,
    pub passive_dividend_cagr_relief: f64,
}

pub fn evaluate_cb_state_owned_financial_reset_veto_and_passive_conversion(
    spec: &CbStateOwnedFinancialResetVetoSpec,
) -> Result<CbStateOwnedFinancialResetVetoReport, crate::errors::CcbError> {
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
    if !spec.audited_bps.is_finite() || spec.audited_bps <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "audited BPS must be finite and positive".into(),
        ));
    }
    if !spec.state_owned_historical_cost_floor_price.is_finite()
        || spec.state_owned_historical_cost_floor_price <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "historical cost floor must be finite and positive".into(),
        ));
    }
    if !spec.expected_annual_dividend_per_share.is_finite()
        || spec.expected_annual_dividend_per_share < 0.0
        || spec.expected_annual_dividend_per_share > 0.25 * spec.stock_spot_price
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "annual dividend must be finite and within 25 percent of spot".into(),
        ));
    }
    if !spec.remaining_maturity_years.is_finite()
        || spec.remaining_maturity_years <= 0.0
        || spec.remaining_maturity_years > 6.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "remaining maturity must be finite and in (0, 6] years".into(),
        ));
    }
    if !spec.forced_call_trigger_ratio.is_finite()
        || !(1.20..=1.35).contains(&spec.forced_call_trigger_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "forced-call trigger ratio must be finite and in [1.20, 1.35]".into(),
        ));
    }

    let effective_institutional_reset_floor_price = if spec.is_state_owned_or_financial_issuer {
        spec.audited_bps
            .max(spec.state_owned_historical_cost_floor_price)
    } else {
        spec.audited_bps
    };
    let is_active_reset_vetoed_by_institutional_floor =
        spec.current_conversion_price <= effective_institutional_reset_floor_price;
    let max_permissible_active_reset_price = spec
        .current_conversion_price
        .min(effective_institutional_reset_floor_price);
    let remaining_full_dividend_cycles = spec.remaining_maturity_years.floor();
    let cumulative_passive_dividend_deduction =
        remaining_full_dividend_cycles * spec.expected_annual_dividend_per_share;
    let projected_terminal_passive_conversion_price =
        (spec.current_conversion_price - cumulative_passive_dividend_deduction).max(1.0);
    let current_forced_call_trigger_stock_price =
        spec.current_conversion_price * spec.forced_call_trigger_ratio;
    let projected_terminal_forced_call_trigger_stock_price =
        projected_terminal_passive_conversion_price * spec.forced_call_trigger_ratio;
    let required_return = |target| {
        (log_ratio(target, spec.stock_spot_price) / spec.remaining_maturity_years)
            .exp_m1()
            .max(0.)
    };
    let required_stock_cagr_without_passive_dividend_reset =
        required_return(current_forced_call_trigger_stock_price);
    let required_stock_cagr_with_passive_dividend_reset =
        required_return(projected_terminal_forced_call_trigger_stock_price);
    let passive_dividend_cagr_relief = (required_stock_cagr_without_passive_dividend_reset
        - required_stock_cagr_with_passive_dividend_reset)
        .max(0.0);

    let report = CbStateOwnedFinancialResetVetoReport {
        effective_institutional_reset_floor_price,
        is_active_reset_vetoed_by_institutional_floor,
        max_permissible_active_reset_price,
        remaining_full_dividend_cycles,
        cumulative_passive_dividend_deduction,
        projected_terminal_passive_conversion_price,
        current_forced_call_trigger_stock_price,
        projected_terminal_forced_call_trigger_stock_price,
        required_stock_cagr_without_passive_dividend_reset,
        required_stock_cagr_with_passive_dividend_reset,
        passive_dividend_cagr_relief,
    };
    if [
        report.effective_institutional_reset_floor_price,
        report.max_permissible_active_reset_price,
        report.remaining_full_dividend_cycles,
        report.cumulative_passive_dividend_deduction,
        report.projected_terminal_passive_conversion_price,
        report.current_forced_call_trigger_stock_price,
        report.projected_terminal_forced_call_trigger_stock_price,
        report.required_stock_cagr_without_passive_dividend_reset,
        report.required_stock_cagr_with_passive_dividend_reset,
        report.passive_dividend_cagr_relief,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "state-owned reset-veto result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDownwardResetEgmVotingGameSpec {
    pub pre_proposal_cb_price_yuan: f64,
    pub post_board_proposal_cb_price_yuan: f64,
    pub stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub statutory_floor_conversion_price_yuan: f64,
    pub expected_post_reset_conversion_premium_rate: f64,
    pub controlling_shareholder_equity_fraction: f64,
    pub does_controlling_shareholder_still_hold_cb: bool,
    pub controlling_shareholder_support_probability_if_eligible: f64,
    /// Eligible minority attendance, including abstentions and excluding recused holders.
    pub minority_attending_equity_turnout_fraction: f64,
    pub minority_pro_reset_vote_fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDownwardResetEgmVotingGameReport {
    pub eligible_insider_voting_weight: f64,
    pub eligible_minority_attending_voting_weight: f64,
    pub expected_pro_reset_vote_share_of_attending: f64,
    /// Inclusive vote decision before rounding the displayed percentage.
    pub passes_two_thirds_supermajority_in_expectation: bool,
    pub estimated_egm_approval_probability: f64,
    pub approved_floor_reset_parity_100: f64,
    pub approved_target_cb_price_yuan: f64,
    pub vetoed_fallback_cb_price_yuan: f64,
    pub probability_weighted_egm_cb_price_yuan: f64,
    pub market_implied_approval_probability_at_post_proposal_price: f64,
    pub egm_event_arbitrage_edge_bps: f64,
}

pub fn evaluate_cb_downward_reset_egm_voting_and_veto_arbitrage(
    spec: &CbDownwardResetEgmVotingGameSpec,
) -> Result<CbDownwardResetEgmVotingGameReport, crate::errors::CcbError> {
    let valid = spec.pre_proposal_cb_price_yuan.is_finite()
        && spec.post_board_proposal_cb_price_yuan.is_finite()
        && spec.stock_price_yuan.is_finite()
        && spec.current_conversion_price_yuan.is_finite()
        && spec.statutory_floor_conversion_price_yuan.is_finite()
        && spec.expected_post_reset_conversion_premium_rate.is_finite()
        && spec.controlling_shareholder_equity_fraction.is_finite()
        && spec
            .controlling_shareholder_support_probability_if_eligible
            .is_finite()
        && spec.minority_attending_equity_turnout_fraction.is_finite()
        && spec.minority_pro_reset_vote_fraction.is_finite()
        && (70.0..=150.0).contains(&spec.pre_proposal_cb_price_yuan)
        && (75.0..=160.0).contains(&spec.post_board_proposal_cb_price_yuan)
        && spec.post_board_proposal_cb_price_yuan >= spec.pre_proposal_cb_price_yuan
        && spec.stock_price_yuan > 1.0
        && spec.stock_price_yuan <= 1_000.0
        && spec.current_conversion_price_yuan > 1.0
        && spec.current_conversion_price_yuan <= 1_000.0
        && spec.statutory_floor_conversion_price_yuan >= 1.0
        && spec.statutory_floor_conversion_price_yuan < spec.current_conversion_price_yuan
        && (0.02..=0.80).contains(&spec.expected_post_reset_conversion_premium_rate)
        && (0.05..=0.80).contains(&spec.controlling_shareholder_equity_fraction)
        && (0.0..=1.0).contains(&spec.controlling_shareholder_support_probability_if_eligible)
        && (0.05..=0.80).contains(&spec.minority_attending_equity_turnout_fraction)
        && (0.05..=0.98).contains(&spec.minority_pro_reset_vote_fraction);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB downward-reset EGM voting game input is invalid".into(),
        ));
    }

    let eligible_insider_voting_weight = if spec.does_controlling_shareholder_still_hold_cb {
        0.0
    } else {
        spec.controlling_shareholder_equity_fraction
    };
    let eligible_minority_attending_voting_weight = minority_attendance(
        spec.controlling_shareholder_equity_fraction,
        spec.minority_attending_equity_turnout_fraction,
    );
    let (
        expected_pro_reset_vote_share_of_attending,
        passes_two_thirds_supermajority_in_expectation,
    ) = reset_vote(
        eligible_insider_voting_weight,
        spec.controlling_shareholder_support_probability_if_eligible,
        eligible_minority_attending_voting_weight,
        spec.minority_pro_reset_vote_fraction,
    );
    let vote_margin = expected_pro_reset_vote_share_of_attending - RESET_SUPERMAJORITY;
    let estimated_egm_approval_probability =
        (1.0 / (1.0 + (-12.0 * vote_margin).exp())).clamp(0.01, 0.99);
    let approved_floor_reset_parity_100 =
        100.0 * spec.stock_price_yuan / spec.statutory_floor_conversion_price_yuan;
    let approved_target_cb_price_yuan = (approved_floor_reset_parity_100
        * (1.0 + spec.expected_post_reset_conversion_premium_rate))
        .max(spec.post_board_proposal_cb_price_yuan);
    let vetoed_fallback_cb_price_yuan = spec.pre_proposal_cb_price_yuan * 0.985;
    let probability_weighted_egm_cb_price_yuan = estimated_egm_approval_probability
        * approved_target_cb_price_yuan
        + (1.0 - estimated_egm_approval_probability) * vetoed_fallback_cb_price_yuan;
    let price_span = (approved_target_cb_price_yuan - vetoed_fallback_cb_price_yuan).max(1e-6);
    let market_implied_approval_probability_at_post_proposal_price =
        ((spec.post_board_proposal_cb_price_yuan - vetoed_fallback_cb_price_yuan) / price_span)
            .clamp(0.0, 1.0);
    let egm_event_arbitrage_edge_bps = 10_000.0
        * (probability_weighted_egm_cb_price_yuan - spec.post_board_proposal_cb_price_yuan)
        / spec.post_board_proposal_cb_price_yuan;

    let report = CbDownwardResetEgmVotingGameReport {
        eligible_insider_voting_weight,
        eligible_minority_attending_voting_weight,
        expected_pro_reset_vote_share_of_attending,
        passes_two_thirds_supermajority_in_expectation,
        estimated_egm_approval_probability,
        approved_floor_reset_parity_100,
        approved_target_cb_price_yuan,
        vetoed_fallback_cb_price_yuan,
        probability_weighted_egm_cb_price_yuan,
        market_implied_approval_probability_at_post_proposal_price,
        egm_event_arbitrage_edge_bps,
    };
    let numeric_fields = [
        report.eligible_insider_voting_weight,
        report.eligible_minority_attending_voting_weight,
        report.expected_pro_reset_vote_share_of_attending,
        report.estimated_egm_approval_probability,
        report.approved_floor_reset_parity_100,
        report.approved_target_cb_price_yuan,
        report.vetoed_fallback_cb_price_yuan,
        report.probability_weighted_egm_cb_price_yuan,
        report.market_implied_approval_probability_at_post_proposal_price,
        report.egm_event_arbitrage_edge_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB downward-reset EGM voting game result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNonResetCommitmentExpiryCountdownSpec {
    pub current_cb_price_yuan: f64,
    pub pure_bond_floor_yuan: f64,
    pub stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub statutory_reset_floor_price_yuan: f64,
    pub reset_trigger_ratio: f64,
    pub remaining_lockup_trading_days: usize,
    pub post_expiry_required_trigger_days: usize,
    pub post_expiry_reset_proposal_probability: f64,
    pub post_reset_target_conversion_premium_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNonResetCommitmentExpiryCountdownReport {
    pub current_parity_100: f64,
    pub stock_to_reset_trigger_ratio: f64,
    pub is_stock_deep_in_reset_trigger_zone: bool,
    pub post_reset_floor_parity_100: f64,
    pub post_reset_target_cb_price_yuan: f64,
    pub gross_reset_option_uplift_yuan: f64,
    pub total_trading_days_to_earliest_proposal: usize,
    pub probability_weighted_expected_cb_price_yuan: f64,
    pub expected_annualized_countdown_return: f64,
    pub is_prime_countdown_ambush_window: bool,
}

pub fn evaluate_cb_non_reset_commitment_expiry_countdown_ambush(
    spec: &CbNonResetCommitmentExpiryCountdownSpec,
) -> Result<CbNonResetCommitmentExpiryCountdownReport, crate::errors::CcbError> {
    let valid = [
        spec.current_cb_price_yuan,
        spec.pure_bond_floor_yuan,
        spec.stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.statutory_reset_floor_price_yuan,
        spec.reset_trigger_ratio,
        spec.post_expiry_reset_proposal_probability,
        spec.post_reset_target_conversion_premium_rate,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (65.0..=135.0).contains(&spec.current_cb_price_yuan)
        && (55.0..=115.0).contains(&spec.pure_bond_floor_yuan)
        && spec.pure_bond_floor_yuan <= spec.current_cb_price_yuan
        && spec.stock_price_yuan > 1.0
        && spec.stock_price_yuan <= 1_000.0
        && spec.current_conversion_price_yuan > 1.0
        && spec.current_conversion_price_yuan <= 1_000.0
        && spec.statutory_reset_floor_price_yuan >= 1.0
        && spec.statutory_reset_floor_price_yuan < spec.current_conversion_price_yuan
        && (0.70..=0.90).contains(&spec.reset_trigger_ratio)
        && (1..=120).contains(&spec.remaining_lockup_trading_days)
        && (1..=15).contains(&spec.post_expiry_required_trigger_days)
        && (0.05..=0.95).contains(&spec.post_expiry_reset_proposal_probability)
        && (0.05..=0.60).contains(&spec.post_reset_target_conversion_premium_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB non-reset commitment expiry countdown input is invalid".into(),
        ));
    }

    let current_parity_100 = 100.0 * spec.stock_price_yuan / spec.current_conversion_price_yuan;
    let trigger_price = spec.reset_trigger_ratio * spec.current_conversion_price_yuan;
    let stock_to_reset_trigger_ratio = spec.stock_price_yuan / trigger_price;
    let is_stock_deep_in_reset_trigger_zone = stock_to_reset_trigger_ratio <= 0.95;
    let post_reset_floor_parity_100 =
        100.0 * spec.stock_price_yuan / spec.statutory_reset_floor_price_yuan;
    let post_reset_target_cb_price_yuan = (post_reset_floor_parity_100
        * (1.0 + spec.post_reset_target_conversion_premium_rate))
        .max(spec.current_cb_price_yuan);
    let gross_reset_option_uplift_yuan =
        post_reset_target_cb_price_yuan - spec.current_cb_price_yuan;
    let total_trading_days_to_earliest_proposal =
        spec.remaining_lockup_trading_days + spec.post_expiry_required_trigger_days;
    let no_reset_fallback_price = (0.5 * (spec.current_cb_price_yuan + spec.pure_bond_floor_yuan))
        .max(spec.pure_bond_floor_yuan);
    let probability_weighted_expected_cb_price_yuan = spec.post_expiry_reset_proposal_probability
        * post_reset_target_cb_price_yuan
        + (1.0 - spec.post_expiry_reset_proposal_probability) * no_reset_fallback_price;
    let period_return = (probability_weighted_expected_cb_price_yuan - spec.current_cb_price_yuan)
        / spec.current_cb_price_yuan;
    let expected_annualized_countdown_return =
        period_return * (242.0 / total_trading_days_to_earliest_proposal as f64);
    let report = CbNonResetCommitmentExpiryCountdownReport {
        current_parity_100,
        stock_to_reset_trigger_ratio,
        is_stock_deep_in_reset_trigger_zone,
        post_reset_floor_parity_100,
        post_reset_target_cb_price_yuan,
        gross_reset_option_uplift_yuan,
        total_trading_days_to_earliest_proposal,
        probability_weighted_expected_cb_price_yuan,
        expected_annualized_countdown_return,
        is_prime_countdown_ambush_window: is_stock_deep_in_reset_trigger_zone
            && spec.remaining_lockup_trading_days <= 25
            && expected_annualized_countdown_return >= 0.15,
    };
    let numeric_fields = [
        report.current_parity_100,
        report.stock_to_reset_trigger_ratio,
        report.post_reset_floor_parity_100,
        report.post_reset_target_cb_price_yuan,
        report.gross_reset_option_uplift_yuan,
        report.probability_weighted_expected_cb_price_yuan,
        report.expected_annualized_countdown_return,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB non-reset commitment expiry countdown result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDownwardResetPropensityPredictionSpec {
    pub market_cb_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub audited_bps_yuan: f64,
    pub days_below_reset_trigger: usize,
    pub required_trigger_days: usize,
    pub insider_unconverted_cb_holding_fraction: f64,
    pub short_term_debt_to_unrestricted_cash_ratio: f64,
    pub is_within_put_or_final_two_year_window: bool,
    pub post_reset_expected_conversion_premium_rate: f64,
}

impl CbDownwardResetPropensityPredictionSpec {
    /// Build a validated reset scenario; holding and funding inputs are assumptions.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let market_cb_price_yuan = bridge.effective_dirty_price_per_100.clamp(75.0, 120.0);
        let raw_conv = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(2.5, 280.0);
        let current_stock_price_yuan = ctx.market.spot.clamp(1.2, (raw_conv * 0.82).max(1.5));
        let current_conversion_price_yuan = raw_conv.max(current_stock_price_yuan + 0.5);
        let spec = Self {
            market_cb_price_yuan,
            current_stock_price_yuan,
            current_conversion_price_yuan,
            audited_bps_yuan: (current_stock_price_yuan * 0.78).clamp(0.60, 180.0),
            days_below_reset_trigger: 12,
            required_trigger_days: 15,
            insider_unconverted_cb_holding_fraction: 0.35,
            short_term_debt_to_unrestricted_cash_ratio: 1.6,
            is_within_put_or_final_two_year_window: true,
            post_reset_expected_conversion_premium_rate: 0.18,
        };
        let _ = evaluate_cb_downward_reset_propensity_prediction_and_event_alpha(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDownwardResetPropensityPredictionReport {
    pub trigger_counting_progress_ratio: f64,
    pub bps_headroom_for_parity_reset_fraction: f64,
    pub achievable_reset_floor_conversion_price_yuan: f64,
    pub post_reset_theoretical_cb_price_yuan: f64,
    pub reset_event_upside_yuan: f64,
    pub composite_reset_propensity_probability: f64,
    pub expected_reset_ambush_alpha_yuan: f64,
}

pub fn evaluate_cb_downward_reset_propensity_prediction_and_event_alpha(
    spec: &CbDownwardResetPropensityPredictionSpec,
) -> Result<CbDownwardResetPropensityPredictionReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.market_cb_price_yuan,
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.audited_bps_yuan,
        spec.insider_unconverted_cb_holding_fraction,
        spec.short_term_debt_to_unrestricted_cash_ratio,
        spec.post_reset_expected_conversion_premium_rate,
    ];
    let valid = all_finite(&finite_fields)
        && (70.0..=125.0).contains(&spec.market_cb_price_yuan)
        && (1.0..=200.0).contains(&spec.current_stock_price_yuan)
        && spec.current_stock_price_yuan < spec.current_conversion_price_yuan
        && spec.current_conversion_price_yuan <= 300.0
        && (0.50..=200.0).contains(&spec.audited_bps_yuan)
        && (10..=20).contains(&spec.required_trigger_days)
        && spec.days_below_reset_trigger <= spec.required_trigger_days
        && (0.0..=0.85).contains(&spec.insider_unconverted_cb_holding_fraction)
        && (0.10..=10.0).contains(&spec.short_term_debt_to_unrestricted_cash_ratio)
        && (0.0..=0.50).contains(&spec.post_reset_expected_conversion_premium_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB downward reset propensity prediction input is invalid".into(),
        ));
    }

    let trigger_counting_progress_ratio =
        (spec.days_below_reset_trigger as f64) / (spec.required_trigger_days as f64);
    let bps_headroom_for_parity_reset_fraction =
        ((spec.current_stock_price_yuan - spec.audited_bps_yuan) / spec.current_stock_price_yuan)
            .clamp(-1.0, 1.0);
    let achievable_reset_floor_conversion_price_yuan = spec
        .current_stock_price_yuan
        .max(spec.audited_bps_yuan)
        .min(spec.current_conversion_price_yuan);
    let post_reset_parity_yuan =
        (100.0 / achievable_reset_floor_conversion_price_yuan) * spec.current_stock_price_yuan;
    let post_reset_theoretical_cb_price_yuan = (post_reset_parity_yuan
        * (1.0 + spec.post_reset_expected_conversion_premium_rate))
        .max(spec.market_cb_price_yuan);
    let reset_event_upside_yuan =
        (post_reset_theoretical_cb_price_yuan - spec.market_cb_price_yuan).max(0.0);
    let put_window_bonus = if spec.is_within_put_or_final_two_year_window {
        0.25
    } else {
        0.0
    };
    let bps_penalty = if spec.audited_bps_yuan >= spec.current_stock_price_yuan {
        -0.25
    } else {
        0.10
    };
    let composite_reset_propensity_probability = (0.15 * trigger_counting_progress_ratio
        + 0.30 * spec.insider_unconverted_cb_holding_fraction
        + 0.20 * (spec.short_term_debt_to_unrestricted_cash_ratio / 3.0).min(1.0)
        + put_window_bonus
        + bps_penalty)
        .clamp(0.02, 0.95);
    let expected_reset_ambush_alpha_yuan =
        composite_reset_propensity_probability * reset_event_upside_yuan;
    let report = CbDownwardResetPropensityPredictionReport {
        trigger_counting_progress_ratio,
        bps_headroom_for_parity_reset_fraction,
        achievable_reset_floor_conversion_price_yuan,
        post_reset_theoretical_cb_price_yuan,
        reset_event_upside_yuan,
        composite_reset_propensity_probability,
        expected_reset_ambush_alpha_yuan,
    };
    let numeric_fields = [
        report.trigger_counting_progress_ratio,
        report.bps_headroom_for_parity_reset_fraction,
        report.achievable_reset_floor_conversion_price_yuan,
        report.post_reset_theoretical_cb_price_yuan,
        report.reset_event_upside_yuan,
        report.composite_reset_propensity_probability,
        report.expected_reset_ambush_alpha_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB downward reset propensity prediction result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbResetDualAnchorRatchetGameSpec {
    pub pre_reset_conversion_price_yuan: f64,
    pub board_day_ma20_stock_price_yuan: f64,
    pub board_day_prev_close_stock_price_yuan: f64,
    pub agm_day_ma20_stock_price_yuan: f64,
    pub agm_day_prev_close_stock_price_yuan: f64,
    pub audited_bps_floor_yuan: f64,
    pub par_value_per_share_yuan: f64,
    pub issuer_target_reset_price_yuan: f64,
    pub current_cb_market_price_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbResetDualAnchorRatchetGameReport {
    pub board_day_statutory_floor_yuan: f64,
    pub agm_day_statutory_floor_yuan: f64,
    pub effective_dual_anchor_reset_floor_yuan: f64,
    pub agm_rally_floor_ratchet_up_yuan: f64,
    pub final_executable_conversion_price_yuan: f64,
    pub passive_under_reset_gap_yuan: f64,
    pub post_reset_conversion_parity_yuan: f64,
    pub is_reset_proposal_rendered_ineffective: bool,
}

pub fn evaluate_cb_reset_dual_anchor_ratchet_and_agm_floor_shift(
    spec: &CbResetDualAnchorRatchetGameSpec,
) -> Result<CbResetDualAnchorRatchetGameReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.pre_reset_conversion_price_yuan,
        spec.board_day_ma20_stock_price_yuan,
        spec.board_day_prev_close_stock_price_yuan,
        spec.agm_day_ma20_stock_price_yuan,
        spec.agm_day_prev_close_stock_price_yuan,
        spec.audited_bps_floor_yuan,
        spec.par_value_per_share_yuan,
        spec.issuer_target_reset_price_yuan,
        spec.current_cb_market_price_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (2.0..=500.0).contains(&spec.pre_reset_conversion_price_yuan)
        && (1.0..=500.0).contains(&spec.board_day_ma20_stock_price_yuan)
        && (1.0..=500.0).contains(&spec.board_day_prev_close_stock_price_yuan)
        && (1.0..=500.0).contains(&spec.agm_day_ma20_stock_price_yuan)
        && (1.0..=500.0).contains(&spec.agm_day_prev_close_stock_price_yuan)
        && (0.5..=300.0).contains(&spec.audited_bps_floor_yuan)
        && (0.1..=10.0).contains(&spec.par_value_per_share_yuan)
        && (1.0..=500.0).contains(&spec.issuer_target_reset_price_yuan)
        && spec.issuer_target_reset_price_yuan <= spec.pre_reset_conversion_price_yuan
        && (70.0..=250.0).contains(&spec.current_cb_market_price_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB dual-anchor reset ratchet input is invalid".into(),
        ));
    }

    let hard_accounting_floor_yuan = spec
        .audited_bps_floor_yuan
        .max(spec.par_value_per_share_yuan);
    let board_day_statutory_floor_yuan = spec
        .board_day_ma20_stock_price_yuan
        .max(spec.board_day_prev_close_stock_price_yuan)
        .max(hard_accounting_floor_yuan);
    let agm_day_statutory_floor_yuan = spec
        .agm_day_ma20_stock_price_yuan
        .max(spec.agm_day_prev_close_stock_price_yuan)
        .max(hard_accounting_floor_yuan);
    let effective_dual_anchor_reset_floor_yuan =
        board_day_statutory_floor_yuan.max(agm_day_statutory_floor_yuan);
    let agm_rally_floor_ratchet_up_yuan =
        (agm_day_statutory_floor_yuan - board_day_statutory_floor_yuan).max(0.0);
    let final_executable_conversion_price_yuan = spec
        .issuer_target_reset_price_yuan
        .max(effective_dual_anchor_reset_floor_yuan)
        .min(spec.pre_reset_conversion_price_yuan);
    let passive_under_reset_gap_yuan =
        (final_executable_conversion_price_yuan - spec.issuer_target_reset_price_yuan).max(0.0);
    let post_reset_conversion_parity_yuan =
        (100.0 / final_executable_conversion_price_yuan) * spec.agm_day_prev_close_stock_price_yuan;
    let is_reset_proposal_rendered_ineffective =
        effective_dual_anchor_reset_floor_yuan >= spec.pre_reset_conversion_price_yuan - 1e-9;
    let report = CbResetDualAnchorRatchetGameReport {
        board_day_statutory_floor_yuan,
        agm_day_statutory_floor_yuan,
        effective_dual_anchor_reset_floor_yuan,
        agm_rally_floor_ratchet_up_yuan,
        final_executable_conversion_price_yuan,
        passive_under_reset_gap_yuan,
        post_reset_conversion_parity_yuan,
        is_reset_proposal_rendered_ineffective,
    };
    let numeric_fields = [
        report.board_day_statutory_floor_yuan,
        report.agm_day_statutory_floor_yuan,
        report.effective_dual_anchor_reset_floor_yuan,
        report.agm_rally_floor_ratchet_up_yuan,
        report.final_executable_conversion_price_yuan,
        report.passive_under_reset_gap_yuan,
        report.post_reset_conversion_parity_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB dual-anchor reset ratchet result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Supplied reset probabilities, depth, and selling-volume scenario between a
/// board proposal and shareholder resolution; no transaction or legal inference.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreResetBoardProposalLeakageAndCarEventSpec {
    pub untouched_baseline_cb_price_per_100: f64,
    pub full_floor_reset_theoretical_cb_price_per_100: f64,
    pub expected_actual_reset_depth_fraction_of_max: f64,
    pub pre_proposal_front_run_implied_probability: f64,
    pub post_proposal_agm_approval_probability: f64,
    pub proposal_to_agm_trading_days: usize,
    pub controller_and_arb_cb_sell_volume_million_yuan: f64,
    pub window_average_daily_cb_turnover_million_yuan: f64,
    pub price_impact_lambda_per_turnover_multiple: f64,
    pub benchmark_daily_cb_index_return: f64,
    pub round_trip_execution_cost_bps: f64,
}

impl CbPreResetBoardProposalLeakageAndCarEventSpec {
    /// Use the effective dirty quote as the untouched baseline; reset valuation,
    /// probabilities, flows, and benchmark returns remain caller-supplied scenarios.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        full_floor_reset_theoretical_cb_price_per_100: f64,
        expected_actual_reset_depth_fraction_of_max: f64,
        pre_proposal_front_run_implied_probability: f64,
        post_proposal_agm_approval_probability: f64,
        proposal_to_agm_trading_days: usize,
        controller_and_arb_cb_sell_volume_million_yuan: f64,
        window_average_daily_cb_turnover_million_yuan: f64,
        price_impact_lambda_per_turnover_multiple: f64,
        benchmark_daily_cb_index_return: f64,
        round_trip_execution_cost_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let candidate = Self {
            untouched_baseline_cb_price_per_100: bridge.effective_dirty_price_per_100,
            full_floor_reset_theoretical_cb_price_per_100,
            expected_actual_reset_depth_fraction_of_max,
            pre_proposal_front_run_implied_probability,
            post_proposal_agm_approval_probability,
            proposal_to_agm_trading_days,
            controller_and_arb_cb_sell_volume_million_yuan,
            window_average_daily_cb_turnover_million_yuan,
            price_impact_lambda_per_turnover_multiple,
            benchmark_daily_cb_index_return,
            round_trip_execution_cost_bps,
        };
        evaluate_cb_pre_reset_board_proposal_leakage_and_car_event(&candidate)?;
        Ok(candidate)
    }
}

/// CAR fields ending in `_pct` are decimal returns (0.01 means one percent).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreResetBoardProposalLeakageAndCarEventReport {
    pub expected_post_agm_approved_cb_price_per_100: f64,
    pub pre_proposal_runup_cb_price_per_100: f64,
    pub post_proposal_open_equilibrium_cb_price_per_100: f64,
    pub pre_proposal_leakage_car_pct: f64,
    pub proposal_announcement_day_jump_car_pct: f64,
    pub pre_agm_selling_pressure_price_drag_per_100: f64,
    pub agm_resolution_surprise_return_pct: f64,
    pub proposal_to_agm_holding_window_car_pct: f64,
    pub full_cycle_cumulative_abnormal_return_pct: f64,
    pub net_exit_at_proposal_open_vs_hold_to_agm_edge_bps: f64,
    pub is_sell_on_board_proposal_news_optimal: bool,
}

/// Evaluate the supplied three-window price path with linear benchmark returns.
/// The terminal scenario assumes approval at the supplied reset depth, less
/// exponential selling impact and a price floor; it is not an empirical CAR fit
/// or an unconditional probability-weighted post-vote price forecast.
pub fn evaluate_cb_pre_reset_board_proposal_leakage_and_car_event(
    spec: &CbPreResetBoardProposalLeakageAndCarEventSpec,
) -> Result<CbPreResetBoardProposalLeakageAndCarEventReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.untouched_baseline_cb_price_per_100,
        spec.full_floor_reset_theoretical_cb_price_per_100,
        spec.expected_actual_reset_depth_fraction_of_max,
        spec.pre_proposal_front_run_implied_probability,
        spec.post_proposal_agm_approval_probability,
        spec.controller_and_arb_cb_sell_volume_million_yuan,
        spec.window_average_daily_cb_turnover_million_yuan,
        spec.price_impact_lambda_per_turnover_multiple,
        spec.benchmark_daily_cb_index_return,
        spec.round_trip_execution_cost_bps,
    ];
    let valid = all_finite(&finite_fields)
        && (60.0..=200.0).contains(&spec.untouched_baseline_cb_price_per_100)
        && (70.0..=300.0).contains(&spec.full_floor_reset_theoretical_cb_price_per_100)
        && spec.full_floor_reset_theoretical_cb_price_per_100
            > spec.untouched_baseline_cb_price_per_100
        && (0.05..=1.0).contains(&spec.expected_actual_reset_depth_fraction_of_max)
        && (0.0..=0.95).contains(&spec.pre_proposal_front_run_implied_probability)
        && (0.05..=1.0).contains(&spec.post_proposal_agm_approval_probability)
        && spec.post_proposal_agm_approval_probability
            > spec.pre_proposal_front_run_implied_probability
        && (3..=30).contains(&spec.proposal_to_agm_trading_days)
        && (0.0..=20_000.0).contains(&spec.controller_and_arb_cb_sell_volume_million_yuan)
        && (1.0..=50_000.0).contains(&spec.window_average_daily_cb_turnover_million_yuan)
        && (0.0..=0.20).contains(&spec.price_impact_lambda_per_turnover_multiple)
        && (-0.05..=0.05).contains(&spec.benchmark_daily_cb_index_return)
        && (0.0..=200.0).contains(&spec.round_trip_execution_cost_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb pre-reset board proposal leakage and car event spec".to_string(),
        ));
    }
    let max_uplift = spec.full_floor_reset_theoretical_cb_price_per_100
        - spec.untouched_baseline_cb_price_per_100;
    let expected_post_agm_approved_cb_price_per_100 = spec.untouched_baseline_cb_price_per_100
        + spec.expected_actual_reset_depth_fraction_of_max * max_uplift;
    let pre_proposal_runup_cb_price_per_100 = spec.untouched_baseline_cb_price_per_100
        + spec.pre_proposal_front_run_implied_probability * max_uplift;
    let post_proposal_open_equilibrium_cb_price_per_100 = spec.untouched_baseline_cb_price_per_100
        + spec.post_proposal_agm_approval_probability
            * spec.expected_actual_reset_depth_fraction_of_max
            * max_uplift;
    let pre_proposal_leakage_car_pct = (pre_proposal_runup_cb_price_per_100
        - spec.untouched_baseline_cb_price_per_100)
        / spec.untouched_baseline_cb_price_per_100
        - spec.benchmark_daily_cb_index_return;
    let proposal_announcement_day_jump_car_pct = (post_proposal_open_equilibrium_cb_price_per_100
        - pre_proposal_runup_cb_price_per_100)
        / pre_proposal_runup_cb_price_per_100
        - spec.benchmark_daily_cb_index_return;
    let window_turnover = spec.window_average_daily_cb_turnover_million_yuan
        * (spec.proposal_to_agm_trading_days as f64);
    let sell_turnover_multiple =
        spec.controller_and_arb_cb_sell_volume_million_yuan / window_turnover;
    let pre_agm_selling_pressure_price_drag_per_100 =
        post_proposal_open_equilibrium_cb_price_per_100
            * (1.0
                - (-spec.price_impact_lambda_per_turnover_multiple * sell_turnover_multiple).exp());
    let realized_agm_cb_price = (expected_post_agm_approved_cb_price_per_100
        - pre_agm_selling_pressure_price_drag_per_100)
        .max(50.0);
    let agm_resolution_surprise_return_pct = (realized_agm_cb_price
        - post_proposal_open_equilibrium_cb_price_per_100)
        / post_proposal_open_equilibrium_cb_price_per_100;
    let window_benchmark_return =
        (spec.proposal_to_agm_trading_days as f64) * spec.benchmark_daily_cb_index_return;
    let proposal_to_agm_holding_window_car_pct =
        agm_resolution_surprise_return_pct - window_benchmark_return;
    let full_cycle_cumulative_abnormal_return_pct = (realized_agm_cb_price
        - spec.untouched_baseline_cb_price_per_100)
        / spec.untouched_baseline_cb_price_per_100
        - ((spec.proposal_to_agm_trading_days + 2) as f64) * spec.benchmark_daily_cb_index_return;
    let net_exit_at_proposal_open_vs_hold_to_agm_edge_bps =
        -10_000.0 * proposal_to_agm_holding_window_car_pct - spec.round_trip_execution_cost_bps;
    let is_sell_on_board_proposal_news_optimal =
        net_exit_at_proposal_open_vs_hold_to_agm_edge_bps > 0.0;
    let report = CbPreResetBoardProposalLeakageAndCarEventReport {
        expected_post_agm_approved_cb_price_per_100,
        pre_proposal_runup_cb_price_per_100,
        post_proposal_open_equilibrium_cb_price_per_100,
        pre_proposal_leakage_car_pct,
        proposal_announcement_day_jump_car_pct,
        pre_agm_selling_pressure_price_drag_per_100,
        agm_resolution_surprise_return_pct,
        proposal_to_agm_holding_window_car_pct,
        full_cycle_cumulative_abnormal_return_pct,
        net_exit_at_proposal_open_vs_hold_to_agm_edge_bps,
        is_sell_on_board_proposal_news_optimal,
    };
    if [
        report.expected_post_agm_approved_cb_price_per_100,
        report.pre_proposal_runup_cb_price_per_100,
        report.post_proposal_open_equilibrium_cb_price_per_100,
        report.pre_proposal_leakage_car_pct,
        report.proposal_announcement_day_jump_car_pct,
        report.pre_agm_selling_pressure_price_drag_per_100,
        report.agm_resolution_surprise_return_pct,
        report.proposal_to_agm_holding_window_car_pct,
        report.full_cycle_cumulative_abnormal_return_pct,
        report.net_exit_at_proposal_open_vs_hold_to_agm_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb pre-reset board proposal leakage and car event spec".to_string(),
        ));
    }
    Ok(report)
}

/// Conditional board authorization and floor/rebound scenario for a reset.
/// Authorization, trigger satisfaction, and applicable floors are caller inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpecialBoardLevelResetWithoutAgmAndFloorClauseSpec {
    pub initial_conversion_price_yuan: f64,
    pub pre_reset_conversion_price_yuan: f64,
    pub trigger_day_20d_vwap_yuan: f64,
    pub trigger_day_1d_vwap_yuan: f64,
    pub latest_audited_bps_yuan: f64,
    pub contractual_soft_floor_pct_of_initial: f64,
    pub expected_15d_agm_waiting_stock_rebound_pct: f64,
    pub traditional_agm_non_affiliated_approval_prob: f64,
    pub board_direct_authorization_active: bool,
    pub pre_reset_cb_bond_floor_per_100: f64,
    pub post_reset_option_elasticity_per_parity_point: f64,
}

impl CbSpecialBoardLevelResetWithoutAgmAndFloorClauseSpec {
    /// Resolve initial/current conversion prices and the per-100 bond floor.
    /// VWAPs, audited book value and authorization remain caller inputs; no
    /// context-derived price or floor is clamped into the scenario domain.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        trigger_day_20d_vwap_yuan: f64,
        trigger_day_1d_vwap_yuan: f64,
        latest_audited_bps_yuan: f64,
        contractual_soft_floor_pct_of_initial: f64,
        expected_15d_agm_waiting_stock_rebound_pct: f64,
        traditional_agm_non_affiliated_approval_prob: f64,
        board_direct_authorization_active: bool,
        post_reset_option_elasticity_per_parity_point: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = validated_bridge(ctx)?;
        let candidate = Self {
            initial_conversion_price_yuan: ctx.contract.spec.spec.conversion.initial_price,
            pre_reset_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            trigger_day_20d_vwap_yuan,
            trigger_day_1d_vwap_yuan,
            latest_audited_bps_yuan,
            contractual_soft_floor_pct_of_initial,
            expected_15d_agm_waiting_stock_rebound_pct,
            traditional_agm_non_affiliated_approval_prob,
            board_direct_authorization_active,
            pre_reset_cb_bond_floor_per_100: bridge.engine_bond_floor_per_100,
            post_reset_option_elasticity_per_parity_point,
        };
        evaluate_cb_special_board_level_reset_without_agm_and_floor_clause(&candidate)?;
        Ok(candidate)
    }
}

/// Floor, parity, and linear option-value diagnostics under the supplied reset rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpecialBoardLevelResetWithoutAgmAndFloorClauseReport {
    pub binding_statutory_and_contractual_floor_yuan: f64,
    pub board_direct_reset_conversion_price_yuan: f64,
    pub traditional_agm_expected_reset_conversion_price_yuan: f64,
    pub conversion_price_reduction_advantage_yuan: f64,
    pub board_direct_post_reset_parity_per_100: f64,
    pub traditional_agm_expected_parity_per_100: f64,
    pub parity_uplift_from_board_direct_clause_per_100: f64,
    pub traditional_agm_risk_adjusted_cb_value_per_100: f64,
    pub board_direct_clause_cb_value_per_100: f64,
    pub special_board_reset_clause_valuation_premium_per_100: f64,
    pub is_reset_capped_by_bps_or_soft_floor: bool,
}

fn cb_special_board_level_reset_without_agm_inputs_valid(
    spec: &CbSpecialBoardLevelResetWithoutAgmAndFloorClauseSpec,
) -> bool {
    [
        spec.initial_conversion_price_yuan,
        spec.pre_reset_conversion_price_yuan,
        spec.trigger_day_20d_vwap_yuan,
        spec.trigger_day_1d_vwap_yuan,
        spec.latest_audited_bps_yuan,
        spec.contractual_soft_floor_pct_of_initial,
        spec.expected_15d_agm_waiting_stock_rebound_pct,
        spec.traditional_agm_non_affiliated_approval_prob,
        spec.pre_reset_cb_bond_floor_per_100,
        spec.post_reset_option_elasticity_per_parity_point,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=500.0).contains(&spec.initial_conversion_price_yuan)
        && (1.0..=500.0).contains(&spec.pre_reset_conversion_price_yuan)
        && (0.5..=500.0).contains(&spec.trigger_day_20d_vwap_yuan)
        && (0.5..=500.0).contains(&spec.trigger_day_1d_vwap_yuan)
        && (0.1..=500.0).contains(&spec.latest_audited_bps_yuan)
        && (0.0..=1.0).contains(&spec.contractual_soft_floor_pct_of_initial)
        && (0.0..=0.40).contains(&spec.expected_15d_agm_waiting_stock_rebound_pct)
        && (0.05..=1.0).contains(&spec.traditional_agm_non_affiliated_approval_prob)
        && (60.0..=130.0).contains(&spec.pre_reset_cb_bond_floor_per_100)
        && (0.10..=1.20).contains(&spec.post_reset_option_elasticity_per_parity_point)
}

/// Compare trigger-day execution with a rebound and approval-probability mixture.
/// Inactive authorization uses the expected conversion price, whose reciprocal
/// need not equal expected parity. Positive uplift fields are floored at zero.
pub fn evaluate_cb_special_board_level_reset_without_agm_and_floor_clause(
    spec: &CbSpecialBoardLevelResetWithoutAgmAndFloorClauseSpec,
) -> Result<CbSpecialBoardLevelResetWithoutAgmAndFloorClauseReport, crate::errors::CcbError> {
    if !cb_special_board_level_reset_without_agm_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB special board-level reset without AGM input is invalid".into(),
        ));
    }
    let soft_floor_yuan =
        spec.initial_conversion_price_yuan * spec.contractual_soft_floor_pct_of_initial;
    let binding_statutory_and_contractual_floor_yuan =
        spec.latest_audited_bps_yuan.max(soft_floor_yuan);
    let trigger_day_vwap_anchor_yuan = spec
        .trigger_day_20d_vwap_yuan
        .max(spec.trigger_day_1d_vwap_yuan);
    let raw_board_direct_conv_price = trigger_day_vwap_anchor_yuan
        .max(binding_statutory_and_contractual_floor_yuan)
        .min(spec.pre_reset_conversion_price_yuan);
    let agm_day_vwap_anchor_yuan =
        trigger_day_vwap_anchor_yuan * (1.0 + spec.expected_15d_agm_waiting_stock_rebound_pct);
    let traditional_agm_approved_conv_price_yuan = agm_day_vwap_anchor_yuan
        .max(binding_statutory_and_contractual_floor_yuan)
        .min(spec.pre_reset_conversion_price_yuan);
    let traditional_agm_expected_reset_conversion_price_yuan = spec
        .traditional_agm_non_affiliated_approval_prob
        * traditional_agm_approved_conv_price_yuan
        + (1.0 - spec.traditional_agm_non_affiliated_approval_prob)
            * spec.pre_reset_conversion_price_yuan;
    let board_direct_reset_conversion_price_yuan = if spec.board_direct_authorization_active {
        raw_board_direct_conv_price
    } else {
        traditional_agm_expected_reset_conversion_price_yuan
    };
    let conversion_price_reduction_advantage_yuan =
        (traditional_agm_expected_reset_conversion_price_yuan
            - board_direct_reset_conversion_price_yuan)
            .max(0.0);
    let pre_reset_parity_per_100 =
        (100.0 / spec.pre_reset_conversion_price_yuan) * spec.trigger_day_1d_vwap_yuan;
    let board_direct_post_reset_parity_per_100 =
        (100.0 / board_direct_reset_conversion_price_yuan) * spec.trigger_day_1d_vwap_yuan;
    let traditional_agm_approved_parity_per_100 =
        (100.0 / traditional_agm_approved_conv_price_yuan) * spec.trigger_day_1d_vwap_yuan;
    let traditional_agm_expected_parity_per_100 = spec.traditional_agm_non_affiliated_approval_prob
        * traditional_agm_approved_parity_per_100
        + (1.0 - spec.traditional_agm_non_affiliated_approval_prob) * pre_reset_parity_per_100;
    let parity_uplift_from_board_direct_clause_per_100 =
        (board_direct_post_reset_parity_per_100 - traditional_agm_expected_parity_per_100).max(0.0);
    let traditional_agm_risk_adjusted_cb_value_per_100 = spec.pre_reset_cb_bond_floor_per_100
        + spec.post_reset_option_elasticity_per_parity_point
            * traditional_agm_expected_parity_per_100;
    let board_direct_clause_cb_value_per_100 = spec.pre_reset_cb_bond_floor_per_100
        + spec.post_reset_option_elasticity_per_parity_point
            * board_direct_post_reset_parity_per_100;
    let special_board_reset_clause_valuation_premium_per_100 =
        (board_direct_clause_cb_value_per_100 - traditional_agm_risk_adjusted_cb_value_per_100)
            .max(0.0);
    let is_reset_capped_by_bps_or_soft_floor =
        binding_statutory_and_contractual_floor_yuan > trigger_day_vwap_anchor_yuan;
    let report = CbSpecialBoardLevelResetWithoutAgmAndFloorClauseReport {
        binding_statutory_and_contractual_floor_yuan,
        board_direct_reset_conversion_price_yuan,
        traditional_agm_expected_reset_conversion_price_yuan,
        conversion_price_reduction_advantage_yuan,
        board_direct_post_reset_parity_per_100,
        traditional_agm_expected_parity_per_100,
        parity_uplift_from_board_direct_clause_per_100,
        traditional_agm_risk_adjusted_cb_value_per_100,
        board_direct_clause_cb_value_per_100,
        special_board_reset_clause_valuation_premium_per_100,
        is_reset_capped_by_bps_or_soft_floor,
    };
    if [
        report.binding_statutory_and_contractual_floor_yuan,
        report.board_direct_reset_conversion_price_yuan,
        report.traditional_agm_expected_reset_conversion_price_yuan,
        report.conversion_price_reduction_advantage_yuan,
        report.board_direct_post_reset_parity_per_100,
        report.traditional_agm_expected_parity_per_100,
        report.parity_uplift_from_board_direct_clause_per_100,
        report.traditional_agm_risk_adjusted_cb_value_per_100,
        report.board_direct_clause_cb_value_per_100,
        report.special_board_reset_clause_valuation_premium_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB special board-level reset without AGM result is non-finite".into(),
        ));
    }
    Ok(report)
}
