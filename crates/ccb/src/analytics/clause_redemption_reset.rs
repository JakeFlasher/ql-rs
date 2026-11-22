//! Conditional call, put-protection, multi-stage downward-reset, commitment-window, and maturity/forfeiture clause analytics.

use super::common::{all_finite, log_price_ratio};
use super::*;
use serde::{Deserialize, Serialize};

/// Classified pre-maturity conversion and repayment regime for a Chinese convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum CbMaturityResolutionRegime {
    /// Stock is already near/above conversion threshold; high natural conversion probability without reset.
    NaturalConversionHighProbability,
    /// Board downward reset lifts conversion probability above 50% and relieves maturity repayment pressure.
    ResetFacilitatedConversionFeasible,
    /// Statutory / BPS floor blocks sufficient downward reset, leaving material cash repayment burden.
    ResetCappedByFloorCashRepaymentRisk,
    /// Post-reset expected cash repayment exceeds issuer available liquidity.
    SevereMaturityDefaultPressure,
}

/// Specification for pre-maturity conversion facilitation and maturity-wall repayment analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaturityWallSpec {
    /// Remaining years to maturity in `(0, 6]`.
    pub remaining_years: f64,
    /// Remaining unconverted CB par amount (RMB, `> 0`).
    pub remaining_par_rmb: f64,
    /// Maturity redemption price per 100 par (including final coupon, `>= 100`).
    pub maturity_redemption_price_100: f64,
    /// Current underlying stock price (`> 0`).
    pub current_spot_price: f64,
    /// Current conversion price (`> 0`).
    pub current_conversion_price: f64,
    /// Statutory / net-asset floor for downward reset (`> 0`).
    pub statutory_reset_floor_price: f64,
    /// Soft-call trigger multiplier in `[1.0, 2.0]`.
    pub soft_call_trigger_multiplier: f64,
    /// Annualized equity volatility (`> 0`).
    pub equity_volatility: f64,
    /// Risk-free rate.
    pub risk_free_rate: f64,
    /// Continuous dividend yield (`>= 0`).
    pub dividend_yield: f64,
    /// Issuer unrestricted cash + undrawn credit lines available for debt service (RMB, `>= 0`).
    pub issuer_available_liquidity_rmb: f64,
    /// Issuer refinancing / borrowing cost spread over risk-free rate (`>= 0`).
    pub issuer_refinancing_spread: f64,
}

impl CbMaturityWallSpec {
    /// Derive remaining life, spot and conversion price from the validated
    /// context. Issue-level par, all-in redemption, reset and funding assumptions
    /// remain explicit; the per-unit contract principal is not issue-level AUM.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        remaining_par_rmb: f64,
        maturity_redemption_price_100: f64,
        statutory_reset_floor_price: f64,
        soft_call_trigger_multiplier: f64,
        equity_volatility: f64,
        risk_free_rate: f64,
        dividend_yield: f64,
        issuer_available_liquidity_rmb: f64,
        issuer_refinancing_spread: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            remaining_years: bridge.remaining_maturity_years,
            remaining_par_rmb,
            maturity_redemption_price_100,
            current_spot_price: ctx.market.spot,
            current_conversion_price: ctx.contract.state.conversion_price,
            statutory_reset_floor_price,
            soft_call_trigger_multiplier,
            equity_volatility,
            risk_free_rate,
            dividend_yield,
            issuer_available_liquidity_rmb,
            issuer_refinancing_spread,
        };
        let _ = evaluate_cb_maturity_wall_and_conversion_facilitation(&candidate)?;
        Ok(candidate)
    }
}

/// Report for pre-maturity conversion facilitation and maturity-wall repayment analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaturityWallReport {
    /// Total cash outflow if all remaining par is redeemed at maturity.
    pub full_maturity_redemption_cash_rmb: f64,
    /// Current conversion parity per 100 par.
    pub current_parity_100: f64,
    /// Target stock price required to trigger conversion at current conversion price.
    pub current_target_conversion_spot: f64,
    /// Risk-neutral first-passage probability before maturity without reset.
    pub unreset_conversion_probability: f64,
    /// Optimal conversion price after downward reset.
    pub post_reset_conversion_price: f64,
    /// Target stock price required for conversion after reset.
    pub post_reset_target_conversion_spot: f64,
    /// Risk-neutral first-passage probability before maturity after reset.
    pub post_reset_conversion_probability: f64,
    /// Incremental conversion probability from a board downward reset.
    pub reset_conversion_probability_uplift: f64,
    /// Expected maturity cash outflow without downward reset.
    pub expected_cash_outflow_unreset_rmb: f64,
    /// Expected maturity cash outflow after downward reset.
    pub expected_cash_outflow_post_reset_rmb: f64,
    /// Expected refinancing cost savings from executing downward reset.
    pub expected_reset_liquidity_savings_rmb: f64,
    /// Liquidity coverage ratio after reset.
    pub post_reset_liquidity_coverage_ratio: f64,
    /// Classified maturity resolution regime.
    pub regime: CbMaturityResolutionRegime,
}

fn cb_upper_barrier_probability(spot: f64, barrier: f64, horizon: f64, mu: f64, sigma: f64) -> f64 {
    if spot >= barrier {
        return 1.0;
    }
    let b = (barrier / spot).ln();
    let std_t = sigma * horizon.sqrt();
    let d1 = (-b + mu * horizon) / std_t;
    let d2 = (-b - mu * horizon) / std_t;
    let exponent = (2.0 * mu * b / (sigma * sigma)).clamp(-500.0, 500.0);
    (ql_math::norm_cdf(d1) + exponent.exp() * ql_math::norm_cdf(d2)).clamp(0.0, 1.0)
}

/// Evaluate conversion facilitation, downward-reset uplift, and maturity-wall liquidity.
pub fn evaluate_cb_maturity_wall_and_conversion_facilitation(
    spec: &CbMaturityWallSpec,
) -> Result<CbMaturityWallReport, crate::errors::CbPricingError> {
    let values = [
        spec.remaining_years,
        spec.remaining_par_rmb,
        spec.maturity_redemption_price_100,
        spec.current_spot_price,
        spec.current_conversion_price,
        spec.statutory_reset_floor_price,
        spec.soft_call_trigger_multiplier,
        spec.equity_volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.issuer_available_liquidity_rmb,
        spec.issuer_refinancing_spread,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "maturity-wall inputs must be finite".into(),
        ));
    }
    if !(0.0..=6.0).contains(&spec.remaining_years)
        || spec.remaining_years <= 0.0
        || spec.remaining_par_rmb <= 0.0
        || spec.maturity_redemption_price_100 < 100.0
        || spec.current_spot_price <= 0.0
        || spec.current_conversion_price <= 0.0
        || spec.statutory_reset_floor_price <= 0.0
        || !(1.0..=2.0).contains(&spec.soft_call_trigger_multiplier)
        || spec.equity_volatility <= 0.0
        || spec.dividend_yield < 0.0
        || spec.issuer_available_liquidity_rmb < 0.0
        || spec.issuer_refinancing_spread < 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "maturity-wall inputs are outside their domain".into(),
        ));
    }

    let full_maturity_redemption_cash_rmb =
        spec.remaining_par_rmb * (spec.maturity_redemption_price_100 / 100.0);
    let current_parity_100 = (100.0 / spec.current_conversion_price) * spec.current_spot_price;
    let effective_trigger_ratio = spec
        .soft_call_trigger_multiplier
        .max(spec.maturity_redemption_price_100 / 100.0);
    let current_target_conversion_spot = spec.current_conversion_price * effective_trigger_ratio;
    let post_reset_conversion_price = spec.current_conversion_price.min(
        spec.statutory_reset_floor_price
            .max(spec.current_spot_price),
    );
    let post_reset_target_conversion_spot = post_reset_conversion_price * effective_trigger_ratio;
    let mu = spec.risk_free_rate
        - spec.dividend_yield
        - 0.5 * spec.equity_volatility * spec.equity_volatility;
    let unreset_conversion_probability = cb_upper_barrier_probability(
        spec.current_spot_price,
        current_target_conversion_spot,
        spec.remaining_years,
        mu,
        spec.equity_volatility,
    );
    let post_reset_conversion_probability = cb_upper_barrier_probability(
        spec.current_spot_price,
        post_reset_target_conversion_spot,
        spec.remaining_years,
        mu,
        spec.equity_volatility,
    );
    let reset_conversion_probability_uplift =
        (post_reset_conversion_probability - unreset_conversion_probability).max(0.0);
    let expected_cash_outflow_unreset_rmb =
        full_maturity_redemption_cash_rmb * (1.0 - unreset_conversion_probability);
    let expected_cash_outflow_post_reset_rmb =
        full_maturity_redemption_cash_rmb * (1.0 - post_reset_conversion_probability);
    let discount = (-spec.risk_free_rate * spec.remaining_years).exp();
    let savings_factor = (1.0
        - (-spec.issuer_refinancing_spread * spec.remaining_years)
            .exp()
            .min(0.999999))
    .max(
        spec.issuer_refinancing_spread * spec.remaining_years
            / (1.0 + spec.issuer_refinancing_spread * spec.remaining_years),
    );
    let expected_reset_liquidity_savings_rmb = (expected_cash_outflow_unreset_rmb
        - expected_cash_outflow_post_reset_rmb)
        * discount
        * savings_factor;
    let post_reset_liquidity_coverage_ratio = if expected_cash_outflow_post_reset_rmb <= 1e-9 {
        100.0
    } else {
        (spec.issuer_available_liquidity_rmb / expected_cash_outflow_post_reset_rmb).min(100.0)
    };
    let regime = if unreset_conversion_probability >= 0.65 {
        CbMaturityResolutionRegime::NaturalConversionHighProbability
    } else if expected_cash_outflow_post_reset_rmb > spec.issuer_available_liquidity_rmb {
        CbMaturityResolutionRegime::SevereMaturityDefaultPressure
    } else if post_reset_conversion_probability >= 0.50 {
        CbMaturityResolutionRegime::ResetFacilitatedConversionFeasible
    } else {
        CbMaturityResolutionRegime::ResetCappedByFloorCashRepaymentRisk
    };
    let report = CbMaturityWallReport {
        full_maturity_redemption_cash_rmb,
        current_parity_100,
        current_target_conversion_spot,
        unreset_conversion_probability,
        post_reset_conversion_price,
        post_reset_target_conversion_spot,
        post_reset_conversion_probability,
        reset_conversion_probability_uplift,
        expected_cash_outflow_unreset_rmb,
        expected_cash_outflow_post_reset_rmb,
        expected_reset_liquidity_savings_rmb,
        post_reset_liquidity_coverage_ratio,
        regime,
    };
    if [
        report.full_maturity_redemption_cash_rmb,
        report.current_parity_100,
        report.current_target_conversion_spot,
        report.unreset_conversion_probability,
        report.post_reset_conversion_price,
        report.post_reset_target_conversion_spot,
        report.post_reset_conversion_probability,
        report.reset_conversion_probability_uplift,
        report.expected_cash_outflow_unreset_rmb,
        report.expected_cash_outflow_post_reset_rmb,
        report.expected_reset_liquidity_savings_rmb,
        report.post_reset_liquidity_coverage_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRedemptionAnnouncementCliffSpec {
    pub spot_price: f64,
    pub conversion_price: f64,
    pub bond_clean_price: f64,
    pub pure_bond_floor_100: f64,
    pub remaining_maturity_years: f64,
    pub non_call_commitment_months: usize,
    pub stock_volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub outstanding_cb_par_cny: f64,
    pub stock_free_float_market_cap_cny: f64,
    pub post_call_conversion_sell_fraction: f64,
    pub stock_price_impact_elasticity: f64,
    pub post_call_arbitrage_discount_rate: f64,
    pub controlling_shareholder_cb_holding_ratio: f64,
    pub fundraising_project_completion_ratio: f64,
}

impl CbRedemptionAnnouncementCliffSpec {
    /// Bridge current prices, floor, remaining maturity and its zero rate, with
    /// a 30% volatility fallback. Six months of non-call protection, zero dividend
    /// yield, aggregate par/free float and selling/board inputs are illustrative;
    /// this does not infer an actual announcement or commitment from maturity.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            bond_clean_price: bridge.effective_clean_price_per_100,
            pure_bond_floor_100: bridge.engine_bond_floor_per_100,
            remaining_maturity_years: bridge.remaining_maturity_years,
            non_call_commitment_months: 6,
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
            outstanding_cb_par_cny: 1_000_000_000.0,
            stock_free_float_market_cap_cny: 10_000_000_000.0,
            post_call_conversion_sell_fraction: 0.50,
            stock_price_impact_elasticity: 1.0,
            post_call_arbitrage_discount_rate: 0.01,
            controlling_shareholder_cb_holding_ratio: 0.20,
            fundraising_project_completion_ratio: 0.80,
        };
        evaluate_cb_redemption_announcement_cliff(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRedemptionAnnouncementCliffReport {
    pub pre_announcement_parity: f64,
    pub pre_announcement_premium_rate: f64,
    pub post_call_stock_dilution_impact_pct: f64,
    pub post_call_equilibrium_parity: f64,
    pub post_call_exercised_bond_price: f64,
    pub call_exercised_cliff_return_pct: f64,
    pub non_call_protection_option_value_100: f64,
    pub post_waiver_fair_bond_price: f64,
    pub call_waived_return_pct: f64,
    pub board_call_exercise_probability: f64,
    pub expected_event_adjusted_bond_price: f64,
    pub expected_event_return_bps: f64,
}

pub fn evaluate_cb_redemption_announcement_cliff(
    spec: &CbRedemptionAnnouncementCliffSpec,
) -> Result<CbRedemptionAnnouncementCliffReport, crate::errors::CcbError> {
    let floating_inputs = [
        spec.spot_price,
        spec.conversion_price,
        spec.bond_clean_price,
        spec.pure_bond_floor_100,
        spec.remaining_maturity_years,
        spec.stock_volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.outstanding_cb_par_cny,
        spec.stock_free_float_market_cap_cny,
        spec.post_call_conversion_sell_fraction,
        spec.stock_price_impact_elasticity,
        spec.post_call_arbitrage_discount_rate,
        spec.controlling_shareholder_cb_holding_ratio,
        spec.fundraising_project_completion_ratio,
    ];
    if !all_finite(&floating_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "redemption cliff inputs must be finite".into(),
        ));
    }
    if spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.bond_clean_price <= 0.0
        || spec.pure_bond_floor_100 <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "spot, conversion, bond, and floor prices must be positive".into(),
        ));
    }
    if spec.remaining_maturity_years <= 0.0 || spec.remaining_maturity_years > 6.0 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "remaining maturity must be in (0, 6] years".into(),
        ));
    }
    if !(3..=12).contains(&spec.non_call_commitment_months) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "non-call commitment must be between three and twelve months".into(),
        ));
    }
    if spec.stock_volatility <= 0.0 || spec.stock_volatility >= 3.0 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "stock volatility must be in (0, 3)".into(),
        ));
    }
    if spec.dividend_yield < 0.0
        || spec.outstanding_cb_par_cny <= 0.0
        || spec.stock_free_float_market_cap_cny <= 0.0
        || !(0.0..=1.0).contains(&spec.post_call_conversion_sell_fraction)
        || !(0.0..=2.0).contains(&spec.stock_price_impact_elasticity)
        || !(0.0..=0.05).contains(&spec.post_call_arbitrage_discount_rate)
        || !(0.0..=1.0).contains(&spec.controlling_shareholder_cb_holding_ratio)
        || !(0.0..=1.0).contains(&spec.fundraising_project_completion_ratio)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "redemption cliff inputs are outside their domains".into(),
        ));
    }

    let pre_announcement_parity = 100.0 * spec.spot_price / spec.conversion_price;
    let pre_announcement_premium_rate =
        (spec.bond_clean_price - pre_announcement_parity) / pre_announcement_parity;
    let post_call_stock_dilution_impact_pct = ((spec.outstanding_cb_par_cny
        / spec.stock_free_float_market_cap_cny)
        * spec.post_call_conversion_sell_fraction
        * spec.stock_price_impact_elasticity)
        .clamp(0.0, 0.30);
    let post_call_equilibrium_parity =
        pre_announcement_parity * (1.0 - post_call_stock_dilution_impact_pct);
    let post_call_exercised_bond_price =
        post_call_equilibrium_parity * (1.0 - spec.post_call_arbitrage_discount_rate);
    let call_exercised_cliff_return_pct =
        (post_call_exercised_bond_price - spec.bond_clean_price) / spec.bond_clean_price;

    let tau_protect =
        (spec.non_call_commitment_months as f64 / 12.0).min(spec.remaining_maturity_years);
    let call_per_share = ql_vol::black_scholes_price(
        spec.spot_price,
        spec.conversion_price,
        spec.stock_volatility,
        tau_protect,
        spec.risk_free_rate,
        spec.dividend_yield,
        true,
    );
    let non_call_protection_option_value_100 = (100.0 / spec.conversion_price) * call_per_share;
    let post_waiver_fair_bond_price = pre_announcement_parity
        .max(spec.pure_bond_floor_100 + non_call_protection_option_value_100);
    let call_waived_return_pct =
        (post_waiver_fair_bond_price - spec.bond_clean_price) / spec.bond_clean_price;

    let maturity_urgency = (1.0 - (spec.remaining_maturity_years / 6.0).clamp(0.0, 1.0)).powi(2);
    let project_readiness = spec.fundraising_project_completion_ratio;
    let insider_premium_preservation_brake =
        1.0 - 0.70 * spec.controlling_shareholder_cb_holding_ratio;
    let board_call_exercise_probability =
        ((0.25 + 0.45 * maturity_urgency + 0.30 * project_readiness)
            * insider_premium_preservation_brake)
            .clamp(0.0, 1.0);
    let expected_event_adjusted_bond_price = board_call_exercise_probability
        * post_call_exercised_bond_price
        + (1.0 - board_call_exercise_probability) * post_waiver_fair_bond_price;
    let expected_event_return_bps = 10_000.0
        * (expected_event_adjusted_bond_price - spec.bond_clean_price)
        / spec.bond_clean_price;

    let report = CbRedemptionAnnouncementCliffReport {
        pre_announcement_parity,
        pre_announcement_premium_rate,
        post_call_stock_dilution_impact_pct,
        post_call_equilibrium_parity,
        post_call_exercised_bond_price,
        call_exercised_cliff_return_pct,
        non_call_protection_option_value_100,
        post_waiver_fair_bond_price,
        call_waived_return_pct,
        board_call_exercise_probability,
        expected_event_adjusted_bond_price,
        expected_event_return_bps,
    };
    if [
        report.pre_announcement_parity,
        report.pre_announcement_premium_rate,
        report.post_call_stock_dilution_impact_pct,
        report.post_call_equilibrium_parity,
        report.post_call_exercised_bond_price,
        report.call_exercised_cliff_return_pct,
        report.non_call_protection_option_value_100,
        report.post_waiver_fair_bond_price,
        report.call_waived_return_pct,
        report.board_call_exercise_probability,
        report.expected_event_adjusted_bond_price,
        report.expected_event_return_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "redemption cliff result is non-finite".into(),
        ));
    }
    Ok(report)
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
    let pre_reset_parity_100 = 100.0 * spec.spot_price / spec.current_conversion_price;
    let floor_reset_parity_100 = 100.0 * spec.spot_price / statutory_reset_floor_conversion_price;
    let parity_uplift_if_floor_reset_100 = (floor_reset_parity_100 - pre_reset_parity_100).max(0.0);
    let minority_present =
        (1.0 - spec.controlling_shareholder_equity_stake) * spec.minority_shareholder_turnout_rate;
    let minority_yes = minority_present * spec.minority_approval_rate_given_turnout;
    let eligible_yes_vote_share_at_meeting = if spec.controlling_shareholder_holds_cb_on_record_date
    {
        spec.minority_approval_rate_given_turnout
    } else {
        (spec.controlling_shareholder_equity_stake + minority_yes)
            / (spec.controlling_shareholder_equity_stake + minority_present)
    };
    let passes_two_thirds_supermajority = eligible_yes_vote_share_at_meeting >= (2.0 / 3.0 - 1e-12);
    let vote_margin = eligible_yes_vote_share_at_meeting - (2.0 / 3.0);
    let effective_shareholder_approval_probability = 1.0 / (1.0 + (-18.0 * vote_margin).exp());
    let approved_expected_price_100 = spec.conditional_floor_reset_prob_given_approval
        * spec.post_floor_reset_theoretical_cb_price_100
        + (1.0 - spec.conditional_floor_reset_prob_given_approval)
            * spec.symbolic_partial_reset_cb_price_100;
    let expected_post_vote_cb_price_100 = effective_shareholder_approval_probability
        * approved_expected_price_100
        + (1.0 - effective_shareholder_approval_probability)
            * spec.rejected_reset_post_vote_cb_price_100;
    let expected_event_return_bps = 10_000.0
        * (expected_post_vote_cb_price_100 - spec.pre_proposal_cb_price_100)
        / spec.pre_proposal_cb_price_100;
    let recusal_veto_downside_shock_100 =
        spec.pre_proposal_cb_price_100 - spec.rejected_reset_post_vote_cb_price_100;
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

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbStepUpCompensatoryTaxSpec {
    pub current_dirty_price_100: f64,
    pub remaining_step_up_coupon_times_years: Vec<f64>,
    pub remaining_step_up_coupons_per_100: Vec<f64>,
    pub stated_maturity_redemption_with_final_coupon_100: f64,
    pub coupon_interest_tax_rate: f64,
    pub redemption_compensation_tax_rate: f64,
    pub secondary_capital_gains_tax_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbStepUpCompensatoryTaxReport {
    pub pure_compensatory_bonus_ex_final_coupon_100: f64,
    pub pre_tax_total_maturity_payout_100: f64,
    pub after_tax_total_maturity_payout_100: f64,
    pub maturity_redemption_tax_drag_100: f64,
    pub pre_tax_yield_to_maturity: f64,
    pub after_tax_hold_to_maturity_ytm: f64,
    pub tax_drag_ytm_bps: f64,
    pub breakeven_pre_redemption_secondary_exit_price_100: f64,
}

pub fn evaluate_cb_step_up_compensatory_redemption_and_tax_ytm(
    spec: &CbStepUpCompensatoryTaxSpec,
) -> Result<CbStepUpCompensatoryTaxReport, crate::errors::CcbError> {
    if !spec.current_dirty_price_100.is_finite() || spec.current_dirty_price_100 <= 0.0 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "step-up current dirty price must be finite and positive".into(),
        ));
    }
    if spec.remaining_step_up_coupon_times_years.is_empty()
        || spec.remaining_step_up_coupon_times_years.len()
            != spec.remaining_step_up_coupons_per_100.len()
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "step-up coupon times and amounts must be non-empty and aligned".into(),
        ));
    }
    let mut previous_time = 0.0;
    for (index, time) in spec.remaining_step_up_coupon_times_years.iter().enumerate() {
        if !time.is_finite()
            || !(0.0 < *time && *time <= 10.0)
            || (index > 0 && *time <= previous_time)
        {
            return Err(crate::errors::CcbError::InvalidRequest(
                "step-up coupon times must be finite, positive, bounded, and increasing".into(),
            ));
        }
        previous_time = *time;
    }
    if spec
        .remaining_step_up_coupons_per_100
        .iter()
        .any(|coupon| !coupon.is_finite() || !(0.0 < *coupon && *coupon <= 10.0))
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "step-up coupon amounts must be finite, positive, and bounded".into(),
        ));
    }
    let final_coupon = *spec
        .remaining_step_up_coupons_per_100
        .last()
        .expect("non-empty step-up coupons validated above");
    if !spec
        .stated_maturity_redemption_with_final_coupon_100
        .is_finite()
        || spec.stated_maturity_redemption_with_final_coupon_100 < 100.0 + final_coupon
        || spec.stated_maturity_redemption_with_final_coupon_100 > 160.0
        || !spec.coupon_interest_tax_rate.is_finite()
        || !spec.redemption_compensation_tax_rate.is_finite()
        || !spec.secondary_capital_gains_tax_rate.is_finite()
        || !(0.0..=0.50).contains(&spec.coupon_interest_tax_rate)
        || !(0.0..=0.50).contains(&spec.redemption_compensation_tax_rate)
        || !(0.0..=0.50).contains(&spec.secondary_capital_gains_tax_rate)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "step-up maturity and tax inputs are outside their domains".into(),
        ));
    }

    let n = spec.remaining_step_up_coupon_times_years.len();
    let pure_compensatory_bonus_ex_final_coupon_100 =
        spec.stated_maturity_redemption_with_final_coupon_100 - 100.0 - final_coupon;
    let pre_tax_total_maturity_payout_100 = spec.stated_maturity_redemption_with_final_coupon_100;
    let maturity_redemption_tax_drag_100 = final_coupon * spec.coupon_interest_tax_rate
        + pure_compensatory_bonus_ex_final_coupon_100 * spec.redemption_compensation_tax_rate
        + (100.0 - spec.current_dirty_price_100).max(0.0) * spec.secondary_capital_gains_tax_rate;
    let after_tax_total_maturity_payout_100 =
        pre_tax_total_maturity_payout_100 - maturity_redemption_tax_drag_100;
    let pv_at = |yield_rate: f64, after_tax: bool| {
        let coupon_tax_multiplier = if after_tax {
            1.0 - spec.coupon_interest_tax_rate
        } else {
            1.0
        };
        let maturity_payout = if after_tax {
            after_tax_total_maturity_payout_100
        } else {
            pre_tax_total_maturity_payout_100
        };
        let mut pv = 0.0;
        for index in 0..(n - 1) {
            pv += spec.remaining_step_up_coupons_per_100[index]
                * coupon_tax_multiplier
                * (-yield_rate * spec.remaining_step_up_coupon_times_years[index]).exp();
        }
        pv + maturity_payout
            * (-yield_rate * spec.remaining_step_up_coupon_times_years[n - 1]).exp()
    };
    let solve_ytm = |after_tax: bool| {
        let lower_yield = -0.15;
        let upper_yield = 0.35;
        let lower_pv = pv_at(lower_yield, after_tax);
        let upper_pv = pv_at(upper_yield, after_tax);
        if !lower_pv.is_finite()
            || !upper_pv.is_finite()
            || spec.current_dirty_price_100 < upper_pv
            || spec.current_dirty_price_100 > lower_pv
        {
            return Err(crate::errors::CcbError::InvalidRequest(
                "current dirty price is outside the YTM bisection bracket".into(),
            ));
        }
        let mut low = lower_yield;
        let mut high = upper_yield;
        for _ in 0..80 {
            let mid = 0.5 * (low + high);
            if pv_at(mid, after_tax) > spec.current_dirty_price_100 {
                low = mid;
            } else {
                high = mid;
            }
        }
        Ok(0.5 * (low + high))
    };
    let pre_tax_yield_to_maturity = solve_ytm(false)?;
    let after_tax_hold_to_maturity_ytm = solve_ytm(true)?;
    let tax_drag_ytm_bps = 10_000.0 * (pre_tax_yield_to_maturity - after_tax_hold_to_maturity_ytm);
    let breakeven_pre_redemption_secondary_exit_price_100 = if after_tax_total_maturity_payout_100
        <= spec.current_dirty_price_100
        || spec.secondary_capital_gains_tax_rate <= 1e-12
    {
        after_tax_total_maturity_payout_100
    } else {
        spec.current_dirty_price_100
            + (after_tax_total_maturity_payout_100 - spec.current_dirty_price_100)
                / (1.0 - spec.secondary_capital_gains_tax_rate)
    };
    let report = CbStepUpCompensatoryTaxReport {
        pure_compensatory_bonus_ex_final_coupon_100,
        pre_tax_total_maturity_payout_100,
        after_tax_total_maturity_payout_100,
        maturity_redemption_tax_drag_100,
        pre_tax_yield_to_maturity,
        after_tax_hold_to_maturity_ytm,
        tax_drag_ytm_bps,
        breakeven_pre_redemption_secondary_exit_price_100,
    };
    if [
        report.pure_compensatory_bonus_ex_final_coupon_100,
        report.pre_tax_total_maturity_payout_100,
        report.after_tax_total_maturity_payout_100,
        report.maturity_redemption_tax_drag_100,
        report.pre_tax_yield_to_maturity,
        report.after_tax_hold_to_maturity_ytm,
        report.tax_drag_ytm_bps,
        report.breakeven_pre_redemption_secondary_exit_price_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "step-up tax result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutRedemptionDefenseLiquiditySpec {
    pub cb_market_dirty_price_100: f64,
    pub put_clean_price_100: f64,
    pub current_year_accrued_coupon_100: f64,
    pub conversion_parity_100: f64,
    pub put_trigger_parity_threshold_100: f64,
    pub outstanding_cb_principal_million_cny: f64,
    pub issuer_unrestricted_cash_million_cny: f64,
    pub issuer_unused_credit_facility_million_cny: f64,
    pub put_exercise_price_sensitivity: f64,
}

impl CbPutRedemptionDefenseLiquiditySpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        put_clean_price_100: f64,
        current_year_accrued_coupon_100: f64,
        put_trigger_parity_threshold_100: f64,
        outstanding_cb_principal_million_cny: f64,
        issuer_unrestricted_cash_million_cny: f64,
        issuer_unused_credit_facility_million_cny: f64,
        put_exercise_price_sensitivity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            cb_market_dirty_price_100: bridge.effective_dirty_price_per_100,
            put_clean_price_100,
            current_year_accrued_coupon_100,
            conversion_parity_100: bridge.parity_per_100,
            put_trigger_parity_threshold_100,
            outstanding_cb_principal_million_cny,
            issuer_unrestricted_cash_million_cny,
            issuer_unused_credit_facility_million_cny,
            put_exercise_price_sensitivity,
        };
        evaluate_cb_put_redemption_defense_and_liquidity_stress(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutRedemptionDefenseLiquidityReport {
    pub put_dirty_execution_price_100: f64,
    pub put_in_the_money_spread_100: f64,
    pub is_put_parity_breached: bool,
    pub estimated_put_tender_participation_ratio: f64,
    pub expected_put_cash_outflow_million_cny: f64,
    pub total_available_liquidity_million_cny: f64,
    pub unrestricted_cash_put_coverage_ratio: f64,
    pub total_liquidity_put_coverage_ratio: f64,
    pub liquidity_shortfall_million_cny: f64,
    pub required_parity_uplift_to_disarm_put_100: f64,
    pub forced_reset_defense_urgency_score: f64,
}

pub fn evaluate_cb_put_redemption_defense_and_liquidity_stress(
    spec: &CbPutRedemptionDefenseLiquiditySpec,
) -> Result<CbPutRedemptionDefenseLiquidityReport, crate::errors::CcbError> {
    if !spec.cb_market_dirty_price_100.is_finite()
        || spec.cb_market_dirty_price_100 <= 0.0
        || !spec.put_clean_price_100.is_finite()
        || !(95.0..=115.0).contains(&spec.put_clean_price_100)
        || !spec.current_year_accrued_coupon_100.is_finite()
        || !(0.0..=10.0).contains(&spec.current_year_accrued_coupon_100)
        || !spec.conversion_parity_100.is_finite()
        || spec.conversion_parity_100 <= 0.0
        || !spec.put_trigger_parity_threshold_100.is_finite()
        || !(50.0..=90.0).contains(&spec.put_trigger_parity_threshold_100)
        || !spec.outstanding_cb_principal_million_cny.is_finite()
        || spec.outstanding_cb_principal_million_cny <= 0.0
        || !spec.issuer_unrestricted_cash_million_cny.is_finite()
        || spec.issuer_unrestricted_cash_million_cny < 0.0
        || !spec.issuer_unused_credit_facility_million_cny.is_finite()
        || spec.issuer_unused_credit_facility_million_cny < 0.0
        || !spec.put_exercise_price_sensitivity.is_finite()
        || spec.put_exercise_price_sensitivity <= 0.0
        || spec.put_exercise_price_sensitivity > 1.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond put redemption defense inputs are outside their domains".into(),
        ));
    }

    let put_dirty_execution_price_100 =
        spec.put_clean_price_100 + spec.current_year_accrued_coupon_100;
    let put_in_the_money_spread_100 =
        (put_dirty_execution_price_100 - spec.cb_market_dirty_price_100).max(0.0);
    let is_put_parity_breached = spec.conversion_parity_100 < spec.put_trigger_parity_threshold_100;
    let estimated_put_tender_participation_ratio =
        if is_put_parity_breached && put_in_the_money_spread_100 > 0.0 {
            ((put_in_the_money_spread_100 / put_dirty_execution_price_100)
                / spec.put_exercise_price_sensitivity)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
    let expected_put_cash_outflow_million_cny = spec.outstanding_cb_principal_million_cny
        * (put_dirty_execution_price_100 / 100.0)
        * estimated_put_tender_participation_ratio;
    let total_available_liquidity_million_cny =
        spec.issuer_unrestricted_cash_million_cny + spec.issuer_unused_credit_facility_million_cny;
    let unrestricted_cash_put_coverage_ratio = if expected_put_cash_outflow_million_cny > 0.0 {
        spec.issuer_unrestricted_cash_million_cny / expected_put_cash_outflow_million_cny
    } else {
        100.0
    };
    let total_liquidity_put_coverage_ratio = if expected_put_cash_outflow_million_cny > 0.0 {
        total_available_liquidity_million_cny / expected_put_cash_outflow_million_cny
    } else {
        100.0
    };
    let liquidity_shortfall_million_cny =
        (expected_put_cash_outflow_million_cny - total_available_liquidity_million_cny).max(0.0);
    let required_parity_uplift_to_disarm_put_100 =
        (spec.put_trigger_parity_threshold_100 - spec.conversion_parity_100).max(0.0);
    let forced_reset_defense_urgency_score = if !is_put_parity_breached {
        0.0
    } else {
        (0.60 * estimated_put_tender_participation_ratio
            + 0.40
                * (1.0
                    - (spec.issuer_unrestricted_cash_million_cny
                        / expected_put_cash_outflow_million_cny.max(1e-9))
                    .clamp(0.0, 1.0)))
        .clamp(0.0, 1.0)
    };
    let report = CbPutRedemptionDefenseLiquidityReport {
        put_dirty_execution_price_100,
        put_in_the_money_spread_100,
        is_put_parity_breached,
        estimated_put_tender_participation_ratio,
        expected_put_cash_outflow_million_cny,
        total_available_liquidity_million_cny,
        unrestricted_cash_put_coverage_ratio,
        total_liquidity_put_coverage_ratio,
        liquidity_shortfall_million_cny,
        required_parity_uplift_to_disarm_put_100,
        forced_reset_defense_urgency_score,
    };
    if [
        report.put_dirty_execution_price_100,
        report.put_in_the_money_spread_100,
        report.estimated_put_tender_participation_ratio,
        report.expected_put_cash_outflow_million_cny,
        report.total_available_liquidity_million_cny,
        report.unrestricted_cash_put_coverage_ratio,
        report.total_liquidity_put_coverage_ratio,
        report.liquidity_shortfall_million_cny,
        report.required_parity_uplift_to_disarm_put_100,
        report.forced_reset_defense_urgency_score,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond put redemption defense result is non-finite".into(),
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
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
    let incremental_new_conversion_shares_million =
        shares_from_conversion_after_reset_million - shares_from_conversion_before_reset_million;
    let fully_diluted_old_shareholder_ownership_before_reset = spec
        .pre_conversion_total_shares_million
        / (spec.pre_conversion_total_shares_million + shares_from_conversion_before_reset_million);
    let fully_diluted_old_shareholder_ownership_after_reset = spec
        .pre_conversion_total_shares_million
        / (spec.pre_conversion_total_shares_million + shares_from_conversion_after_reset_million);
    let additional_ownership_dilution_ratio = fully_diluted_old_shareholder_ownership_before_reset
        - fully_diluted_old_shareholder_ownership_after_reset;
    let cb_holder_aggregate_wealth_gain_million_cny = spec.cb_outstanding_principal_million_cny
        * (spec.post_reset_cb_theoretical_price_100 - spec.pre_reset_cb_theoretical_price_100)
        / 100.0;
    let implied_post_reset_ex_dilution_stock_price = (spec.pre_conversion_total_shares_million
        * spec.stock_spot_price
        - cb_holder_aggregate_wealth_gain_million_cny)
        .max(0.0)
        / spec.pre_conversion_total_shares_million;
    let controlling_shareholder_net_wealth_change_million_cny = (spec
        .controlling_shareholder_cb_holding_ratio
        - spec.controlling_shareholder_equity_stake_ratio)
        * cb_holder_aggregate_wealth_gain_million_cny;
    let reset_room_utilization_ratio =
        if (spec.current_conversion_price - spec.legal_floor_conversion_price) > 1e-12 {
            ((spec.current_conversion_price - spec.proposed_reset_conversion_price)
                / (spec.current_conversion_price - spec.legal_floor_conversion_price))
                .clamp(0.0, 1.0)
        } else {
            1.0
        };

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
pub struct CbForcedCallDormantForfeitureSpec {
    pub pre_call_cb_outstanding_principal_million_cny: f64,
    pub stock_spot_price: f64,
    pub conversion_price: f64,
    pub call_redemption_dirty_price_100: f64,
    pub dormant_unconverted_principal_ratio: f64,
    pub existing_common_shares_before_call_million: f64,
}

impl CbForcedCallDormantForfeitureSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_call_cb_outstanding_principal_million_cny: f64,
        call_redemption_dirty_price_100: f64,
        dormant_unconverted_principal_ratio: f64,
        existing_common_shares_before_call_million: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            pre_call_cb_outstanding_principal_million_cny,
            stock_spot_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            call_redemption_dirty_price_100,
            dormant_unconverted_principal_ratio,
            existing_common_shares_before_call_million,
        };
        evaluate_cb_forced_call_dormant_forfeiture_and_anti_dilution_gain(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbForcedCallDormantForfeitureReport {
    pub conversion_parity_100: f64,
    pub per_100_forfeited_value_on_forced_call: f64,
    pub forfeiture_loss_ratio_per_dormant_bond: f64,
    pub converted_principal_million_cny: f64,
    pub dormant_redeemed_principal_million_cny: f64,
    pub issuer_cash_redemption_outlay_million_cny: f64,
    pub aggregate_dormant_holder_forfeited_wealth_million_cny: f64,
    pub full_conversion_new_shares_million: f64,
    pub actual_conversion_new_shares_million: f64,
    pub avoided_new_share_issuance_million: f64,
    pub existing_shareholder_anti_dilution_wealth_gain_per_share_cny: f64,
}

pub fn evaluate_cb_forced_call_dormant_forfeiture_and_anti_dilution_gain(
    spec: &CbForcedCallDormantForfeitureSpec,
) -> Result<CbForcedCallDormantForfeitureReport, crate::errors::CcbError> {
    if !spec
        .pre_call_cb_outstanding_principal_million_cny
        .is_finite()
        || spec.pre_call_cb_outstanding_principal_million_cny <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pre-call convertible-bond principal must be finite and positive".into(),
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
    if !spec.call_redemption_dirty_price_100.is_finite()
        || !(100.0..=108.0).contains(&spec.call_redemption_dirty_price_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "call redemption dirty price must be finite and in [100, 108]".into(),
        ));
    }
    if !spec.dormant_unconverted_principal_ratio.is_finite()
        || !(0.0..=0.30).contains(&spec.dormant_unconverted_principal_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "dormant unconverted ratio must be finite and in [0, 0.30]".into(),
        ));
    }
    if !spec.existing_common_shares_before_call_million.is_finite()
        || spec.existing_common_shares_before_call_million <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "existing common shares must be finite and positive".into(),
        ));
    }

    let conversion_parity_100 = 100.0 * spec.stock_spot_price / spec.conversion_price;
    let per_100_forfeited_value_on_forced_call =
        (conversion_parity_100 - spec.call_redemption_dirty_price_100).max(0.0);
    let forfeiture_loss_ratio_per_dormant_bond =
        per_100_forfeited_value_on_forced_call / conversion_parity_100;
    let converted_principal_million_cny = spec.pre_call_cb_outstanding_principal_million_cny
        * (1.0 - spec.dormant_unconverted_principal_ratio);
    let dormant_redeemed_principal_million_cny = spec.pre_call_cb_outstanding_principal_million_cny
        * spec.dormant_unconverted_principal_ratio;
    let issuer_cash_redemption_outlay_million_cny =
        dormant_redeemed_principal_million_cny * (spec.call_redemption_dirty_price_100 / 100.0);
    let aggregate_dormant_holder_forfeited_wealth_million_cny =
        dormant_redeemed_principal_million_cny * (per_100_forfeited_value_on_forced_call / 100.0);
    let full_conversion_new_shares_million =
        spec.pre_call_cb_outstanding_principal_million_cny / spec.conversion_price;
    let actual_conversion_new_shares_million =
        converted_principal_million_cny / spec.conversion_price;
    let avoided_new_share_issuance_million =
        full_conversion_new_shares_million - actual_conversion_new_shares_million;
    let existing_shareholder_anti_dilution_wealth_gain_per_share_cny =
        aggregate_dormant_holder_forfeited_wealth_million_cny
            / (spec.existing_common_shares_before_call_million
                + actual_conversion_new_shares_million);

    let report = CbForcedCallDormantForfeitureReport {
        conversion_parity_100,
        per_100_forfeited_value_on_forced_call,
        forfeiture_loss_ratio_per_dormant_bond,
        converted_principal_million_cny,
        dormant_redeemed_principal_million_cny,
        issuer_cash_redemption_outlay_million_cny,
        aggregate_dormant_holder_forfeited_wealth_million_cny,
        full_conversion_new_shares_million,
        actual_conversion_new_shares_million,
        avoided_new_share_issuance_million,
        existing_shareholder_anti_dilution_wealth_gain_per_share_cny,
    };
    if [
        report.conversion_parity_100,
        report.per_100_forfeited_value_on_forced_call,
        report.forfeiture_loss_ratio_per_dormant_bond,
        report.converted_principal_million_cny,
        report.dormant_redeemed_principal_million_cny,
        report.issuer_cash_redemption_outlay_million_cny,
        report.aggregate_dormant_holder_forfeited_wealth_million_cny,
        report.full_conversion_new_shares_million,
        report.actual_conversion_new_shares_million,
        report.avoided_new_share_issuance_million,
        report.existing_shareholder_anti_dilution_wealth_gain_per_share_cny,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "forced-call forfeiture result is non-finite".into(),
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
    let model_cb_fair_value_under_commitment_100 = spec.pure_bond_floor_100
        + spec.vanilla_conversion_option_value_100
        + frozen_reset_option_present_value_100;
    let model_cb_fair_value_if_reset_proposed_at_expiry_100 = spec.pure_bond_floor_100
        + spec.vanilla_conversion_option_value_100
        + spec.unrestricted_reset_option_value_100;
    let expiry_unlock_expected_rebound_100 = (model_cb_fair_value_if_reset_proposed_at_expiry_100
        * spec.board_post_expiry_reset_propensity_probability
        + (spec.pure_bond_floor_100 + spec.vanilla_conversion_option_value_100)
            * (1.0 - spec.board_post_expiry_reset_propensity_probability))
        - spec.cb_market_dirty_price_100;
    let downside_cushion_to_ex_reset_fair_value_100 = spec.cb_market_dirty_price_100
        - (spec.pure_bond_floor_100 + spec.vanilla_conversion_option_value_100);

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
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
        spec.current_conversion_price <= effective_institutional_reset_floor_price + 1e-12;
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
    let required_stock_cagr_without_passive_dividend_reset =
        ((current_forced_call_trigger_stock_price / spec.stock_spot_price)
            .powf(1.0 / spec.remaining_maturity_years)
            - 1.0)
            .max(0.0);
    let required_stock_cagr_with_passive_dividend_reset =
        ((projected_terminal_forced_call_trigger_stock_price / spec.stock_spot_price)
            .powf(1.0 / spec.remaining_maturity_years)
            - 1.0)
            .max(0.0);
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
pub struct CbPutAvoidancePrecisionResetSpec {
    pub stock_spot_price: f64,
    pub current_conversion_price: f64,
    pub legal_floor_conversion_price: f64,
    pub put_trigger_parity_threshold_100: f64,
    pub board_target_safety_buffer_above_put_parity_100: f64,
    pub pure_bond_floor_100: f64,
    pub option_delta_to_parity: f64,
    pub stock_annualized_volatility: f64,
}

impl CbPutAvoidancePrecisionResetSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        legal_floor_conversion_price: f64,
        put_trigger_parity_threshold_100: f64,
        board_target_safety_buffer_above_put_parity_100: f64,
        option_delta_to_parity: f64,
        stock_annualized_volatility: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            stock_spot_price: ctx.market.spot,
            current_conversion_price,
            legal_floor_conversion_price,
            put_trigger_parity_threshold_100,
            board_target_safety_buffer_above_put_parity_100,
            pure_bond_floor_100: bridge.engine_bond_floor_per_100.clamp(0.01, 120.0),
            option_delta_to_parity,
            stock_annualized_volatility,
        };
        let _ = evaluate_cb_put_avoidance_precision_reset_vs_floor_reset(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutAvoidancePrecisionResetReport {
    pub pre_reset_parity_100: f64,
    pub full_floor_reset_parity_100: f64,
    pub target_precision_reset_parity_100: f64,
    pub precision_reset_conversion_price: f64,
    pub achieved_precision_reset_parity_100: f64,
    pub reset_depth_utilization_ratio: f64,
    pub parity_shortfall_vs_full_floor_reset_100: f64,
    pub cb_valuation_disappointment_gap_100: f64,
    pub stock_drawdown_buffer_before_put_retrigger_ratio: f64,
    pub one_month_put_retrigger_probability: f64,
}

pub fn evaluate_cb_put_avoidance_precision_reset_vs_floor_reset(
    spec: &CbPutAvoidancePrecisionResetSpec,
) -> Result<CbPutAvoidancePrecisionResetReport, crate::errors::CcbError> {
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
    if !spec.legal_floor_conversion_price.is_finite()
        || spec.legal_floor_conversion_price <= 0.0
        || spec.legal_floor_conversion_price > spec.current_conversion_price
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "legal floor conversion price must be finite, positive, and no greater than current price".into(),
        ));
    }
    if !spec.put_trigger_parity_threshold_100.is_finite()
        || !(50.0..=85.0).contains(&spec.put_trigger_parity_threshold_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put trigger parity threshold must be finite and in [50, 85]".into(),
        ));
    }
    if !spec
        .board_target_safety_buffer_above_put_parity_100
        .is_finite()
        || !(1.0..=25.0).contains(&spec.board_target_safety_buffer_above_put_parity_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "board safety buffer must be finite and in [1, 25]".into(),
        ));
    }
    if !spec.pure_bond_floor_100.is_finite()
        || spec.pure_bond_floor_100 <= 0.0
        || spec.pure_bond_floor_100 > 120.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "pure bond floor must be finite, positive, and no greater than 120".into(),
        ));
    }
    if !spec.option_delta_to_parity.is_finite()
        || spec.option_delta_to_parity <= 0.0
        || spec.option_delta_to_parity > 1.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "option delta to parity must be finite and in (0, 1]".into(),
        ));
    }
    if !spec.stock_annualized_volatility.is_finite()
        || spec.stock_annualized_volatility <= 0.0
        || spec.stock_annualized_volatility > 3.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "stock annualized volatility must be finite and in (0, 3]".into(),
        ));
    }

    let pre_reset_parity_100 = 100.0 * spec.stock_spot_price / spec.current_conversion_price;
    let full_floor_reset_parity_100 =
        100.0 * spec.stock_spot_price / spec.legal_floor_conversion_price;
    let target_precision_reset_parity_100 = spec.put_trigger_parity_threshold_100
        + spec.board_target_safety_buffer_above_put_parity_100;
    let raw_precision_conversion_price =
        100.0 * spec.stock_spot_price / target_precision_reset_parity_100;
    let precision_reset_conversion_price = raw_precision_conversion_price.clamp(
        spec.legal_floor_conversion_price,
        spec.current_conversion_price,
    );
    let achieved_precision_reset_parity_100 =
        100.0 * spec.stock_spot_price / precision_reset_conversion_price;
    let reset_depth_utilization_ratio =
        if (spec.current_conversion_price - spec.legal_floor_conversion_price) > 1e-12 {
            ((spec.current_conversion_price - precision_reset_conversion_price)
                / (spec.current_conversion_price - spec.legal_floor_conversion_price))
                .clamp(0.0, 1.0)
        } else {
            1.0
        };
    let parity_shortfall_vs_full_floor_reset_100 =
        (full_floor_reset_parity_100 - achieved_precision_reset_parity_100).max(0.0);
    let cb_valuation_disappointment_gap_100 =
        parity_shortfall_vs_full_floor_reset_100 * spec.option_delta_to_parity;
    let stock_drawdown_buffer_before_put_retrigger_ratio = ((achieved_precision_reset_parity_100
        - spec.put_trigger_parity_threshold_100)
        / achieved_precision_reset_parity_100)
        .max(0.0);
    let dt = 30.0 / 252.0;
    let one_month_put_retrigger_probability =
        if achieved_precision_reset_parity_100 <= spec.put_trigger_parity_threshold_100 {
            1.0
        } else {
            let z = ((spec.put_trigger_parity_threshold_100 / achieved_precision_reset_parity_100)
                .ln()
                + 0.5 * spec.stock_annualized_volatility * spec.stock_annualized_volatility * dt)
                / (spec.stock_annualized_volatility * dt.sqrt());
            ql_math::distributions::norm_cdf(z)
        };

    let report = CbPutAvoidancePrecisionResetReport {
        pre_reset_parity_100,
        full_floor_reset_parity_100,
        target_precision_reset_parity_100,
        precision_reset_conversion_price,
        achieved_precision_reset_parity_100,
        reset_depth_utilization_ratio,
        parity_shortfall_vs_full_floor_reset_100,
        cb_valuation_disappointment_gap_100,
        stock_drawdown_buffer_before_put_retrigger_ratio,
        one_month_put_retrigger_probability,
    };
    if [
        report.pre_reset_parity_100,
        report.full_floor_reset_parity_100,
        report.target_precision_reset_parity_100,
        report.precision_reset_conversion_price,
        report.achieved_precision_reset_parity_100,
        report.reset_depth_utilization_ratio,
        report.parity_shortfall_vs_full_floor_reset_100,
        report.cb_valuation_disappointment_gap_100,
        report.stock_drawdown_buffer_before_put_retrigger_ratio,
        report.one_month_put_retrigger_probability,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put-avoidance precision reset result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for prospectus soft-call counter interruption and rolling-window
/// count-reset analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSoftCallCounterInterruptionGameSpec {
    pub current_stock_price: f64,
    pub conversion_price: f64,
    pub soft_call_trigger_ratio: f64,
    pub required_qualifying_days: usize,
    pub rolling_window_days: usize,
    pub accumulated_qualifying_days: usize,
    pub elapsed_window_days: usize,
    pub current_cb_market_price_100: f64,
    pub forced_call_notice_compressed_premium_ratio: f64,
    pub counter_interruption_preserved_premium_ratio: f64,
    pub daily_stock_log_volatility: f64,
}

impl CbSoftCallCounterInterruptionGameSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        soft_call_trigger_ratio: f64,
        required_qualifying_days: usize,
        rolling_window_days: usize,
        accumulated_qualifying_days: usize,
        elapsed_window_days: usize,
        forced_call_notice_compressed_premium_ratio: f64,
        counter_interruption_preserved_premium_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let annual_vol = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.35, |s| s.flat_volatility);
        let spec = Self {
            current_stock_price: ctx.market.spot,
            conversion_price: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            soft_call_trigger_ratio,
            required_qualifying_days,
            rolling_window_days,
            accumulated_qualifying_days,
            elapsed_window_days,
            daily_stock_log_volatility: (annual_vol / 252.0_f64.sqrt()).clamp(0.001, 0.20),
            current_cb_market_price_100: bridge.effective_dirty_price_per_100.clamp(90.0, 400.0),
            forced_call_notice_compressed_premium_ratio,
            counter_interruption_preserved_premium_ratio,
        };
        let _ = evaluate_cb_soft_call_counter_interruption_and_window_game(&spec)?;
        Ok(spec)
    }
}

/// Report from the soft-call count-reset/window-gaming analyzer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSoftCallCounterInterruptionGameReport {
    pub trigger_stock_price: f64,
    pub conversion_parity_100: f64,
    pub remaining_needed_qualifying_days: usize,
    pub remaining_window_days: usize,
    pub max_allowable_miss_days_in_current_window: usize,
    pub is_knife_edge_must_qualify_every_remaining_day: bool,
    pub stock_buffer_over_trigger_ratio: f64,
    pub single_day_qualify_probability: f64,
    pub single_day_interruption_probability: f64,
    pub window_call_trigger_completion_probability: f64,
    pub window_counter_interruption_probability: f64,
    pub forced_call_post_notice_cb_price_100: f64,
    pub interrupted_counter_cb_price_100: f64,
    pub premium_preservation_spread_100: f64,
    pub probability_weighted_expected_cb_price_100: f64,
    pub expected_mark_to_market_return_ratio: f64,
}

/// Quantify the probability of completing a 15/30-style soft-call window and
/// the value preserved when holders interrupt the count before notice.
pub fn evaluate_cb_soft_call_counter_interruption_and_window_game(
    spec: &CbSoftCallCounterInterruptionGameSpec,
) -> Result<CbSoftCallCounterInterruptionGameReport, crate::errors::CcbError> {
    if !spec.current_stock_price.is_finite()
        || spec.current_stock_price <= 0.0
        || !spec.conversion_price.is_finite()
        || spec.conversion_price <= 0.0
        || !spec.soft_call_trigger_ratio.is_finite()
        || !(1.10..=1.60).contains(&spec.soft_call_trigger_ratio)
        || !(5..=30).contains(&spec.required_qualifying_days)
        || !(spec.required_qualifying_days..=60).contains(&spec.rolling_window_days)
        || spec.accumulated_qualifying_days >= spec.required_qualifying_days
        || spec.elapsed_window_days < spec.accumulated_qualifying_days
        || spec.elapsed_window_days >= spec.rolling_window_days
        || !spec.current_cb_market_price_100.is_finite()
        || !(90.0..=400.0).contains(&spec.current_cb_market_price_100)
        || !spec.forced_call_notice_compressed_premium_ratio.is_finite()
        || !(-0.05..=0.15).contains(&spec.forced_call_notice_compressed_premium_ratio)
        || !spec
            .counter_interruption_preserved_premium_ratio
            .is_finite()
        || spec.counter_interruption_preserved_premium_ratio
            <= spec.forced_call_notice_compressed_premium_ratio
        || spec.counter_interruption_preserved_premium_ratio > 1.0
        || !spec.daily_stock_log_volatility.is_finite()
        || !(0.001..=0.20).contains(&spec.daily_stock_log_volatility)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "soft-call counter-interruption inputs are outside their domains".into(),
        ));
    }

    let trigger_stock_price = spec.conversion_price * spec.soft_call_trigger_ratio;
    let conversion_parity_100 = 100.0 * spec.current_stock_price / spec.conversion_price;
    let remaining_needed_qualifying_days =
        spec.required_qualifying_days - spec.accumulated_qualifying_days;
    let remaining_window_days = spec.rolling_window_days - spec.elapsed_window_days;
    let max_allowable_miss_days_in_current_window =
        remaining_window_days.saturating_sub(remaining_needed_qualifying_days);
    let is_knife_edge_must_qualify_every_remaining_day =
        remaining_window_days == remaining_needed_qualifying_days;
    let stock_buffer_over_trigger_ratio = spec.current_stock_price / trigger_stock_price - 1.0;
    let single_day_qualify_z = ((spec.current_stock_price / trigger_stock_price).ln()
        - 0.5 * spec.daily_stock_log_volatility * spec.daily_stock_log_volatility)
        / spec.daily_stock_log_volatility;
    let single_day_qualify_probability =
        ql_math::distributions::norm_cdf(single_day_qualify_z).clamp(0.0, 1.0);
    let single_day_interruption_probability =
        (1.0 - single_day_qualify_probability).clamp(0.0, 1.0);

    let window_call_trigger_completion_probability =
        if remaining_window_days < remaining_needed_qualifying_days {
            0.0
        } else {
            let n = remaining_window_days;
            let k = remaining_needed_qualifying_days;
            let p = single_day_qualify_probability;
            let q = 1.0 - p;
            let mut tail = 0.0;
            for successes in k..=n {
                let mut coefficient = 1.0;
                for factor in 1..=successes {
                    coefficient *= (n - successes + factor) as f64 / factor as f64;
                }
                tail += coefficient * p.powi(successes as i32) * q.powi((n - successes) as i32);
            }
            tail.clamp(0.0, 1.0)
        };
    let window_counter_interruption_probability =
        (1.0 - window_call_trigger_completion_probability).clamp(0.0, 1.0);
    let forced_call_post_notice_cb_price_100 =
        conversion_parity_100 * (1.0 + spec.forced_call_notice_compressed_premium_ratio);
    let interrupted_counter_cb_price_100 =
        conversion_parity_100 * (1.0 + spec.counter_interruption_preserved_premium_ratio);
    let premium_preservation_spread_100 =
        interrupted_counter_cb_price_100 - forced_call_post_notice_cb_price_100;
    let probability_weighted_expected_cb_price_100 = window_call_trigger_completion_probability
        * forced_call_post_notice_cb_price_100
        + window_counter_interruption_probability * interrupted_counter_cb_price_100;
    let expected_mark_to_market_return_ratio =
        probability_weighted_expected_cb_price_100 / spec.current_cb_market_price_100 - 1.0;
    let report = CbSoftCallCounterInterruptionGameReport {
        trigger_stock_price,
        conversion_parity_100,
        remaining_needed_qualifying_days,
        remaining_window_days,
        max_allowable_miss_days_in_current_window,
        is_knife_edge_must_qualify_every_remaining_day,
        stock_buffer_over_trigger_ratio,
        single_day_qualify_probability,
        single_day_interruption_probability,
        window_call_trigger_completion_probability,
        window_counter_interruption_probability,
        forced_call_post_notice_cb_price_100,
        interrupted_counter_cb_price_100,
        premium_preservation_spread_100,
        probability_weighted_expected_cb_price_100,
        expected_mark_to_market_return_ratio,
    };
    if [
        report.trigger_stock_price,
        report.conversion_parity_100,
        report.stock_buffer_over_trigger_ratio,
        report.single_day_qualify_probability,
        report.single_day_interruption_probability,
        report.window_call_trigger_completion_probability,
        report.window_counter_interruption_probability,
        report.forced_call_post_notice_cb_price_100,
        report.interrupted_counter_cb_price_100,
        report.premium_preservation_spread_100,
        report.probability_weighted_expected_cb_price_100,
        report.expected_mark_to_market_return_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "soft-call counter-interruption result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIssuerEndgameThreePathCoverageSpec {
    pub remaining_unconverted_par_million_yuan: f64,
    pub maturity_redemption_price_total_100: f64,
    pub current_stock_price: f64,
    pub current_conversion_price: f64,
    pub audited_bps_reset_floor_price: f64,
    pub parity_threshold_for_voluntary_conversion_100: f64,
    pub unrestricted_cash_and_equivalents_million_yuan: f64,
    pub projected_cumulative_free_cash_flow_million_yuan: f64,
    pub unused_committed_bank_credit_line_million_yuan: f64,
    pub short_term_other_debt_maturing_million_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIssuerEndgameThreePathCoverageReport {
    pub total_maturity_cash_redemption_obligation_million_yuan: f64,
    pub current_conversion_parity_100: f64,
    pub max_achievable_parity_at_bps_floor_100: f64,
    pub stock_rally_needed_without_reset_ratio: f64,
    pub stock_rally_needed_after_floor_reset_ratio: f64,
    pub is_reset_to_bps_floor_sufficient_for_conversion: bool,
    pub is_trapped_in_bps_floor_reset_failure: bool,
    pub net_internal_liquidity_available_for_cb_million_yuan: f64,
    pub total_liquidity_with_credit_lines_million_yuan: f64,
    pub internal_cash_redemption_coverage_ratio: f64,
    pub total_liquidity_redemption_coverage_ratio: f64,
    pub hard_cash_redemption_funding_shortfall_million_yuan: f64,
    pub faces_substantive_default_or_rollover_distress: bool,
}

pub fn evaluate_cb_issuer_endgame_three_path_and_cash_redemption_coverage(
    spec: &CbIssuerEndgameThreePathCoverageSpec,
) -> Result<CbIssuerEndgameThreePathCoverageReport, crate::errors::CcbError> {
    if !spec.remaining_unconverted_par_million_yuan.is_finite()
        || !(10.0..=50_000.0).contains(&spec.remaining_unconverted_par_million_yuan)
        || spec.remaining_unconverted_par_million_yuan <= 10.0
        || !spec.maturity_redemption_price_total_100.is_finite()
        || !(100.0..=130.0).contains(&spec.maturity_redemption_price_total_100)
        || !spec.current_stock_price.is_finite()
        || spec.current_stock_price <= 0.0
        || !spec.current_conversion_price.is_finite()
        || spec.current_conversion_price <= 0.0
        || !spec.audited_bps_reset_floor_price.is_finite()
        || spec.audited_bps_reset_floor_price <= 0.0
        || spec.audited_bps_reset_floor_price > spec.current_conversion_price
        || !spec
            .parity_threshold_for_voluntary_conversion_100
            .is_finite()
        || !(95.0..=135.0).contains(&spec.parity_threshold_for_voluntary_conversion_100)
        || !spec
            .unrestricted_cash_and_equivalents_million_yuan
            .is_finite()
        || spec.unrestricted_cash_and_equivalents_million_yuan < 0.0
        || !spec
            .projected_cumulative_free_cash_flow_million_yuan
            .is_finite()
        || !(-10_000.0..=50_000.0).contains(&spec.projected_cumulative_free_cash_flow_million_yuan)
        || !spec
            .unused_committed_bank_credit_line_million_yuan
            .is_finite()
        || spec.unused_committed_bank_credit_line_million_yuan < 0.0
        || !spec.short_term_other_debt_maturing_million_yuan.is_finite()
        || spec.short_term_other_debt_maturing_million_yuan < 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "issuer endgame and cash-redemption fields are outside their finite domains".into(),
        ));
    }

    let total_maturity_cash_redemption_obligation_million_yuan = spec
        .remaining_unconverted_par_million_yuan
        * (spec.maturity_redemption_price_total_100 / 100.0);
    let current_conversion_parity_100 =
        100.0 * spec.current_stock_price / spec.current_conversion_price;
    let max_achievable_parity_at_bps_floor_100 =
        100.0 * spec.current_stock_price / spec.audited_bps_reset_floor_price;
    let stock_rally_needed_without_reset_ratio =
        (spec.parity_threshold_for_voluntary_conversion_100 / current_conversion_parity_100 - 1.0)
            .max(0.0);
    let stock_rally_needed_after_floor_reset_ratio = (spec
        .parity_threshold_for_voluntary_conversion_100
        / max_achievable_parity_at_bps_floor_100
        - 1.0)
        .max(0.0);
    let is_reset_to_bps_floor_sufficient_for_conversion = max_achievable_parity_at_bps_floor_100
        >= spec.parity_threshold_for_voluntary_conversion_100;
    let is_trapped_in_bps_floor_reset_failure = !is_reset_to_bps_floor_sufficient_for_conversion
        && current_conversion_parity_100 < spec.parity_threshold_for_voluntary_conversion_100;
    let net_internal_liquidity_available_for_cb_million_yuan = (spec
        .unrestricted_cash_and_equivalents_million_yuan
        + spec.projected_cumulative_free_cash_flow_million_yuan
        - spec.short_term_other_debt_maturing_million_yuan)
        .max(0.0);
    let total_liquidity_with_credit_lines_million_yuan =
        net_internal_liquidity_available_for_cb_million_yuan
            + spec.unused_committed_bank_credit_line_million_yuan;
    let internal_cash_redemption_coverage_ratio =
        net_internal_liquidity_available_for_cb_million_yuan
            / total_maturity_cash_redemption_obligation_million_yuan;
    let total_liquidity_redemption_coverage_ratio = total_liquidity_with_credit_lines_million_yuan
        / total_maturity_cash_redemption_obligation_million_yuan;
    let hard_cash_redemption_funding_shortfall_million_yuan =
        (total_maturity_cash_redemption_obligation_million_yuan
            - total_liquidity_with_credit_lines_million_yuan)
            .max(0.0);
    let faces_substantive_default_or_rollover_distress =
        is_trapped_in_bps_floor_reset_failure && total_liquidity_redemption_coverage_ratio < 1.0;
    let report = CbIssuerEndgameThreePathCoverageReport {
        total_maturity_cash_redemption_obligation_million_yuan,
        current_conversion_parity_100,
        max_achievable_parity_at_bps_floor_100,
        stock_rally_needed_without_reset_ratio,
        stock_rally_needed_after_floor_reset_ratio,
        is_reset_to_bps_floor_sufficient_for_conversion,
        is_trapped_in_bps_floor_reset_failure,
        net_internal_liquidity_available_for_cb_million_yuan,
        total_liquidity_with_credit_lines_million_yuan,
        internal_cash_redemption_coverage_ratio,
        total_liquidity_redemption_coverage_ratio,
        hard_cash_redemption_funding_shortfall_million_yuan,
        faces_substantive_default_or_rollover_distress,
    };
    if [
        report.total_maturity_cash_redemption_obligation_million_yuan,
        report.current_conversion_parity_100,
        report.max_achievable_parity_at_bps_floor_100,
        report.stock_rally_needed_without_reset_ratio,
        report.stock_rally_needed_after_floor_reset_ratio,
        report.net_internal_liquidity_available_for_cb_million_yuan,
        report.total_liquidity_with_credit_lines_million_yuan,
        report.internal_cash_redemption_coverage_ratio,
        report.total_liquidity_redemption_coverage_ratio,
        report.hard_cash_redemption_funding_shortfall_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "issuer endgame and cash-redemption result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrePutResetDefenseSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub available_unrestricted_cash_million_yuan: f64,
    pub current_stock_price: f64,
    pub current_conversion_price: f64,
    pub put_trigger_ratio: f64,
    pub put_price_per_100_par: f64,
    pub cb_market_clean_price_before_announcement: f64,
    pub statutory_floor_conversion_price: f64,
    pub target_safety_buffer_above_put_trigger: f64,
    pub post_reset_expected_conversion_premium_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrePutResetDefenseReport {
    pub current_parity_100: f64,
    pub current_put_trigger_stock_price: f64,
    pub maximum_put_cash_drain_million_yuan: f64,
    pub cash_shortfall_if_put_triggered_million_yuan: f64,
    pub minimum_reset_conversion_price_to_defuse_put: f64,
    pub feasible_reset_conversion_price: f64,
    pub can_reset_fully_defuse_put_above_floor: bool,
    pub post_reset_parity_100: f64,
    pub post_reset_theoretical_cb_price: f64,
    pub expected_event_holding_return_ratio: f64,
}

pub fn evaluate_cb_pre_put_window_reset_defense_and_event_return(
    spec: &CbPrePutResetDefenseSpec,
) -> Result<CbPrePutResetDefenseReport, crate::errors::CcbError> {
    let valid = spec.outstanding_cb_par_million_yuan.is_finite()
        && spec.outstanding_cb_par_million_yuan > 1.0
        && spec.outstanding_cb_par_million_yuan <= 50_000.0
        && spec.available_unrestricted_cash_million_yuan.is_finite()
        && (0.0..=100_000.0).contains(&spec.available_unrestricted_cash_million_yuan)
        && spec.current_stock_price.is_finite()
        && spec.current_stock_price > 0.0
        && spec.current_conversion_price.is_finite()
        && spec.current_conversion_price > 0.0
        && spec.put_trigger_ratio.is_finite()
        && (0.50..=0.85).contains(&spec.put_trigger_ratio)
        && spec.current_stock_price < spec.put_trigger_ratio * spec.current_conversion_price
        && spec.put_price_per_100_par.is_finite()
        && (95.0..=115.0).contains(&spec.put_price_per_100_par)
        && spec.cb_market_clean_price_before_announcement.is_finite()
        && (70.0..=130.0).contains(&spec.cb_market_clean_price_before_announcement)
        && spec.statutory_floor_conversion_price.is_finite()
        && spec.statutory_floor_conversion_price > 0.0
        && spec.statutory_floor_conversion_price <= spec.current_conversion_price
        && spec.target_safety_buffer_above_put_trigger.is_finite()
        && (0.05..=0.50).contains(&spec.target_safety_buffer_above_put_trigger)
        && spec
            .post_reset_expected_conversion_premium_ratio
            .is_finite()
        && (0.0..=0.60).contains(&spec.post_reset_expected_conversion_premium_ratio);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond pre-put reset defense fields are outside their finite domains".into(),
        ));
    }

    let current_parity_100 = 100.0 * spec.current_stock_price / spec.current_conversion_price;
    let current_put_trigger_stock_price = spec.put_trigger_ratio * spec.current_conversion_price;
    let maximum_put_cash_drain_million_yuan =
        spec.outstanding_cb_par_million_yuan * (spec.put_price_per_100_par / 100.0);
    let cash_shortfall_if_put_triggered_million_yuan = (maximum_put_cash_drain_million_yuan
        - spec.available_unrestricted_cash_million_yuan)
        .max(0.0);
    let minimum_reset_conversion_price_to_defuse_put = spec.current_stock_price
        / (spec.put_trigger_ratio * (1.0 + spec.target_safety_buffer_above_put_trigger));
    let feasible_reset_conversion_price = minimum_reset_conversion_price_to_defuse_put
        .max(spec.statutory_floor_conversion_price)
        .min(spec.current_conversion_price);
    let can_reset_fully_defuse_put_above_floor =
        minimum_reset_conversion_price_to_defuse_put >= spec.statutory_floor_conversion_price;
    let post_reset_parity_100 = 100.0 * spec.current_stock_price / feasible_reset_conversion_price;
    let post_reset_theoretical_cb_price = (post_reset_parity_100
        * (1.0 + spec.post_reset_expected_conversion_premium_ratio))
        .max(spec.put_price_per_100_par);
    let expected_event_holding_return_ratio = (post_reset_theoretical_cb_price
        - spec.cb_market_clean_price_before_announcement)
        / spec.cb_market_clean_price_before_announcement;
    let report = CbPrePutResetDefenseReport {
        current_parity_100,
        current_put_trigger_stock_price,
        maximum_put_cash_drain_million_yuan,
        cash_shortfall_if_put_triggered_million_yuan,
        minimum_reset_conversion_price_to_defuse_put,
        feasible_reset_conversion_price,
        can_reset_fully_defuse_put_above_floor,
        post_reset_parity_100,
        post_reset_theoretical_cb_price,
        expected_event_holding_return_ratio,
    };
    if [
        report.current_parity_100,
        report.current_put_trigger_stock_price,
        report.maximum_put_cash_drain_million_yuan,
        report.cash_shortfall_if_put_triggered_million_yuan,
        report.minimum_reset_conversion_price_to_defuse_put,
        report.feasible_reset_conversion_price,
        report.post_reset_parity_100,
        report.post_reset_theoretical_cb_price,
        report.expected_event_holding_return_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond pre-put reset defense result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRedemptionNoticeCliffSpec {
    pub outstanding_cb_par_at_notice_million_yuan: f64,
    pub pre_notice_cb_market_price: f64,
    pub pre_notice_stock_price: f64,
    pub conversion_price: f64,
    pub redemption_call_price_per_100_par: f64,
    pub expected_conversion_arbitrage_discount_ratio: f64,
    pub stock_impact_drop_from_forced_conversion_selling_ratio: f64,
    pub unconverted_retail_forfeiture_fraction: f64,
}

impl CbRedemptionNoticeCliffSpec {
    /// Derive market fields from the unified bridge, retaining the existing cliff scenarios.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        redemption_call_price_per_100_par: f64,
        expected_conversion_arbitrage_discount_ratio: f64,
        stock_impact_drop_from_forced_conversion_selling_ratio: f64,
        unconverted_retail_forfeiture_fraction: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let outstanding_cb_par_at_notice_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(1.01, 50_000.0);
        let pre_notice_cb_market_price = bridge.effective_dirty_price_per_100.clamp(105.01, 500.0);
        let pre_notice_stock_price = ctx.market.spot;
        let conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        Ok(Self {
            outstanding_cb_par_at_notice_million_yuan,
            pre_notice_cb_market_price,
            pre_notice_stock_price,
            conversion_price,
            redemption_call_price_per_100_par,
            expected_conversion_arbitrage_discount_ratio,
            stock_impact_drop_from_forced_conversion_selling_ratio,
            unconverted_retail_forfeiture_fraction,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRedemptionNoticeCliffReport {
    pub pre_notice_conversion_parity_100: f64,
    pub pre_notice_conversion_premium_ratio: f64,
    pub premium_compression_loss_per_100_par: f64,
    pub post_notice_equilibrium_stock_price: f64,
    pub post_notice_equilibrium_parity_100: f64,
    pub post_notice_equilibrium_cb_price: f64,
    pub total_holder_drawdown_from_notice_ratio: f64,
    pub forfeited_holder_loss_per_100_par: f64,
    pub aggregate_retail_forfeiture_windfall_to_issuer_million_yuan: f64,
}

pub fn evaluate_cb_redemption_notice_premium_collapse_and_forfeiture_cliff(
    spec: &CbRedemptionNoticeCliffSpec,
) -> Result<CbRedemptionNoticeCliffReport, crate::errors::CcbError> {
    let valid = spec.outstanding_cb_par_at_notice_million_yuan.is_finite()
        && spec.outstanding_cb_par_at_notice_million_yuan > 1.0
        && spec.outstanding_cb_par_at_notice_million_yuan <= 50_000.0
        && spec.pre_notice_cb_market_price.is_finite()
        && spec.pre_notice_cb_market_price > 105.0
        && spec.pre_notice_cb_market_price <= 500.0
        && spec.pre_notice_stock_price.is_finite()
        && spec.pre_notice_stock_price > 0.0
        && spec.conversion_price.is_finite()
        && spec.conversion_price > 0.0
        && spec.redemption_call_price_per_100_par.is_finite()
        && (100.0..=105.0).contains(&spec.redemption_call_price_per_100_par)
        && spec
            .expected_conversion_arbitrage_discount_ratio
            .is_finite()
        && (0.0..=0.08).contains(&spec.expected_conversion_arbitrage_discount_ratio)
        && spec
            .stock_impact_drop_from_forced_conversion_selling_ratio
            .is_finite()
        && (0.0..=0.25).contains(&spec.stock_impact_drop_from_forced_conversion_selling_ratio)
        && spec.unconverted_retail_forfeiture_fraction.is_finite()
        && (0.0..=0.10).contains(&spec.unconverted_retail_forfeiture_fraction);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond redemption-notice cliff fields are outside their finite domains"
                .into(),
        ));
    }

    let pre_notice_conversion_parity_100 =
        100.0 * spec.pre_notice_stock_price / spec.conversion_price;
    let pre_notice_conversion_premium_ratio = (spec.pre_notice_cb_market_price
        - pre_notice_conversion_parity_100)
        / pre_notice_conversion_parity_100;
    let premium_compression_loss_per_100_par =
        (spec.pre_notice_cb_market_price - pre_notice_conversion_parity_100).max(0.0);
    let post_notice_equilibrium_stock_price = spec.pre_notice_stock_price
        * (1.0 - spec.stock_impact_drop_from_forced_conversion_selling_ratio);
    let post_notice_equilibrium_parity_100 =
        100.0 * post_notice_equilibrium_stock_price / spec.conversion_price;
    let post_notice_equilibrium_cb_price = (post_notice_equilibrium_parity_100
        * (1.0 - spec.expected_conversion_arbitrage_discount_ratio))
        .max(spec.redemption_call_price_per_100_par);
    let total_holder_drawdown_from_notice_ratio = (spec.pre_notice_cb_market_price
        - post_notice_equilibrium_cb_price)
        / spec.pre_notice_cb_market_price;
    let forfeited_holder_loss_per_100_par =
        (post_notice_equilibrium_cb_price - spec.redemption_call_price_per_100_par).max(0.0);
    let aggregate_retail_forfeiture_windfall_to_issuer_million_yuan = spec
        .outstanding_cb_par_at_notice_million_yuan
        * spec.unconverted_retail_forfeiture_fraction
        * (forfeited_holder_loss_per_100_par / 100.0);
    let report = CbRedemptionNoticeCliffReport {
        pre_notice_conversion_parity_100,
        pre_notice_conversion_premium_ratio,
        premium_compression_loss_per_100_par,
        post_notice_equilibrium_stock_price,
        post_notice_equilibrium_parity_100,
        post_notice_equilibrium_cb_price,
        total_holder_drawdown_from_notice_ratio,
        forfeited_holder_loss_per_100_par,
        aggregate_retail_forfeiture_windfall_to_issuer_million_yuan,
    };
    if [
        report.pre_notice_conversion_parity_100,
        report.pre_notice_conversion_premium_ratio,
        report.premium_compression_loss_per_100_par,
        report.post_notice_equilibrium_stock_price,
        report.post_notice_equilibrium_parity_100,
        report.post_notice_equilibrium_cb_price,
        report.total_holder_drawdown_from_notice_ratio,
        report.forfeited_holder_loss_per_100_par,
        report.aggregate_retail_forfeiture_windfall_to_issuer_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "convertible-bond redemption-notice cliff result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFinalYearMaturityVsConversionSprintSpec {
    pub cb_market_dirty_price_per_100: f64,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub maturity_redemption_price_per_100: f64,
    pub taxable_redemption_interest_portion_per_100: f64,
    pub retail_withholding_tax_rate: f64,
    pub remaining_years_to_maturity: f64,
    pub statutory_floor_conversion_price_yuan: f64,
}

impl CbFinalYearMaturityVsConversionSprintSpec {
    /// Keep market price, tax and reset-floor scenarios explicit for the live schema.
    /// The evaluator owns the narrower final-year pricing domains after bridging.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_market_dirty_price_per_100: f64,
        taxable_redemption_interest_portion_per_100: f64,
        retail_withholding_tax_rate: f64,
        statutory_floor_conversion_price_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let remaining_years_to_maturity = bridge.remaining_maturity_years.clamp(0.02, 1.50);
        let maturity_redemption_price_per_100 = ctx
            .contract
            .spec
            .spec
            .maturity_redemption_pct
            .clamp(100.0, 150.0);
        let current_stock_price_yuan = ctx.market.spot.clamp(0.5, 1_000.0);
        let current_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(0.5, 1_000.0);
        Ok(Self {
            cb_market_dirty_price_per_100,
            current_stock_price_yuan,
            current_conversion_price_yuan,
            maturity_redemption_price_per_100,
            taxable_redemption_interest_portion_per_100,
            retail_withholding_tax_rate,
            remaining_years_to_maturity,
            statutory_floor_conversion_price_yuan,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFinalYearMaturityVsConversionSprintReport {
    pub current_conversion_parity_100: f64,
    pub institutional_pre_tax_maturity_proceeds_per_100: f64,
    pub retail_after_tax_maturity_proceeds_per_100: f64,
    pub institutional_annualized_maturity_yield_rate: f64,
    pub retail_annualized_after_tax_maturity_yield_rate: f64,
    pub is_in_pseudo_parity_trap_below_redemption: bool,
    pub required_stock_price_for_institutional_conversion: f64,
    pub required_stock_return_for_institutional_conversion: f64,
    pub maximum_reset_conversion_price_to_induce_conversion_at_current_spot: f64,
    pub can_board_reset_induce_conversion_above_floor: bool,
}

pub fn evaluate_cb_final_year_maturity_redemption_vs_conversion_sprint(
    spec: &CbFinalYearMaturityVsConversionSprintSpec,
) -> Result<CbFinalYearMaturityVsConversionSprintReport, crate::errors::CcbError> {
    let valid = spec.cb_market_dirty_price_per_100.is_finite()
        && spec.cb_market_dirty_price_per_100 > 85.0
        && spec.cb_market_dirty_price_per_100 <= 160.0
        && spec.current_stock_price_yuan.is_finite()
        && spec.current_stock_price_yuan > 0.5
        && spec.current_stock_price_yuan <= 1_000.0
        && spec.current_conversion_price_yuan.is_finite()
        && spec.current_conversion_price_yuan > 0.5
        && spec.current_conversion_price_yuan <= 1_000.0
        && spec.maturity_redemption_price_per_100.is_finite()
        && (101.0..=130.0).contains(&spec.maturity_redemption_price_per_100)
        && spec.taxable_redemption_interest_portion_per_100.is_finite()
        && spec.taxable_redemption_interest_portion_per_100 >= 1.0
        && spec.taxable_redemption_interest_portion_per_100
            <= spec.maturity_redemption_price_per_100 - 100.0 + 1e-9
        && spec.retail_withholding_tax_rate.is_finite()
        && (0.0..=0.30).contains(&spec.retail_withholding_tax_rate)
        && spec.remaining_years_to_maturity.is_finite()
        && spec.remaining_years_to_maturity > 0.02
        && spec.remaining_years_to_maturity <= 1.5
        && spec.statutory_floor_conversion_price_yuan.is_finite()
        && spec.statutory_floor_conversion_price_yuan > 0.5
        && spec.statutory_floor_conversion_price_yuan <= spec.current_conversion_price_yuan;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB final-year maturity redemption versus conversion sprint input is invalid".into(),
        ));
    }

    let current_conversion_parity_100 =
        100.0 * spec.current_stock_price_yuan / spec.current_conversion_price_yuan;
    let institutional_pre_tax_maturity_proceeds_per_100 = spec.maturity_redemption_price_per_100;
    let retail_after_tax_maturity_proceeds_per_100 = spec.maturity_redemption_price_per_100
        - spec.taxable_redemption_interest_portion_per_100 * spec.retail_withholding_tax_rate;
    let institutional_annualized_maturity_yield_rate =
        (institutional_pre_tax_maturity_proceeds_per_100 / spec.cb_market_dirty_price_per_100)
            .powf(1.0 / spec.remaining_years_to_maturity)
            - 1.0;
    let retail_annualized_after_tax_maturity_yield_rate =
        (retail_after_tax_maturity_proceeds_per_100 / spec.cb_market_dirty_price_per_100)
            .powf(1.0 / spec.remaining_years_to_maturity)
            - 1.0;
    let is_in_pseudo_parity_trap_below_redemption = current_conversion_parity_100 >= 100.0
        && current_conversion_parity_100 < institutional_pre_tax_maturity_proceeds_per_100;
    let required_stock_price_for_institutional_conversion =
        (institutional_pre_tax_maturity_proceeds_per_100 / 100.0)
            * spec.current_conversion_price_yuan;
    let required_stock_return_for_institutional_conversion =
        (required_stock_price_for_institutional_conversion - spec.current_stock_price_yuan)
            / spec.current_stock_price_yuan;
    let maximum_reset_conversion_price_to_induce_conversion_at_current_spot =
        100.0 * spec.current_stock_price_yuan / institutional_pre_tax_maturity_proceeds_per_100;
    let can_board_reset_induce_conversion_above_floor =
        maximum_reset_conversion_price_to_induce_conversion_at_current_spot
            >= spec.statutory_floor_conversion_price_yuan;

    let report = CbFinalYearMaturityVsConversionSprintReport {
        current_conversion_parity_100,
        institutional_pre_tax_maturity_proceeds_per_100,
        retail_after_tax_maturity_proceeds_per_100,
        institutional_annualized_maturity_yield_rate,
        retail_annualized_after_tax_maturity_yield_rate,
        is_in_pseudo_parity_trap_below_redemption,
        required_stock_price_for_institutional_conversion,
        required_stock_return_for_institutional_conversion,
        maximum_reset_conversion_price_to_induce_conversion_at_current_spot,
        can_board_reset_induce_conversion_above_floor,
    };
    let numeric_fields = [
        report.current_conversion_parity_100,
        report.institutional_pre_tax_maturity_proceeds_per_100,
        report.retail_after_tax_maturity_proceeds_per_100,
        report.institutional_annualized_maturity_yield_rate,
        report.retail_annualized_after_tax_maturity_yield_rate,
        report.required_stock_price_for_institutional_conversion,
        report.required_stock_return_for_institutional_conversion,
        report.maximum_reset_conversion_price_to_induce_conversion_at_current_spot,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB final-year maturity redemption versus conversion sprint result is non-finite"
                .into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConditionalPutCounterResetDefenseSpec {
    pub current_consecutive_days_below_put_trigger: usize,
    pub required_consecutive_days_for_put: usize,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub conditional_put_trigger_ratio: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub put_exercise_price_per_100: f64,
    pub stock_daily_turnover_value_million_yuan: f64,
    pub order_book_illiquidity_impact_elasticity: f64,
    pub issuer_short_term_borrowing_annual_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConditionalPutCounterResetDefenseReport {
    pub put_trigger_stock_price_yuan: f64,
    pub remaining_days_until_put_triggered: usize,
    pub single_day_stock_return_needed_to_reset_counter: f64,
    pub is_achievable_within_ten_percent_daily_price_limit: bool,
    pub estimated_buying_capital_to_lift_stock_million_yuan: f64,
    pub avoided_immediate_put_cash_outflow_million_yuan: f64,
    pub newly_gained_buffer_trading_days_after_reset: usize,
    pub saved_bridge_financing_interest_million_yuan: f64,
    pub defense_benefit_to_intervention_cost_multiple: f64,
}

pub fn evaluate_cb_conditional_put_counter_reset_defense_and_buffer_extension(
    spec: &CbConditionalPutCounterResetDefenseSpec,
) -> Result<CbConditionalPutCounterResetDefenseReport, crate::errors::CcbError> {
    let finite_domain = spec.current_stock_price_yuan.is_finite()
        && spec.current_conversion_price_yuan.is_finite()
        && spec.conditional_put_trigger_ratio.is_finite()
        && spec.outstanding_cb_par_million_yuan.is_finite()
        && spec.put_exercise_price_per_100.is_finite()
        && spec.stock_daily_turnover_value_million_yuan.is_finite()
        && spec.order_book_illiquidity_impact_elasticity.is_finite()
        && spec.issuer_short_term_borrowing_annual_rate.is_finite()
        && (15..=40).contains(&spec.required_consecutive_days_for_put)
        && spec.current_consecutive_days_below_put_trigger >= 1
        && spec.current_consecutive_days_below_put_trigger < spec.required_consecutive_days_for_put
        && spec.current_stock_price_yuan > 0.5
        && spec.current_stock_price_yuan <= 1_000.0
        && spec.current_conversion_price_yuan > 0.5
        && spec.current_conversion_price_yuan <= 1_000.0
        && (0.50..=0.85).contains(&spec.conditional_put_trigger_ratio)
        && spec.current_stock_price_yuan
            < spec.conditional_put_trigger_ratio * spec.current_conversion_price_yuan
        && spec.outstanding_cb_par_million_yuan > 1.0
        && spec.outstanding_cb_par_million_yuan <= 50_000.0
        && (100.0..=115.0).contains(&spec.put_exercise_price_per_100)
        && spec.stock_daily_turnover_value_million_yuan > 1.0
        && spec.stock_daily_turnover_value_million_yuan <= 50_000.0
        && (0.10..=5.0).contains(&spec.order_book_illiquidity_impact_elasticity)
        && (0.01..=0.25).contains(&spec.issuer_short_term_borrowing_annual_rate);
    if !finite_domain {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conditional-put counter-reset defense input is invalid".into(),
        ));
    }

    let put_trigger_stock_price_yuan =
        spec.conditional_put_trigger_ratio * spec.current_conversion_price_yuan;
    let remaining_days_until_put_triggered =
        spec.required_consecutive_days_for_put - spec.current_consecutive_days_below_put_trigger;
    let single_day_stock_return_needed_to_reset_counter = (put_trigger_stock_price_yuan
        - spec.current_stock_price_yuan)
        / spec.current_stock_price_yuan;
    let is_achievable_within_ten_percent_daily_price_limit =
        single_day_stock_return_needed_to_reset_counter <= 0.10;
    let estimated_buying_capital_to_lift_stock_million_yuan = spec
        .stock_daily_turnover_value_million_yuan
        * (single_day_stock_return_needed_to_reset_counter
            / spec.order_book_illiquidity_impact_elasticity)
            .max(0.01);
    let avoided_immediate_put_cash_outflow_million_yuan =
        spec.outstanding_cb_par_million_yuan * (spec.put_exercise_price_per_100 / 100.0);
    let newly_gained_buffer_trading_days_after_reset = spec.required_consecutive_days_for_put;
    let saved_bridge_financing_interest_million_yuan =
        avoided_immediate_put_cash_outflow_million_yuan
            * spec.issuer_short_term_borrowing_annual_rate
            * (newly_gained_buffer_trading_days_after_reset as f64 / 252.0);
    let defense_benefit_to_intervention_cost_multiple =
        avoided_immediate_put_cash_outflow_million_yuan
            / estimated_buying_capital_to_lift_stock_million_yuan.max(1e-6);

    let report = CbConditionalPutCounterResetDefenseReport {
        put_trigger_stock_price_yuan,
        remaining_days_until_put_triggered,
        single_day_stock_return_needed_to_reset_counter,
        is_achievable_within_ten_percent_daily_price_limit,
        estimated_buying_capital_to_lift_stock_million_yuan,
        avoided_immediate_put_cash_outflow_million_yuan,
        newly_gained_buffer_trading_days_after_reset,
        saved_bridge_financing_interest_million_yuan,
        defense_benefit_to_intervention_cost_multiple,
    };
    let numeric_fields = [
        report.put_trigger_stock_price_yuan,
        report.single_day_stock_return_needed_to_reset_counter,
        report.estimated_buying_capital_to_lift_stock_million_yuan,
        report.avoided_immediate_put_cash_outflow_million_yuan,
        report.saved_bridge_financing_interest_million_yuan,
        report.defense_benefit_to_intervention_cost_multiple,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conditional-put counter-reset defense result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrimaryUnderwritingAndForfeitureSpec {
    pub total_issue_par_million_yuan: f64,
    pub shareholder_priority_placement_fraction: f64,
    pub valid_public_subscription_multiple: f64,
    pub unpaid_lottery_forfeiture_rate: f64,
    pub expected_first_day_listing_price_yuan: f64,
    pub underwriting_fee_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrimaryUnderwritingAndForfeitureReport {
    pub public_tranche_par_million_yuan: f64,
    pub gross_lottery_win_rate: f64,
    pub underwriter_absorbed_par_million_yuan: f64,
    pub underwriter_absorption_to_total_issue_ratio: f64,
    pub is_issuance_aborted_above_30pct_underwriting_cap: bool,
    pub underwriter_net_pnl_million_yuan: f64,
    pub breakeven_listing_price_for_underwriter_yuan: f64,
}

pub fn evaluate_cb_primary_underwriting_forfeiture_and_abort_threshold(
    spec: &CbPrimaryUnderwritingAndForfeitureSpec,
) -> Result<CbPrimaryUnderwritingAndForfeitureReport, crate::errors::CcbError> {
    let valid = spec.total_issue_par_million_yuan.is_finite()
        && spec.shareholder_priority_placement_fraction.is_finite()
        && spec.valid_public_subscription_multiple.is_finite()
        && spec.unpaid_lottery_forfeiture_rate.is_finite()
        && spec.expected_first_day_listing_price_yuan.is_finite()
        && spec.underwriting_fee_rate.is_finite()
        && (50.0..=50_000.0).contains(&spec.total_issue_par_million_yuan)
        && (0.0..=0.95).contains(&spec.shareholder_priority_placement_fraction)
        && (0.5..=20_000.0).contains(&spec.valid_public_subscription_multiple)
        && (0.0..=0.50).contains(&spec.unpaid_lottery_forfeiture_rate)
        && (80.0..=160.0).contains(&spec.expected_first_day_listing_price_yuan)
        && (0.001..=0.03).contains(&spec.underwriting_fee_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB primary underwriting and forfeiture input is invalid".into(),
        ));
    }

    let public_tranche_par_million_yuan =
        spec.total_issue_par_million_yuan * (1.0 - spec.shareholder_priority_placement_fraction);
    let gross_lottery_win_rate = (1.0 / spec.valid_public_subscription_multiple).min(1.0);
    let unsubscribed_fraction = (1.0 - spec.valid_public_subscription_multiple).max(0.0);
    let subscribed_fraction = 1.0 - unsubscribed_fraction;
    let forfeited_fraction_of_public =
        unsubscribed_fraction + subscribed_fraction * spec.unpaid_lottery_forfeiture_rate;
    let underwriter_absorbed_par_million_yuan =
        public_tranche_par_million_yuan * forfeited_fraction_of_public;
    let underwriter_absorption_to_total_issue_ratio =
        underwriter_absorbed_par_million_yuan / spec.total_issue_par_million_yuan;
    let is_issuance_aborted_above_30pct_underwriting_cap =
        underwriter_absorption_to_total_issue_ratio > 0.30;
    let underwriting_fee_million_yuan =
        spec.total_issue_par_million_yuan * spec.underwriting_fee_rate;
    let mark_to_market_on_absorbed_million = underwriter_absorbed_par_million_yuan
        * ((spec.expected_first_day_listing_price_yuan - 100.0) / 100.0);
    let underwriter_net_pnl_million_yuan =
        underwriting_fee_million_yuan + mark_to_market_on_absorbed_million;
    let breakeven_listing_price_for_underwriter_yuan =
        if underwriter_absorbed_par_million_yuan > 1e-9 {
            (100.0 * (1.0 - underwriting_fee_million_yuan / underwriter_absorbed_par_million_yuan))
                .max(0.0)
        } else {
            0.0
        };

    let report = CbPrimaryUnderwritingAndForfeitureReport {
        public_tranche_par_million_yuan,
        gross_lottery_win_rate,
        underwriter_absorbed_par_million_yuan,
        underwriter_absorption_to_total_issue_ratio,
        is_issuance_aborted_above_30pct_underwriting_cap,
        underwriter_net_pnl_million_yuan,
        breakeven_listing_price_for_underwriter_yuan,
    };
    let numeric_fields = [
        report.public_tranche_par_million_yuan,
        report.gross_lottery_win_rate,
        report.underwriter_absorbed_par_million_yuan,
        report.underwriter_absorption_to_total_issue_ratio,
        report.underwriter_net_pnl_million_yuan,
        report.breakeven_listing_price_for_underwriter_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB primary underwriting and forfeiture result is non-finite".into(),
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
    pub minority_attending_equity_turnout_fraction: f64,
    pub minority_pro_reset_vote_fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDownwardResetEgmVotingGameReport {
    pub eligible_insider_voting_weight: f64,
    pub eligible_minority_attending_voting_weight: f64,
    pub expected_pro_reset_vote_share_of_attending: f64,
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
    let eligible_minority_attending_voting_weight = (1.0
        - spec.controlling_shareholder_equity_fraction)
        * spec.minority_attending_equity_turnout_fraction;
    let total_attending_eligible_weight =
        eligible_insider_voting_weight + eligible_minority_attending_voting_weight;
    let expected_pro_votes = eligible_insider_voting_weight
        * spec.controlling_shareholder_support_probability_if_eligible
        + eligible_minority_attending_voting_weight * spec.minority_pro_reset_vote_fraction;
    let expected_pro_reset_vote_share_of_attending =
        expected_pro_votes / total_attending_eligible_weight;
    let passes_two_thirds_supermajority_in_expectation =
        expected_pro_reset_vote_share_of_attending >= (2.0 / 3.0);
    let vote_margin = expected_pro_reset_vote_share_of_attending - (2.0 / 3.0);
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
pub struct CbPutDeclarationVsSecondarySaleSpec {
    pub put_par_price_yuan: f64,
    pub current_year_accrued_coupon_yuan: f64,
    pub secondary_market_bid_price_yuan: f64,
    pub is_subject_to_20pct_coupon_withholding_tax: bool,
    pub put_cash_settlement_lag_days: usize,
    pub annualized_opportunity_funding_rate: f64,
    pub secondary_sale_commission_and_slippage_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutDeclarationVsSecondarySaleReport {
    pub gross_put_exercise_payout_yuan: f64,
    pub coupon_withholding_tax_deduction_yuan: f64,
    pub settlement_lag_funding_cost_yuan: f64,
    pub net_present_put_exercise_proceeds_yuan: f64,
    pub net_secondary_market_sale_proceeds_yuan: f64,
    pub put_exercise_minus_secondary_sale_edge_bps: f64,
    pub no_arbitrage_put_floor_bid_price_yuan: f64,
    pub is_formal_put_declaration_preferable: bool,
}

pub fn evaluate_cb_put_declaration_vs_secondary_sale_net_proceeds(
    spec: &CbPutDeclarationVsSecondarySaleSpec,
) -> Result<CbPutDeclarationVsSecondarySaleReport, crate::errors::CcbError> {
    let valid = spec.put_par_price_yuan.is_finite()
        && spec.current_year_accrued_coupon_yuan.is_finite()
        && spec.secondary_market_bid_price_yuan.is_finite()
        && spec.annualized_opportunity_funding_rate.is_finite()
        && spec.secondary_sale_commission_and_slippage_bps.is_finite()
        && (98.0..=105.0).contains(&spec.put_par_price_yuan)
        && (0.05..=5.0).contains(&spec.current_year_accrued_coupon_yuan)
        && (95.0..=110.0).contains(&spec.secondary_market_bid_price_yuan)
        && (1..=20).contains(&spec.put_cash_settlement_lag_days)
        && (0.0..=0.20).contains(&spec.annualized_opportunity_funding_rate)
        && (0.0..=100.0).contains(&spec.secondary_sale_commission_and_slippage_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB put declaration versus secondary sale input is invalid".into(),
        ));
    }

    let gross_put_exercise_payout_yuan =
        spec.put_par_price_yuan + spec.current_year_accrued_coupon_yuan;
    let coupon_withholding_tax_deduction_yuan = if spec.is_subject_to_20pct_coupon_withholding_tax {
        0.20 * spec.current_year_accrued_coupon_yuan
    } else {
        0.0
    };
    let after_tax_put_payout_yuan =
        gross_put_exercise_payout_yuan - coupon_withholding_tax_deduction_yuan;
    let settlement_lag_funding_cost_yuan = after_tax_put_payout_yuan
        * spec.annualized_opportunity_funding_rate
        * (spec.put_cash_settlement_lag_days as f64 / 365.0);
    let net_present_put_exercise_proceeds_yuan =
        after_tax_put_payout_yuan - settlement_lag_funding_cost_yuan;
    let net_secondary_market_sale_proceeds_yuan = spec.secondary_market_bid_price_yuan
        * (1.0 - spec.secondary_sale_commission_and_slippage_bps / 10_000.0);
    let put_exercise_minus_secondary_sale_edge_bps = 10_000.0
        * (net_present_put_exercise_proceeds_yuan - net_secondary_market_sale_proceeds_yuan)
        / spec.secondary_market_bid_price_yuan;
    let no_arbitrage_put_floor_bid_price_yuan = net_present_put_exercise_proceeds_yuan
        / (1.0 - spec.secondary_sale_commission_and_slippage_bps / 10_000.0);
    let is_formal_put_declaration_preferable =
        net_present_put_exercise_proceeds_yuan > net_secondary_market_sale_proceeds_yuan + 1e-9;

    let report = CbPutDeclarationVsSecondarySaleReport {
        gross_put_exercise_payout_yuan,
        coupon_withholding_tax_deduction_yuan,
        settlement_lag_funding_cost_yuan,
        net_present_put_exercise_proceeds_yuan,
        net_secondary_market_sale_proceeds_yuan,
        put_exercise_minus_secondary_sale_edge_bps,
        no_arbitrage_put_floor_bid_price_yuan,
        is_formal_put_declaration_preferable,
    };
    let numeric_fields = [
        report.gross_put_exercise_payout_yuan,
        report.coupon_withholding_tax_deduction_yuan,
        report.settlement_lag_funding_cost_yuan,
        report.net_present_put_exercise_proceeds_yuan,
        report.net_secondary_market_sale_proceeds_yuan,
        report.put_exercise_minus_secondary_sale_edge_bps,
        report.no_arbitrage_put_floor_bid_price_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB put declaration versus secondary sale result is non-finite".into(),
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
pub struct CbNonRedemptionCommitmentWindowSpec {
    pub market_cb_price_yuan: f64,
    pub stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub pure_bond_floor_yuan: f64,
    pub remaining_commitment_trading_days: usize,
    pub minimum_recount_days_after_expiry: usize,
    pub annualized_stock_volatility: f64,
    pub risk_free_rate_annual: f64,
}

impl CbNonRedemptionCommitmentWindowSpec {
    /// Bridge resolved prices into the existing trading-day commitment model.
    /// Floor and day-count scenarios remain explicit; the evaluator owns their domains.
    /// Use the market flat volatility, or 30% when no equity surface is supplied.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pure_bond_floor_yuan: f64,
        remaining_commitment_trading_days: usize,
        minimum_recount_days_after_expiry: usize,
        risk_free_rate_annual: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        Ok(Self {
            market_cb_price_yuan: bridge.effective_dirty_price_per_100.clamp(110.0, 400.0),
            stock_price_yuan: ctx.market.spot.clamp(1.0, 1_000.0),
            conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date)
                .clamp(1.0, 1_000.0),
            pure_bond_floor_yuan,
            remaining_commitment_trading_days,
            minimum_recount_days_after_expiry,
            annualized_stock_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility)
                .clamp(0.05, 2.0),
            risk_free_rate_annual,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNonRedemptionCommitmentWindowReport {
    pub conversion_value_yuan: f64,
    pub observed_conversion_premium_rate: f64,
    pub effective_protected_trading_days: usize,
    pub effective_protected_years: f64,
    pub protected_window_embedded_put_value_yuan: f64,
    pub theoretical_protected_cb_fair_value_yuan: f64,
    pub commitment_expiry_premium_compression_risk_yuan: f64,
}

pub fn evaluate_cb_non_redemption_commitment_window_and_recount_game(
    spec: &CbNonRedemptionCommitmentWindowSpec,
) -> Result<CbNonRedemptionCommitmentWindowReport, crate::errors::CcbError> {
    let valid = [
        spec.market_cb_price_yuan,
        spec.stock_price_yuan,
        spec.conversion_price_yuan,
        spec.pure_bond_floor_yuan,
        spec.annualized_stock_volatility,
        spec.risk_free_rate_annual,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (110.0..=400.0).contains(&spec.market_cb_price_yuan)
        && (2.0..=500.0).contains(&spec.stock_price_yuan)
        && (1.0..=300.0).contains(&spec.conversion_price_yuan)
        && (80.0..=125.0).contains(&spec.pure_bond_floor_yuan)
        && spec.remaining_commitment_trading_days <= 252
        && (10..=30).contains(&spec.minimum_recount_days_after_expiry)
        && (0.10..=1.20).contains(&spec.annualized_stock_volatility)
        && (0.005..=0.10).contains(&spec.risk_free_rate_annual);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB non-redemption commitment window input is invalid".into(),
        ));
    }

    let conversion_value_yuan = (100.0 / spec.conversion_price_yuan) * spec.stock_price_yuan;
    let observed_conversion_premium_rate =
        (spec.market_cb_price_yuan - conversion_value_yuan) / conversion_value_yuan;
    let effective_protected_trading_days =
        spec.remaining_commitment_trading_days + spec.minimum_recount_days_after_expiry;
    let effective_protected_years = effective_protected_trading_days as f64 / 242.0;
    let vt = (spec.annualized_stock_volatility * effective_protected_years.sqrt()).max(1e-12);
    let r = spec.risk_free_rate_annual;
    let t = effective_protected_years;
    let d1 = (log_price_ratio(conversion_value_yuan, spec.pure_bond_floor_yuan)
        + (r + 0.5 * spec.annualized_stock_volatility.powi(2)) * t)
        / vt;
    let d2 = d1 - vt;
    let protected_window_embedded_put_value_yuan =
        (spec.pure_bond_floor_yuan * (-r * t).exp() * ql_math::norm_cdf(-d2)
            - conversion_value_yuan * ql_math::norm_cdf(-d1))
        .max(0.0);
    let theoretical_protected_cb_fair_value_yuan =
        conversion_value_yuan + protected_window_embedded_put_value_yuan;
    let commitment_expiry_premium_compression_risk_yuan =
        (spec.market_cb_price_yuan - conversion_value_yuan).max(0.0);
    let report = CbNonRedemptionCommitmentWindowReport {
        conversion_value_yuan,
        observed_conversion_premium_rate,
        effective_protected_trading_days,
        effective_protected_years,
        protected_window_embedded_put_value_yuan,
        theoretical_protected_cb_fair_value_yuan,
        commitment_expiry_premium_compression_risk_yuan,
    };
    let numeric_fields = [
        report.conversion_value_yuan,
        report.observed_conversion_premium_rate,
        report.effective_protected_years,
        report.protected_window_embedded_put_value_yuan,
        report.theoretical_protected_cb_fair_value_yuan,
        report.commitment_expiry_premium_compression_risk_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB non-redemption commitment window result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConditionalPutWindowAndAccrualGameSpec {
    pub market_cb_price_yuan: f64,
    pub stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub remaining_years_to_maturity: f64,
    pub current_accrual_year_coupon_rate: f64,
    pub elapsed_fraction_of_current_accrual_year: f64,
    pub has_already_exercised_or_triggered_in_current_year: bool,
    pub consecutive_days_below_70pct_trigger: usize,
    pub credit_discount_rate_annual: f64,
}

impl CbConditionalPutWindowAndAccrualGameSpec {
    /// Bridge prices and maturity into the existing accrual-year put model.
    /// Coupon, annual exercise status and trigger observations remain explicit.
    /// The evaluator owns the narrower stock and conversion-price domains.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        current_accrual_year_coupon_rate: f64,
        elapsed_fraction_of_current_accrual_year: f64,
        has_already_exercised_or_triggered_in_current_year: bool,
        consecutive_days_below_70pct_trigger: usize,
        credit_discount_rate_annual: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        Ok(Self {
            market_cb_price_yuan: bridge.effective_dirty_price_per_100.clamp(60.0, 150.0),
            stock_price_yuan: ctx.market.spot.clamp(1.0, 1_000.0),
            conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date)
                .clamp(1.0, 1_000.0),
            remaining_years_to_maturity: bridge.remaining_maturity_years.clamp(0.10, 6.0),
            current_accrual_year_coupon_rate,
            elapsed_fraction_of_current_accrual_year,
            has_already_exercised_or_triggered_in_current_year,
            consecutive_days_below_70pct_trigger,
            credit_discount_rate_annual,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConditionalPutWindowAndAccrualGameReport {
    pub is_inside_final_two_accrual_years_put_window: bool,
    pub put_trigger_stock_price_yuan: f64,
    pub contractual_put_exercise_price_with_accrued_yuan: f64,
    pub effective_years_until_put_exercisable: f64,
    pub discounted_put_protection_floor_yuan: f64,
    pub downside_cushion_to_put_floor_yuan: f64,
    pub issuer_annual_put_quota_exhausted_flag: bool,
}

pub fn evaluate_cb_conditional_put_window_accrual_and_issuer_defense(
    spec: &CbConditionalPutWindowAndAccrualGameSpec,
) -> Result<CbConditionalPutWindowAndAccrualGameReport, crate::errors::CcbError> {
    let valid = [
        spec.market_cb_price_yuan,
        spec.stock_price_yuan,
        spec.conversion_price_yuan,
        spec.remaining_years_to_maturity,
        spec.current_accrual_year_coupon_rate,
        spec.elapsed_fraction_of_current_accrual_year,
        spec.credit_discount_rate_annual,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (60.0..=150.0).contains(&spec.market_cb_price_yuan)
        && (1.0..=200.0).contains(&spec.stock_price_yuan)
        && (1.0..=300.0).contains(&spec.conversion_price_yuan)
        && (0.10..=6.0).contains(&spec.remaining_years_to_maturity)
        && (0.001..=0.05).contains(&spec.current_accrual_year_coupon_rate)
        && (0.0..=1.0).contains(&spec.elapsed_fraction_of_current_accrual_year)
        && spec.consecutive_days_below_70pct_trigger <= 30
        && (0.01..=0.25).contains(&spec.credit_discount_rate_annual);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conditional put window and accrual game input is invalid".into(),
        ));
    }

    let is_inside_final_two_accrual_years_put_window = spec.remaining_years_to_maturity <= 2.0;
    let put_trigger_stock_price_yuan = 0.70 * spec.conversion_price_yuan;
    let contractual_put_exercise_price_with_accrued_yuan = 100.0
        * (1.0
            + spec.current_accrual_year_coupon_rate
                * spec.elapsed_fraction_of_current_accrual_year);
    let remaining_counting_years =
        (30usize.saturating_sub(spec.consecutive_days_below_70pct_trigger) as f64) / 242.0;
    let effective_years_until_put_exercisable = (if !is_inside_final_two_accrual_years_put_window {
        (spec.remaining_years_to_maturity - 2.0) + (30.0 / 242.0)
    } else if spec.has_already_exercised_or_triggered_in_current_year {
        (1.0 - spec.elapsed_fraction_of_current_accrual_year) + (30.0 / 242.0)
    } else {
        remaining_counting_years
    })
    .min(spec.remaining_years_to_maturity);
    let discounted_put_protection_floor_yuan = contractual_put_exercise_price_with_accrued_yuan
        * (-spec.credit_discount_rate_annual * effective_years_until_put_exercisable).exp();
    let downside_cushion_to_put_floor_yuan =
        discounted_put_protection_floor_yuan - spec.market_cb_price_yuan;
    let issuer_annual_put_quota_exhausted_flag = is_inside_final_two_accrual_years_put_window
        && spec.has_already_exercised_or_triggered_in_current_year;
    let report = CbConditionalPutWindowAndAccrualGameReport {
        is_inside_final_two_accrual_years_put_window,
        put_trigger_stock_price_yuan,
        contractual_put_exercise_price_with_accrued_yuan,
        effective_years_until_put_exercisable,
        discounted_put_protection_floor_yuan,
        downside_cushion_to_put_floor_yuan,
        issuer_annual_put_quota_exhausted_flag,
    };
    let numeric_fields = [
        report.put_trigger_stock_price_yuan,
        report.contractual_put_exercise_price_with_accrued_yuan,
        report.effective_years_until_put_exercisable,
        report.discounted_put_protection_floor_yuan,
        report.downside_cushion_to_put_floor_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB conditional put window and accrual game result is non-finite".into(),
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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
pub struct CbPutLiquidityBackstopCoverageSpec {
    pub outstanding_cb_par_billion_yuan: f64,
    pub put_trigger_price_per_note_yuan: f64,
    pub current_cb_secondary_price_yuan: f64,
    pub unrestricted_cash_billion_yuan: f64,
    pub minimum_operating_cash_floor_billion_yuan: f64,
    pub committed_undrawn_bank_credit_billion_yuan: f64,
    pub credit_line_drawdown_haircut: f64,
    pub quarterly_operating_cash_flow_billion_yuan: f64,
}

impl CbPutLiquidityBackstopCoverageSpec {
    /// Bridge the bounded dirty quote. Put price, aggregate issue size, cash,
    /// bank credit and operating cash flow are illustrative scenario defaults;
    /// the contract's per-unit principal is not an issuer-wide balance sheet.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            outstanding_cb_par_billion_yuan: 1.0,
            put_trigger_price_per_note_yuan: 103.0,
            current_cb_secondary_price_yuan: bridge
                .effective_dirty_price_per_100
                .clamp(60.0, 150.0),
            unrestricted_cash_billion_yuan: 1.5,
            minimum_operating_cash_floor_billion_yuan: 0.5,
            committed_undrawn_bank_credit_billion_yuan: 1.0,
            credit_line_drawdown_haircut: 0.20,
            quarterly_operating_cash_flow_billion_yuan: 0.20,
        };
        let _ = evaluate_cb_put_liquidity_backstop_and_credit_coverage(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutLiquidityBackstopCoverageReport {
    pub put_exercise_arbitrage_spread_yuan: f64,
    pub rational_put_exercise_probability: f64,
    pub expected_put_repayment_outflow_billion_yuan: f64,
    pub deployable_internal_cash_billion_yuan: f64,
    pub effective_bank_credit_backstop_billion_yuan: f64,
    pub total_liquidity_buffer_billion_yuan: f64,
    pub put_liquidity_coverage_ratio: f64,
    pub is_put_fully_covered_without_distress: bool,
}

pub fn evaluate_cb_put_liquidity_backstop_and_credit_coverage(
    spec: &CbPutLiquidityBackstopCoverageSpec,
) -> Result<CbPutLiquidityBackstopCoverageReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_cb_par_billion_yuan,
        spec.put_trigger_price_per_note_yuan,
        spec.current_cb_secondary_price_yuan,
        spec.unrestricted_cash_billion_yuan,
        spec.minimum_operating_cash_floor_billion_yuan,
        spec.committed_undrawn_bank_credit_billion_yuan,
        spec.credit_line_drawdown_haircut,
        spec.quarterly_operating_cash_flow_billion_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (0.05..=100.0).contains(&spec.outstanding_cb_par_billion_yuan)
        && (100.0..=110.0).contains(&spec.put_trigger_price_per_note_yuan)
        && (60.0..=150.0).contains(&spec.current_cb_secondary_price_yuan)
        && (0.0..=200.0).contains(&spec.unrestricted_cash_billion_yuan)
        && (0.0..=100.0).contains(&spec.minimum_operating_cash_floor_billion_yuan)
        && spec.minimum_operating_cash_floor_billion_yuan
            <= spec.unrestricted_cash_billion_yuan * 1.50 + 1.0
        && (0.0..=200.0).contains(&spec.committed_undrawn_bank_credit_billion_yuan)
        && (0.0..=0.60).contains(&spec.credit_line_drawdown_haircut)
        && (-20.0..=100.0).contains(&spec.quarterly_operating_cash_flow_billion_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB put liquidity backstop and credit coverage input is invalid".into(),
        ));
    }

    let put_exercise_arbitrage_spread_yuan =
        spec.put_trigger_price_per_note_yuan - spec.current_cb_secondary_price_yuan;
    let rational_put_exercise_probability =
        (1.0 / (1.0 + (-0.50 * put_exercise_arbitrage_spread_yuan).exp())).clamp(0.0, 1.0);
    let expected_put_repayment_outflow_billion_yuan = spec.outstanding_cb_par_billion_yuan
        * (spec.put_trigger_price_per_note_yuan / 100.0)
        * rational_put_exercise_probability;
    let deployable_internal_cash_billion_yuan = (spec.unrestricted_cash_billion_yuan
        - spec.minimum_operating_cash_floor_billion_yuan)
        .max(0.0)
        + spec.quarterly_operating_cash_flow_billion_yuan.max(0.0);
    let effective_bank_credit_backstop_billion_yuan =
        spec.committed_undrawn_bank_credit_billion_yuan * (1.0 - spec.credit_line_drawdown_haircut);
    let total_liquidity_buffer_billion_yuan =
        deployable_internal_cash_billion_yuan + effective_bank_credit_backstop_billion_yuan;
    let put_liquidity_coverage_ratio =
        total_liquidity_buffer_billion_yuan / expected_put_repayment_outflow_billion_yuan.max(1e-6);
    let is_put_fully_covered_without_distress = put_liquidity_coverage_ratio >= 1.10;
    let report = CbPutLiquidityBackstopCoverageReport {
        put_exercise_arbitrage_spread_yuan,
        rational_put_exercise_probability,
        expected_put_repayment_outflow_billion_yuan,
        deployable_internal_cash_billion_yuan,
        effective_bank_credit_backstop_billion_yuan,
        total_liquidity_buffer_billion_yuan,
        put_liquidity_coverage_ratio,
        is_put_fully_covered_without_distress,
    };
    let numeric_fields = [
        report.put_exercise_arbitrage_spread_yuan,
        report.rational_put_exercise_probability,
        report.expected_put_repayment_outflow_billion_yuan,
        report.deployable_internal_cash_billion_yuan,
        report.effective_bank_credit_backstop_billion_yuan,
        report.total_liquidity_buffer_billion_yuan,
        report.put_liquidity_coverage_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB put liquidity backstop and credit coverage result is non-finite".into(),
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

/// Inputs for a sequential non-call commitment recount and renewal chain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMultiCycleNonCallRecountSpec {
    pub current_commitment_remaining_trading_days: usize,
    pub statutory_post_expiry_recount_min_days: usize,
    pub expected_daily_trigger_qualification_prob: f64,
    pub fundraising_project_completion_ratio: f64,
    pub controlling_shareholder_remaining_holding_ratio: f64,
    pub next_commitment_duration_trading_days: usize,
    pub remaining_maturity_trading_days: usize,
    pub annualized_time_value_theta_per_100: f64,
}

impl CbMultiCycleNonCallRecountSpec {
    /// Bridge the commitment-chain inputs from a resolved CB analytics context.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        current_commitment_remaining_trading_days: usize,
        expected_daily_trigger_qualification_prob: f64,
        fundraising_project_completion_ratio: f64,
        controlling_shareholder_remaining_holding_ratio: f64,
        next_commitment_duration_trading_days: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let remaining_maturity_trading_days =
            ((bridge.remaining_maturity_years * 242.0).round() as usize).clamp(20, 1_500);
        let annualized_time_value_theta_per_100 = (bridge.engine_equity_option_value_per_100
            / bridge.remaining_maturity_years.max(0.5))
        .clamp(1.0, 35.0);
        let spec = Self {
            current_commitment_remaining_trading_days,
            statutory_post_expiry_recount_min_days: 15,
            expected_daily_trigger_qualification_prob,
            fundraising_project_completion_ratio,
            controlling_shareholder_remaining_holding_ratio,
            next_commitment_duration_trading_days,
            remaining_maturity_trading_days,
            annualized_time_value_theta_per_100,
        };
        if !cb_multi_cycle_non_call_recount_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB multi-cycle non-call recount input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Expected protection and option-time-value outputs for a multi-cycle chain.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMultiCycleNonCallRecountReport {
    pub expected_recount_accumulation_trading_days: f64,
    pub single_cycle_guaranteed_protection_days: f64,
    pub renewal_commitment_probability: f64,
    pub expected_multi_cycle_protection_trading_days: f64,
    pub effective_protected_life_years: f64,
    pub preserved_option_time_value_per_100: f64,
}

fn cb_multi_cycle_non_call_recount_inputs_valid(spec: &CbMultiCycleNonCallRecountSpec) -> bool {
    let finite_fields = [
        spec.expected_daily_trigger_qualification_prob,
        spec.fundraising_project_completion_ratio,
        spec.controlling_shareholder_remaining_holding_ratio,
        spec.annualized_time_value_theta_per_100,
    ];
    all_finite(&finite_fields)
        && spec.current_commitment_remaining_trading_days <= 250
        && (10..=20).contains(&spec.statutory_post_expiry_recount_min_days)
        && spec.expected_daily_trigger_qualification_prob > 0.05
        && spec.expected_daily_trigger_qualification_prob <= 1.0
        && (0.0..=1.0).contains(&spec.fundraising_project_completion_ratio)
        && (0.0..=1.0).contains(&spec.controlling_shareholder_remaining_holding_ratio)
        && (60..=250).contains(&spec.next_commitment_duration_trading_days)
        && (20..=1_500).contains(&spec.remaining_maturity_trading_days)
        && spec.annualized_time_value_theta_per_100 > 0.0
        && spec.annualized_time_value_theta_per_100 <= 35.0
}

/// Evaluate the post-expiry recount and sequential board commitment chain.
pub fn evaluate_cb_multi_cycle_non_call_recount_and_chaining(
    spec: &CbMultiCycleNonCallRecountSpec,
) -> Result<CbMultiCycleNonCallRecountReport, crate::errors::CcbError> {
    if !cb_multi_cycle_non_call_recount_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB multi-cycle non-call recount input is invalid".into(),
        ));
    }

    let expected_recount_accumulation_trading_days = spec.statutory_post_expiry_recount_min_days
        as f64
        / spec.expected_daily_trigger_qualification_prob;
    let remaining_maturity = spec.remaining_maturity_trading_days as f64;
    let single_cycle_guaranteed_protection_days = (spec.current_commitment_remaining_trading_days
        as f64
        + expected_recount_accumulation_trading_days)
        .min(remaining_maturity);
    let unspent_project_incentive = 1.0 - spec.fundraising_project_completion_ratio;
    let renewal_commitment_probability = (0.55 * unspent_project_incentive
        + 0.45 * spec.controlling_shareholder_remaining_holding_ratio)
        .clamp(0.0, 0.95);
    let expected_multi_cycle_protection_trading_days = (single_cycle_guaranteed_protection_days
        + renewal_commitment_probability
            * (spec.next_commitment_duration_trading_days as f64
                + expected_recount_accumulation_trading_days))
        .min(remaining_maturity);
    let effective_protected_life_years = expected_multi_cycle_protection_trading_days / 242.0;
    let preserved_option_time_value_per_100 =
        spec.annualized_time_value_theta_per_100 * -(-effective_protected_life_years).exp_m1();
    let report = CbMultiCycleNonCallRecountReport {
        expected_recount_accumulation_trading_days,
        single_cycle_guaranteed_protection_days,
        renewal_commitment_probability,
        expected_multi_cycle_protection_trading_days,
        effective_protected_life_years,
        preserved_option_time_value_per_100,
    };
    let outputs = [
        report.expected_recount_accumulation_trading_days,
        report.single_cycle_guaranteed_protection_days,
        report.renewal_commitment_probability,
        report.expected_multi_cycle_protection_trading_days,
        report.effective_protected_life_years,
        report.preserved_option_time_value_per_100,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB multi-cycle non-call recount result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for estimating the forced-conversion share supply wave between a
/// conditional call notice and the final conversion halt.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCallConversionSupplyFloodSpec {
    pub remaining_unconverted_cb_par_million_yuan: f64,
    pub conversion_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub remaining_conversion_window_days: usize,
    pub converted_share_immediate_sell_fraction: f64,
    pub stock_average_daily_turnover_million_yuan: f64,
    pub stock_free_float_market_cap_million_yuan: f64,
    pub stock_price_impact_elasticity: f64,
    pub round_trip_arb_friction_bps: f64,
}

impl CbCallConversionSupplyFloodSpec {
    /// Build the supply-flood inputs from a resolved contract and market view.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        remaining_unconverted_cb_par_million_yuan: f64,
        remaining_conversion_window_days: usize,
        converted_share_immediate_sell_fraction: f64,
        stock_average_daily_turnover_million_yuan: f64,
        stock_free_float_market_cap_million_yuan: f64,
        stock_price_impact_elasticity: f64,
        round_trip_arb_friction_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            remaining_unconverted_cb_par_million_yuan,
            conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            current_stock_price_yuan: ctx.market.spot,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            remaining_conversion_window_days,
            converted_share_immediate_sell_fraction,
            stock_average_daily_turnover_million_yuan,
            stock_free_float_market_cap_million_yuan,
            stock_price_impact_elasticity,
            round_trip_arb_friction_bps,
        };
        if !cb_call_conversion_supply_flood_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB call-conversion supply-flood input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Supply, dilution, price-pressure, and inventory-conversion arbitrage
/// diagnostics for a conditional call conversion window.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCallConversionSupplyFloodReport {
    pub total_new_shares_to_be_issued_million: f64,
    pub float_dilution_expansion_pct: f64,
    pub daily_converted_equity_selling_flow_million_yuan: f64,
    pub daily_selling_to_stock_adv_ratio: f64,
    pub cumulative_window_stock_price_pressure_pct: f64,
    pub current_conversion_parity_per_100: f64,
    pub negative_premium_discount_spread_per_100: f64,
    pub net_t1_inventory_conversion_arb_yield_bps: f64,
    pub is_discount_conversion_arbitrage_open: bool,
}

fn cb_call_conversion_supply_flood_inputs_valid(spec: &CbCallConversionSupplyFloodSpec) -> bool {
    let finite_fields = [
        spec.remaining_unconverted_cb_par_million_yuan,
        spec.conversion_price_yuan,
        spec.current_stock_price_yuan,
        spec.current_cb_dirty_price_per_100,
        spec.converted_share_immediate_sell_fraction,
        spec.stock_average_daily_turnover_million_yuan,
        spec.stock_free_float_market_cap_million_yuan,
        spec.stock_price_impact_elasticity,
        spec.round_trip_arb_friction_bps,
    ];
    all_finite(&finite_fields)
        && spec.remaining_unconverted_cb_par_million_yuan > 0.0
        && spec.conversion_price_yuan > 0.0
        && spec.conversion_price_yuan <= 2_000.0
        && spec.current_stock_price_yuan > 0.0
        && spec.current_stock_price_yuan <= 2_000.0
        && spec.current_cb_dirty_price_per_100 > 0.0
        && spec.current_cb_dirty_price_per_100 <= 500.0
        && (1..=60).contains(&spec.remaining_conversion_window_days)
        && (0.0..=1.0).contains(&spec.converted_share_immediate_sell_fraction)
        && spec.stock_average_daily_turnover_million_yuan > 0.0
        && spec.stock_free_float_market_cap_million_yuan > 0.0
        && (0.0..=2.0).contains(&spec.stock_price_impact_elasticity)
        && (0.0..=500.0).contains(&spec.round_trip_arb_friction_bps)
}

/// Evaluate forced-conversion supply, dilution pressure, and the T+1
/// inventory conversion trade for a callable Chinese convertible bond.
pub fn evaluate_cb_call_conversion_supply_flood(
    spec: &CbCallConversionSupplyFloodSpec,
) -> Result<CbCallConversionSupplyFloodReport, crate::errors::CcbError> {
    if !cb_call_conversion_supply_flood_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB call-conversion supply-flood input is invalid".into(),
        ));
    }
    let window_days = spec.remaining_conversion_window_days as f64;
    let total_new_shares_to_be_issued_million =
        spec.remaining_unconverted_cb_par_million_yuan / spec.conversion_price_yuan;
    let float_dilution_expansion_pct = total_new_shares_to_be_issued_million
        * spec.current_stock_price_yuan
        / spec.stock_free_float_market_cap_million_yuan;
    let daily_converted_equity_selling_flow_million_yuan = total_new_shares_to_be_issued_million
        * spec.current_stock_price_yuan
        * spec.converted_share_immediate_sell_fraction
        / window_days;
    let daily_selling_to_stock_adv_ratio = daily_converted_equity_selling_flow_million_yuan
        / spec.stock_average_daily_turnover_million_yuan;
    let cumulative_window_stock_price_pressure_pct = -((spec.stock_price_impact_elasticity
        * window_days.sqrt()
        * daily_selling_to_stock_adv_ratio)
        .min(0.35));
    let current_conversion_parity_per_100 =
        100.0 / spec.conversion_price_yuan * spec.current_stock_price_yuan;
    let negative_premium_discount_spread_per_100 =
        (current_conversion_parity_per_100 - spec.current_cb_dirty_price_per_100).max(0.0);
    let net_t1_inventory_conversion_arb_yield_bps =
        negative_premium_discount_spread_per_100 / spec.current_cb_dirty_price_per_100 * 10_000.0
            - spec.round_trip_arb_friction_bps;
    let report = CbCallConversionSupplyFloodReport {
        total_new_shares_to_be_issued_million,
        float_dilution_expansion_pct,
        daily_converted_equity_selling_flow_million_yuan,
        daily_selling_to_stock_adv_ratio,
        cumulative_window_stock_price_pressure_pct,
        current_conversion_parity_per_100,
        negative_premium_discount_spread_per_100,
        net_t1_inventory_conversion_arb_yield_bps,
        is_discount_conversion_arbitrage_open: net_t1_inventory_conversion_arb_yield_bps > 0.0,
    };
    let numeric_fields = [
        report.total_new_shares_to_be_issued_million,
        report.float_dilution_expansion_pct,
        report.daily_converted_equity_selling_flow_million_yuan,
        report.daily_selling_to_stock_adv_ratio,
        report.cumulative_window_stock_price_pressure_pct,
        report.current_conversion_parity_per_100,
        report.negative_premium_discount_spread_per_100,
        report.net_t1_inventory_conversion_arb_yield_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB call-conversion supply-flood result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Put-window revocation and post-cancellation residual-float scenario inputs.
/// The declaration window is expressed in trading days (normally five).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutDeclarationAndResidualSqueezeSpec {
    pub pre_put_outstanding_par_million_yuan: f64,
    pub net_after_tax_put_payout_per_100: f64,
    pub declaration_window_cb_volatility: f64,
    pub declaration_window_trading_days: usize,
    pub realized_put_execution_fraction: f64,
    pub post_put_fundamental_cb_value_per_100: f64,
    pub small_float_scarcity_elasticity: f64,
}

impl CbPutDeclarationAndResidualSqueezeSpec {
    /// Bridge the dirty quote, volatility, and existing resolved-principal proxy.
    /// Issue-level outstanding par should be supplied explicitly when available.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        net_after_tax_put_payout_per_100: f64,
        declaration_window_trading_days: usize,
        realized_put_execution_fraction: f64,
        small_float_scarcity_elasticity: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            pre_put_outstanding_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(30.0, 50_000.0),
            net_after_tax_put_payout_per_100,
            declaration_window_cb_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility.clamp(0.02, 1.50)),
            declaration_window_trading_days,
            realized_put_execution_fraction,
            post_put_fundamental_cb_value_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(60.0, 200.0),
            small_float_scarcity_elasticity,
        };
        evaluate_cb_put_declaration_revocation_and_residual_squeeze(&spec)?;
        Ok(spec)
    }
}

/// Revocation optionality, scarcity uplift, and the thirty-million-par screen.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutDeclarationAndResidualSqueezeReport {
    pub declaration_window_revocation_option_value_per_100: f64,
    pub put_cancelled_par_million_yuan: f64,
    pub surviving_residual_par_million_yuan: f64,
    pub float_contraction_multiplier: f64,
    pub post_put_scarcity_premium_uplift_per_100: f64,
    pub expected_post_put_secondary_price_per_100: f64,
    pub breaches_thirty_million_delisting_floor: bool,
    pub enters_post_put_mini_float_squeeze_regime: bool,
}

/// Value the specified revocation approximation and residual-float scarcity rule.
/// Below thirty million yuan of remaining par, the scarcity uplift is suppressed.
pub fn evaluate_cb_put_declaration_revocation_and_residual_squeeze(
    spec: &CbPutDeclarationAndResidualSqueezeSpec,
) -> Result<CbPutDeclarationAndResidualSqueezeReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.pre_put_outstanding_par_million_yuan,
        spec.net_after_tax_put_payout_per_100,
        spec.declaration_window_cb_volatility,
        spec.realized_put_execution_fraction,
        spec.post_put_fundamental_cb_value_per_100,
        spec.small_float_scarcity_elasticity,
    ];
    let valid = all_finite(&finite_fields)
        && (30.0..=50_000.0).contains(&spec.pre_put_outstanding_par_million_yuan)
        && (95.0..=115.0).contains(&spec.net_after_tax_put_payout_per_100)
        && (0.02..=1.50).contains(&spec.declaration_window_cb_volatility)
        && (1..=15).contains(&spec.declaration_window_trading_days)
        && (0.0..=0.999).contains(&spec.realized_put_execution_fraction)
        && (60.0..=200.0).contains(&spec.post_put_fundamental_cb_value_per_100)
        && (0.0..=30.0).contains(&spec.small_float_scarcity_elasticity);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb put declaration and residual squeeze spec".to_string(),
        ));
    }

    let sqrt_two_over_pi = (2.0 / std::f64::consts::PI).sqrt();
    let declaration_window_revocation_option_value_per_100 = 0.50
        * sqrt_two_over_pi
        * spec.net_after_tax_put_payout_per_100
        * spec.declaration_window_cb_volatility
        * (spec.declaration_window_trading_days as f64 / 242.0).sqrt();
    let put_cancelled_par_million_yuan =
        spec.pre_put_outstanding_par_million_yuan * spec.realized_put_execution_fraction;
    let surviving_residual_par_million_yuan =
        spec.pre_put_outstanding_par_million_yuan * (1.0 - spec.realized_put_execution_fraction);
    let float_contraction_multiplier =
        spec.pre_put_outstanding_par_million_yuan / surviving_residual_par_million_yuan.max(1.0);
    let breaches_thirty_million_delisting_floor = surviving_residual_par_million_yuan < 30.0;
    let post_put_scarcity_premium_uplift_per_100 = if breaches_thirty_million_delisting_floor {
        0.0
    } else {
        spec.small_float_scarcity_elasticity * float_contraction_multiplier.ln()
    };
    let expected_post_put_secondary_price_per_100 =
        spec.post_put_fundamental_cb_value_per_100 + post_put_scarcity_premium_uplift_per_100;
    let enters_post_put_mini_float_squeeze_regime = (30.0..=150.0)
        .contains(&surviving_residual_par_million_yuan)
        && spec.realized_put_execution_fraction >= 0.50;
    let report = CbPutDeclarationAndResidualSqueezeReport {
        declaration_window_revocation_option_value_per_100,
        put_cancelled_par_million_yuan,
        surviving_residual_par_million_yuan,
        float_contraction_multiplier,
        post_put_scarcity_premium_uplift_per_100,
        expected_post_put_secondary_price_per_100,
        breaches_thirty_million_delisting_floor,
        enters_post_put_mini_float_squeeze_regime,
    };
    if [
        report.declaration_window_revocation_option_value_per_100,
        report.put_cancelled_par_million_yuan,
        report.surviving_residual_par_million_yuan,
        report.float_contraction_multiplier,
        report.post_put_scarcity_premium_uplift_per_100,
        report.expected_post_put_secondary_price_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb put declaration and residual squeeze spec".to_string(),
        ));
    }
    Ok(report)
}

/// Conditional trigger-day call versus forbearance scenario assumptions.
/// Trigger satisfaction and the issuer's protection commitment are external inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDay15BoardCallBinaryGameSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_parity_per_100: f64,
    pub call_redemption_price_per_100: f64,
    pub estimated_board_call_exercise_probability: f64,
    pub call_conversion_discount_pct: f64,
    pub forbearance_protection_months: f64,
    pub monthly_option_theta_rebound_per_100: f64,
    pub max_overnight_gap_loss_tolerance_per_100: f64,
}

impl CbDay15BoardCallBinaryGameSpec {
    /// Bridge dirty price, parity, and call redemption price from `CbAnalyticsContext`.
    /// Use the active issuer-call window, falling back to the first window;
    /// normalize its cash price to per 100 before applying the scenario clamp.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        estimated_board_call_exercise_probability: f64,
        call_conversion_discount_pct: f64,
        forbearance_protection_months: f64,
        monthly_option_theta_rebound_per_100: f64,
        max_overnight_gap_loss_tolerance_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let calls = &ctx.contract.spec.spec.issuer_calls;
        let call_redemption_price_per_100 = calls
            .iter()
            .find(|call| {
                ctx.contract.valuation_date >= call.start_date
                    && ctx.contract.valuation_date <= call.end_date
            })
            .or_else(|| calls.first())
            .map_or(100.0, |call| {
                (call.price * 100.0 / ctx.contract.spec.spec.face_per_unit).clamp(100.0, 115.0)
            });
        let spec = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_parity_per_100: bridge.parity_per_100,
            call_redemption_price_per_100,
            estimated_board_call_exercise_probability,
            call_conversion_discount_pct,
            forbearance_protection_months,
            monthly_option_theta_rebound_per_100,
            max_overnight_gap_loss_tolerance_per_100,
        };
        // Preserve raw quote passthrough for existing callers, including quotes
        // outside the evaluator domain. Validate all other scenario inputs here.
        let validation_spec = Self {
            current_cb_dirty_price_per_100: spec.current_cb_dirty_price_per_100.clamp(100.0, 400.0),
            ..spec
        };
        let _ = evaluate_cb_day15_board_call_binary_game(&validation_spec)?;
        Ok(spec)
    }
}

/// Binary overnight PnL, break-even probability, and the prescribed gap-budget rule.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDay15BoardCallBinaryGameReport {
    pub vulnerable_conversion_premium_per_100: f64,
    pub post_call_announcement_fair_price_per_100: f64,
    pub call_exercised_cliff_loss_per_100: f64,
    pub forbearance_granted_rebound_gain_per_100: f64,
    pub expected_overnight_binary_pnl_per_100: f64,
    pub breakeven_call_exercise_probability: f64,
    pub optimal_pre_close_derisk_fraction: f64,
    pub recommends_full_exit_before_day15_close: bool,
}

/// Evaluate the supplied call/forbearance payoffs, not a legal trigger detector
/// or a calibrated board probability. Exit flags implement the scenario rule.
pub fn evaluate_cb_day15_board_call_binary_game(
    spec: &CbDay15BoardCallBinaryGameSpec,
) -> Result<CbDay15BoardCallBinaryGameReport, crate::errors::CcbError> {
    let valid = [
        spec.current_cb_dirty_price_per_100,
        spec.current_parity_per_100,
        spec.call_redemption_price_per_100,
        spec.estimated_board_call_exercise_probability,
        spec.call_conversion_discount_pct,
        spec.forbearance_protection_months,
        spec.monthly_option_theta_rebound_per_100,
        spec.max_overnight_gap_loss_tolerance_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (100.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (100.0..=400.0).contains(&spec.current_parity_per_100)
        && (100.0..=115.0).contains(&spec.call_redemption_price_per_100)
        && (0.0..=1.0).contains(&spec.estimated_board_call_exercise_probability)
        && (0.0..=0.15).contains(&spec.call_conversion_discount_pct)
        && (3.0..=24.0).contains(&spec.forbearance_protection_months)
        && (0.0..=5.0).contains(&spec.monthly_option_theta_rebound_per_100)
        && (0.5..=100.0).contains(&spec.max_overnight_gap_loss_tolerance_per_100);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb day15 board call binary game spec".to_string(),
        ));
    }

    let vulnerable_conversion_premium_per_100 =
        (spec.current_cb_dirty_price_per_100 - spec.current_parity_per_100).max(0.0);
    let discounted_parity_per_100 =
        spec.current_parity_per_100 * (1.0 - spec.call_conversion_discount_pct);
    let post_call_announcement_fair_price_per_100 =
        discounted_parity_per_100.max(spec.call_redemption_price_per_100);
    let call_exercised_cliff_loss_per_100 =
        (spec.current_cb_dirty_price_per_100 - post_call_announcement_fair_price_per_100).max(0.0);
    let forbearance_granted_rebound_gain_per_100 =
        spec.forbearance_protection_months * spec.monthly_option_theta_rebound_per_100;
    let expected_overnight_binary_pnl_per_100 = (1.0
        - spec.estimated_board_call_exercise_probability)
        * forbearance_granted_rebound_gain_per_100
        - spec.estimated_board_call_exercise_probability * call_exercised_cliff_loss_per_100;
    let total_binary_span =
        call_exercised_cliff_loss_per_100 + forbearance_granted_rebound_gain_per_100;
    let breakeven_call_exercise_probability = if total_binary_span <= 1e-12 {
        0.0
    } else {
        forbearance_granted_rebound_gain_per_100 / total_binary_span
    };
    let retained_fraction_by_gap_limit = if call_exercised_cliff_loss_per_100 <= 1e-12 {
        1.0
    } else {
        (spec.max_overnight_gap_loss_tolerance_per_100 / call_exercised_cliff_loss_per_100)
            .clamp(0.0, 1.0)
    };
    let optimal_pre_close_derisk_fraction = if expected_overnight_binary_pnl_per_100 <= 0.0 {
        1.0
    } else {
        1.0 - retained_fraction_by_gap_limit
    };
    let recommends_full_exit_before_day15_close = expected_overnight_binary_pnl_per_100 <= 0.0
        || spec.estimated_board_call_exercise_probability > breakeven_call_exercise_probability;
    if [
        vulnerable_conversion_premium_per_100,
        post_call_announcement_fair_price_per_100,
        call_exercised_cliff_loss_per_100,
        forbearance_granted_rebound_gain_per_100,
        expected_overnight_binary_pnl_per_100,
        breakeven_call_exercise_probability,
        optimal_pre_close_derisk_fraction,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb day15 board call binary game spec".to_string(),
        ));
    }
    Ok(CbDay15BoardCallBinaryGameReport {
        vulnerable_conversion_premium_per_100,
        post_call_announcement_fair_price_per_100,
        call_exercised_cliff_loss_per_100,
        forbearance_granted_rebound_gain_per_100,
        expected_overnight_binary_pnl_per_100,
        breakeven_call_exercise_probability,
        optimal_pre_close_derisk_fraction,
        recommends_full_exit_before_day15_close,
    })
}

/// Maturity quote convention and supplied investor tax assumptions. Yields use
/// terminal payouts only, without intervening coupons or put-trigger likelihood.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaturityRedemptionQuoteAndYtpCrossoverSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub stated_maturity_redemption_price_per_100: f64,
    pub final_year_coupon_per_100: f64,
    pub is_redemption_price_inclusive_of_final_coupon: bool,
    pub investor_redemption_tax_rate: f64,
    pub remaining_years_to_maturity: f64,
    pub put_clean_price_per_100: f64,
    pub current_year_accrued_coupon_at_put_per_100: f64,
    pub remaining_years_to_put_window: f64,
    pub secondary_exit_slippage_and_fee_per_100: f64,
}

impl CbMaturityRedemptionQuoteAndYtpCrossoverSpec {
    /// Bridge dirty price, maturity redemption percentage, and remaining maturity
    /// from `CbAnalyticsContext`, then validate the complete candidate.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        final_year_coupon_per_100: f64,
        is_redemption_price_inclusive_of_final_coupon: bool,
        investor_redemption_tax_rate: f64,
        put_clean_price_per_100: f64,
        current_year_accrued_coupon_at_put_per_100: f64,
        remaining_years_to_put_window: f64,
        secondary_exit_slippage_and_fee_per_100: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let remaining_years_to_maturity = bridge.remaining_maturity_years.clamp(0.10, 6.0);
        let candidate = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            stated_maturity_redemption_price_per_100: ctx
                .contract
                .spec
                .spec
                .maturity_redemption_pct
                .clamp(100.0, 130.0),
            final_year_coupon_per_100,
            is_redemption_price_inclusive_of_final_coupon,
            investor_redemption_tax_rate,
            remaining_years_to_maturity,
            put_clean_price_per_100,
            current_year_accrued_coupon_at_put_per_100,
            remaining_years_to_put_window,
            secondary_exit_slippage_and_fee_per_100,
        };
        let _ = evaluate_cb_maturity_redemption_quote_and_ytp_crossover(&candidate)?;
        Ok(candidate)
    }
}

/// Terminal cash, tax drag, and continuous-yield comparison. The exit advantage
/// assumes a secondary sale at the pre-tax payout less the supplied friction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMaturityRedemptionQuoteAndYtpCrossoverReport {
    pub total_pre_tax_maturity_payout_per_100: f64,
    pub maturity_redemption_tax_drag_per_100: f64,
    pub net_after_tax_maturity_payout_per_100: f64,
    pub pre_maturity_secondary_exit_net_advantage_per_100: f64,
    pub pre_tax_continuous_ytm: f64,
    pub after_tax_continuous_ytm: f64,
    pub net_after_tax_put_payout_per_100: f64,
    pub after_tax_continuous_ytp: f64,
    pub ytp_minus_ytm_spread_bps: f64,
    pub is_put_floor_dominant_over_maturity: bool,
}

/// Distinguish inclusive/exclusive final coupons and compare supplied put and
/// maturity payout scenarios; no prospectus text or tax-status inference occurs.
pub fn evaluate_cb_maturity_redemption_quote_and_ytp_crossover(
    spec: &CbMaturityRedemptionQuoteAndYtpCrossoverSpec,
) -> Result<CbMaturityRedemptionQuoteAndYtpCrossoverReport, crate::errors::CcbError> {
    let valid = [
        spec.current_cb_dirty_price_per_100,
        spec.stated_maturity_redemption_price_per_100,
        spec.final_year_coupon_per_100,
        spec.investor_redemption_tax_rate,
        spec.remaining_years_to_maturity,
        spec.put_clean_price_per_100,
        spec.current_year_accrued_coupon_at_put_per_100,
        spec.remaining_years_to_put_window,
        spec.secondary_exit_slippage_and_fee_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (60.0..=200.0).contains(&spec.current_cb_dirty_price_per_100)
        && (100.0..=130.0).contains(&spec.stated_maturity_redemption_price_per_100)
        && (0.1..=8.0).contains(&spec.final_year_coupon_per_100)
        && (!spec.is_redemption_price_inclusive_of_final_coupon
            || spec.stated_maturity_redemption_price_per_100
                >= 100.0 + spec.final_year_coupon_per_100)
        && (0.0..=0.30).contains(&spec.investor_redemption_tax_rate)
        && (0.10..=6.0).contains(&spec.remaining_years_to_maturity)
        && (98.0..=110.0).contains(&spec.put_clean_price_per_100)
        && (0.0..=5.0).contains(&spec.current_year_accrued_coupon_at_put_per_100)
        && (0.05..=6.0).contains(&spec.remaining_years_to_put_window)
        && spec.remaining_years_to_put_window <= spec.remaining_years_to_maturity
        && (0.0..=3.0).contains(&spec.secondary_exit_slippage_and_fee_per_100);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb maturity redemption quote and ytp crossover spec".into(),
        ));
    }
    let total_pre_tax_maturity_payout_per_100 =
        if spec.is_redemption_price_inclusive_of_final_coupon {
            spec.stated_maturity_redemption_price_per_100
        } else {
            spec.stated_maturity_redemption_price_per_100 + spec.final_year_coupon_per_100
        };
    let maturity_redemption_tax_drag_per_100 = (total_pre_tax_maturity_payout_per_100 - 100.0)
        .max(0.0)
        * spec.investor_redemption_tax_rate;
    let net_after_tax_maturity_payout_per_100 =
        total_pre_tax_maturity_payout_per_100 - maturity_redemption_tax_drag_per_100;
    let pre_maturity_secondary_exit_net_advantage_per_100 =
        maturity_redemption_tax_drag_per_100 - spec.secondary_exit_slippage_and_fee_per_100;
    let pre_tax_continuous_ytm =
        (total_pre_tax_maturity_payout_per_100 / spec.current_cb_dirty_price_per_100).ln()
            / spec.remaining_years_to_maturity;
    let after_tax_continuous_ytm =
        (net_after_tax_maturity_payout_per_100 / spec.current_cb_dirty_price_per_100).ln()
            / spec.remaining_years_to_maturity;
    let net_after_tax_put_payout_per_100 = spec.put_clean_price_per_100
        + spec.current_year_accrued_coupon_at_put_per_100
            * (1.0 - spec.investor_redemption_tax_rate);
    let after_tax_continuous_ytp =
        (net_after_tax_put_payout_per_100 / spec.current_cb_dirty_price_per_100).ln()
            / spec.remaining_years_to_put_window;
    let ytp_minus_ytm_spread_bps = (after_tax_continuous_ytp - after_tax_continuous_ytm) * 10_000.0;
    let is_put_floor_dominant_over_maturity = after_tax_continuous_ytp > after_tax_continuous_ytm
        && net_after_tax_put_payout_per_100 > spec.current_cb_dirty_price_per_100;
    let report = CbMaturityRedemptionQuoteAndYtpCrossoverReport {
        total_pre_tax_maturity_payout_per_100,
        maturity_redemption_tax_drag_per_100,
        net_after_tax_maturity_payout_per_100,
        pre_maturity_secondary_exit_net_advantage_per_100,
        pre_tax_continuous_ytm,
        after_tax_continuous_ytm,
        net_after_tax_put_payout_per_100,
        after_tax_continuous_ytp,
        ytp_minus_ytm_spread_bps,
        is_put_floor_dominant_over_maturity,
    };
    if [
        report.total_pre_tax_maturity_payout_per_100,
        report.maturity_redemption_tax_drag_per_100,
        report.net_after_tax_maturity_payout_per_100,
        report.pre_maturity_secondary_exit_net_advantage_per_100,
        report.pre_tax_continuous_ytm,
        report.after_tax_continuous_ytm,
        report.net_after_tax_put_payout_per_100,
        report.after_tax_continuous_ytp,
        report.ytp_minus_ytm_spread_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb maturity redemption quote and ytp crossover spec".into(),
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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

/// Final conversion-only window with disjoint dormant-retail and locked par.
/// Days, outreach effectiveness, and lock status are caller-supplied scenarios.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFinalConversionOnlyDaysOrphanForfeitureAndIssuerWindfallSpec {
    pub pre_halt_outstanding_par_million_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub call_redemption_price_per_100: f64,
    pub remaining_conversion_only_trading_days: usize,
    pub dormant_retail_pre_outreach_par_fraction: f64,
    pub judicial_frozen_and_pledged_locked_par_fraction: f64,
    pub broker_and_trustee_outreach_recovery_rate: f64,
    pub conversion_sell_pressure_stock_impact_bps: f64,
}

impl CbFinalConversionOnlyDaysOrphanForfeitureAndIssuerWindfallSpec {
    /// Validate the contract bridge and retain its spot and conversion price.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        call_redemption_price_per_100: f64,
        remaining_conversion_only_trading_days: usize,
        dormant_retail_pre_outreach_par_fraction: f64,
        judicial_frozen_and_pledged_locked_par_fraction: f64,
        broker_and_trustee_outreach_recovery_rate: f64,
        conversion_sell_pressure_stock_impact_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            pre_halt_outstanding_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(5.0, 50_000.0),
            current_stock_price_yuan: ctx.market.spot,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            call_redemption_price_per_100,
            remaining_conversion_only_trading_days,
            dormant_retail_pre_outreach_par_fraction,
            judicial_frozen_and_pledged_locked_par_fraction,
            broker_and_trustee_outreach_recovery_rate,
            conversion_sell_pressure_stock_impact_bps,
        };
        if !cb_final_conversion_only_days_orphan_forfeiture_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB final conversion-only days orphan forfeiture input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Forgone conversion value, not forfeiture of the redemption payment itself.
/// The issuer windfall uses pre-impact parity; holder loss uses post-impact parity.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFinalConversionOnlyDaysOrphanForfeitureAndIssuerWindfallReport {
    pub conversion_parity_per_100: f64,
    pub effective_post_impact_conversion_value_per_100: f64,
    pub per_100_par_forfeiture_loss_yuan: f64,
    pub per_100_par_forfeiture_loss_pct_of_parity: f64,
    pub rescued_retail_par_million_yuan: f64,
    pub terminal_unconverted_orphan_par_fraction: f64,
    pub terminal_unconverted_orphan_par_million_yuan: f64,
    pub aggregate_bondholder_forfeiture_loss_million_yuan: f64,
    pub avoided_new_shares_issued_million: f64,
    pub issuer_equity_dilution_windfall_million_yuan: f64,
    pub triggers_high_orphan_forfeiture_regulatory_alert: bool,
}

fn cb_final_conversion_only_days_orphan_forfeiture_inputs_valid(
    spec: &CbFinalConversionOnlyDaysOrphanForfeitureAndIssuerWindfallSpec,
) -> bool {
    [
        spec.pre_halt_outstanding_par_million_yuan,
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.call_redemption_price_per_100,
        spec.dormant_retail_pre_outreach_par_fraction,
        spec.judicial_frozen_and_pledged_locked_par_fraction,
        spec.broker_and_trustee_outreach_recovery_rate,
        spec.conversion_sell_pressure_stock_impact_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (5.0..=50_000.0).contains(&spec.pre_halt_outstanding_par_million_yuan)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (0.5..=500.0).contains(&spec.current_conversion_price_yuan)
        && (100.0..=115.0).contains(&spec.call_redemption_price_per_100)
        && (1..=3).contains(&spec.remaining_conversion_only_trading_days)
        && (0.0..=0.30).contains(&spec.dormant_retail_pre_outreach_par_fraction)
        && (0.0..=0.20).contains(&spec.judicial_frozen_and_pledged_locked_par_fraction)
        && spec.dormant_retail_pre_outreach_par_fraction
            + spec.judicial_frozen_and_pledged_locked_par_fraction
            <= 0.40 + 1e-12
        && (0.0..=0.98).contains(&spec.broker_and_trustee_outreach_recovery_rate)
        && (0.0..=500.0).contains(&spec.conversion_sell_pressure_stock_impact_bps)
}

/// Apply square-root outreach recovery while locked par remains unconverted.
/// The alert is a model threshold, not an exchange determination. Scheduling,
/// judicial release, taxes, and actual conversion execution are not inferred.
pub fn evaluate_cb_final_conversion_only_days_orphan_forfeiture_and_issuer_windfall(
    spec: &CbFinalConversionOnlyDaysOrphanForfeitureAndIssuerWindfallSpec,
) -> Result<CbFinalConversionOnlyDaysOrphanForfeitureAndIssuerWindfallReport, crate::errors::CcbError>
{
    if !cb_final_conversion_only_days_orphan_forfeiture_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB final conversion-only days orphan forfeiture input is invalid".into(),
        ));
    }
    let conversion_parity_per_100 =
        (100.0 / spec.current_conversion_price_yuan) * spec.current_stock_price_yuan;
    let effective_post_impact_conversion_value_per_100 =
        conversion_parity_per_100 * (1.0 - spec.conversion_sell_pressure_stock_impact_bps * 1e-4);
    let per_100_par_forfeiture_loss_yuan = (effective_post_impact_conversion_value_per_100
        - spec.call_redemption_price_per_100)
        .max(0.0);
    let per_100_par_forfeiture_loss_pct_of_parity =
        per_100_par_forfeiture_loss_yuan / conversion_parity_per_100.max(1e-6);
    let effective_outreach_recovery_fraction = spec.broker_and_trustee_outreach_recovery_rate
        * (spec.remaining_conversion_only_trading_days as f64 / 3.0).sqrt();
    let rescued_retail_par_million_yuan = spec.pre_halt_outstanding_par_million_yuan
        * spec.dormant_retail_pre_outreach_par_fraction
        * effective_outreach_recovery_fraction;
    let unrescued_retail_par_fraction = spec.dormant_retail_pre_outreach_par_fraction
        * (1.0 - effective_outreach_recovery_fraction);
    let terminal_unconverted_orphan_par_fraction =
        unrescued_retail_par_fraction + spec.judicial_frozen_and_pledged_locked_par_fraction;
    let terminal_unconverted_orphan_par_million_yuan =
        spec.pre_halt_outstanding_par_million_yuan * terminal_unconverted_orphan_par_fraction;
    let aggregate_bondholder_forfeiture_loss_million_yuan =
        terminal_unconverted_orphan_par_million_yuan * (per_100_par_forfeiture_loss_yuan / 100.0);
    let avoided_new_shares_issued_million =
        terminal_unconverted_orphan_par_million_yuan / spec.current_conversion_price_yuan;
    let issuer_equity_dilution_windfall_million_yuan = terminal_unconverted_orphan_par_million_yuan
        * ((conversion_parity_per_100 - spec.call_redemption_price_per_100).max(0.0) / 100.0);
    let triggers_high_orphan_forfeiture_regulatory_alert = terminal_unconverted_orphan_par_fraction
        >= 0.02
        || aggregate_bondholder_forfeiture_loss_million_yuan >= 5.0;
    let report = CbFinalConversionOnlyDaysOrphanForfeitureAndIssuerWindfallReport {
        conversion_parity_per_100,
        effective_post_impact_conversion_value_per_100,
        per_100_par_forfeiture_loss_yuan,
        per_100_par_forfeiture_loss_pct_of_parity,
        rescued_retail_par_million_yuan,
        terminal_unconverted_orphan_par_fraction,
        terminal_unconverted_orphan_par_million_yuan,
        aggregate_bondholder_forfeiture_loss_million_yuan,
        avoided_new_shares_issued_million,
        issuer_equity_dilution_windfall_million_yuan,
        triggers_high_orphan_forfeiture_regulatory_alert,
    };
    if [
        report.conversion_parity_per_100,
        report.effective_post_impact_conversion_value_per_100,
        report.per_100_par_forfeiture_loss_yuan,
        report.per_100_par_forfeiture_loss_pct_of_parity,
        report.rescued_retail_par_million_yuan,
        report.terminal_unconverted_orphan_par_fraction,
        report.terminal_unconverted_orphan_par_million_yuan,
        report.aggregate_bondholder_forfeiture_loss_million_yuan,
        report.avoided_new_shares_issued_million,
        report.issuer_equity_dilution_windfall_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB final conversion-only days orphan forfeiture result is non-finite".into(),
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
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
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

/// Conditional-put and defensive-reset scenario. Eligibility, AGM delay, and
/// the applicable statutory/prospectus floor are supplied, not inferred.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutTriggeredDownwardResetDefenseAndCashPreservationSpec {
    pub in_put_eligible_final_two_years: bool,
    pub current_stock_spot_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub put_trigger_ratio_of_conversion_price: f64,
    pub days_below_put_trigger_so_far: usize,
    pub agm_notice_and_execution_trading_days: usize,
    pub proposed_defensive_conversion_price_yuan: f64,
    pub statutory_reset_floor_price_yuan: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub put_payout_per_100_par: f64,
    pub expected_put_exercise_rate_if_triggered: f64,
    pub issuer_unrestricted_cash_million_yuan: f64,
    pub emergency_liquidity_cost_rate: f64,
    pub pre_conversion_shares_million: f64,
}

impl CbPutTriggeredDownwardResetDefenseAndCashPreservationSpec {
    /// Derive spot, resolved conversion price, outstanding par and a
    /// par-plus-nonnegative-accrued payout. Put eligibility remains supplied;
    /// out-of-domain market and contract values are rejected, not clamped.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        in_put_eligible_final_two_years: bool,
        put_trigger_ratio_of_conversion_price: f64,
        days_below_put_trigger_so_far: usize,
        agm_notice_and_execution_trading_days: usize,
        proposed_defensive_conversion_price_yuan: f64,
        statutory_reset_floor_price_yuan: f64,
        expected_put_exercise_rate_if_triggered: f64,
        issuer_unrestricted_cash_million_yuan: f64,
        emergency_liquidity_cost_rate: f64,
        pre_conversion_shares_million: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            in_put_eligible_final_two_years,
            current_stock_spot_yuan: ctx.market.spot,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            put_trigger_ratio_of_conversion_price,
            days_below_put_trigger_so_far,
            agm_notice_and_execution_trading_days,
            proposed_defensive_conversion_price_yuan,
            statutory_reset_floor_price_yuan,
            outstanding_cb_par_million_yuan: ctx.contract.state.outstanding_principal,
            put_payout_per_100_par: 100.0 + bridge.accrued_interest_per_100.max(0.0),
            expected_put_exercise_rate_if_triggered,
            issuer_unrestricted_cash_million_yuan,
            emergency_liquidity_cost_rate,
            pre_conversion_shares_million,
        };
        evaluate_cb_put_triggered_downward_reset_defense_and_cash_preservation(&candidate)?;
        Ok(candidate)
    }
}

/// Put liquidity exposure versus full-conversion dilution cost. Net benefit is
/// a window-conditional comparison, not gated by preemption feasibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutTriggeredDownwardResetDefenseAndCashPreservationReport {
    pub current_put_trigger_price_yuan: f64,
    pub post_reset_put_trigger_price_yuan: f64,
    pub is_currently_accumulating_put_days: bool,
    pub can_defensive_reset_preempt_put_trigger: bool,
    pub unhedged_put_cash_outflow_million_yuan: f64,
    pub put_liquidity_shortfall_million_yuan: f64,
    pub put_distress_financing_cost_million_yuan: f64,
    pub pre_reset_full_conversion_dilution_ratio: f64,
    pub post_reset_full_conversion_dilution_ratio: f64,
    pub incremental_defensive_reset_dilution_ratio: f64,
    pub incremental_dilution_equity_cost_million_yuan: f64,
    pub net_issuer_defensive_reset_benefit_million_yuan: f64,
}

/// Compare a strictly-before-day-30 defensive reset against the supplied
/// conditional-put cash outflow and incremental full-conversion equity dilution.
pub fn evaluate_cb_put_triggered_downward_reset_defense_and_cash_preservation(
    spec: &CbPutTriggeredDownwardResetDefenseAndCashPreservationSpec,
) -> Result<CbPutTriggeredDownwardResetDefenseAndCashPreservationReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb put triggered downward reset defense and cash preservation spec"
                .to_string(),
        )
    };
    if [
        spec.current_stock_spot_yuan,
        spec.current_conversion_price_yuan,
        spec.put_trigger_ratio_of_conversion_price,
        spec.proposed_defensive_conversion_price_yuan,
        spec.statutory_reset_floor_price_yuan,
        spec.outstanding_cb_par_million_yuan,
        spec.put_payout_per_100_par,
        spec.expected_put_exercise_rate_if_triggered,
        spec.issuer_unrestricted_cash_million_yuan,
        spec.emergency_liquidity_cost_rate,
        spec.pre_conversion_shares_million,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(1.0..=300.0).contains(&spec.current_stock_spot_yuan)
        || !(2.0..=500.0).contains(&spec.current_conversion_price_yuan)
        || !(0.50..=0.85).contains(&spec.put_trigger_ratio_of_conversion_price)
        || spec.days_below_put_trigger_so_far > 30
        || !(5..=25).contains(&spec.agm_notice_and_execution_trading_days)
        || !(1.0..=500.0).contains(&spec.proposed_defensive_conversion_price_yuan)
        || !(1.0..=500.0).contains(&spec.statutory_reset_floor_price_yuan)
        || spec.proposed_defensive_conversion_price_yuan > spec.current_conversion_price_yuan
        || spec.proposed_defensive_conversion_price_yuan < spec.statutory_reset_floor_price_yuan
        || !(10.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        || !(100.0..=110.0).contains(&spec.put_payout_per_100_par)
        || !(0.05..=1.0).contains(&spec.expected_put_exercise_rate_if_triggered)
        || !(0.0..=50_000.0).contains(&spec.issuer_unrestricted_cash_million_yuan)
        || !(0.02..=0.30).contains(&spec.emergency_liquidity_cost_rate)
        || !(10.0..=50_000.0).contains(&spec.pre_conversion_shares_million)
    {
        return Err(invalid());
    }
    let current_put_trigger_price_yuan =
        spec.current_conversion_price_yuan * spec.put_trigger_ratio_of_conversion_price;
    let post_reset_put_trigger_price_yuan =
        spec.proposed_defensive_conversion_price_yuan * spec.put_trigger_ratio_of_conversion_price;
    let is_currently_accumulating_put_days = spec.in_put_eligible_final_two_years
        && spec.current_stock_spot_yuan < current_put_trigger_price_yuan;
    let can_defensive_reset_preempt_put_trigger = spec.in_put_eligible_final_two_years
        && spec.days_below_put_trigger_so_far + spec.agm_notice_and_execution_trading_days < 30
        && post_reset_put_trigger_price_yuan <= spec.current_stock_spot_yuan;
    let unhedged_put_cash_outflow_million_yuan = if spec.in_put_eligible_final_two_years {
        spec.outstanding_cb_par_million_yuan * spec.put_payout_per_100_par / 100.0
            * spec.expected_put_exercise_rate_if_triggered
    } else {
        0.0
    };
    let put_liquidity_shortfall_million_yuan = (unhedged_put_cash_outflow_million_yuan
        - spec.issuer_unrestricted_cash_million_yuan)
        .max(0.0);
    let put_distress_financing_cost_million_yuan = (unhedged_put_cash_outflow_million_yuan
        + put_liquidity_shortfall_million_yuan)
        * spec.emergency_liquidity_cost_rate;
    let shares_pre_million =
        spec.outstanding_cb_par_million_yuan / spec.current_conversion_price_yuan;
    let shares_post_million =
        spec.outstanding_cb_par_million_yuan / spec.proposed_defensive_conversion_price_yuan;
    let pre_reset_full_conversion_dilution_ratio =
        shares_pre_million / (spec.pre_conversion_shares_million + shares_pre_million);
    let post_reset_full_conversion_dilution_ratio =
        shares_post_million / (spec.pre_conversion_shares_million + shares_post_million);
    let incremental_defensive_reset_dilution_ratio =
        post_reset_full_conversion_dilution_ratio - pre_reset_full_conversion_dilution_ratio;
    let incremental_dilution_equity_cost_million_yuan = (shares_post_million - shares_pre_million)
        * spec.current_stock_spot_yuan
        * (1.0 - post_reset_full_conversion_dilution_ratio);
    let net_issuer_defensive_reset_benefit_million_yuan = if spec.in_put_eligible_final_two_years {
        put_distress_financing_cost_million_yuan - incremental_dilution_equity_cost_million_yuan
    } else {
        0.0
    };
    let report = CbPutTriggeredDownwardResetDefenseAndCashPreservationReport {
        current_put_trigger_price_yuan,
        post_reset_put_trigger_price_yuan,
        is_currently_accumulating_put_days,
        can_defensive_reset_preempt_put_trigger,
        unhedged_put_cash_outflow_million_yuan,
        put_liquidity_shortfall_million_yuan,
        put_distress_financing_cost_million_yuan,
        pre_reset_full_conversion_dilution_ratio,
        post_reset_full_conversion_dilution_ratio,
        incremental_defensive_reset_dilution_ratio,
        incremental_dilution_equity_cost_million_yuan,
        net_issuer_defensive_reset_benefit_million_yuan,
    };
    if [
        report.current_put_trigger_price_yuan,
        report.post_reset_put_trigger_price_yuan,
        report.unhedged_put_cash_outflow_million_yuan,
        report.put_liquidity_shortfall_million_yuan,
        report.put_distress_financing_cost_million_yuan,
        report.pre_reset_full_conversion_dilution_ratio,
        report.post_reset_full_conversion_dilution_ratio,
        report.incremental_defensive_reset_dilution_ratio,
        report.incremental_dilution_equity_cost_million_yuan,
        report.net_issuer_defensive_reset_benefit_million_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied call-count and waiver scenario, not a regulatory eligibility check.
/// The parity threshold is validated metadata; qualifying counts are inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConditionCallCountResetAndBoardWaiverExpiryCycleSpec {
    pub current_cb_price: f64,
    pub current_parity_value: f64,
    pub call_trigger_parity_threshold: f64,
    pub required_qualifying_days: usize,
    pub rolling_window_days: usize,
    pub mandatory_pre_warning_lead_days: usize,
    pub current_accumulated_qualifying_days: usize,
    pub in_active_non_call_waiver_period: bool,
    pub remaining_waiver_commitment_trading_days: usize,
    pub daily_prob_stock_above_trigger: f64,
    pub daily_time_value_theta_cny: f64,
    pub call_exercise_probability_at_decision: f64,
}

impl CbPreConditionCallCountResetAndBoardWaiverExpiryCycleSpec {
    /// Bridge dirty price and parity per 100; supplied counts, waiver terms
    /// and probabilities are not inferred from the market quote.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        call_trigger_parity_threshold: f64,
        required_qualifying_days: usize,
        rolling_window_days: usize,
        mandatory_pre_warning_lead_days: usize,
        current_accumulated_qualifying_days: usize,
        in_active_non_call_waiver_period: bool,
        remaining_waiver_commitment_trading_days: usize,
        daily_prob_stock_above_trigger: f64,
        daily_time_value_theta_cny: f64,
        call_exercise_probability_at_decision: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            current_cb_price: bridge.effective_dirty_price_per_100,
            current_parity_value: bridge.parity_per_100,
            call_trigger_parity_threshold,
            required_qualifying_days,
            rolling_window_days,
            mandatory_pre_warning_lead_days,
            current_accumulated_qualifying_days,
            in_active_non_call_waiver_period,
            remaining_waiver_commitment_trading_days,
            daily_prob_stock_above_trigger,
            daily_time_value_theta_cny,
            call_exercise_probability_at_decision,
        };
        let _ =
            evaluate_cb_pre_condition_call_count_reset_and_board_waiver_expiry_cycle(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPreConditionCallCountResetAndBoardWaiverExpiryCycleReport {
    pub effective_counted_days_after_rule: usize,
    pub pre_warning_announcement_triggered: bool,
    pub trading_days_until_pre_warning: usize,
    pub guaranteed_minimum_call_free_trading_days: usize,
    pub expected_trading_days_to_next_board_decision: f64,
    pub zeroed_out_historical_qualifying_days: usize,
    pub post_waiver_safety_window_valuation_uplift_cny: f64,
    pub call_compression_expected_drag_cny: f64,
    pub net_cycle_adjusted_cb_fair_price: f64,
    pub in_post_waiver_protected_recount_window: bool,
}

/// Reset historical qualifying days during a waiver and apply the supplied
/// warning lead, expected waiting time, theta uplift and premium compression.
pub fn evaluate_cb_pre_condition_call_count_reset_and_board_waiver_expiry_cycle(
    spec: &CbPreConditionCallCountResetAndBoardWaiverExpiryCycleSpec,
) -> Result<CbPreConditionCallCountResetAndBoardWaiverExpiryCycleReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB pre-condition call count reset and board waiver expiry cycle input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.current_cb_price,
        spec.current_parity_value,
        spec.call_trigger_parity_threshold,
        spec.daily_prob_stock_above_trigger,
        spec.daily_time_value_theta_cny,
        spec.call_exercise_probability_at_decision,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.current_cb_price > 0.0
        && spec.current_parity_value > 0.0
        && spec.call_trigger_parity_threshold > 0.0
        && (10..=30).contains(&spec.required_qualifying_days)
        && spec.rolling_window_days >= spec.required_qualifying_days
        && spec.rolling_window_days <= 45
        && spec.mandatory_pre_warning_lead_days >= 1
        && spec.mandatory_pre_warning_lead_days < spec.required_qualifying_days
        && spec.current_accumulated_qualifying_days <= spec.required_qualifying_days
        && spec.remaining_waiver_commitment_trading_days <= 500
        && spec.daily_prob_stock_above_trigger > 0.0
        && spec.daily_prob_stock_above_trigger <= 1.0
        && (0.0..=10.0).contains(&spec.daily_time_value_theta_cny)
        && (0.0..=1.0).contains(&spec.call_exercise_probability_at_decision);
    if !valid {
        return Err(invalid());
    }
    let (effective_counted_days_after_rule, zeroed_out_historical_qualifying_days) =
        if spec.in_active_non_call_waiver_period {
            (0, spec.current_accumulated_qualifying_days)
        } else {
            (spec.current_accumulated_qualifying_days, 0)
        };
    let warning_threshold_days =
        spec.required_qualifying_days - spec.mandatory_pre_warning_lead_days;
    let pre_warning_announcement_triggered = !spec.in_active_non_call_waiver_period
        && effective_counted_days_after_rule >= warning_threshold_days;
    let remaining_days_to_trigger = spec
        .required_qualifying_days
        .saturating_sub(effective_counted_days_after_rule);
    let guaranteed_minimum_call_free_trading_days = if spec.in_active_non_call_waiver_period {
        spec.remaining_waiver_commitment_trading_days + spec.required_qualifying_days
    } else {
        remaining_days_to_trigger
    };
    let trading_days_until_pre_warning = if spec.in_active_non_call_waiver_period {
        spec.remaining_waiver_commitment_trading_days + warning_threshold_days
    } else {
        warning_threshold_days.saturating_sub(effective_counted_days_after_rule)
    };
    let expected_trading_days_to_next_board_decision =
        (spec.remaining_waiver_commitment_trading_days as f64)
            + (remaining_days_to_trigger as f64) / spec.daily_prob_stock_above_trigger;
    let post_waiver_safety_window_valuation_uplift_cny =
        (guaranteed_minimum_call_free_trading_days as f64) * spec.daily_time_value_theta_cny;
    let excess_premium_over_parity = (spec.current_cb_price - spec.current_parity_value).max(0.0);
    let urgency_weight = 1.0
        - ((guaranteed_minimum_call_free_trading_days as f64)
            / ((spec.rolling_window_days + spec.remaining_waiver_commitment_trading_days).max(1)
                as f64))
            .min(1.0);
    let call_compression_expected_drag_cny =
        excess_premium_over_parity * spec.call_exercise_probability_at_decision * urgency_weight;
    let net_cycle_adjusted_cb_fair_price = (spec.current_parity_value
        + post_waiver_safety_window_valuation_uplift_cny
        - call_compression_expected_drag_cny)
        .max(spec.current_parity_value.min(spec.current_cb_price));
    let in_post_waiver_protected_recount_window = spec.in_active_non_call_waiver_period
        || effective_counted_days_after_rule < warning_threshold_days;
    let report = CbPreConditionCallCountResetAndBoardWaiverExpiryCycleReport {
        effective_counted_days_after_rule,
        pre_warning_announcement_triggered,
        trading_days_until_pre_warning,
        guaranteed_minimum_call_free_trading_days,
        expected_trading_days_to_next_board_decision,
        zeroed_out_historical_qualifying_days,
        post_waiver_safety_window_valuation_uplift_cny,
        call_compression_expected_drag_cny,
        net_cycle_adjusted_cb_fair_price,
        in_post_waiver_protected_recount_window,
    };
    if [
        report.expected_trading_days_to_next_board_decision,
        report.post_waiver_safety_window_valuation_uplift_cny,
        report.call_compression_expected_drag_cny,
        report.net_cycle_adjusted_cb_fair_price,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied permanent put cancellation and surviving-float scarcity scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetSpec {
    pub pre_put_outstanding_cb_par_million_yuan: f64,
    pub put_execution_cancellation_fraction: f64,
    pub put_settlement_payout_per_100_yuan: f64,
    pub pre_put_common_shares_million: f64,
    pub controlling_shareholder_ownership_ratio: f64,
    pub pre_reset_conversion_price_yuan: f64,
    pub target_post_reset_conversion_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub baseline_surviving_cb_fair_price_per_100: f64,
    pub micro_float_scarcity_elasticity_per_100: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetReport {
    pub permanently_cancelled_cb_par_million_yuan: f64,
    pub surviving_unconverted_cb_par_million_yuan: f64,
    pub issuer_put_cash_outflow_million_yuan: f64,
    pub pre_cancellation_reset_controller_dilution_pct: f64,
    pub post_cancellation_reset_controller_dilution_pct: f64,
    pub controller_dilution_relief_from_cancellation_pct: f64,
    pub surviving_float_scarcity_valuation_uplift_per_100: f64,
    pub post_cancellation_surviving_cb_equilibrium_price_per_100: f64,
    pub enters_sub_200m_micro_float_regime: bool,
}

/// Remove put-back par permanently and apply the prescribed dilution/scarcity proxy.
pub fn evaluate_cb_mandatory_put_cancellation_no_resale_and_surviving_float_ratchet(
    spec: &CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetSpec,
) -> Result<CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB mandatory put cancellation no-resale and surviving float ratchet input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.pre_put_outstanding_cb_par_million_yuan,
        spec.put_execution_cancellation_fraction,
        spec.put_settlement_payout_per_100_yuan,
        spec.pre_put_common_shares_million,
        spec.controlling_shareholder_ownership_ratio,
        spec.pre_reset_conversion_price_yuan,
        spec.target_post_reset_conversion_price_yuan,
        spec.current_stock_price_yuan,
        spec.baseline_surviving_cb_fair_price_per_100,
        spec.micro_float_scarcity_elasticity_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=50_000.0).contains(&spec.pre_put_outstanding_cb_par_million_yuan)
        && (0.05..=0.98).contains(&spec.put_execution_cancellation_fraction)
        && (100.0..=110.0).contains(&spec.put_settlement_payout_per_100_yuan)
        && (20.0..=500_000.0).contains(&spec.pre_put_common_shares_million)
        && (0.10..=0.85).contains(&spec.controlling_shareholder_ownership_ratio)
        && (1.0..=500.0).contains(&spec.pre_reset_conversion_price_yuan)
        && (0.5..=500.0).contains(&spec.target_post_reset_conversion_price_yuan)
        && spec.target_post_reset_conversion_price_yuan <= spec.pre_reset_conversion_price_yuan
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (70.0..=200.0).contains(&spec.baseline_surviving_cb_fair_price_per_100)
        && (0.0..=30.0).contains(&spec.micro_float_scarcity_elasticity_per_100);
    if !valid {
        return Err(invalid());
    }
    let permanently_cancelled_cb_par_million_yuan =
        spec.pre_put_outstanding_cb_par_million_yuan * spec.put_execution_cancellation_fraction;
    let surviving_unconverted_cb_par_million_yuan =
        spec.pre_put_outstanding_cb_par_million_yuan - permanently_cancelled_cb_par_million_yuan;
    let issuer_put_cash_outflow_million_yuan = permanently_cancelled_cb_par_million_yuan
        * (spec.put_settlement_payout_per_100_yuan / 100.0);
    let pre_cancel_reset_shares =
        spec.pre_put_outstanding_cb_par_million_yuan / spec.target_post_reset_conversion_price_yuan;
    let post_cancel_reset_shares =
        surviving_unconverted_cb_par_million_yuan / spec.target_post_reset_conversion_price_yuan;
    let controller_shares =
        spec.pre_put_common_shares_million * spec.controlling_shareholder_ownership_ratio;
    let post_reset_stake_without_cancel =
        controller_shares / (spec.pre_put_common_shares_million + pre_cancel_reset_shares);
    let post_reset_stake_with_cancel =
        controller_shares / (spec.pre_put_common_shares_million + post_cancel_reset_shares);
    let pre_cancellation_reset_controller_dilution_pct =
        spec.controlling_shareholder_ownership_ratio - post_reset_stake_without_cancel;
    let post_cancellation_reset_controller_dilution_pct =
        spec.controlling_shareholder_ownership_ratio - post_reset_stake_with_cancel;
    let controller_dilution_relief_from_cancellation_pct =
        (pre_cancellation_reset_controller_dilution_pct
            - post_cancellation_reset_controller_dilution_pct)
            .max(0.0);
    let scarcity_factor = (200.0 / surviving_unconverted_cb_par_million_yuan.max(15.0))
        .ln()
        .max(0.0);
    let surviving_float_scarcity_valuation_uplift_per_100 =
        spec.micro_float_scarcity_elasticity_per_100 * scarcity_factor;
    let post_cancellation_surviving_cb_equilibrium_price_per_100 = spec
        .baseline_surviving_cb_fair_price_per_100
        + surviving_float_scarcity_valuation_uplift_per_100;
    let enters_sub_200m_micro_float_regime = surviving_unconverted_cb_par_million_yuan <= 200.0;
    let report = CbMandatoryPutCancellationNoResaleAndSurvivingFloatRatchetReport {
        permanently_cancelled_cb_par_million_yuan,
        surviving_unconverted_cb_par_million_yuan,
        issuer_put_cash_outflow_million_yuan,
        pre_cancellation_reset_controller_dilution_pct,
        post_cancellation_reset_controller_dilution_pct,
        controller_dilution_relief_from_cancellation_pct,
        surviving_float_scarcity_valuation_uplift_per_100,
        post_cancellation_surviving_cb_equilibrium_price_per_100,
        enters_sub_200m_micro_float_regime,
    };
    if ![
        report.permanently_cancelled_cb_par_million_yuan,
        report.surviving_unconverted_cb_par_million_yuan,
        report.issuer_put_cash_outflow_million_yuan,
        report.pre_cancellation_reset_controller_dilution_pct,
        report.post_cancellation_reset_controller_dilution_pct,
        report.controller_dilution_relief_from_cancellation_pct,
        report.surviving_float_scarcity_valuation_uplift_per_100,
        report.post_cancellation_surviving_cb_equilibrium_price_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Final-two-interest-years put scenario. Observed counters are supplied by the
/// caller; this diagnostic does not maintain an exercise or reset event ledger.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionSpec {
    pub current_interest_bearing_year: usize,
    pub total_maturity_interest_years: usize,
    pub accumulated_below_70pct_days_in_current_window: usize,
    pub trading_days_remaining_in_current_interest_year: usize,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub put_trigger_threshold_ratio: f64,
    pub put_clean_price_per_100: f64,
    pub current_accrued_interest_per_100: f64,
    pub pure_bond_floor_without_put_per_100: f64,
    pub issuer_unrestricted_cash_to_outstanding_cb_ratio: f64,
    pub downward_reset_board_evasion_probability: f64,
}

impl CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionSpec {
    /// Approximate the interest year from remaining maturity on a six-year
    /// template; explicit counters and issuer assumptions are evaluator-owned.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        accumulated_below_70pct_days_in_current_window: usize,
        trading_days_remaining_in_current_interest_year: usize,
        put_trigger_threshold_ratio: f64,
        put_clean_price_per_100: f64,
        issuer_unrestricted_cash_to_outstanding_cb_ratio: f64,
        downward_reset_board_evasion_probability: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let total_maturity_interest_years = 6usize;
        let rem_years = bridge.remaining_maturity_years.clamp(0.05, 6.0);
        let elapsed_years = (6.0 - rem_years).clamp(0.0, 5.99);
        let current_interest_bearing_year = (elapsed_years.floor() as usize + 1).clamp(1, 6);
        let current_stock_price_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let current_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let current_accrued_interest_per_100 = bridge.accrued_interest_per_100.clamp(0.0, 5.0);
        let pure_bond_floor_without_put_per_100 =
            bridge.engine_bond_floor_per_100.clamp(60.0, 120.0);
        Ok(Self {
            current_interest_bearing_year,
            total_maturity_interest_years,
            accumulated_below_70pct_days_in_current_window,
            trading_days_remaining_in_current_interest_year,
            current_stock_price_yuan,
            current_conversion_price_yuan,
            put_trigger_threshold_ratio,
            put_clean_price_per_100,
            current_accrued_interest_per_100,
            pure_bond_floor_without_put_per_100,
            issuer_unrestricted_cash_to_outstanding_cb_ratio,
            downward_reset_board_evasion_probability,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionReport {
    pub is_inside_final_two_interest_years_put_window: bool,
    pub effective_valid_put_counter_days: usize,
    pub remaining_days_needed_to_trigger_put: usize,
    pub can_complete_30day_count_before_interest_year_rollover: bool,
    pub current_put_trigger_stock_price_yuan: f64,
    pub full_put_exercise_dirty_payout_per_100: f64,
    pub standalone_put_floor_uplift_over_bond_floor_per_100: f64,
    pub probability_weighted_effective_put_protection_per_100: f64,
    pub effective_put_supported_cb_floor_per_100: f64,
    pub minimum_conversion_price_reset_to_clear_70pct_trigger_yuan: f64,
    pub is_counter_wiped_by_interest_year_boundary_rollover: bool,
}

/// Apply the supplied window/progress and reset-evasion weights. A rollover flag
/// describes counter expiry, not an immediate mutation of a still-valid count.
/// The reset price reaches equality with the strict below-threshold condition.
pub fn evaluate_cb_put_trigger_final_two_years_calendar_boundary_and_reset_evasion(
    spec: &CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionSpec,
) -> Result<CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionReport, crate::errors::CcbError>
{
    let domains = [
        (spec.current_stock_price_yuan, 1.0, 500.0),
        (spec.current_conversion_price_yuan, 1.0, 500.0),
        (spec.put_trigger_threshold_ratio, 0.50, 0.80),
        (spec.put_clean_price_per_100, 100.0, 105.0),
        (spec.current_accrued_interest_per_100, 0.0, 5.0),
        (spec.pure_bond_floor_without_put_per_100, 50.0, 125.0),
        (
            spec.issuer_unrestricted_cash_to_outstanding_cb_ratio,
            0.0,
            5.0,
        ),
        (spec.downward_reset_board_evasion_probability, 0.0, 1.0),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
        || !(5..=6).contains(&spec.total_maturity_interest_years)
        || !(1..=spec.total_maturity_interest_years).contains(&spec.current_interest_bearing_year)
        || spec.accumulated_below_70pct_days_in_current_window > 30
        || !(1..=250).contains(&spec.trading_days_remaining_in_current_interest_year)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB final-two-interest-years put boundary and reset evasion specification"
                .into(),
        ));
    }
    let is_inside_final_two_interest_years_put_window =
        spec.current_interest_bearing_year + 1 >= spec.total_maturity_interest_years;
    let effective_valid_put_counter_days = if is_inside_final_two_interest_years_put_window {
        spec.accumulated_below_70pct_days_in_current_window
    } else {
        0
    };
    let remaining_days_needed_to_trigger_put =
        30usize.saturating_sub(effective_valid_put_counter_days);
    let can_complete_30day_count_before_interest_year_rollover =
        is_inside_final_two_interest_years_put_window
            && spec.trading_days_remaining_in_current_interest_year
                >= remaining_days_needed_to_trigger_put;
    let is_counter_wiped_by_interest_year_boundary_rollover =
        !is_inside_final_two_interest_years_put_window
            || (remaining_days_needed_to_trigger_put > 0
                && spec.trading_days_remaining_in_current_interest_year
                    < remaining_days_needed_to_trigger_put);
    let current_put_trigger_stock_price_yuan =
        spec.put_trigger_threshold_ratio * spec.current_conversion_price_yuan;
    let full_put_exercise_dirty_payout_per_100 =
        spec.put_clean_price_per_100 + spec.current_accrued_interest_per_100;
    let standalone_put_floor_uplift_over_bond_floor_per_100 =
        (full_put_exercise_dirty_payout_per_100 - spec.pure_bond_floor_without_put_per_100)
            .max(0.0);
    let progress_weight = if !is_inside_final_two_interest_years_put_window {
        0.15
    } else if can_complete_30day_count_before_interest_year_rollover {
        0.50 + 0.50 * (effective_valid_put_counter_days as f64 / 30.0)
    } else {
        0.25
    };
    let cash_credibility_factor = spec
        .issuer_unrestricted_cash_to_outstanding_cb_ratio
        .min(1.0);
    let effective_survival_of_put_right = progress_weight
        * (1.0 - 0.50 * spec.downward_reset_board_evasion_probability)
        * (0.50 + 0.50 * cash_credibility_factor);
    let probability_weighted_effective_put_protection_per_100 =
        standalone_put_floor_uplift_over_bond_floor_per_100 * effective_survival_of_put_right;
    let effective_put_supported_cb_floor_per_100 = spec.pure_bond_floor_without_put_per_100
        + probability_weighted_effective_put_protection_per_100;
    let minimum_conversion_price_reset_to_clear_70pct_trigger_yuan =
        (spec.current_stock_price_yuan / spec.put_trigger_threshold_ratio)
            .min(spec.current_conversion_price_yuan);
    let report = CbPutTriggerFinalTwoYearsCalendarBoundaryAndResetEvasionReport {
        is_inside_final_two_interest_years_put_window,
        effective_valid_put_counter_days,
        remaining_days_needed_to_trigger_put,
        can_complete_30day_count_before_interest_year_rollover,
        current_put_trigger_stock_price_yuan,
        full_put_exercise_dirty_payout_per_100,
        standalone_put_floor_uplift_over_bond_floor_per_100,
        probability_weighted_effective_put_protection_per_100,
        effective_put_supported_cb_floor_per_100,
        minimum_conversion_price_reset_to_clear_70pct_trigger_yuan,
        is_counter_wiped_by_interest_year_boundary_rollover,
    };
    if [
        report.current_put_trigger_stock_price_yuan,
        report.full_put_exercise_dirty_payout_per_100,
        report.standalone_put_floor_uplift_over_bond_floor_per_100,
        report.probability_weighted_effective_put_protection_per_100,
        report.effective_put_supported_cb_floor_per_100,
        report.minimum_conversion_price_reset_to_clear_70pct_trigger_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB final-two-interest-years put boundary and reset evasion result is non-finite"
                .into(),
        ));
    }
    Ok(report)
}

/// Conditional put declaration, interest-tax and funding-cost scenario inputs.
/// Day counts and withdrawal eligibility are caller assumptions, not venue rules.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowSpec {
    pub put_clean_price_per_100: f64,
    pub current_year_accrued_interest_per_100: f64,
    pub individual_investor_tax_rate_on_interest: f64,
    pub declaration_window_trading_days: u8,
    pub post_window_settlement_freeze_days: u8,
    pub annualized_funding_opportunity_cost_rate: f64,
    pub pre_declaration_cb_dirty_price_per_100: f64,
    pub intraday_rebound_parity_per_100: f64,
    pub intraday_rebound_cb_market_dirty_price_per_100: f64,
    pub put_execution_handling_fee_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowReport {
    pub gross_put_payout_per_100_yuan: f64,
    pub net_after_tax_put_payout_per_100_yuan: f64,
    pub total_capital_freeze_days: u8,
    pub freeze_window_funding_cost_per_100_yuan: f64,
    pub economic_net_put_proceeds_per_100_yuan: f64,
    pub put_arbitrage_spread_over_pre_declaration_price_yuan: f64,
    pub rebound_exit_advantage_over_put_yuan: f64,
    pub is_put_declaration_withdrawal_optimal: bool,
    /// 1 retains the put, 2 converts, 3 sells the CB; conversion wins exit ties.
    pub optimal_exit_channel_code: u8,
}

impl CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let pre_declaration_cb_dirty_price_per_100 =
            bridge.effective_dirty_price_per_100.clamp(70.0, 200.0);
        let intraday_rebound_parity_per_100 = (bridge.parity_per_100 * 1.06).clamp(30.0, 250.0);
        let intraday_rebound_cb_market_dirty_price_per_100 =
            (pre_declaration_cb_dirty_price_per_100 * 1.03)
                .max(intraday_rebound_parity_per_100)
                .clamp(70.0, 260.0);
        let spec = Self {
            put_clean_price_per_100: 100.0,
            current_year_accrued_interest_per_100: 1.50,
            individual_investor_tax_rate_on_interest: 0.20,
            declaration_window_trading_days: 5,
            post_window_settlement_freeze_days: 3,
            annualized_funding_opportunity_cost_rate: 0.025,
            pre_declaration_cb_dirty_price_per_100,
            intraday_rebound_parity_per_100,
            intraday_rebound_cb_market_dirty_price_per_100,
            put_execution_handling_fee_bps: 0.5,
        };
        let _ = evaluate_cb_put_execution_five_trading_day_declaration_and_freeze_window(&spec)?;
        Ok(spec)
    }
}

/// Apply the supplied 242-day funding convention and compare immediate exits.
/// The payout includes the handling fee; a tie with the put retains the put.
pub fn evaluate_cb_put_execution_five_trading_day_declaration_and_freeze_window(
    spec: &CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowSpec,
) -> Result<CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.put_clean_price_per_100,
        spec.current_year_accrued_interest_per_100,
        spec.individual_investor_tax_rate_on_interest,
        spec.annualized_funding_opportunity_cost_rate,
        spec.pre_declaration_cb_dirty_price_per_100,
        spec.intraday_rebound_parity_per_100,
        spec.intraday_rebound_cb_market_dirty_price_per_100,
        spec.put_execution_handling_fee_bps,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put execution declaration and freeze window spec contains non-finite values".into(),
        ));
    }
    if !(95.0..=115.0).contains(&spec.put_clean_price_per_100)
        || !(0.0..=6.0).contains(&spec.current_year_accrued_interest_per_100)
        || !(0.0..=0.30).contains(&spec.individual_investor_tax_rate_on_interest)
        || !(3..=10).contains(&spec.declaration_window_trading_days)
        || !(1..=10).contains(&spec.post_window_settlement_freeze_days)
        || !(0.001..=0.20).contains(&spec.annualized_funding_opportunity_cost_rate)
        || !(50.0..=250.0).contains(&spec.pre_declaration_cb_dirty_price_per_100)
        || !(20.0..=300.0).contains(&spec.intraday_rebound_parity_per_100)
        || !(50.0..=300.0).contains(&spec.intraday_rebound_cb_market_dirty_price_per_100)
        || !(0.0..=20.0).contains(&spec.put_execution_handling_fee_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put execution declaration and freeze window spec failed domain validation".into(),
        ));
    }

    let gross_put_payout_per_100_yuan =
        spec.put_clean_price_per_100 + spec.current_year_accrued_interest_per_100;
    let interest_tax_yuan =
        spec.current_year_accrued_interest_per_100 * spec.individual_investor_tax_rate_on_interest;
    let handling_fee_yuan =
        gross_put_payout_per_100_yuan * (spec.put_execution_handling_fee_bps / 10_000.0);
    let net_after_tax_put_payout_per_100_yuan =
        gross_put_payout_per_100_yuan - interest_tax_yuan - handling_fee_yuan;
    let total_capital_freeze_days = spec
        .declaration_window_trading_days
        .saturating_add(spec.post_window_settlement_freeze_days);
    let freeze_window_funding_cost_per_100_yuan = net_after_tax_put_payout_per_100_yuan
        * spec.annualized_funding_opportunity_cost_rate
        * (f64::from(total_capital_freeze_days) / 242.0);
    let economic_net_put_proceeds_per_100_yuan =
        net_after_tax_put_payout_per_100_yuan - freeze_window_funding_cost_per_100_yuan;
    let put_arbitrage_spread_over_pre_declaration_price_yuan =
        economic_net_put_proceeds_per_100_yuan - spec.pre_declaration_cb_dirty_price_per_100;
    let best_rebound_alternative_yuan = spec
        .intraday_rebound_parity_per_100
        .max(spec.intraday_rebound_cb_market_dirty_price_per_100);
    let rebound_exit_advantage_over_put_yuan =
        best_rebound_alternative_yuan - economic_net_put_proceeds_per_100_yuan;
    let is_put_declaration_withdrawal_optimal = rebound_exit_advantage_over_put_yuan > 0.0;
    let optimal_exit_channel_code = if !is_put_declaration_withdrawal_optimal {
        1
    } else if spec.intraday_rebound_parity_per_100
        >= spec.intraday_rebound_cb_market_dirty_price_per_100
    {
        2
    } else {
        3
    };

    let report = CbPutExecutionFiveTradingDayDeclarationAndFreezeWindowReport {
        gross_put_payout_per_100_yuan,
        net_after_tax_put_payout_per_100_yuan,
        total_capital_freeze_days,
        freeze_window_funding_cost_per_100_yuan,
        economic_net_put_proceeds_per_100_yuan,
        put_arbitrage_spread_over_pre_declaration_price_yuan,
        rebound_exit_advantage_over_put_yuan,
        is_put_declaration_withdrawal_optimal,
        optimal_exit_channel_code,
    };
    let report_fields = [
        report.gross_put_payout_per_100_yuan,
        report.net_after_tax_put_payout_per_100_yuan,
        report.freeze_window_funding_cost_per_100_yuan,
        report.economic_net_put_proceeds_per_100_yuan,
        report.put_arbitrage_spread_over_pre_declaration_price_yuan,
        report.rebound_exit_advantage_over_put_yuan,
    ];
    if !all_finite(&report_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "put execution declaration and freeze window report contains non-finite outputs".into(),
        ));
    }
    Ok(report)
}
