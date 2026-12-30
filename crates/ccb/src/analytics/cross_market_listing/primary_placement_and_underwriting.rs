//! Primary CB preemptive placement, IPO subscription buffers, inquiry bookbuilding, standby underwriting, and sponsor inventory analytics.

use super::super::CbAnalyticsContext;
use super::super::common::all_finite;
use super::listing_bridge;
use crate::errors::CbPricingError;
use crate::governance::{ExactRatio, inst_decimal};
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
    /// Assumed inclusive SSE carry cutoff in (0, 1]. Actual ranking requires the full book.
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

// Keep par per share exact until both the unit count and the board-lot minimum
// have been decided. Shenzhen and CIBM count complete 100-yuan units only.
pub(super) struct Placement {
    par_per_share: ExactRatio,
    unit_par: u128,
    cutoff: ExactRatio,
    min_shares_for_one_unit: u64,
}

fn placement_range() -> CbPricingError {
    CbPricingError::InvalidRequest("placement share or unit count exceeds supported range".into())
}

impl Placement {
    pub(super) fn new(
        shanghai: bool,
        issue_par: f64,
        shares: f64,
        cutoff: f64,
    ) -> Result<Self, CbPricingError> {
        let par_per_share = if issue_par.max(shares) >= u128::MAX as f64 {
            // Cancel common trailing zeros before reading very large integer totals.
            let (par, count) = (issue_par.to_string(), shares.to_string());
            let zeros = |v: &str| v.len() - v.trim_end_matches('0').len();
            let drop = zeros(&par).min(zeros(&count));
            let reduced = |v: &str| v[..v.len() - drop].parse().map_err(|_| placement_range());
            ExactRatio::new(reduced(&par)?, reduced(&count)?)?
        } else {
            let count = inst_decimal(shares)?;
            inst_decimal(issue_par)?.times(&ExactRatio::new(count.denominator, count.numerator)?)?
        };
        let (unit_par, cutoff) = if shanghai {
            (1_000, inst_decimal(cutoff)?)
        } else {
            (100, ExactRatio::integer(1))
        };
        let target = cutoff.times(&ExactRatio::integer(unit_par))?;
        let min_shares_for_one_unit = Self::minimum(&par_per_share, &target)?;
        Ok(Self {
            par_per_share,
            unit_par,
            cutoff,
            min_shares_for_one_unit,
        })
    }

    fn minimum(rate: &ExactRatio, par: &ExactRatio) -> Result<u64, CbPricingError> {
        let shares = par.times(&ExactRatio::new(rate.denominator, rate.numerator)?)?;
        u64::try_from(shares.numerator.div_ceil(shares.denominator)).map_err(|_| placement_range())
    }

    fn board_shares(shares: u64, board: usize) -> Result<usize, CbPricingError> {
        usize::try_from(shares)
            .ok()
            .and_then(|n| n.div_ceil(board).checked_mul(board))
            .ok_or_else(placement_range)
    }

    pub(super) fn shanghai_half_lot(&self) -> Result<usize, CbPricingError> {
        Self::board_shares(
            Self::minimum(&self.par_per_share, &ExactRatio::integer(500))?,
            100,
        )
    }

    pub(super) fn first_board_lot(
        mut self,
        board: usize,
        quoted_rate: f64,
    ) -> Result<(usize, PreemptivePlacementReport), CbPricingError> {
        let mut shares = Self::board_shares(self.min_shares_for_one_unit, board)?;
        if shares > board {
            // A quoted repeating rate can round below its exact boundary (e.g.
            // 500/1500). Honor only that representable quote, never its predecessor.
            let previous = shares - board;
            let boundary = self
                .cutoff
                .times(&ExactRatio::new(self.unit_par, previous as u128)?)?;
            let n = boundary.numerator as f64;
            let d = boundary.denominator as f64;
            if n as u128 == boundary.numerator
                && d as u128 == boundary.denominator
                && quoted_rate == n / d
            {
                self.par_per_share = boundary;
                self.min_shares_for_one_unit = previous as u64;
                shares = previous;
            }
        }
        Ok((shares, self.allocate(&ExactRatio::integer(shares as u128))?))
    }

    pub(super) fn allocate(
        &self,
        held: &ExactRatio,
    ) -> Result<PreemptivePlacementReport, CbPricingError> {
        let units = self
            .par_per_share
            .times(&ExactRatio::new(1, self.unit_par)?)?
            .times(held)?;
        let base_integer_units =
            u64::try_from(units.numerator / units.denominator).map_err(|_| placement_range())?;
        let fraction = ExactRatio::new(units.numerator % units.denominator, units.denominator)?;
        let fractional_carry_awarded = fraction.checked_cmp(&self.cutoff)?.is_ge();
        let allocated_units = base_integer_units
            .checked_add(u64::from(fractional_carry_awarded))
            .ok_or_else(placement_range)?;
        Ok(PreemptivePlacementReport {
            placement_par_per_share: self.par_per_share.numerator as f64
                / self.par_per_share.denominator as f64,
            placement_unit_par: self.unit_par as f64,
            theoretical_units: units.numerator as f64 / units.denominator as f64,
            base_integer_units,
            fractional_remainder: fraction.numerator as f64 / fraction.denominator as f64,
            fractional_carry_awarded,
            allocated_units,
            allocated_par_amount: (u128::from(allocated_units) * self.unit_par) as f64,
            min_shares_for_one_unit: self.min_shares_for_one_unit,
        })
    }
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
        || spec.investor_shares > spec.total_common_shares
        || !spec.sse_exact_carry_cutoff.is_finite()
        || spec.sse_exact_carry_cutoff <= 0.0
        || spec.sse_exact_carry_cutoff > 1.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "preemptive-placement inputs are outside their finite domain".into(),
        ));
    }
    Placement::new(
        spec.venue == crate::contract::Venue::Sse,
        spec.issue_par_amount,
        spec.total_common_shares,
        spec.sse_exact_carry_cutoff,
    )?
    .allocate(&inst_decimal(spec.investor_shares)?)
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
    /// Assumed inclusive SSE carry cutoff in (0, 1]. Actual ranking requires the full book.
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
    /// Capped by SSE/SZSE Day-1 [56.7, 157.3] RMB circuit-breaker range.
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
    let account_demand = spec
        .per_account_subscription_par
        .min(spec.online_total_subscription_par);
    let expected_winning_par_per_account =
        (account_demand * online_lottery_win_rate).min(online_pool_par_amount);
    let initial_parity_100 =
        ql_math::scaled_math::mul_ratio(100., spec.record_date_spot, spec.initial_conversion_price);
    let unconstrained_listing_price_100 =
        initial_parity_100 * (1.0 + spec.expected_listing_premium_rate);
    let first_day_capped_listing_price_100 = unconstrained_listing_price_100.clamp(56.7, 157.3);
    let listing_return = (first_day_capped_listing_price_100 - 100.) / 100.;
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
    /// Share of fully diluted equity obtained by converting the actual allocation.
    pub anti_dilution_ownership_preserved_pct: f64,
    pub repo_financed_amount: f64,
    pub self_funded_equity_cash: f64,
    pub lockup_financing_interest_cost: f64,
    pub lockup_accrued_coupon_income: f64,
    pub lockup_illiquidity_put_discount_100: f64,
    pub collar_hedge_net_cost_rmb: f64,
    pub unhedged_expected_net_profit_rmb: f64,
    pub collar_hedged_expected_net_profit_rmb: f64,
    /// Zero if no units were allotted.
    pub levered_return_on_self_funded_cash: f64,
    /// Par if no units were allotted.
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
    let anti_dilution_ownership_preserved_pct = (allocated_par_amount
        / spec.initial_conversion_price)
        / (spec.total_common_shares + new_shares);

    let repo_financed_amount = allocated_par_amount * spec.pledge_advance_rate;
    let self_funded_equity_cash = allocated_par_amount - repo_financed_amount;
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
    let (levered_return_on_self_funded_cash, breakeven_post_lockup_clean_price_100) =
        if allocated_par_amount == 0.0 {
            (0.0, 100.0)
        } else {
            (
                unhedged_expected_net_profit_rmb / self_funded_equity_cash,
                100.0
                    * (1.0
                        + (lockup_financing_interest_cost - lockup_accrued_coupon_income)
                            / allocated_par_amount),
            )
        };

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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbUnderwriterStandbyCommitmentSpec {
    pub total_cb_issue_amount_million_yuan: f64,
    pub existing_shareholder_placement_ratio: f64,
    pub public_lottery_forfeiture_rate_of_online_pool: f64,
    /// Additional share of the total issue, excluding online forfeitures.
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

// Institutional and online shortfalls draw from the same unplaced pool.
// Compare quoted decimal shares before rounding near the capacity boundary.
fn standby_fits(placed: f64, forfeited: f64, direct: f64) -> bool {
    let available = (1. - placed) * (1. - forfeited);
    if (available - direct).abs() > 2. * f64::EPSILON {
        return direct < available;
    }
    let exact = || -> Result<bool, CbPricingError> {
        let one = ExactRatio::integer(1);
        let room = one
            .minus(&inst_decimal(placed)?)?
            .times(&one.minus(&inst_decimal(forfeited)?)?)?;
        Ok(inst_decimal(direct)?.checked_cmp(&room)?.is_le())
    };
    exact().unwrap_or(direct <= available)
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
        || !standby_fits(
            spec.existing_shareholder_placement_ratio,
            spec.public_lottery_forfeiture_rate_of_online_pool,
            spec.direct_institutional_underwriting_shortfall_ratio,
        )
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
        .min(online_public_pool_share_ratio);
    let triggers_30pct_regulatory_issuance_abort_warning =
        total_underwriter_standby_takeup_ratio >= spec.regulatory_abort_underwriting_cap_ratio;
    let underwriter_standby_par_inventory_million_yuan =
        spec.total_cb_issue_amount_million_yuan * total_underwriter_standby_takeup_ratio;
    let gross_underwriting_fee_revenue_million_yuan =
        spec.total_cb_issue_amount_million_yuan * spec.underwriting_and_sponsorship_fee_rate;
    let fee_cushion_per_100_standby_par = if total_underwriter_standby_takeup_ratio > 0.0 {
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
        let bridge = listing_bridge(ctx)?;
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
    /// Expected allocation before the issuance-abort test.
    pub household_expected_won_lots: f64,
    /// Listing profit is zero if the bonds are never issued.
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
    let household_matrix_at_least_one_lot_probability =
        -((-single_full_account_winning_probability).ln_1p()
            * spec.household_matrix_account_count as f64)
            .exp_m1();
    let household_orders = (spec.household_matrix_account_count as f64 * 1000.)
        .min(total_online_valid_subscription_lots);
    let household_expected_won_lots =
        (household_orders * per_lot_winning_rate).min(online_public_pool_lots);
    let forfeited_share_of_total_issue =
        spec.retail_forfeiture_rate_of_online_pool * (1.0 - spec.shareholder_placement_ratio);
    let is_issuance_aborted_by_30pct_forfeiture = forfeited_share_of_total_issue >= 0.30;
    let (
        household_expected_listing_profit_cny,
        underwriter_standby_absorbed_cny,
        underwriter_net_fee_and_standby_pnl_cny,
    ) = if is_issuance_aborted_by_30pct_forfeiture {
        (0.0, 0.0, 0.0)
    } else {
        let gain_per_100 = spec.expected_listing_clean_price - 100.0;
        let standby = spec.retail_forfeiture_rate_of_online_pool * online_public_pool_cny;
        let pnl = spec.underwriting_fee_rate_of_total_issue * spec.total_issue_size_cny
            + standby * (gain_per_100 / 100.0);
        (
            household_expected_won_lots * 10.0 * gain_per_100,
            standby,
            pnl,
        )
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
        let bridge = listing_bridge(ctx)?;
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
        let bridge = listing_bridge(ctx)?;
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
        let bridge = listing_bridge(ctx)?;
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
        let bridge = listing_bridge(ctx)?;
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
        let bridge = listing_bridge(ctx)?;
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
        let bridge = listing_bridge(ctx)?;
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
