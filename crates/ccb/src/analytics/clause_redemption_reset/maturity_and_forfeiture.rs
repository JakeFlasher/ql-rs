//! Maturity-wall conversion facilitation, final-year redemption vs conversion sprints, issuer endgame coverage, maturity quote/YTP crossover, step-up tax YTM, and primary/forced-call/orphan forfeiture analytics.

use crate::analytics::CbAnalyticsContext;
use crate::analytics::common::{all_finite, barrier_probabilities, validated_bridge};
use ql_ad::ScaledJetCoeff;
use ql_math::scaled_math::{log_ratio, mul_ratio};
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
        let bridge = validated_bridge(ctx)?;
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
    let current_parity_100 = mul_ratio(
        100.0,
        spec.current_spot_price,
        spec.current_conversion_price,
    );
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
    let upper = |target| {
        let distance = log_ratio(target, spec.current_spot_price);
        barrier_probabilities(distance, -mu, spec.equity_volatility, spec.remaining_years)
    };
    let (_, unreset_conversion_probability, unreset_survival) =
        upper(current_target_conversion_spot)?;
    let (_, post_reset_conversion_probability, post_reset_survival) =
        upper(post_reset_target_conversion_spot)?;
    // Subtract the smaller probabilities, before converting to cash.
    let reset_conversion_probability_uplift =
        if unreset_conversion_probability > post_reset_survival {
            unreset_survival - post_reset_survival
        } else {
            post_reset_conversion_probability - unreset_conversion_probability
        }
        .max(0.);
    let expected_cash_outflow_unreset_rmb = full_maturity_redemption_cash_rmb * unreset_survival;
    let expected_cash_outflow_post_reset_rmb =
        full_maturity_redemption_cash_rmb * post_reset_survival;
    let savings_factor = -(-spec.issuer_refinancing_spread * spec.remaining_years).exp_m1();
    let expected_reset_liquidity_savings_rmb = (ScaledJetCoeff::from_log_product(
        savings_factor,
        -spec.risk_free_rate * spec.remaining_years,
    ) * reset_conversion_probability_uplift
        * full_maturity_redemption_cash_rmb)
        .to_f64();
    let post_reset_liquidity_coverage_ratio = if expected_cash_outflow_post_reset_rmb == 0. {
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

/// Continuously compounded yield in the existing [-15%, 35%] bracket.
/// The stated redemption includes the final coupon, which is taxed once.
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
        spec.stated_maturity_redemption_with_final_coupon_100 - (100.0 + final_coupon);
    let pre_tax_total_maturity_payout_100 = spec.stated_maturity_redemption_with_final_coupon_100;
    let maturity_redemption_tax_drag_100 = final_coupon * spec.coupon_interest_tax_rate
        + pure_compensatory_bonus_ex_final_coupon_100 * spec.redemption_compensation_tax_rate
        + (100.0 - spec.current_dirty_price_100).max(0.0) * spec.secondary_capital_gains_tax_rate;
    let after_tax_total_maturity_payout_100 =
        pre_tax_total_maturity_payout_100 - maturity_redemption_tax_drag_100;
    let price = spec.current_dirty_price_100;
    let times = &spec.remaining_step_up_coupon_times_years;
    let coupons = &spec.remaining_step_up_coupons_per_100[..n - 1];
    let maturity = times[n - 1];
    let w = ScaledJetCoeff::from_f64;
    let solve_change = |base: f64, payout: f64, net_fraction: f64, gap: ScaledJetCoeff| {
        if gap.is_zero() {
            return Ok(0.);
        }
        let residual = |shift: f64| {
            let change = |t: f64| {
                let x: f64 = -shift * t;
                let delta = if x < -0.5 {
                    w(x.exp()) - w(1.)
                } else {
                    w(x.exp_m1())
                };
                delta * (-base * t).exp()
            };
            let mut pv = gap + w(payout) * change(maturity);
            for (&c, &t) in coupons.iter().zip(times) {
                pv = pv + w(c) * net_fraction * change(t);
            }
            pv.to_f64()
        };
        ql_math::brent_solve(residual, -0.15 - base, 0.35 - base, 0., 80).or_else(|_| {
            // Preserve a quote generated exactly at a bracket endpoint in
            // the caller's cashflow order, even if its rounded PV is outside.
            let bound = if gap.to_f64() > 0. { 0.35 } else { -0.15 };
            let early = coupons
                .iter()
                .zip(times)
                .map(|(&c, &t)| c * net_fraction * (-bound * t).exp())
                .sum::<f64>();
            if early + payout * (-bound * maturity).exp() == price {
                Ok(bound - base)
            } else {
                Err(crate::errors::CcbError::InvalidRequest(
                    "current dirty price is outside the YTM bisection bracket".into(),
                ))
            }
        })
    };
    // PV(y) - price = PV(0) - price + sum C_i expm1(-y t_i).
    let gap = coupons
        .iter()
        .fold(w(pre_tax_total_maturity_payout_100 - price), |s, &c| {
            s + w(c)
        });
    let pre_tax_yield_to_maturity = solve_change(0., pre_tax_total_maturity_payout_100, 1., gap)?;
    // At the pre-tax yield the remaining deficit is exactly PV(tax).
    // Solve the yield change itself, including when both yields round alike.
    let discount = |t: f64| (-pre_tax_yield_to_maturity * t).exp();
    let tax_pv = coupons.iter().zip(times).fold(
        w(maturity_redemption_tax_drag_100) * discount(maturity),
        |s, (&c, &t)| s + w(c) * spec.coupon_interest_tax_rate * discount(t),
    );
    let shift = solve_change(
        pre_tax_yield_to_maturity,
        after_tax_total_maturity_payout_100,
        1. - spec.coupon_interest_tax_rate,
        -tax_pv,
    )?;
    let after_tax_hold_to_maturity_ytm = pre_tax_yield_to_maturity + shift;
    let tax_drag_ytm_bps = -10_000.0 * shift;
    let breakeven_pre_redemption_secondary_exit_price_100 = if after_tax_total_maturity_payout_100
        <= spec.current_dirty_price_100
        || spec.secondary_capital_gains_tax_rate == 0.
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
        validated_bridge(ctx)?;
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

    let conversion_parity_100 = mul_ratio(100.0, spec.stock_spot_price, spec.conversion_price);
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
        dormant_redeemed_principal_million_cny / spec.conversion_price;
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
        let bridge = validated_bridge(ctx)?;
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
    let annualized = |payout| {
        (log_ratio(payout, spec.cb_market_dirty_price_per_100) / spec.remaining_years_to_maturity)
            .exp_m1()
    };
    let institutional_annualized_maturity_yield_rate =
        annualized(institutional_pre_tax_maturity_proceeds_per_100);
    let retail_annualized_after_tax_maturity_yield_rate =
        annualized(retail_after_tax_maturity_proceeds_per_100);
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

// Compare quoted decimal fractions near 30%, before converting to par
// amounts. The same issue composition must give the same threshold result.
fn absorption_share(placed: f64, subscribed: f64, unpaid: f64) -> (f64, bool) {
    use crate::governance::{ExactRatio, inst_decimal};
    let exact = || -> Result<_, crate::errors::CbPricingError> {
        let one = ExactRatio::integer(1);
        let paid = inst_decimal(subscribed)?.times(&one.minus(&inst_decimal(unpaid)?)?)?;
        let residual = one
            .minus(&inst_decimal(placed)?)?
            .times(&one.minus(&paid)?)?;
        Ok((
            residual.numerator as f64 / residual.denominator as f64,
            residual.checked_cmp(&ExactRatio::new(3, 10)?)?.is_gt(),
        ))
    };
    exact().unwrap_or_else(|_| {
        let share = (1. - placed) * (1. - subscribed + subscribed * unpaid);
        (share, share > 0.30)
    })
}

/// Project the economics of completing the issue, including the fee and
/// inventory P&L even when the strict 30% suspension indicator is set.
/// This scenario flag does not determine the issuer's actual decision.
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
    let (
        underwriter_absorption_to_total_issue_ratio,
        is_issuance_aborted_above_30pct_underwriting_cap,
    ) = absorption_share(
        spec.shareholder_priority_placement_fraction,
        spec.valid_public_subscription_multiple.min(1.),
        spec.unpaid_lottery_forfeiture_rate,
    );
    let underwriter_absorbed_par_million_yuan =
        spec.total_issue_par_million_yuan * underwriter_absorption_to_total_issue_ratio;
    let underwriting_fee_million_yuan =
        spec.total_issue_par_million_yuan * spec.underwriting_fee_rate;
    let mark_to_market_on_absorbed_million = underwriter_absorbed_par_million_yuan
        * ((spec.expected_first_day_listing_price_yuan - 100.0) / 100.0);
    let underwriter_net_pnl_million_yuan =
        underwriting_fee_million_yuan + mark_to_market_on_absorbed_million;
    let breakeven_listing_price_for_underwriter_yuan =
        if underwriter_absorbed_par_million_yuan > underwriting_fee_million_yuan {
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
        let bridge = validated_bridge(ctx)?;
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
    let yield_at = |payout: f64, years: f64| {
        let price = spec.current_cb_dirty_price_per_100;
        // Keep the quoted ratio convention, centering the difference near par.
        let growth = if (payout - price).abs() <= price * 1e-4 {
            log_ratio(payout, price)
        } else {
            (payout / price).ln()
        };
        growth / years
    };
    let pre_tax_continuous_ytm = yield_at(
        total_pre_tax_maturity_payout_per_100,
        spec.remaining_years_to_maturity,
    );
    let after_tax_continuous_ytm = yield_at(
        net_after_tax_maturity_payout_per_100,
        spec.remaining_years_to_maturity,
    );
    let net_after_tax_put_payout_per_100 = spec.put_clean_price_per_100
        + spec.current_year_accrued_coupon_at_put_per_100
            * (1.0 - spec.investor_redemption_tax_rate);
    let after_tax_continuous_ytp = yield_at(
        net_after_tax_put_payout_per_100,
        spec.remaining_years_to_put_window,
    );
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
        validated_bridge(ctx)?;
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
