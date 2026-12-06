//! Contingent-convertible (CoCo) valuation, bank CET1 capital replenishment, P/B floor traps, and Tier-1 capital holding analytics.

use super::super::common::all_finite;
use super::super::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use ql_ad::{Dual, Real};
use ql_math::brent_solve;
use serde::{Deserialize, Serialize};

/// Loss-absorption mechanism used by a contingent convertible bond.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum CocoLossAbsorptionMechanism {
    EquityConversion { conversion_price: f64 },
    PrincipalWriteDown { write_down_fraction: f64 },
}

/// Market and contractual inputs for a De Spiegeleer--Schoutens CoCo.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CocoBondSpec {
    pub par_amount: f64,
    pub maturity_years: f64,
    pub spot: f64,
    pub trigger_spot: f64,
    pub volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub coupon_schedule: Vec<(f64, f64)>,
    pub mechanism: CocoLossAbsorptionMechanism,
}

/// Present-value decomposition and sensitivities for a CoCo.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct CocoValuationReport {
    pub straight_bond_pv: f64,
    pub down_and_in_conversion_or_writedown_pv: f64,
    pub cancelled_coupons_pv: f64,
    pub total_price: f64,
    pub risk_neutral_trigger_probability: f64,
    pub implied_coco_yield: f64,
    pub implied_coco_spread: f64,
    pub delta: f64,
}

fn coco_hit_probability<T: Real>(
    spot: T,
    trigger_spot: T,
    volatility: T,
    maturity_years: f64,
    lambda: f64,
) -> T {
    let sqrt_t = maturity_years.sqrt();
    let sigma_sqrt_t = volatility * sqrt_t;
    let x1 = (spot / trigger_spot).ln() / sigma_sqrt_t + T::from_f64(1.0 + lambda) * sigma_sqrt_t;
    let y1 = (trigger_spot / spot).ln() / sigma_sqrt_t + T::from_f64(1.0 + lambda) * sigma_sqrt_t;
    let ratio = trigger_spot / spot;
    (-x1 + sigma_sqrt_t).norm_cdf() + ratio.powf(2.0 * lambda) * (y1 - sigma_sqrt_t).norm_cdf()
}

fn coco_di_cash<T: Real>(
    spot: T,
    trigger_spot: T,
    volatility: T,
    risk_free_rate: T,
    maturity_years: f64,
    lambda: f64,
) -> T {
    (-(risk_free_rate * maturity_years)).exp()
        * coco_hit_probability(spot, trigger_spot, volatility, maturity_years, lambda)
}

fn coco_di_asset<T: Real>(
    spot: T,
    trigger_spot: T,
    volatility: T,
    dividend_yield: T,
    maturity_years: f64,
    lambda: f64,
) -> T {
    let sqrt_t = maturity_years.sqrt();
    let sigma_sqrt_t = volatility * sqrt_t;
    let x1 = (spot / trigger_spot).ln() / sigma_sqrt_t + T::from_f64(1.0 + lambda) * sigma_sqrt_t;
    let y1 = (trigger_spot / spot).ln() / sigma_sqrt_t + T::from_f64(1.0 + lambda) * sigma_sqrt_t;
    let ratio = trigger_spot / spot;
    spot * (-(dividend_yield * maturity_years)).exp()
        * ((-x1).norm_cdf() + ratio.powf(2.0 * lambda + 2.0) * y1.norm_cdf())
}

fn coco_total_price<T: Real>(spec: &CocoBondSpec, spot: T) -> T {
    let rate = T::from_f64(spec.risk_free_rate);
    let dividend = T::from_f64(spec.dividend_yield);
    let volatility = T::from_f64(spec.volatility);
    let lambda =
        (spec.risk_free_rate - spec.dividend_yield - 0.5 * spec.volatility * spec.volatility)
            / (spec.volatility * spec.volatility);
    let straight_bond = T::from_f64(spec.par_amount) * (-(rate * spec.maturity_years)).exp()
        + spec
            .coupon_schedule
            .iter()
            .copied()
            .fold(T::zero(), |sum, (time, amount)| {
                sum + T::from_f64(amount) * (-(rate * time)).exp()
            });
    let cancelled_coupons =
        spec.coupon_schedule
            .iter()
            .copied()
            .fold(T::zero(), |sum, (time, amount)| {
                sum + T::from_f64(amount)
                    * coco_di_cash(
                        spot,
                        T::from_f64(spec.trigger_spot),
                        volatility,
                        rate,
                        time,
                        lambda,
                    )
            });
    let maturity_cash = coco_di_cash(
        spot,
        T::from_f64(spec.trigger_spot),
        volatility,
        rate,
        spec.maturity_years,
        lambda,
    );
    let adjustment = match spec.mechanism {
        CocoLossAbsorptionMechanism::EquityConversion { conversion_price } => {
            T::from_f64(spec.par_amount / conversion_price)
                * coco_di_asset(
                    spot,
                    T::from_f64(spec.trigger_spot),
                    volatility,
                    dividend,
                    spec.maturity_years,
                    lambda,
                )
                - T::from_f64(spec.par_amount) * maturity_cash
        }
        CocoLossAbsorptionMechanism::PrincipalWriteDown {
            write_down_fraction,
        } => -T::from_f64(write_down_fraction * spec.par_amount) * maturity_cash,
    };
    straight_bond + adjustment - cancelled_coupons
}

/// Price a De Spiegeleer--Schoutens contingent convertible bond.
pub fn price_coco_de_spiegeleer_schoutens(
    spec: &CocoBondSpec,
) -> Result<CocoValuationReport, crate::errors::CbPricingError> {
    if !spec.par_amount.is_finite()
        || spec.par_amount <= 0.0
        || !spec.maturity_years.is_finite()
        || spec.maturity_years <= 0.0
        || !spec.spot.is_finite()
        || spec.spot <= 0.0
        || !spec.trigger_spot.is_finite()
        || spec.trigger_spot <= 0.0
        || spec.trigger_spot >= spec.spot
        || !spec.volatility.is_finite()
        || spec.volatility <= 0.0
        || !spec.risk_free_rate.is_finite()
        || !spec.dividend_yield.is_finite()
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "CoCo market inputs are outside their finite domain".into(),
        ));
    }
    if spec.coupon_schedule.iter().any(|(time, amount)| {
        !time.is_finite()
            || *time <= 0.0
            || *time > spec.maturity_years
            || !amount.is_finite()
            || *amount < 0.0
    }) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "CoCo coupon schedule is invalid".into(),
        ));
    }
    match spec.mechanism {
        CocoLossAbsorptionMechanism::EquityConversion { conversion_price }
            if !conversion_price.is_finite() || conversion_price <= 0.0 =>
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "CoCo conversion price must be finite and positive".into(),
            ));
        }
        CocoLossAbsorptionMechanism::PrincipalWriteDown {
            write_down_fraction,
        } if !write_down_fraction.is_finite()
            || write_down_fraction <= 0.0
            || write_down_fraction > 1.0 =>
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "CoCo write-down fraction must lie in (0, 1]".into(),
            ));
        }
        _ => {}
    }

    let lambda =
        (spec.risk_free_rate - spec.dividend_yield - 0.5 * spec.volatility * spec.volatility)
            / (spec.volatility * spec.volatility);
    let rate = spec.risk_free_rate;
    let straight_bond_pv = spec.par_amount * (-rate * spec.maturity_years).exp()
        + spec
            .coupon_schedule
            .iter()
            .copied()
            .map(|(time, amount)| amount * (-rate * time).exp())
            .sum::<f64>();
    let cancelled_coupons_pv = spec
        .coupon_schedule
        .iter()
        .copied()
        .map(|(time, amount)| {
            amount
                * coco_di_cash::<f64>(
                    spec.spot,
                    spec.trigger_spot,
                    spec.volatility,
                    spec.risk_free_rate,
                    time,
                    lambda,
                )
        })
        .sum::<f64>();
    let maturity_cash = coco_di_cash::<f64>(
        spec.spot,
        spec.trigger_spot,
        spec.volatility,
        spec.risk_free_rate,
        spec.maturity_years,
        lambda,
    );
    let down_and_in_conversion_or_writedown_pv = match spec.mechanism {
        CocoLossAbsorptionMechanism::EquityConversion { conversion_price } => {
            (spec.par_amount / conversion_price)
                * coco_di_asset::<f64>(
                    spec.spot,
                    spec.trigger_spot,
                    spec.volatility,
                    spec.dividend_yield,
                    spec.maturity_years,
                    lambda,
                )
                - spec.par_amount * maturity_cash
        }
        CocoLossAbsorptionMechanism::PrincipalWriteDown {
            write_down_fraction,
        } => -write_down_fraction * spec.par_amount * maturity_cash,
    };
    let total_price =
        straight_bond_pv + down_and_in_conversion_or_writedown_pv - cancelled_coupons_pv;
    let trigger_probability = coco_hit_probability::<f64>(
        spec.spot,
        spec.trigger_spot,
        spec.volatility,
        spec.maturity_years,
        lambda,
    )
    .clamp(0.0, 1.0);
    let mut objective = |yield_rate: f64| {
        spec.par_amount * (-yield_rate * spec.maturity_years).exp()
            + spec
                .coupon_schedule
                .iter()
                .copied()
                .map(|(time, amount)| amount * (-yield_rate * time).exp())
                .sum::<f64>()
            - total_price
    };
    let implied_coco_yield = brent_solve(&mut objective, -0.5, 5.0, 1e-13, 300)
        .map_err(|error| crate::errors::CbPricingError::Solver(error.to_string()))?;
    let spot_ad = Dual::<1>::variable(spec.spot, 0);
    let value_spot = coco_total_price(spec, spot_ad);
    if !total_price.is_finite()
        || !straight_bond_pv.is_finite()
        || !down_and_in_conversion_or_writedown_pv.is_finite()
        || !cancelled_coupons_pv.is_finite()
        || !(implied_coco_yield - spec.risk_free_rate).is_finite()
        || !trigger_probability.is_finite()
        || !implied_coco_yield.is_finite()
        || !value_spot.d[0].is_finite()
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(CocoValuationReport {
        straight_bond_pv,
        down_and_in_conversion_or_writedown_pv,
        cancelled_coupons_pv,
        total_price,
        risk_neutral_trigger_probability: trigger_probability,
        implied_coco_yield,
        implied_coco_spread: implied_coco_yield - spec.risk_free_rate,
        delta: value_spot.d[0],
    })
}

/// Inputs for a bank convertible-bond dividend conversion and CET1 analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BankCbCapitalConversionSpec {
    pub current_spot_price: f64,
    pub current_conversion_price: f64,
    pub audited_bps_floor: f64,
    pub annual_cash_dividend_per_share: f64,
    pub remaining_dividend_events: usize,
    pub soft_call_trigger_ratio: f64,
    pub outstanding_cb_par_billion_cny: f64,
    pub current_cet1_capital_billion_cny: f64,
    pub risk_weighted_assets_billion_cny: f64,
    pub regulatory_cet1_target_ratio: f64,
    pub strategic_shareholder_commitment_fraction: f64,
    pub total_shares_outstanding_billion: f64,
}

impl BankCbCapitalConversionSpec {
    /// Bridge spot, conversion price and remaining years (at most 15 dividend
    /// events). Book value, dividends, call trigger, issuer-wide capital, issue
    /// size, shares and shareholder commitment are illustrative assumptions,
    /// not audited bank data or a conversion-eligibility determination.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_conversion_price = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            current_spot_price: ctx.market.spot,
            current_conversion_price,
            audited_bps_floor: current_conversion_price * 0.90,
            annual_cash_dividend_per_share: current_conversion_price * 0.02,
            remaining_dividend_events: bridge.remaining_maturity_years.ceil().min(15.0) as usize,
            soft_call_trigger_ratio: 1.30,
            outstanding_cb_par_billion_cny: 1.0,
            current_cet1_capital_billion_cny: 90.0,
            risk_weighted_assets_billion_cny: 1_000.0,
            regulatory_cet1_target_ratio: 0.105,
            strategic_shareholder_commitment_fraction: 0.30,
            total_shares_outstanding_billion: 10.0,
        };
        evaluate_bank_cb_cet1_capital_conversion(&spec)?;
        Ok(spec)
    }
}

/// Dividend-reset, soft-call, CET1, and dilution outputs for a bank
/// convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BankCbCapitalConversionReport {
    pub current_pb_ratio: f64,
    pub voluntary_downward_reset_allowed: bool,
    pub max_voluntary_reset_conversion_price: f64,
    pub post_dividend_passive_conversion_price: f64,
    pub initial_soft_call_trigger_stock_price: f64,
    pub post_dividend_soft_call_trigger_stock_price: f64,
    pub required_stock_appreciation_for_soft_call: f64,
    pub current_cet1_ratio: f64,
    pub full_conversion_cet1_ratio: f64,
    pub full_conversion_cet1_uplift_bps: f64,
    pub strategic_conversion_cet1_ratio: f64,
    pub required_converted_par_for_cet1_target_billion_cny: f64,
    pub full_conversion_eps_dilution_rate: f64,
}

/// Evaluate dividend-induced conversion-price reductions and CET1 conversion
/// capacity for a bank convertible bond.
pub fn evaluate_bank_cb_cet1_capital_conversion(
    spec: &BankCbCapitalConversionSpec,
) -> Result<BankCbCapitalConversionReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.current_spot_price,
        spec.current_conversion_price,
        spec.audited_bps_floor,
        spec.annual_cash_dividend_per_share,
        spec.soft_call_trigger_ratio,
        spec.outstanding_cb_par_billion_cny,
        spec.current_cet1_capital_billion_cny,
        spec.risk_weighted_assets_billion_cny,
        spec.regulatory_cet1_target_ratio,
        spec.strategic_shareholder_commitment_fraction,
        spec.total_shares_outstanding_billion,
    ];
    let cumulative_dividends =
        spec.remaining_dividend_events as f64 * spec.annual_cash_dividend_per_share;
    if !all_finite(&finite_inputs)
        || spec.current_spot_price <= 0.0
        || spec.current_conversion_price <= 0.0
        || spec.audited_bps_floor <= 0.0
        || spec.annual_cash_dividend_per_share < 0.0
        || spec.remaining_dividend_events > 15
        || spec.soft_call_trigger_ratio <= 1.0
        || spec.soft_call_trigger_ratio > 2.0
        || spec.outstanding_cb_par_billion_cny <= 0.0
        || spec.current_cet1_capital_billion_cny <= 0.0
        || spec.risk_weighted_assets_billion_cny <= 0.0
        || !(0.04..0.30).contains(&spec.regulatory_cet1_target_ratio)
        || !(0.0..=1.0).contains(&spec.strategic_shareholder_commitment_fraction)
        || spec.total_shares_outstanding_billion <= 0.0
        || !cumulative_dividends.is_finite()
        || spec.current_conversion_price - cumulative_dividends <= 0.05
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "bank conversion inputs must be finite and satisfy their domain constraints".into(),
        ));
    }

    let current_pb_ratio = spec.current_spot_price / spec.audited_bps_floor;
    let voluntary_downward_reset_allowed = spec.current_conversion_price > spec.audited_bps_floor;
    let max_voluntary_reset_conversion_price = if voluntary_downward_reset_allowed {
        spec.audited_bps_floor
    } else {
        spec.current_conversion_price
    };
    let post_dividend_passive_conversion_price =
        spec.current_conversion_price - cumulative_dividends;
    let initial_soft_call_trigger_stock_price =
        spec.current_conversion_price * spec.soft_call_trigger_ratio;
    let post_dividend_soft_call_trigger_stock_price =
        post_dividend_passive_conversion_price * spec.soft_call_trigger_ratio;
    let required_stock_appreciation_for_soft_call =
        (post_dividend_soft_call_trigger_stock_price / spec.current_spot_price - 1.0).max(0.0);

    let current_cet1_ratio =
        spec.current_cet1_capital_billion_cny / spec.risk_weighted_assets_billion_cny;
    let full_conversion_cet1_ratio = (spec.current_cet1_capital_billion_cny
        + spec.outstanding_cb_par_billion_cny)
        / spec.risk_weighted_assets_billion_cny;
    let full_conversion_cet1_uplift_bps =
        (full_conversion_cet1_ratio - current_cet1_ratio) * 10_000.0;
    let strategic_conversion_cet1_ratio = (spec.current_cet1_capital_billion_cny
        + spec.strategic_shareholder_commitment_fraction * spec.outstanding_cb_par_billion_cny)
        / spec.risk_weighted_assets_billion_cny;
    let required_converted_par_for_cet1_target_billion_cny = (spec.regulatory_cet1_target_ratio
        * spec.risk_weighted_assets_billion_cny
        - spec.current_cet1_capital_billion_cny)
        .clamp(0.0, spec.outstanding_cb_par_billion_cny);
    let new_shares_billion =
        spec.outstanding_cb_par_billion_cny / post_dividend_passive_conversion_price;
    let full_conversion_eps_dilution_rate =
        new_shares_billion / (spec.total_shares_outstanding_billion + new_shares_billion);

    let report = BankCbCapitalConversionReport {
        current_pb_ratio,
        voluntary_downward_reset_allowed,
        max_voluntary_reset_conversion_price,
        post_dividend_passive_conversion_price,
        initial_soft_call_trigger_stock_price,
        post_dividend_soft_call_trigger_stock_price,
        required_stock_appreciation_for_soft_call,
        current_cet1_ratio,
        full_conversion_cet1_ratio,
        full_conversion_cet1_uplift_bps,
        strategic_conversion_cet1_ratio,
        required_converted_par_for_cet1_target_billion_cny,
        full_conversion_eps_dilution_rate,
    };
    if [
        report.current_pb_ratio,
        report.max_voluntary_reset_conversion_price,
        report.post_dividend_passive_conversion_price,
        report.initial_soft_call_trigger_stock_price,
        report.post_dividend_soft_call_trigger_stock_price,
        report.required_stock_appreciation_for_soft_call,
        report.current_cet1_ratio,
        report.full_conversion_cet1_ratio,
        report.full_conversion_cet1_uplift_bps,
        report.strategic_conversion_cet1_ratio,
        report.required_converted_par_for_cet1_target_billion_cny,
        report.full_conversion_eps_dilution_rate,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "bank conversion result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankCet1CapitalConversionGameSpec {
    pub current_stock_price_yuan: f64,
    pub audited_bps_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub annual_cash_dividend_per_share_yuan: f64,
    pub remaining_dividend_cycles_to_maturity: usize,
    pub outstanding_cb_par_billion_yuan: f64,
    pub bank_risk_weighted_assets_billion_yuan: f64,
    pub pre_conversion_cet1_ratio: f64,
    pub strategic_shareholder_committed_conversion_fraction: f64,
    pub soft_call_trigger_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankCet1CapitalConversionGameReport {
    pub current_price_to_book_pb_ratio: f64,
    pub is_downward_reset_blocked_or_capped_by_bps: bool,
    pub terminal_dividend_adjusted_conversion_price_yuan: f64,
    pub terminal_soft_call_trigger_stock_price_yuan: f64,
    pub required_stock_appreciation_to_trigger_soft_call: f64,
    pub full_conversion_cet1_uplift_bps: f64,
    pub post_full_conversion_cet1_ratio: f64,
    pub guaranteed_strategic_cet1_uplift_bps: f64,
}

pub fn evaluate_cb_bank_cet1_capital_replenishment_and_pb_floor_trap(
    spec: &CbBankCet1CapitalConversionGameSpec,
) -> Result<CbBankCet1CapitalConversionGameReport, crate::errors::CcbError> {
    let valid = [
        spec.current_stock_price_yuan,
        spec.audited_bps_yuan,
        spec.current_conversion_price_yuan,
        spec.annual_cash_dividend_per_share_yuan,
        spec.outstanding_cb_par_billion_yuan,
        spec.bank_risk_weighted_assets_billion_yuan,
        spec.pre_conversion_cet1_ratio,
        spec.strategic_shareholder_committed_conversion_fraction,
        spec.soft_call_trigger_ratio,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=200.0).contains(&spec.current_stock_price_yuan)
        && (1.0..=200.0).contains(&spec.audited_bps_yuan)
        && (1.0..=200.0).contains(&spec.current_conversion_price_yuan)
        && (0.0..=20.0).contains(&spec.annual_cash_dividend_per_share_yuan)
        && spec.remaining_dividend_cycles_to_maturity <= 6
        && spec.annual_cash_dividend_per_share_yuan
            * (spec.remaining_dividend_cycles_to_maturity as f64)
            < 0.70 * spec.current_conversion_price_yuan
        && (0.5..=100.0).contains(&spec.outstanding_cb_par_billion_yuan)
        && (50.0..=50_000.0).contains(&spec.bank_risk_weighted_assets_billion_yuan)
        && (0.06..=0.20).contains(&spec.pre_conversion_cet1_ratio)
        && (0.0..=1.0).contains(&spec.strategic_shareholder_committed_conversion_fraction)
        && (1.20..=1.35).contains(&spec.soft_call_trigger_ratio);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bank CET1 capital conversion game input is invalid".into(),
        ));
    }

    let current_price_to_book_pb_ratio = spec.current_stock_price_yuan / spec.audited_bps_yuan;
    let is_downward_reset_blocked_or_capped_by_bps =
        spec.audited_bps_yuan >= spec.current_stock_price_yuan;
    let cumulative_dividends = spec.annual_cash_dividend_per_share_yuan
        * (spec.remaining_dividend_cycles_to_maturity as f64);
    let terminal_dividend_adjusted_conversion_price_yuan =
        (spec.current_conversion_price_yuan - cumulative_dividends).max(1.0);
    let terminal_soft_call_trigger_stock_price_yuan =
        spec.soft_call_trigger_ratio * terminal_dividend_adjusted_conversion_price_yuan;
    let required_stock_appreciation_to_trigger_soft_call =
        ((terminal_soft_call_trigger_stock_price_yuan - spec.current_stock_price_yuan)
            / spec.current_stock_price_yuan)
            .max(0.0);
    let full_conversion_cet1_uplift_bps = 10_000.0
        * (spec.outstanding_cb_par_billion_yuan / spec.bank_risk_weighted_assets_billion_yuan);
    let post_full_conversion_cet1_ratio = spec.pre_conversion_cet1_ratio
        + (spec.outstanding_cb_par_billion_yuan / spec.bank_risk_weighted_assets_billion_yuan);
    let guaranteed_strategic_cet1_uplift_bps =
        full_conversion_cet1_uplift_bps * spec.strategic_shareholder_committed_conversion_fraction;
    let report = CbBankCet1CapitalConversionGameReport {
        current_price_to_book_pb_ratio,
        is_downward_reset_blocked_or_capped_by_bps,
        terminal_dividend_adjusted_conversion_price_yuan,
        terminal_soft_call_trigger_stock_price_yuan,
        required_stock_appreciation_to_trigger_soft_call,
        full_conversion_cet1_uplift_bps,
        post_full_conversion_cet1_ratio,
        guaranteed_strategic_cet1_uplift_bps,
    };
    let numeric_fields = [
        report.current_price_to_book_pb_ratio,
        report.terminal_dividend_adjusted_conversion_price_yuan,
        report.terminal_soft_call_trigger_stock_price_yuan,
        report.required_stock_appreciation_to_trigger_soft_call,
        report.full_conversion_cet1_uplift_bps,
        report.post_full_conversion_cet1_ratio,
        report.guaranteed_strategic_cet1_uplift_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bank CET1 capital conversion game result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a bank convertible-bond conversion and capital-replenishment
/// walk-down analysis.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankCet1CapitalConversionSpec {
    pub current_conversion_price_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub audited_bps_yuan: f64,
    pub expected_annual_cash_dividend_per_share_yuan: f64,
    pub remaining_dividend_cycles: usize,
    pub soft_call_trigger_ratio: f64,
    pub outstanding_cb_par_billion_yuan: f64,
    pub risk_weighted_assets_billion_yuan: f64,
    pub current_cet1_ratio: f64,
    pub target_conversion_completion_fraction: f64,
}

impl CbBankCet1CapitalConversionSpec {
    /// Construct bank-CB capital-conversion inputs from the resolved
    /// contract/market context while preserving the live conversion terms.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        audited_bps_yuan: f64,
        expected_annual_cash_dividend_per_share_yuan: f64,
        remaining_dividend_cycles: usize,
        soft_call_trigger_ratio: f64,
        outstanding_cb_par_billion_yuan: f64,
        risk_weighted_assets_billion_yuan: f64,
        current_cet1_ratio: f64,
        target_conversion_completion_fraction: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let current_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let current_stock_price_yuan = ctx.market.spot;
        if !current_conversion_price_yuan.is_finite()
            || current_conversion_price_yuan <= 0.0
            || !current_stock_price_yuan.is_finite()
            || current_stock_price_yuan <= 0.0
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "current conversion and stock prices must be finite and positive".into(),
            ));
        }
        let spec = Self {
            current_conversion_price_yuan,
            current_stock_price_yuan,
            audited_bps_yuan,
            expected_annual_cash_dividend_per_share_yuan,
            remaining_dividend_cycles,
            soft_call_trigger_ratio,
            outstanding_cb_par_billion_yuan,
            risk_weighted_assets_billion_yuan,
            current_cet1_ratio,
            target_conversion_completion_fraction,
        };
        if !cb_bank_cet1_conversion_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "bank CB CET1 conversion input is invalid".into(),
            ));
        }
        let _ = evaluate_cb_bank_cet1_capital_replenishment_and_dividend_walkdown(&spec)?;
        Ok(spec)
    }
}

/// Capital, dividend walk-down, and strategic conversion outputs for a bank
/// convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankCet1CapitalConversionReport {
    pub is_voluntary_reset_blocked_by_bps: bool,
    pub terminal_dividend_adjusted_conversion_price_yuan: f64,
    pub terminal_soft_call_trigger_stock_price_yuan: f64,
    pub required_stock_price_appreciation_to_soft_call_pct: f64,
    pub cet1_capital_injected_billion_yuan: f64,
    pub cet1_ratio_uplift_bps: f64,
    pub post_conversion_cet1_ratio: f64,
    pub major_shareholder_immediate_conversion_loss_per_100: f64,
}

fn cb_bank_cet1_conversion_inputs_valid(spec: &CbBankCet1CapitalConversionSpec) -> bool {
    let finite_fields = [
        spec.current_conversion_price_yuan,
        spec.current_stock_price_yuan,
        spec.audited_bps_yuan,
        spec.expected_annual_cash_dividend_per_share_yuan,
        spec.soft_call_trigger_ratio,
        spec.outstanding_cb_par_billion_yuan,
        spec.risk_weighted_assets_billion_yuan,
        spec.current_cet1_ratio,
        spec.target_conversion_completion_fraction,
    ];
    all_finite(&finite_fields)
        && spec.current_conversion_price_yuan > 0.0
        && spec.current_stock_price_yuan > 0.0
        && spec.audited_bps_yuan > 0.0
        && spec.expected_annual_cash_dividend_per_share_yuan >= 0.0
        && spec.remaining_dividend_cycles <= 6
        && spec.soft_call_trigger_ratio >= 1.10
        && spec.soft_call_trigger_ratio <= 1.50
        && spec.outstanding_cb_par_billion_yuan > 0.0
        && spec.risk_weighted_assets_billion_yuan > 0.0
        && spec.current_cet1_ratio > 0.04
        && spec.current_cet1_ratio < 0.25
        && spec.target_conversion_completion_fraction > 0.0
        && spec.target_conversion_completion_fraction <= 1.0
}

/// Evaluate bank CB dividend adjustment, soft-call reach, and CET1 uplift.
pub fn evaluate_cb_bank_cet1_capital_replenishment_and_dividend_walkdown(
    spec: &CbBankCet1CapitalConversionSpec,
) -> Result<CbBankCet1CapitalConversionReport, crate::errors::CcbError> {
    if !cb_bank_cet1_conversion_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bank CB CET1 conversion input is invalid".into(),
        ));
    }

    let is_voluntary_reset_blocked_by_bps = spec.audited_bps_yuan
        >= spec.current_conversion_price_yuan
        || spec.current_stock_price_yuan < spec.audited_bps_yuan;
    let cumulative_dividend_deduction =
        spec.expected_annual_cash_dividend_per_share_yuan * spec.remaining_dividend_cycles as f64;
    let terminal_dividend_adjusted_conversion_price_yuan =
        (spec.current_conversion_price_yuan - cumulative_dividend_deduction).max(0.01);
    let terminal_soft_call_trigger_stock_price_yuan =
        terminal_dividend_adjusted_conversion_price_yuan * spec.soft_call_trigger_ratio;
    let required_stock_price_appreciation_to_soft_call_pct =
        ((terminal_soft_call_trigger_stock_price_yuan - spec.current_stock_price_yuan)
            / spec.current_stock_price_yuan)
            .max(0.0);
    let cet1_capital_injected_billion_yuan =
        spec.outstanding_cb_par_billion_yuan * spec.target_conversion_completion_fraction;
    let cet1_ratio_uplift =
        cet1_capital_injected_billion_yuan / spec.risk_weighted_assets_billion_yuan;
    let cet1_ratio_uplift_bps = cet1_ratio_uplift * 10_000.0;
    let post_conversion_cet1_ratio = spec.current_cet1_ratio + cet1_ratio_uplift;
    let current_parity_per_100 =
        (100.0 / spec.current_conversion_price_yuan) * spec.current_stock_price_yuan;
    let major_shareholder_immediate_conversion_loss_per_100 =
        (100.0 - current_parity_per_100).max(0.0);
    let report = CbBankCet1CapitalConversionReport {
        is_voluntary_reset_blocked_by_bps,
        terminal_dividend_adjusted_conversion_price_yuan,
        terminal_soft_call_trigger_stock_price_yuan,
        required_stock_price_appreciation_to_soft_call_pct,
        cet1_capital_injected_billion_yuan,
        cet1_ratio_uplift_bps,
        post_conversion_cet1_ratio,
        major_shareholder_immediate_conversion_loss_per_100,
    };
    let outputs = [
        report.terminal_dividend_adjusted_conversion_price_yuan,
        report.terminal_soft_call_trigger_stock_price_yuan,
        report.required_stock_price_appreciation_to_soft_call_pct,
        report.cet1_capital_injected_billion_yuan,
        report.cet1_ratio_uplift_bps,
        report.post_conversion_cet1_ratio,
        report.major_shareholder_immediate_conversion_loss_per_100,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bank CB CET1 conversion result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Bank-book credit and equity look-through capital scenario with FTP economics.
/// The supplied weights are a desk approximation, not a regulatory classification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCommercialBankCapitalWeightAndTier1HoldingAllocationSpec {
    pub cb_dirty_price_per_100: f64,
    pub conversion_parity_per_100: f64,
    pub expected_annualized_cb_carry_and_rolldown_yield: f64,
    pub issuer_qualifies_as_nfra_investment_grade_corporate: bool,
    pub is_held_in_trading_book: bool,
    pub cb_equity_delta: f64,
    pub trading_book_equity_sensitivity_risk_weight: f64,
    pub trading_book_vega_capital_charge_rate: f64,
    pub bank_internal_ftp_funding_rate: f64,
    pub annualized_expected_credit_loss_rate: f64,
    pub corporate_income_tax_rate: f64,
    pub target_capital_adequacy_ratio: f64,
    pub bank_hurdle_roe_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCommercialBankCapitalWeightAndTier1HoldingAllocationReport {
    pub base_credit_risk_weight: f64,
    pub equity_look_through_rwa_multiplier: f64,
    pub effective_combined_risk_weight: f64,
    pub risk_weighted_assets_per_100_par: f64,
    pub regulatory_capital_consumed_per_100_par: f64,
    pub pre_tax_net_ftp_spread_per_100_par: f64,
    pub after_tax_net_profit_per_100_par: f64,
    pub regulatory_capital_raroc: f64,
    pub economic_value_added_eva_per_100_par: f64,
    pub exceeds_bank_hurdle_roe: bool,
}

impl CbCommercialBankCapitalWeightAndTier1HoldingAllocationSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        expected_annualized_cb_carry_and_rolldown_yield: f64,
        issuer_qualifies_as_nfra_investment_grade_corporate: bool,
        is_held_in_trading_book: bool,
        cb_equity_delta: f64,
        trading_book_equity_sensitivity_risk_weight: f64,
        trading_book_vega_capital_charge_rate: f64,
        bank_internal_ftp_funding_rate: f64,
        annualized_expected_credit_loss_rate: f64,
        corporate_income_tax_rate: f64,
        target_capital_adequacy_ratio: f64,
        bank_hurdle_roe_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_dirty_price_per_100 = bridge.effective_dirty_price_per_100.clamp(70.0, 250.0);
        let conversion_parity_per_100 = bridge.parity_per_100.clamp(20.0, 250.0);
        Ok(Self {
            cb_dirty_price_per_100,
            conversion_parity_per_100,
            expected_annualized_cb_carry_and_rolldown_yield,
            issuer_qualifies_as_nfra_investment_grade_corporate,
            is_held_in_trading_book,
            cb_equity_delta,
            trading_book_equity_sensitivity_risk_weight,
            trading_book_vega_capital_charge_rate,
            bank_internal_ftp_funding_rate,
            annualized_expected_credit_loss_rate,
            corporate_income_tax_rate,
            target_capital_adequacy_ratio,
            bank_hurdle_roe_rate,
        })
    }
}

pub fn evaluate_cb_commercial_bank_capital_weight_and_tier1_holding_allocation(
    spec: &CbCommercialBankCapitalWeightAndTier1HoldingAllocationSpec,
) -> Result<CbCommercialBankCapitalWeightAndTier1HoldingAllocationReport, crate::errors::CcbError> {
    let domains = [
        (spec.cb_dirty_price_per_100, 70.0, 250.0),
        (spec.conversion_parity_per_100, 20.0, 250.0),
        (
            spec.expected_annualized_cb_carry_and_rolldown_yield,
            -0.05,
            0.25,
        ),
        (spec.cb_equity_delta, 0.0, 1.0),
        (spec.trading_book_equity_sensitivity_risk_weight, 0.20, 1.00),
        (spec.trading_book_vega_capital_charge_rate, 0.0, 0.10),
        (spec.bank_internal_ftp_funding_rate, 0.005, 0.08),
        (spec.annualized_expected_credit_loss_rate, 0.0, 0.10),
        (spec.corporate_income_tax_rate, 0.0, 0.35),
        (spec.target_capital_adequacy_ratio, 0.08, 0.20),
        (spec.bank_hurdle_roe_rate, 0.03, 0.25),
    ];
    if domains
        .iter()
        .any(|&(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "commercial-bank capital allocation inputs are outside their finite domains".into(),
        ));
    }
    let base_credit_risk_weight = if spec.issuer_qualifies_as_nfra_investment_grade_corporate {
        0.75
    } else {
        1.00
    };
    let equity_look_through_rwa_multiplier = if spec.is_held_in_trading_book {
        12.5 * (spec.cb_equity_delta * spec.trading_book_equity_sensitivity_risk_weight * 0.08
            + spec.trading_book_vega_capital_charge_rate)
    } else if spec.conversion_parity_per_100 > 110.0 {
        0.50 * spec.cb_equity_delta
    } else {
        0.0
    };
    let effective_combined_risk_weight =
        base_credit_risk_weight + equity_look_through_rwa_multiplier;
    let risk_weighted_assets_per_100_par =
        spec.cb_dirty_price_per_100 * effective_combined_risk_weight;
    let regulatory_capital_consumed_per_100_par =
        risk_weighted_assets_per_100_par * spec.target_capital_adequacy_ratio;
    let pre_tax_net_ftp_spread_per_100_par = spec.cb_dirty_price_per_100
        * (spec.expected_annualized_cb_carry_and_rolldown_yield
            - spec.bank_internal_ftp_funding_rate
            - spec.annualized_expected_credit_loss_rate);
    let after_tax_net_profit_per_100_par =
        pre_tax_net_ftp_spread_per_100_par * (1.0 - spec.corporate_income_tax_rate);
    let regulatory_capital_raroc =
        after_tax_net_profit_per_100_par / regulatory_capital_consumed_per_100_par;
    let economic_value_added_eva_per_100_par = after_tax_net_profit_per_100_par
        - regulatory_capital_consumed_per_100_par * spec.bank_hurdle_roe_rate;
    let exceeds_bank_hurdle_roe = regulatory_capital_raroc >= spec.bank_hurdle_roe_rate;
    let report = CbCommercialBankCapitalWeightAndTier1HoldingAllocationReport {
        base_credit_risk_weight,
        equity_look_through_rwa_multiplier,
        effective_combined_risk_weight,
        risk_weighted_assets_per_100_par,
        regulatory_capital_consumed_per_100_par,
        pre_tax_net_ftp_spread_per_100_par,
        after_tax_net_profit_per_100_par,
        regulatory_capital_raroc,
        economic_value_added_eva_per_100_par,
        exceeds_bank_hurdle_roe,
    };
    if [
        report.base_credit_risk_weight,
        report.equity_look_through_rwa_multiplier,
        report.effective_combined_risk_weight,
        report.risk_weighted_assets_per_100_par,
        report.regulatory_capital_consumed_per_100_par,
        report.pre_tax_net_ftp_spread_per_100_par,
        report.after_tax_net_profit_per_100_par,
        report.regulatory_capital_raroc,
        report.economic_value_added_eva_per_100_par,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "commercial-bank capital allocation result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Bank CET1 conversion scenario with a book-value active-reset floor and a
/// separate passive dividend adjustment. Capital is replenished at converted par;
/// the bailout loss is a par-to-parity proxy, not the holder's purchase-price PnL.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCommercialBankTier1CapitalReplenishmentForcedConversionEndgameSpec {
    pub bank_risk_weighted_assets_billion_yuan: f64,
    pub pre_conversion_cet1_capital_billion_yuan: f64,
    pub regulatory_target_cet1_ratio: f64,
    pub outstanding_bank_cb_par_billion_yuan: f64,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub latest_audited_bps_yuan: f64,
    pub expected_cumulative_cash_dividends_to_maturity_yuan: f64,
    pub market_voluntary_conversion_threshold_parity_per_100: f64,
    pub white_knight_state_holder_max_bailout_par_billion_yuan: f64,
    pub current_cb_dirty_price_per_100: f64,
}

impl CbCommercialBankTier1CapitalReplenishmentForcedConversionEndgameSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        bank_risk_weighted_assets_billion_yuan: f64,
        pre_conversion_cet1_capital_billion_yuan: f64,
        regulatory_target_cet1_ratio: f64,
        outstanding_bank_cb_par_billion_yuan: f64,
        latest_audited_bps_yuan: f64,
        expected_cumulative_cash_dividends_to_maturity_yuan: f64,
        market_voluntary_conversion_threshold_parity_per_100: f64,
        white_knight_state_holder_max_bailout_par_billion_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            bank_risk_weighted_assets_billion_yuan,
            pre_conversion_cet1_capital_billion_yuan,
            regulatory_target_cet1_ratio,
            outstanding_bank_cb_par_billion_yuan,
            current_stock_price_yuan: ctx.market.spot,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            latest_audited_bps_yuan,
            expected_cumulative_cash_dividends_to_maturity_yuan,
            market_voluntary_conversion_threshold_parity_per_100,
            white_knight_state_holder_max_bailout_par_billion_yuan,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
        };
        let _ = evaluate_cb_commercial_bank_tier1_capital_replenishment_forced_conversion_endgame(
            &candidate,
        )?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCommercialBankTier1CapitalReplenishmentForcedConversionEndgameReport {
    pub is_active_reset_blocked_by_bps_floor: bool,
    pub dividend_passively_adjusted_terminal_conversion_price_yuan: f64,
    pub terminal_dividend_adjusted_parity_per_100: f64,
    pub pre_conversion_cet1_adequacy_ratio: f64,
    pub required_cet1_capital_replenishment_billion_yuan: f64,
    pub minimum_cb_conversion_fraction_for_cet1_target: f64,
    pub white_knight_premium_conversion_loss_billion_yuan: f64,
    pub post_bailout_cet1_adequacy_ratio: f64,
    pub cet1_target_achievable_via_dividend_or_white_knight: bool,
}

/// Evaluate the supplied capital-target and conversion proxies. The dirty quote
/// is validated context; target ratios and bailout capacity are scenario inputs,
/// not a regulatory capital recognition or legal conversion determination.
pub fn evaluate_cb_commercial_bank_tier1_capital_replenishment_forced_conversion_endgame(
    spec: &CbCommercialBankTier1CapitalReplenishmentForcedConversionEndgameSpec,
) -> Result<
    CbCommercialBankTier1CapitalReplenishmentForcedConversionEndgameReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB commercial bank Tier-1 capital replenishment endgame input is invalid".into(),
        )
    };
    let valid = [
        spec.bank_risk_weighted_assets_billion_yuan,
        spec.pre_conversion_cet1_capital_billion_yuan,
        spec.regulatory_target_cet1_ratio,
        spec.outstanding_bank_cb_par_billion_yuan,
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.latest_audited_bps_yuan,
        spec.expected_cumulative_cash_dividends_to_maturity_yuan,
        spec.market_voluntary_conversion_threshold_parity_per_100,
        spec.white_knight_state_holder_max_bailout_par_billion_yuan,
        spec.current_cb_dirty_price_per_100,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (50.0..=50_000.0).contains(&spec.bank_risk_weighted_assets_billion_yuan)
        && (4.0..=5_000.0).contains(&spec.pre_conversion_cet1_capital_billion_yuan)
        && (0.075..=0.15).contains(&spec.regulatory_target_cet1_ratio)
        && (0.5..=60.0).contains(&spec.outstanding_bank_cb_par_billion_yuan)
        && (1.5..=100.0).contains(&spec.current_stock_price_yuan)
        && (1.5..=100.0).contains(&spec.current_conversion_price_yuan)
        && (2.0..=150.0).contains(&spec.latest_audited_bps_yuan)
        && (0.0..=spec.current_conversion_price_yuan * 0.60)
            .contains(&spec.expected_cumulative_cash_dividends_to_maturity_yuan)
        && (100.0..=135.0).contains(&spec.market_voluntary_conversion_threshold_parity_per_100)
        && (0.0..=spec.outstanding_bank_cb_par_billion_yuan)
            .contains(&spec.white_knight_state_holder_max_bailout_par_billion_yuan)
        && (80.0..=200.0).contains(&spec.current_cb_dirty_price_per_100);
    if !valid {
        return Err(invalid());
    }

    let is_active_reset_blocked_by_bps_floor =
        spec.latest_audited_bps_yuan >= spec.current_conversion_price_yuan;
    let dividend_passively_adjusted_terminal_conversion_price_yuan = (spec
        .current_conversion_price_yuan
        - spec.expected_cumulative_cash_dividends_to_maturity_yuan)
        .max(1.0);
    let terminal_dividend_adjusted_parity_per_100 = (100.0
        / dividend_passively_adjusted_terminal_conversion_price_yuan)
        * spec.current_stock_price_yuan;
    let pre_conversion_cet1_adequacy_ratio =
        spec.pre_conversion_cet1_capital_billion_yuan / spec.bank_risk_weighted_assets_billion_yuan;
    let required_cet1_capital_replenishment_billion_yuan = (spec.regulatory_target_cet1_ratio
        * spec.bank_risk_weighted_assets_billion_yuan
        - spec.pre_conversion_cet1_capital_billion_yuan)
        .max(0.0);
    let minimum_cb_conversion_fraction_for_cet1_target =
        (required_cet1_capital_replenishment_billion_yuan
            / spec.outstanding_bank_cb_par_billion_yuan)
            .clamp(0.0, 1.0);

    let voluntary_market_conversion_triggered = terminal_dividend_adjusted_parity_per_100
        >= spec.market_voluntary_conversion_threshold_parity_per_100;
    let converted_par_billion_yuan = if voluntary_market_conversion_triggered {
        spec.outstanding_bank_cb_par_billion_yuan
    } else {
        spec.white_knight_state_holder_max_bailout_par_billion_yuan
    };
    let parity_gap_ratio = ((100.0 - terminal_dividend_adjusted_parity_per_100) / 100.0).max(0.0);
    let white_knight_premium_conversion_loss_billion_yuan = if voluntary_market_conversion_triggered
    {
        0.0
    } else {
        converted_par_billion_yuan * parity_gap_ratio
    };
    let post_bailout_cet1_adequacy_ratio = (spec.pre_conversion_cet1_capital_billion_yuan
        + converted_par_billion_yuan)
        / spec.bank_risk_weighted_assets_billion_yuan;
    let cet1_target_achievable_via_dividend_or_white_knight =
        post_bailout_cet1_adequacy_ratio >= spec.regulatory_target_cet1_ratio - 1e-9;

    let report = CbCommercialBankTier1CapitalReplenishmentForcedConversionEndgameReport {
        is_active_reset_blocked_by_bps_floor,
        dividend_passively_adjusted_terminal_conversion_price_yuan,
        terminal_dividend_adjusted_parity_per_100,
        pre_conversion_cet1_adequacy_ratio,
        required_cet1_capital_replenishment_billion_yuan,
        minimum_cb_conversion_fraction_for_cet1_target,
        white_knight_premium_conversion_loss_billion_yuan,
        post_bailout_cet1_adequacy_ratio,
        cet1_target_achievable_via_dividend_or_white_knight,
    };
    if ![
        report.dividend_passively_adjusted_terminal_conversion_price_yuan,
        report.terminal_dividend_adjusted_parity_per_100,
        report.pre_conversion_cet1_adequacy_ratio,
        report.required_cet1_capital_replenishment_billion_yuan,
        report.minimum_cb_conversion_fraction_for_cet1_target,
        report.white_knight_premium_conversion_loss_billion_yuan,
        report.post_bailout_cet1_adequacy_ratio,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
