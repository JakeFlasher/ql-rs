//! Exchangeable-bond pledge coverage and trust maintenance, NAFMII CRMW, SPT CBO waterfalls, split ratings, PBOC SFISF, repo haircuts, and credit recovery analytics.

use super::common::all_finite;
use super::*;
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

/// Exchangeable-bond share-pledge status buckets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ExchangeablePledgeStatus {
    ComfortableAboveInitial,
    NormalMaintenance,
    WarningZone,
    MaintenanceBreachTopUpRequired,
}

/// Inputs for exchangeable-bond pledge coverage and margin analytics.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExchangeablePledgeSpec {
    pub pledged_shares: f64,
    pub escrow_cash: f64,
    pub spot_price: f64,
    pub conversion_price: f64,
    pub outstanding_principal: f64,
    pub unpaid_interest_reserve: f64,
    pub initial_coverage_ratio: f64,
    pub warning_coverage_ratio: f64,
    pub maintenance_coverage_ratio: f64,
    pub top_up_target_ratio: f64,
    pub equity_volatility: f64,
    pub risk_free_rate: f64,
    pub dividend_yield: f64,
    pub horizon_years: f64,
}

/// Exchangeable-bond pledge coverage report, including deterministic top-up
/// quantities and terminal/first-passage breach probabilities.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExchangeablePledgeReport {
    pub collateral_market_value: f64,
    pub secured_liability_amount: f64,
    pub current_coverage_ratio: f64,
    pub share_exchange_coverage_ratio: f64,
    pub status: ExchangeablePledgeStatus,
    pub warning_trigger_spot: f64,
    pub maintenance_trigger_spot: f64,
    pub required_top_up_cash: f64,
    pub required_top_up_shares: f64,
    pub releasable_excess_shares: f64,
    pub terminal_maintenance_breach_probability: f64,
    pub first_passage_maintenance_breach_probability: f64,
}

/// Evaluate SSE/SZSE exchangeable-bond pledge coverage and maintenance
/// margin top-up requirements.
pub fn evaluate_exchangeable_bond_pledge_coverage(
    spec: &ExchangeablePledgeSpec,
) -> Result<ExchangeablePledgeReport, crate::errors::CcbError> {
    let finite = [
        spec.pledged_shares,
        spec.escrow_cash,
        spec.spot_price,
        spec.conversion_price,
        spec.outstanding_principal,
        spec.unpaid_interest_reserve,
        spec.initial_coverage_ratio,
        spec.warning_coverage_ratio,
        spec.maintenance_coverage_ratio,
        spec.top_up_target_ratio,
        spec.equity_volatility,
        spec.risk_free_rate,
        spec.dividend_yield,
        spec.horizon_years,
    ]
    .iter()
    .all(|value| value.is_finite());
    if !finite
        || spec.pledged_shares <= 0.0
        || spec.escrow_cash < 0.0
        || spec.spot_price <= 0.0
        || spec.conversion_price <= 0.0
        || spec.outstanding_principal <= 0.0
        || spec.unpaid_interest_reserve < 0.0
        || spec.equity_volatility < 0.0
        || spec.horizon_years <= 0.0
        || spec.maintenance_coverage_ratio < 1.0
        || spec.maintenance_coverage_ratio > spec.warning_coverage_ratio
        || spec.warning_coverage_ratio > spec.initial_coverage_ratio
        || spec.top_up_target_ratio < spec.maintenance_coverage_ratio
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "exchangeable pledge inputs are outside their finite domain".into(),
        ));
    }

    let secured_liability_amount = spec.outstanding_principal + spec.unpaid_interest_reserve;
    let collateral_market_value = spec.pledged_shares * spec.spot_price + spec.escrow_cash;
    let current_coverage_ratio = collateral_market_value / secured_liability_amount;
    let required_exchange_shares = spec.outstanding_principal / spec.conversion_price;
    let share_exchange_coverage_ratio = spec.pledged_shares / required_exchange_shares;
    let warning_trigger_spot = ((spec.warning_coverage_ratio * secured_liability_amount
        - spec.escrow_cash)
        / spec.pledged_shares)
        .max(0.0);
    let maintenance_trigger_spot = ((spec.maintenance_coverage_ratio * secured_liability_amount
        - spec.escrow_cash)
        / spec.pledged_shares)
        .max(0.0);
    let status = if current_coverage_ratio >= spec.initial_coverage_ratio {
        ExchangeablePledgeStatus::ComfortableAboveInitial
    } else if current_coverage_ratio >= spec.warning_coverage_ratio {
        ExchangeablePledgeStatus::NormalMaintenance
    } else if current_coverage_ratio >= spec.maintenance_coverage_ratio {
        ExchangeablePledgeStatus::WarningZone
    } else {
        ExchangeablePledgeStatus::MaintenanceBreachTopUpRequired
    };
    let required_top_up_cash = if current_coverage_ratio < spec.maintenance_coverage_ratio {
        (spec.top_up_target_ratio * secured_liability_amount - collateral_market_value).max(0.0)
    } else {
        0.0
    };
    let required_top_up_shares = required_top_up_cash / spec.spot_price;
    let releasable_excess_shares = ((collateral_market_value
        - spec.initial_coverage_ratio * secured_liability_amount)
        / spec.spot_price)
        .max(0.0)
        .min((spec.pledged_shares - required_exchange_shares).max(0.0));

    let (terminal_probability, first_passage_probability) = if maintenance_trigger_spot <= 0.0 {
        (0.0, 0.0)
    } else if spec.equity_volatility == 0.0 {
        let terminal_spot = spec.spot_price
            * ((spec.risk_free_rate - spec.dividend_yield) * spec.horizon_years).exp();
        let terminal = if terminal_spot <= maintenance_trigger_spot {
            1.0
        } else {
            0.0
        };
        let first = if spec.spot_price <= maintenance_trigger_spot || terminal > 0.0 {
            1.0
        } else {
            0.0
        };
        (terminal, first)
    } else {
        let sigma = spec.equity_volatility;
        let sigma_sqrt_t = sigma * spec.horizon_years.sqrt();
        let mu = spec.risk_free_rate - spec.dividend_yield - 0.5 * sigma * sigma;
        let spot_ratio = maintenance_trigger_spot / spec.spot_price;
        let b = if spot_ratio.is_finite() && spot_ratio > 0.0 {
            spot_ratio.ln()
        } else {
            maintenance_trigger_spot.ln() - spec.spot_price.ln()
        };
        let terminal_z = (b - mu * spec.horizon_years) / sigma_sqrt_t;
        let reflected_z = (b + mu * spec.horizon_years) / sigma_sqrt_t;
        let terminal = ql_math::norm_cdf(terminal_z).clamp(0.0, 1.0);
        let reflection_term = {
            let n = ql_math::norm_cdf(reflected_z);
            if n == 0.0 {
                0.0
            } else {
                (2.0 * mu * b / (sigma * sigma) + n.ln()).exp()
            }
        };
        let first = (terminal + reflection_term).clamp(0.0, 1.0);
        let first = if spec.spot_price <= maintenance_trigger_spot {
            1.0
        } else {
            first
        };
        (terminal, first)
    };
    let outputs = [
        collateral_market_value,
        secured_liability_amount,
        current_coverage_ratio,
        share_exchange_coverage_ratio,
        warning_trigger_spot,
        maintenance_trigger_spot,
        required_top_up_cash,
        required_top_up_shares,
        releasable_excess_shares,
        terminal_probability,
        first_passage_probability,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(ExchangeablePledgeReport {
        collateral_market_value,
        secured_liability_amount,
        current_coverage_ratio,
        share_exchange_coverage_ratio,
        status,
        warning_trigger_spot,
        maintenance_trigger_spot,
        required_top_up_cash,
        required_top_up_shares,
        releasable_excess_shares,
        terminal_maintenance_breach_probability: terminal_probability,
        first_passage_maintenance_breach_probability: first_passage_probability,
    })
}

/// Resolution routes observed in distressed Chinese convertible-bond cases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChineseCbDefaultResolutionPath {
    SmallInvestorPriorityPayoff,
    MaturityExtensionInstallments,
    CourtReorganizationCashStockTrust,
    DelistedOtcLiquidation,
}

/// Inputs for the substantive default and restructuring waterfall.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChineseCbDefaultRestructuringSpec {
    pub holding_par_amount: f64,
    pub unpaid_accrued_per_100: f64,
    pub distressed_discount_rate: f64,
    pub small_holder_cap_par: f64,
    pub extension_years: Vec<f64>,
    pub extension_principal_weights: Vec<f64>,
    pub extension_coupon_rate: f64,
    pub reorg_immediate_cash_cap_par: f64,
    pub reorg_stock_allocation_fraction: f64,
    pub reorg_administrative_transfer_price: f64,
    pub current_stock_price: f64,
    pub reorg_trust_recovery_rate: f64,
    pub enterprise_liquidation_value: f64,
    pub priority_and_secured_claims: f64,
    pub total_unsecured_pari_passu_claims: f64,
    pub path_probabilities: [f64; 4],
}

/// Present-value and recovery outputs for all four resolution routes.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChineseCbDefaultRestructuringReport {
    pub total_claim_amount: f64,
    pub small_investor_priority_pv: f64,
    pub small_investor_recovery_rate: f64,
    pub maturity_extension_pv: f64,
    pub maturity_extension_recovery_rate: f64,
    pub court_reorganization_pv: f64,
    pub court_reorganization_recovery_rate: f64,
    pub delisted_liquidation_pv: f64,
    pub delisted_liquidation_recovery_rate: f64,
    pub expected_recovery_pv: f64,
    pub expected_recovery_per_100_par: f64,
    pub small_account_split_arbitrage_gain: f64,
    pub dominant_resolution_path: ChineseCbDefaultResolutionPath,
}

/// Evaluate priority payoff, extension, court reorganisation, and delisted
/// OTC liquidation recoveries for a distressed Chinese convertible bond.
pub fn evaluate_chinese_cb_default_and_restructuring(
    spec: &ChineseCbDefaultRestructuringSpec,
) -> Result<ChineseCbDefaultRestructuringReport, crate::errors::CcbError> {
    let scalar_inputs = [
        spec.holding_par_amount,
        spec.unpaid_accrued_per_100,
        spec.distressed_discount_rate,
        spec.small_holder_cap_par,
        spec.extension_coupon_rate,
        spec.reorg_immediate_cash_cap_par,
        spec.reorg_stock_allocation_fraction,
        spec.reorg_administrative_transfer_price,
        spec.current_stock_price,
        spec.reorg_trust_recovery_rate,
        spec.enterprise_liquidation_value,
        spec.priority_and_secured_claims,
        spec.total_unsecured_pari_passu_claims,
    ];
    if !all_finite(&scalar_inputs)
        || !all_finite(&spec.extension_years)
        || spec
            .extension_principal_weights
            .iter()
            .any(|value| !value.is_finite())
        || spec
            .path_probabilities
            .iter()
            .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "Chinese CB restructuring inputs must be finite".into(),
        ));
    }
    if spec.holding_par_amount <= 0.0
        || spec.unpaid_accrued_per_100 < 0.0
        || spec.distressed_discount_rate <= 0.0
        || spec.small_holder_cap_par < 0.0
        || spec.extension_years.is_empty()
        || spec.extension_years.len() != spec.extension_principal_weights.len()
        || spec.extension_years.iter().any(|value| *value <= 0.0)
        || spec
            .extension_years
            .windows(2)
            .any(|window| window[1] <= window[0])
        || spec
            .extension_principal_weights
            .iter()
            .any(|value| *value < 0.0)
        || (spec.extension_principal_weights.iter().sum::<f64>() - 1.0).abs() > 1e-9
        || spec.extension_coupon_rate < 0.0
        || spec.reorg_immediate_cash_cap_par < 0.0
        || !(0.0..=1.0).contains(&spec.reorg_stock_allocation_fraction)
        || spec.reorg_administrative_transfer_price <= 0.0
        || spec.current_stock_price <= 0.0
        || !(0.0..=1.0).contains(&spec.reorg_trust_recovery_rate)
        || spec.enterprise_liquidation_value < 0.0
        || spec.priority_and_secured_claims < 0.0
        || spec.total_unsecured_pari_passu_claims <= 0.0
        || spec
            .path_probabilities
            .iter()
            .any(|probability| !(0.0..=1.0).contains(probability))
        || (spec.path_probabilities.iter().sum::<f64>() - 1.0).abs() > 1e-9
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "Chinese CB restructuring inputs are outside their domain".into(),
        ));
    }

    let claim_multiplier = 1.0 + spec.unpaid_accrued_per_100 / 100.0;
    let total_claim_amount = spec.holding_par_amount * claim_multiplier;
    let mut ext_unit_recovery = 0.0;
    for (index, (&time, &weight)) in spec
        .extension_years
        .iter()
        .zip(spec.extension_principal_weights.iter())
        .enumerate()
    {
        let previous_time = if index == 0 {
            0.0
        } else {
            spec.extension_years[index - 1]
        };
        let delta_t = time - previous_time;
        let remaining_principal = 1.0
            - spec.extension_principal_weights[..index]
                .iter()
                .copied()
                .sum::<f64>();
        let cashflow = weight + remaining_principal * spec.extension_coupon_rate * delta_t;
        ext_unit_recovery += cashflow * (-spec.distressed_discount_rate * time).exp();
    }
    let maturity_extension_pv = total_claim_amount * ext_unit_recovery;

    let priority_par = spec.holding_par_amount.min(spec.small_holder_cap_par);
    let excess_par = (spec.holding_par_amount - priority_par).max(0.0);
    let small_investor_priority_pv =
        priority_par * claim_multiplier + excess_par * claim_multiplier * ext_unit_recovery;
    let small_investor_recovery_rate = small_investor_priority_pv / total_claim_amount;
    let small_account_split_arbitrage_gain =
        (total_claim_amount - small_investor_priority_pv).max(0.0);

    let immediate_cash_claim =
        total_claim_amount.min(spec.reorg_immediate_cash_cap_par * claim_multiplier);
    let residual_claim = (total_claim_amount - immediate_cash_claim).max(0.0);
    let stock_claim = residual_claim * spec.reorg_stock_allocation_fraction;
    let stock_pv =
        stock_claim * (spec.current_stock_price / spec.reorg_administrative_transfer_price);
    let trust_claim = residual_claim * (1.0 - spec.reorg_stock_allocation_fraction);
    let trust_pv =
        trust_claim * spec.reorg_trust_recovery_rate * (-spec.distressed_discount_rate).exp();
    let court_reorganization_pv = immediate_cash_claim + stock_pv + trust_pv;
    let court_reorganization_recovery_rate = court_reorganization_pv / total_claim_amount;

    let unsecured_pool =
        (spec.enterprise_liquidation_value - spec.priority_and_secured_claims).max(0.0);
    let liquidation_rate = (unsecured_pool / spec.total_unsecured_pari_passu_claims)
        .clamp(0.0, 1.0)
        * (-spec.distressed_discount_rate).exp();
    let delisted_liquidation_pv = total_claim_amount * liquidation_rate;

    let path_pvs = [
        small_investor_priority_pv,
        maturity_extension_pv,
        court_reorganization_pv,
        delisted_liquidation_pv,
    ];
    let path_contributions: [f64; 4] =
        std::array::from_fn(|index| spec.path_probabilities[index] * path_pvs[index]);
    let expected_recovery_pv = path_contributions.iter().sum::<f64>();
    let expected_recovery_per_100_par = expected_recovery_pv / spec.holding_par_amount * 100.0;
    let dominant_index = path_contributions
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| left.total_cmp(right))
        .map(|(index, _)| index)
        .unwrap_or(0);
    let dominant_resolution_path = match dominant_index {
        0 => ChineseCbDefaultResolutionPath::SmallInvestorPriorityPayoff,
        1 => ChineseCbDefaultResolutionPath::MaturityExtensionInstallments,
        2 => ChineseCbDefaultResolutionPath::CourtReorganizationCashStockTrust,
        _ => ChineseCbDefaultResolutionPath::DelistedOtcLiquidation,
    };
    let report = ChineseCbDefaultRestructuringReport {
        total_claim_amount,
        small_investor_priority_pv,
        small_investor_recovery_rate,
        maturity_extension_pv,
        maturity_extension_recovery_rate: ext_unit_recovery,
        court_reorganization_pv,
        court_reorganization_recovery_rate,
        delisted_liquidation_pv,
        delisted_liquidation_recovery_rate: liquidation_rate,
        expected_recovery_pv,
        expected_recovery_per_100_par,
        small_account_split_arbitrage_gain,
        dominant_resolution_path,
    };
    let outputs = [
        report.total_claim_amount,
        report.small_investor_priority_pv,
        report.small_investor_recovery_rate,
        report.maturity_extension_pv,
        report.maturity_extension_recovery_rate,
        report.court_reorganization_pv,
        report.court_reorganization_recovery_rate,
        report.delisted_liquidation_pv,
        report.delisted_liquidation_recovery_rate,
        report.expected_recovery_pv,
        report.expected_recovery_per_100_par,
        report.small_account_split_arbitrage_gain,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::NonFiniteResult);
    }
    Ok(report)
}

/// Specification for Chinese convertible bond rating downgrade, CSDC repo
/// haircut, and forced de-leveraging impact.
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
    /// Uncovered shortfall raised by forced CB liquidation (RMB).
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

/// Evaluate the feedback loop between a rating downgrade, a CSDC repo haircut,
/// and forced convertible-bond deleveraging.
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

    let pledged_par_rmb = spec.outstanding_par_rmb * spec.repo_pledged_par_share;
    let initial_pledged_market_value_rmb = pledged_par_rmb * (spec.initial_clean_price_100 / 100.0);
    let initial_repo_borrowing_capacity_rmb =
        initial_pledged_market_value_rmb * spec.initial_csdc_conversion_factor;
    let active_repo_debt_rmb =
        initial_repo_borrowing_capacity_rmb * spec.pledged_account_utilization_ratio;
    let fundamental_return_shock =
        -spec.credit_spread_duration * (1e-4 * spec.downgrade_credit_spread_widening_bps);
    let fundamental_post_downgrade_clean_price_100 =
        spec.initial_clean_price_100 * fundamental_return_shock.exp();
    let fundamental_price_drop_bps = 10_000.0
        * (1.0 - fundamental_post_downgrade_clean_price_100 / spec.initial_clean_price_100);
    let post_downgrade_repo_capacity_rmb = pledged_par_rmb
        * (fundamental_post_downgrade_clean_price_100 / 100.0)
        * spec.post_downgrade_csdc_conversion_factor;
    let aggregate_repo_margin_shortfall_rmb =
        (active_repo_debt_rmb - post_downgrade_repo_capacity_rmb).max(0.0);
    let forced_deleveraging_sell_notional_rmb =
        aggregate_repo_margin_shortfall_rmb * (1.0 - spec.external_cash_buffer_coverage_ratio);
    let stressed_adv_rmb =
        spec.average_daily_turnover_rmb * spec.post_downgrade_liquidity_retention;
    let forced_deleveraging_impact_bps = 10_000.0
        * spec.impact_coeff
        * spec.daily_volatility
        * (forced_deleveraging_sell_notional_rmb / stressed_adv_rmb).sqrt();
    let equilibrium_stressed_clean_price_100 =
        fundamental_post_downgrade_clean_price_100 * (-1e-4 * forced_deleveraging_impact_bps).exp();
    let total_downgrade_drawdown_pct = (spec.initial_clean_price_100
        - equilibrium_stressed_clean_price_100)
        / spec.initial_clean_price_100;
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
pub struct CbCreditEnhancementGuaranteeSpec {
    pub issue_par_million_cny: f64,
    pub maturity_years: f64,
    pub risk_free_rate: f64,
    pub annual_coupon_rate: f64,
    pub maturity_redemption_price_100: f64,
    pub issuer_standalone_annual_default_prob: f64,
    pub guarantor_annual_default_prob: f64,
    pub issuer_guarantor_asset_correlation: f64,
    pub standalone_unsecured_recovery_rate: f64,
    pub pledged_collateral_market_value_million_cny: f64,
    pub collateral_liquidation_haircut_fraction: f64,
}

impl CbCreditEnhancementGuaranteeSpec {
    /// Build an illustrative guarantee scenario, not inferred guarantor terms.
    /// Outstanding principal is used as the million-CNY issue-size proxy; tenor
    /// and redemption come from the contract. Assumptions are 2.5% risk-free,
    /// 1% coupon, 2%/1% issuer/guarantor default probabilities, 40% correlation
    /// and unsecured recovery, and 120% collateral coverage with a 30% haircut.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let issue_par_million_cny = ctx.contract.state.outstanding_principal;
        let spec = Self {
            issue_par_million_cny,
            maturity_years: bridge.remaining_maturity_years,
            risk_free_rate: 0.025,
            annual_coupon_rate: 0.01,
            maturity_redemption_price_100: ctx.contract.spec.spec.maturity_redemption_pct,
            issuer_standalone_annual_default_prob: 0.02,
            guarantor_annual_default_prob: 0.01,
            issuer_guarantor_asset_correlation: 0.40,
            standalone_unsecured_recovery_rate: 0.40,
            pledged_collateral_market_value_million_cny: 1.20 * issue_par_million_cny,
            collateral_liquidation_haircut_fraction: 0.30,
        };
        evaluate_cb_credit_enhancement_and_double_default_recovery(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditEnhancementGuaranteeReport {
    pub gross_collateral_coverage_ratio: f64,
    pub stressed_collateral_recovery_rate: f64,
    pub effective_combined_recovery_rate: f64,
    pub joint_double_default_annual_prob: f64,
    pub standalone_credit_spread_bps: f64,
    pub enhanced_credit_spread_bps: f64,
    pub credit_spread_compression_bps: f64,
    pub pure_bond_floor_standalone_100: f64,
    pub pure_bond_floor_enhanced_100: f64,
    pub bond_floor_uplift_100: f64,
}

pub fn evaluate_cb_credit_enhancement_and_double_default_recovery(
    spec: &CbCreditEnhancementGuaranteeSpec,
) -> Result<CbCreditEnhancementGuaranteeReport, crate::errors::CcbError> {
    let numeric_inputs = [
        spec.issue_par_million_cny,
        spec.maturity_years,
        spec.risk_free_rate,
        spec.annual_coupon_rate,
        spec.maturity_redemption_price_100,
        spec.issuer_standalone_annual_default_prob,
        spec.guarantor_annual_default_prob,
        spec.issuer_guarantor_asset_correlation,
        spec.standalone_unsecured_recovery_rate,
        spec.pledged_collateral_market_value_million_cny,
        spec.collateral_liquidation_haircut_fraction,
    ];
    if !all_finite(&numeric_inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "credit-enhancement inputs must be finite".into(),
        ));
    }
    if spec.issue_par_million_cny <= 0.0
        || !(0.0 < spec.maturity_years && spec.maturity_years <= 10.0)
        || !(-0.02..=0.15).contains(&spec.risk_free_rate)
        || !(0.0..=0.15).contains(&spec.annual_coupon_rate)
        || !(100.0..=150.0).contains(&spec.maturity_redemption_price_100)
        || !(0.0 < spec.issuer_standalone_annual_default_prob
            && spec.issuer_standalone_annual_default_prob < 0.50)
        || !(0.0 < spec.guarantor_annual_default_prob && spec.guarantor_annual_default_prob < 0.50)
        || !(0.0..=0.95).contains(&spec.issuer_guarantor_asset_correlation)
        || !(0.0..=0.90).contains(&spec.standalone_unsecured_recovery_rate)
        || spec.pledged_collateral_market_value_million_cny < 0.0
        || !(0.0..=0.90).contains(&spec.collateral_liquidation_haircut_fraction)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "credit-enhancement inputs are outside their domains".into(),
        ));
    }

    let gross_collateral_coverage_ratio =
        spec.pledged_collateral_market_value_million_cny / spec.issue_par_million_cny;
    let stressed_collateral_recovery_rate = (gross_collateral_coverage_ratio
        * (1.0 - spec.collateral_liquidation_haircut_fraction))
        .clamp(0.0, 1.0);
    let effective_combined_recovery_rate = (stressed_collateral_recovery_rate
        + (1.0 - stressed_collateral_recovery_rate) * spec.standalone_unsecured_recovery_rate)
        .clamp(0.0, 0.98);
    let z_issuer = ql_math::inv_norm_cdf(spec.issuer_standalone_annual_default_prob);
    let z_guarantor = ql_math::inv_norm_cdf(spec.guarantor_annual_default_prob);
    let joint_double_default_annual_prob = ql_math::bivariate_normal_cdf(
        z_issuer,
        z_guarantor,
        spec.issuer_guarantor_asset_correlation,
    )
    .clamp(1e-8, spec.issuer_standalone_annual_default_prob);
    let standalone_hazard = -(1.0 - spec.issuer_standalone_annual_default_prob).ln();
    let enhanced_hazard = -(1.0 - joint_double_default_annual_prob).ln();
    let standalone_credit_spread =
        standalone_hazard * (1.0 - spec.standalone_unsecured_recovery_rate);
    let enhanced_credit_spread = enhanced_hazard * (1.0 - effective_combined_recovery_rate);
    let standalone_credit_spread_bps = 10_000.0 * standalone_credit_spread;
    let enhanced_credit_spread_bps = 10_000.0 * enhanced_credit_spread;
    let credit_spread_compression_bps = standalone_credit_spread_bps - enhanced_credit_spread_bps;
    let bond_pv = |discount_yield: f64| {
        let n_years = spec.maturity_years.ceil() as usize;
        let mut pv = 0.0;
        for k in 1..n_years {
            let t_k = spec.maturity_years - (n_years - k) as f64;
            if t_k > 0.0 {
                pv += (100.0 * spec.annual_coupon_rate) * (-discount_yield * t_k).exp();
            }
        }
        pv + spec.maturity_redemption_price_100 * (-discount_yield * spec.maturity_years).exp()
    };
    let pure_bond_floor_standalone_100 = bond_pv(spec.risk_free_rate + standalone_credit_spread);
    let pure_bond_floor_enhanced_100 = bond_pv(spec.risk_free_rate + enhanced_credit_spread);
    let bond_floor_uplift_100 = pure_bond_floor_enhanced_100 - pure_bond_floor_standalone_100;
    let report = CbCreditEnhancementGuaranteeReport {
        gross_collateral_coverage_ratio,
        stressed_collateral_recovery_rate,
        effective_combined_recovery_rate,
        joint_double_default_annual_prob,
        standalone_credit_spread_bps,
        enhanced_credit_spread_bps,
        credit_spread_compression_bps,
        pure_bond_floor_standalone_100,
        pure_bond_floor_enhanced_100,
        bond_floor_uplift_100,
    };
    if [
        report.gross_collateral_coverage_ratio,
        report.stressed_collateral_recovery_rate,
        report.effective_combined_recovery_rate,
        report.joint_double_default_annual_prob,
        report.standalone_credit_spread_bps,
        report.enhanced_credit_spread_bps,
        report.credit_spread_compression_bps,
        report.pure_bond_floor_standalone_100,
        report.pure_bond_floor_enhanced_100,
        report.bond_floor_uplift_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "credit-enhancement result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareholderPledgeResetRescueSpec {
    pub spot_stock_price: f64,
    pub major_shareholder_total_shares_million: f64,
    pub pledged_shares_million: f64,
    pub pledge_loan_principal_million_cny: f64,
    pub warning_line_maintenance_ratio: f64,
    pub liquidation_line_maintenance_ratio: f64,
    pub cb_outstanding_principal_million_cny: f64,
    pub issuer_unrestricted_cash_million_cny: f64,
    pub reset_trigger_is_active: bool,
}

impl CbShareholderPledgeResetRescueSpec {
    /// Validate the core bridge before adding the shareholder's pledge scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        major_shareholder_total_shares_million: f64,
        pledged_shares_million: f64,
        pledge_loan_principal_million_cny: f64,
        warning_line_maintenance_ratio: f64,
        liquidation_line_maintenance_ratio: f64,
        cb_outstanding_principal_million_cny: f64,
        issuer_unrestricted_cash_million_cny: f64,
        reset_trigger_is_active: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            spot_stock_price: ctx.market.spot,
            major_shareholder_total_shares_million,
            pledged_shares_million,
            pledge_loan_principal_million_cny,
            warning_line_maintenance_ratio,
            liquidation_line_maintenance_ratio,
            cb_outstanding_principal_million_cny,
            issuer_unrestricted_cash_million_cny,
            reset_trigger_is_active,
        };
        evaluate_cb_shareholder_pledge_margin_and_reset_rescue(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareholderPledgeResetRescueReport {
    pub shareholder_pledge_ratio: f64,
    pub pledged_collateral_market_value_million_cny: f64,
    pub current_maintenance_coverage_ratio: f64,
    pub warning_line_stock_price: f64,
    pub liquidation_line_stock_price: f64,
    pub distance_to_liquidation_ratio: f64,
    pub is_below_warning_line: bool,
    pub is_below_liquidation_line: bool,
    pub required_cash_margin_cure_to_warning_million_cny: f64,
    pub issuer_cb_cash_shortfall_ratio: f64,
    pub pledge_distress_intensity: f64,
    pub board_reset_rescue_incentive_score: f64,
}

pub fn evaluate_cb_shareholder_pledge_margin_and_reset_rescue(
    spec: &CbShareholderPledgeResetRescueSpec,
) -> Result<CbShareholderPledgeResetRescueReport, crate::errors::CcbError> {
    if !spec.spot_stock_price.is_finite()
        || spec.spot_stock_price <= 0.0
        || !spec.major_shareholder_total_shares_million.is_finite()
        || spec.major_shareholder_total_shares_million <= 0.0
        || !spec.pledged_shares_million.is_finite()
        || !(spec.pledged_shares_million > 0.0
            && spec.pledged_shares_million <= spec.major_shareholder_total_shares_million)
        || !spec.pledge_loan_principal_million_cny.is_finite()
        || spec.pledge_loan_principal_million_cny <= 0.0
        || !spec.warning_line_maintenance_ratio.is_finite()
        || !(spec.warning_line_maintenance_ratio > 1.0
            && spec.warning_line_maintenance_ratio <= 3.0)
        || !spec.liquidation_line_maintenance_ratio.is_finite()
        || !(spec.liquidation_line_maintenance_ratio > 1.0
            && spec.liquidation_line_maintenance_ratio < spec.warning_line_maintenance_ratio)
        || !spec.cb_outstanding_principal_million_cny.is_finite()
        || spec.cb_outstanding_principal_million_cny <= 0.0
        || !spec.issuer_unrestricted_cash_million_cny.is_finite()
        || spec.issuer_unrestricted_cash_million_cny < 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "shareholder pledge and reset-rescue inputs are outside their domains".into(),
        ));
    }

    let shareholder_pledge_ratio =
        spec.pledged_shares_million / spec.major_shareholder_total_shares_million;
    let pledged_collateral_market_value_million_cny =
        spec.spot_stock_price * spec.pledged_shares_million;
    let current_maintenance_coverage_ratio =
        pledged_collateral_market_value_million_cny / spec.pledge_loan_principal_million_cny;
    let warning_line_stock_price = (spec.pledge_loan_principal_million_cny
        * spec.warning_line_maintenance_ratio)
        / spec.pledged_shares_million;
    let liquidation_line_stock_price = (spec.pledge_loan_principal_million_cny
        * spec.liquidation_line_maintenance_ratio)
        / spec.pledged_shares_million;
    let distance_to_liquidation_ratio =
        (spec.spot_stock_price - liquidation_line_stock_price) / spec.spot_stock_price;
    let is_below_warning_line = spec.spot_stock_price < warning_line_stock_price;
    let is_below_liquidation_line = spec.spot_stock_price < liquidation_line_stock_price;
    let required_cash_margin_cure_to_warning_million_cny = ((spec.warning_line_maintenance_ratio
        * spec.pledge_loan_principal_million_cny
        - pledged_collateral_market_value_million_cny)
        / spec.warning_line_maintenance_ratio)
        .max(0.0);
    let issuer_cb_cash_shortfall_ratio = ((spec.cb_outstanding_principal_million_cny
        - spec.issuer_unrestricted_cash_million_cny)
        .max(0.0)
        / spec.cb_outstanding_principal_million_cny)
        .clamp(0.0, 1.0);
    let pledge_distress_intensity = ((spec.warning_line_maintenance_ratio
        - current_maintenance_coverage_ratio)
        / (spec.warning_line_maintenance_ratio - 1.0))
        .clamp(0.0, 1.0);
    let board_reset_rescue_incentive_score = if spec.reset_trigger_is_active {
        (0.45 * shareholder_pledge_ratio
            + 0.35 * pledge_distress_intensity
            + 0.20 * issuer_cb_cash_shortfall_ratio)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    let report = CbShareholderPledgeResetRescueReport {
        shareholder_pledge_ratio,
        pledged_collateral_market_value_million_cny,
        current_maintenance_coverage_ratio,
        warning_line_stock_price,
        liquidation_line_stock_price,
        distance_to_liquidation_ratio,
        is_below_warning_line,
        is_below_liquidation_line,
        required_cash_margin_cure_to_warning_million_cny,
        issuer_cb_cash_shortfall_ratio,
        pledge_distress_intensity,
        board_reset_rescue_incentive_score,
    };
    if [
        report.shareholder_pledge_ratio,
        report.pledged_collateral_market_value_million_cny,
        report.current_maintenance_coverage_ratio,
        report.warning_line_stock_price,
        report.liquidation_line_stock_price,
        report.distance_to_liquidation_ratio,
        report.required_cash_margin_cure_to_warning_million_cny,
        report.issuer_cb_cash_shortfall_ratio,
        report.pledge_distress_intensity,
        report.board_reset_rescue_incentive_score,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "shareholder pledge and reset-rescue result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondShareReductionComparisonSpec {
    pub eb_issue_par_million_yuan: f64,
    pub current_stock_price: f64,
    pub initial_exchange_price: f64,
    pub pledged_shares_million: f64,
    pub contractual_collateral_coverage_floor_ratio: f64,
    pub proposed_downward_reset_exchange_price: f64,
    pub eb_annual_coupon_rate: f64,
    pub comparable_pledge_loan_interest_rate: f64,
    pub expected_holding_years_to_exchange: f64,
    pub direct_block_sale_discount_and_impact_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondShareReductionComparisonReport {
    pub initial_required_exchange_shares_million: f64,
    pub current_collateral_market_value_million_yuan: f64,
    pub current_collateral_coverage_ratio: f64,
    pub min_exchange_price_without_additional_share_topup: f64,
    pub post_reset_required_exchange_shares_million: f64,
    pub additional_shares_topup_required_million: f64,
    pub breaches_collateral_coverage_floor: bool,
    pub coupon_interest_savings_million_yuan: f64,
    pub direct_block_sale_net_proceeds_million_yuan: f64,
    pub eb_exchange_effective_proceeds_million_yuan: f64,
    pub eb_over_direct_block_sale_net_advantage_million_yuan: f64,
    pub effective_exit_premium_over_spot_ratio: f64,
}

pub fn evaluate_cb_exchangeable_bond_pledge_cap_and_share_reduction_advantage(
    spec: &CbExchangeableBondShareReductionComparisonSpec,
) -> Result<CbExchangeableBondShareReductionComparisonReport, crate::errors::CcbError> {
    if !spec.eb_issue_par_million_yuan.is_finite()
        || !(10.0..=50_000.0).contains(&spec.eb_issue_par_million_yuan)
        || spec.eb_issue_par_million_yuan <= 10.0
        || !spec.current_stock_price.is_finite()
        || spec.current_stock_price <= 0.0
        || !spec.initial_exchange_price.is_finite()
        || !(0.5 * spec.current_stock_price..=2.5 * spec.current_stock_price)
            .contains(&spec.initial_exchange_price)
        || !spec.pledged_shares_million.is_finite()
        || spec.pledged_shares_million
            < spec.eb_issue_par_million_yuan / spec.initial_exchange_price
        || !spec.contractual_collateral_coverage_floor_ratio.is_finite()
        || !(1.0..=2.5).contains(&spec.contractual_collateral_coverage_floor_ratio)
        || !spec.proposed_downward_reset_exchange_price.is_finite()
        || spec.proposed_downward_reset_exchange_price <= 0.0
        || spec.proposed_downward_reset_exchange_price > spec.initial_exchange_price
        || !spec.eb_annual_coupon_rate.is_finite()
        || !(0.0..=0.10).contains(&spec.eb_annual_coupon_rate)
        || !spec.comparable_pledge_loan_interest_rate.is_finite()
        || spec.comparable_pledge_loan_interest_rate < spec.eb_annual_coupon_rate
        || spec.comparable_pledge_loan_interest_rate > 0.20
        || !spec.expected_holding_years_to_exchange.is_finite()
        || !(0.25..=5.0).contains(&spec.expected_holding_years_to_exchange)
        || spec.expected_holding_years_to_exchange <= 0.25
        || !spec.direct_block_sale_discount_and_impact_ratio.is_finite()
        || !(0.0..=0.20).contains(&spec.direct_block_sale_discount_and_impact_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable-bond pledge and share-reduction fields are outside their finite domains"
                .into(),
        ));
    }

    let initial_required_exchange_shares_million =
        spec.eb_issue_par_million_yuan / spec.initial_exchange_price;
    let current_collateral_market_value_million_yuan =
        spec.pledged_shares_million * spec.current_stock_price;
    let current_collateral_coverage_ratio =
        current_collateral_market_value_million_yuan / spec.eb_issue_par_million_yuan;
    let min_exchange_price_without_additional_share_topup =
        spec.eb_issue_par_million_yuan / spec.pledged_shares_million;
    let post_reset_required_exchange_shares_million =
        spec.eb_issue_par_million_yuan / spec.proposed_downward_reset_exchange_price;
    let additional_shares_topup_required_million =
        (post_reset_required_exchange_shares_million - spec.pledged_shares_million).max(0.0);
    let breaches_collateral_coverage_floor =
        current_collateral_coverage_ratio < spec.contractual_collateral_coverage_floor_ratio;
    let coupon_interest_savings_million_yuan = spec.eb_issue_par_million_yuan
        * (spec.comparable_pledge_loan_interest_rate - spec.eb_annual_coupon_rate)
        * spec.expected_holding_years_to_exchange;
    let direct_block_sale_net_proceeds_million_yuan = initial_required_exchange_shares_million
        * spec.current_stock_price
        * (1.0 - spec.direct_block_sale_discount_and_impact_ratio);
    let eb_exchange_effective_proceeds_million_yuan =
        spec.eb_issue_par_million_yuan + coupon_interest_savings_million_yuan;
    let eb_over_direct_block_sale_net_advantage_million_yuan =
        eb_exchange_effective_proceeds_million_yuan - direct_block_sale_net_proceeds_million_yuan;
    let effective_exit_premium_over_spot_ratio = (eb_exchange_effective_proceeds_million_yuan
        / (initial_required_exchange_shares_million * spec.current_stock_price))
        - 1.0;

    let report = CbExchangeableBondShareReductionComparisonReport {
        initial_required_exchange_shares_million,
        current_collateral_market_value_million_yuan,
        current_collateral_coverage_ratio,
        min_exchange_price_without_additional_share_topup,
        post_reset_required_exchange_shares_million,
        additional_shares_topup_required_million,
        breaches_collateral_coverage_floor,
        coupon_interest_savings_million_yuan,
        direct_block_sale_net_proceeds_million_yuan,
        eb_exchange_effective_proceeds_million_yuan,
        eb_over_direct_block_sale_net_advantage_million_yuan,
        effective_exit_premium_over_spot_ratio,
    };
    if [
        report.initial_required_exchange_shares_million,
        report.current_collateral_market_value_million_yuan,
        report.current_collateral_coverage_ratio,
        report.min_exchange_price_without_additional_share_topup,
        report.post_reset_required_exchange_shares_million,
        report.additional_shares_topup_required_million,
        report.coupon_interest_savings_million_yuan,
        report.direct_block_sale_net_proceeds_million_yuan,
        report.eb_exchange_effective_proceeds_million_yuan,
        report.eb_over_direct_block_sale_net_advantage_million_yuan,
        report.effective_exit_premium_over_spot_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable-bond pledge and share-reduction result is non-finite".into(),
        ));
    }
    Ok(report)
}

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
        (initial_market_value_million_yuan - repo_borrowing_balance_million_yuan).max(1e-6);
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
    let cash_freed_per_par_sold = (spec.cb_clean_price_per_100 / 100.0)
        * (1.0 - spec.shocked_standard_bond_conversion_ratio).max(0.05);
    let forced_cb_liquidation_par_to_cure_deficit_million_yuan =
        (standard_bond_deficit_shortfall_million_yuan / cash_freed_per_par_sold)
            .min(spec.cb_holding_par_million_yuan);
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareholderEquityPledgePressureSpec {
    pub current_stock_price_yuan: f64,
    pub pledge_initial_stock_price_yuan: f64,
    pub initial_loan_to_value_ratio: f64,
    pub warning_collateral_coverage_ratio: f64,
    pub liquidation_collateral_coverage_ratio: f64,
    pub insider_ownership_fraction: f64,
    pub pledged_fraction_of_insider_shares: f64,
    pub cb_outstanding_to_market_cap_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbShareholderEquityPledgePressureReport {
    pub loan_per_pledged_share_yuan: f64,
    pub current_collateral_coverage_ratio: f64,
    pub warning_trigger_stock_price_yuan: f64,
    pub liquidation_trigger_stock_price_yuan: f64,
    pub distance_to_liquidation_drawdown_fraction: f64,
    pub pledged_share_fraction_of_total_equity: f64,
    pub downward_reset_urgency_score: f64,
    pub pledge_distress_regime_code: u8,
}

pub fn evaluate_cb_shareholder_equity_pledge_margin_call_and_reset_urgency(
    spec: &CbShareholderEquityPledgePressureSpec,
) -> Result<CbShareholderEquityPledgePressureReport, crate::errors::CcbError> {
    let valid = spec.current_stock_price_yuan.is_finite()
        && spec.pledge_initial_stock_price_yuan.is_finite()
        && spec.initial_loan_to_value_ratio.is_finite()
        && spec.warning_collateral_coverage_ratio.is_finite()
        && spec.liquidation_collateral_coverage_ratio.is_finite()
        && spec.insider_ownership_fraction.is_finite()
        && spec.pledged_fraction_of_insider_shares.is_finite()
        && spec.cb_outstanding_to_market_cap_ratio.is_finite()
        && spec.current_stock_price_yuan > 1.0
        && spec.current_stock_price_yuan <= 1_000.0
        && spec.pledge_initial_stock_price_yuan > 1.0
        && spec.pledge_initial_stock_price_yuan <= 1_000.0
        && (0.20..=0.70).contains(&spec.initial_loan_to_value_ratio)
        && (1.35..=1.80).contains(&spec.warning_collateral_coverage_ratio)
        && (1.15..=1.50).contains(&spec.liquidation_collateral_coverage_ratio)
        && spec.liquidation_collateral_coverage_ratio < spec.warning_collateral_coverage_ratio
        && (0.05..=0.85).contains(&spec.insider_ownership_fraction)
        && (0.05..=1.0).contains(&spec.pledged_fraction_of_insider_shares)
        && (0.01..=0.50).contains(&spec.cb_outstanding_to_market_cap_ratio);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB shareholder equity-pledge pressure input is invalid".into(),
        ));
    }

    let loan_per_pledged_share_yuan =
        spec.pledge_initial_stock_price_yuan * spec.initial_loan_to_value_ratio;
    let current_collateral_coverage_ratio =
        spec.current_stock_price_yuan / loan_per_pledged_share_yuan;
    let warning_trigger_stock_price_yuan =
        loan_per_pledged_share_yuan * spec.warning_collateral_coverage_ratio;
    let liquidation_trigger_stock_price_yuan =
        loan_per_pledged_share_yuan * spec.liquidation_collateral_coverage_ratio;
    let distance_to_liquidation_drawdown_fraction = ((spec.current_stock_price_yuan
        - liquidation_trigger_stock_price_yuan)
        / spec.current_stock_price_yuan)
        .max(0.0);
    let pledged_share_fraction_of_total_equity =
        spec.insider_ownership_fraction * spec.pledged_fraction_of_insider_shares;
    let coverage_shortfall = ((spec.warning_collateral_coverage_ratio
        - current_collateral_coverage_ratio)
        / (spec.warning_collateral_coverage_ratio - spec.liquidation_collateral_coverage_ratio))
        .clamp(0.0, 1.5);
    let downward_reset_urgency_score = (0.50 * spec.pledged_fraction_of_insider_shares
        + 0.30 * coverage_shortfall
        + 0.20 * (spec.cb_outstanding_to_market_cap_ratio / 0.25).min(1.0))
    .clamp(0.0, 1.0);
    let pledge_distress_regime_code =
        if spec.current_stock_price_yuan <= liquidation_trigger_stock_price_yuan {
            3
        } else if spec.current_stock_price_yuan <= warning_trigger_stock_price_yuan {
            2
        } else {
            1
        };
    let report = CbShareholderEquityPledgePressureReport {
        loan_per_pledged_share_yuan,
        current_collateral_coverage_ratio,
        warning_trigger_stock_price_yuan,
        liquidation_trigger_stock_price_yuan,
        distance_to_liquidation_drawdown_fraction,
        pledged_share_fraction_of_total_equity,
        downward_reset_urgency_score,
        pledge_distress_regime_code,
    };
    let numeric_fields = [
        report.loan_per_pledged_share_yuan,
        report.current_collateral_coverage_ratio,
        report.warning_trigger_stock_price_yuan,
        report.liquidation_trigger_stock_price_yuan,
        report.distance_to_liquidation_drawdown_fraction,
        report.pledged_share_fraction_of_total_equity,
        report.downward_reset_urgency_score,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB shareholder equity-pledge pressure result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbVsExchangeableBondRelativeValueSpec {
    pub underlying_stock_price_yuan: f64,
    pub eb_market_price_yuan: f64,
    pub eb_exchange_price_yuan: f64,
    pub eb_pure_bond_floor_yuan: f64,
    pub eb_pledged_shares_to_full_exchange_shares_ratio: f64,
    pub eb_issuer_pre_exchange_ownership_fraction: f64,
    pub eb_full_exchange_ownership_dilution_to_issuer: f64,
    pub eb_issuer_minimum_control_ownership_floor: f64,
    pub sibling_cb_market_price_yuan: f64,
    pub sibling_cb_conversion_price_yuan: f64,
    pub sibling_cb_total_equity_dilution_fraction: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbVsExchangeableBondRelativeValueReport {
    pub eb_exchange_parity_100: f64,
    pub eb_exchange_premium_rate: f64,
    pub eb_pledge_collateral_coverage_ratio: f64,
    pub eb_issuer_post_exchange_ownership_fraction: f64,
    pub does_full_eb_exchange_breach_control_floor: bool,
    pub sibling_cb_dilution_adjusted_parity_100: f64,
    pub sibling_cb_effective_conversion_premium_rate: f64,
    pub cb_minus_eb_effective_premium_spread_bps: f64,
    pub is_eb_cheaper_on_dilution_adjusted_basis: bool,
}

pub fn evaluate_cb_vs_exchangeable_bond_collateral_and_relative_value(
    spec: &CbVsExchangeableBondRelativeValueSpec,
) -> Result<CbVsExchangeableBondRelativeValueReport, crate::errors::CcbError> {
    let valid = [
        spec.underlying_stock_price_yuan,
        spec.eb_market_price_yuan,
        spec.eb_exchange_price_yuan,
        spec.eb_pure_bond_floor_yuan,
        spec.eb_pledged_shares_to_full_exchange_shares_ratio,
        spec.eb_issuer_pre_exchange_ownership_fraction,
        spec.eb_full_exchange_ownership_dilution_to_issuer,
        spec.eb_issuer_minimum_control_ownership_floor,
        spec.sibling_cb_market_price_yuan,
        spec.sibling_cb_conversion_price_yuan,
        spec.sibling_cb_total_equity_dilution_fraction,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.underlying_stock_price_yuan > 1.0
        && spec.underlying_stock_price_yuan <= 1_000.0
        && (60.0..=300.0).contains(&spec.eb_market_price_yuan)
        && spec.eb_exchange_price_yuan > 1.0
        && spec.eb_exchange_price_yuan <= 1_000.0
        && (50.0..=130.0).contains(&spec.eb_pure_bond_floor_yuan)
        && spec.eb_pure_bond_floor_yuan <= spec.eb_market_price_yuan
        && (1.0..=3.0).contains(&spec.eb_pledged_shares_to_full_exchange_shares_ratio)
        && (0.05..=0.85).contains(&spec.eb_issuer_pre_exchange_ownership_fraction)
        && (0.005..=0.40).contains(&spec.eb_full_exchange_ownership_dilution_to_issuer)
        && spec.eb_full_exchange_ownership_dilution_to_issuer
            < spec.eb_issuer_pre_exchange_ownership_fraction
        && (0.0..=0.70).contains(&spec.eb_issuer_minimum_control_ownership_floor)
        && (60.0..=300.0).contains(&spec.sibling_cb_market_price_yuan)
        && spec.sibling_cb_conversion_price_yuan > 1.0
        && spec.sibling_cb_conversion_price_yuan <= 1_000.0
        && (0.005..=0.40).contains(&spec.sibling_cb_total_equity_dilution_fraction);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB versus exchangeable bond relative-value input is invalid".into(),
        ));
    }

    let eb_exchange_parity_100 =
        100.0 * spec.underlying_stock_price_yuan / spec.eb_exchange_price_yuan;
    let eb_exchange_premium_rate =
        (spec.eb_market_price_yuan - eb_exchange_parity_100) / eb_exchange_parity_100;
    let eb_pledge_collateral_coverage_ratio =
        spec.eb_pledged_shares_to_full_exchange_shares_ratio * (eb_exchange_parity_100 / 100.0);
    let eb_issuer_post_exchange_ownership_fraction = spec.eb_issuer_pre_exchange_ownership_fraction
        - spec.eb_full_exchange_ownership_dilution_to_issuer;
    let does_full_eb_exchange_breach_control_floor =
        eb_issuer_post_exchange_ownership_fraction < spec.eb_issuer_minimum_control_ownership_floor;
    let raw_cb_parity_100 =
        100.0 * spec.underlying_stock_price_yuan / spec.sibling_cb_conversion_price_yuan;
    let sibling_cb_dilution_adjusted_parity_100 =
        raw_cb_parity_100 / (1.0 + spec.sibling_cb_total_equity_dilution_fraction);
    let sibling_cb_effective_conversion_premium_rate = (spec.sibling_cb_market_price_yuan
        - sibling_cb_dilution_adjusted_parity_100)
        / sibling_cb_dilution_adjusted_parity_100;
    let cb_minus_eb_effective_premium_spread_bps =
        10_000.0 * (sibling_cb_effective_conversion_premium_rate - eb_exchange_premium_rate);
    let report = CbVsExchangeableBondRelativeValueReport {
        eb_exchange_parity_100,
        eb_exchange_premium_rate,
        eb_pledge_collateral_coverage_ratio,
        eb_issuer_post_exchange_ownership_fraction,
        does_full_eb_exchange_breach_control_floor,
        sibling_cb_dilution_adjusted_parity_100,
        sibling_cb_effective_conversion_premium_rate,
        cb_minus_eb_effective_premium_spread_bps,
        is_eb_cheaper_on_dilution_adjusted_basis: cb_minus_eb_effective_premium_spread_bps > 1e-6,
    };
    let numeric_fields = [
        report.eb_exchange_parity_100,
        report.eb_exchange_premium_rate,
        report.eb_pledge_collateral_coverage_ratio,
        report.eb_issuer_post_exchange_ownership_fraction,
        report.sibling_cb_dilution_adjusted_parity_100,
        report.sibling_cb_effective_conversion_premium_rate,
        report.cb_minus_eb_effective_premium_spread_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB versus exchangeable bond relative-value result is non-finite".into(),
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubParCreditDistressTriageSpec {
    pub market_cb_price_yuan: f64,
    pub stock_price_yuan: f64,
    pub conversion_price_yuan: f64,
    pub maturity_redemption_price_yuan: f64,
    pub remaining_years_to_maturity: f64,
    pub unrestricted_cash_and_operating_cf_billion_yuan: f64,
    pub short_term_debt_ex_cb_billion_yuan: f64,
    pub outstanding_cb_par_billion_yuan: f64,
    pub estimated_senior_unsecured_recovery_rate: f64,
    pub post_reset_target_cb_valuation_yuan: f64,
    pub implied_cumulative_default_probability: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubParCreditDistressTriageReport {
    pub conversion_value_yuan: f64,
    pub unencumbered_cash_to_short_term_debt_coverage: f64,
    pub pull_to_maturity_yield_annualized: f64,
    pub distressed_recovery_floor_yuan: f64,
    pub downside_loss_to_recovery_floor_fraction: f64,
    pub reset_revaluation_upside_return_fraction: f64,
    pub risk_adjusted_expected_payoff_ratio: f64,
    pub credit_triage_regime_code: u8,
}

pub fn evaluate_cb_sub_par_credit_distress_triage_and_recovery_payoff(
    spec: &CbSubParCreditDistressTriageSpec,
) -> Result<CbSubParCreditDistressTriageReport, crate::errors::CcbError> {
    let valid = [
        spec.market_cb_price_yuan,
        spec.stock_price_yuan,
        spec.conversion_price_yuan,
        spec.maturity_redemption_price_yuan,
        spec.remaining_years_to_maturity,
        spec.unrestricted_cash_and_operating_cf_billion_yuan,
        spec.short_term_debt_ex_cb_billion_yuan,
        spec.outstanding_cb_par_billion_yuan,
        spec.estimated_senior_unsecured_recovery_rate,
        spec.post_reset_target_cb_valuation_yuan,
        spec.implied_cumulative_default_probability,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (30.0..=100.0).contains(&spec.market_cb_price_yuan)
        && (0.50..=200.0).contains(&spec.stock_price_yuan)
        && (1.0..=300.0).contains(&spec.conversion_price_yuan)
        && (100.0..=130.0).contains(&spec.maturity_redemption_price_yuan)
        && (0.20..=6.0).contains(&spec.remaining_years_to_maturity)
        && (0.0..=500.0).contains(&spec.unrestricted_cash_and_operating_cf_billion_yuan)
        && (0.0..=500.0).contains(&spec.short_term_debt_ex_cb_billion_yuan)
        && (0.05..=50.0).contains(&spec.outstanding_cb_par_billion_yuan)
        && (0.05..=0.85).contains(&spec.estimated_senior_unsecured_recovery_rate)
        && spec.market_cb_price_yuan <= spec.post_reset_target_cb_valuation_yuan
        && spec.post_reset_target_cb_valuation_yuan <= 140.0
        && (0.01..=0.95).contains(&spec.implied_cumulative_default_probability);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-par credit distress triage input is invalid".into(),
        ));
    }

    let conversion_value_yuan = (100.0 / spec.conversion_price_yuan) * spec.stock_price_yuan;
    let unencumbered_cash_to_short_term_debt_coverage = spec
        .unrestricted_cash_and_operating_cf_billion_yuan
        / (spec.short_term_debt_ex_cb_billion_yuan + spec.outstanding_cb_par_billion_yuan);
    let pull_to_maturity_yield_annualized = (spec.maturity_redemption_price_yuan
        / spec.market_cb_price_yuan)
        .powf(1.0 / spec.remaining_years_to_maturity)
        - 1.0;
    let distressed_recovery_floor_yuan = 100.0 * spec.estimated_senior_unsecured_recovery_rate;
    let downside_loss_to_recovery_floor_fraction =
        ((spec.market_cb_price_yuan - distressed_recovery_floor_yuan) / spec.market_cb_price_yuan)
            .max(0.0);
    let reset_revaluation_upside_return_fraction = ((spec.post_reset_target_cb_valuation_yuan
        - spec.market_cb_price_yuan)
        / spec.market_cb_price_yuan)
        .max(0.0);
    let risk_adjusted_expected_payoff_ratio = (1.0 - spec.implied_cumulative_default_probability)
        * reset_revaluation_upside_return_fraction
        - spec.implied_cumulative_default_probability * downside_loss_to_recovery_floor_fraction;
    let credit_triage_regime_code = if spec.stock_price_yuan < 1.20
        || unencumbered_cash_to_short_term_debt_coverage < 0.50
        || risk_adjusted_expected_payoff_ratio < 0.0
    {
        3
    } else if unencumbered_cash_to_short_term_debt_coverage >= 1.0
        && risk_adjusted_expected_payoff_ratio >= 0.10
    {
        1
    } else {
        2
    };
    let report = CbSubParCreditDistressTriageReport {
        conversion_value_yuan,
        unencumbered_cash_to_short_term_debt_coverage,
        pull_to_maturity_yield_annualized,
        distressed_recovery_floor_yuan,
        downside_loss_to_recovery_floor_fraction,
        reset_revaluation_upside_return_fraction,
        risk_adjusted_expected_payoff_ratio,
        credit_triage_regime_code,
    };
    let numeric_fields = [
        report.conversion_value_yuan,
        report.unencumbered_cash_to_short_term_debt_coverage,
        report.pull_to_maturity_yield_annualized,
        report.distressed_recovery_floor_yuan,
        report.downside_loss_to_recovery_floor_fraction,
        report.reset_revaluation_upside_return_fraction,
        report.risk_adjusted_expected_payoff_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-par credit distress triage result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGuaranteeAndPledgeCreditEnhancementSpec {
    pub outstanding_cb_principal_and_interest_billion_yuan: f64,
    pub pledged_asset_market_value_billion_yuan: f64,
    pub contractual_maintenance_coverage_ratio: f64,
    pub standalone_issuer_credit_spread_bps: f64,
    pub guarantor_credit_spread_bps: f64,
    pub guarantor_credit_substitution_weight: f64,
    pub guarantor_default_correlation: f64,
    pub unenhanced_pure_bond_floor_yuan: f64,
    pub effective_bond_floor_duration_years: f64,
}

impl CbGuaranteeAndPledgeCreditEnhancementSpec {
    /// Bridge principal, floor and duration; explicit enhancement assumptions
    /// remain subject to evaluator validation.
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pledged_asset_market_value_billion_yuan: f64,
        contractual_maintenance_coverage_ratio: f64,
        standalone_issuer_credit_spread_bps: f64,
        guarantor_credit_spread_bps: f64,
        guarantor_credit_substitution_weight: f64,
        guarantor_default_correlation: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let outstanding_cb_principal_and_interest_billion_yuan =
            (ctx.contract.state.outstanding_principal / 1_000.0).clamp(0.05, 50.0);
        let unenhanced_pure_bond_floor_yuan = bridge.engine_bond_floor_per_100.clamp(60.0, 115.0);
        let effective_bond_floor_duration_years = bridge.remaining_maturity_years.clamp(0.20, 6.0);
        Ok(Self {
            outstanding_cb_principal_and_interest_billion_yuan,
            pledged_asset_market_value_billion_yuan,
            contractual_maintenance_coverage_ratio,
            standalone_issuer_credit_spread_bps,
            guarantor_credit_spread_bps,
            guarantor_credit_substitution_weight,
            guarantor_default_correlation,
            unenhanced_pure_bond_floor_yuan,
            effective_bond_floor_duration_years,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGuaranteeAndPledgeCreditEnhancementReport {
    pub pledged_collateral_coverage_ratio: f64,
    pub collateral_top_up_shortfall_billion_yuan: f64,
    pub is_collateral_top_up_triggered: bool,
    pub effective_enhanced_credit_spread_bps: f64,
    pub credit_enhancement_spread_compression_bps: f64,
    pub pure_bond_floor_uplift_yuan: f64,
    pub enhanced_pure_bond_floor_yuan: f64,
}

pub fn evaluate_cb_guarantee_and_pledge_credit_enhancement(
    spec: &CbGuaranteeAndPledgeCreditEnhancementSpec,
) -> Result<CbGuaranteeAndPledgeCreditEnhancementReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_cb_principal_and_interest_billion_yuan,
        spec.pledged_asset_market_value_billion_yuan,
        spec.contractual_maintenance_coverage_ratio,
        spec.standalone_issuer_credit_spread_bps,
        spec.guarantor_credit_spread_bps,
        spec.guarantor_credit_substitution_weight,
        spec.guarantor_default_correlation,
        spec.unenhanced_pure_bond_floor_yuan,
        spec.effective_bond_floor_duration_years,
    ];
    let valid = all_finite(&finite_fields)
        && (0.05..=50.0).contains(&spec.outstanding_cb_principal_and_interest_billion_yuan)
        && (0.0..=100.0).contains(&spec.pledged_asset_market_value_billion_yuan)
        && (1.0..=3.0).contains(&spec.contractual_maintenance_coverage_ratio)
        && (50.0..=1_500.0).contains(&spec.standalone_issuer_credit_spread_bps)
        && (10.0..=spec.standalone_issuer_credit_spread_bps)
            .contains(&spec.guarantor_credit_spread_bps)
        && (0.0..=1.0).contains(&spec.guarantor_credit_substitution_weight)
        && (0.0..=0.90).contains(&spec.guarantor_default_correlation)
        && (60.0..=115.0).contains(&spec.unenhanced_pure_bond_floor_yuan)
        && (0.20..=6.0).contains(&spec.effective_bond_floor_duration_years);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB guarantee and pledge credit enhancement input is invalid".into(),
        ));
    }

    let pledged_collateral_coverage_ratio = spec.pledged_asset_market_value_billion_yuan
        / spec.outstanding_cb_principal_and_interest_billion_yuan;
    let collateral_top_up_shortfall_billion_yuan = (spec.contractual_maintenance_coverage_ratio
        * spec.outstanding_cb_principal_and_interest_billion_yuan
        - spec.pledged_asset_market_value_billion_yuan)
        .max(0.0);
    let is_collateral_top_up_triggered =
        pledged_collateral_coverage_ratio < spec.contractual_maintenance_coverage_ratio;
    let effective_enhanced_credit_spread_bps = (spec.standalone_issuer_credit_spread_bps
        * (1.0
            - spec.guarantor_credit_substitution_weight
                * (1.0 - spec.guarantor_default_correlation)))
        .max(spec.guarantor_credit_spread_bps);
    let credit_enhancement_spread_compression_bps =
        (spec.standalone_issuer_credit_spread_bps - effective_enhanced_credit_spread_bps).max(0.0);
    let pure_bond_floor_uplift_yuan = spec.unenhanced_pure_bond_floor_yuan
        * (credit_enhancement_spread_compression_bps / 10_000.0)
        * spec.effective_bond_floor_duration_years;
    let enhanced_pure_bond_floor_yuan =
        spec.unenhanced_pure_bond_floor_yuan + pure_bond_floor_uplift_yuan;
    let report = CbGuaranteeAndPledgeCreditEnhancementReport {
        pledged_collateral_coverage_ratio,
        collateral_top_up_shortfall_billion_yuan,
        is_collateral_top_up_triggered,
        effective_enhanced_credit_spread_bps,
        credit_enhancement_spread_compression_bps,
        pure_bond_floor_uplift_yuan,
        enhanced_pure_bond_floor_yuan,
    };
    let numeric_fields = [
        report.pledged_collateral_coverage_ratio,
        report.collateral_top_up_shortfall_billion_yuan,
        report.effective_enhanced_credit_spread_bps,
        report.credit_enhancement_spread_compression_bps,
        report.pure_bond_floor_uplift_yuan,
        report.enhanced_pure_bond_floor_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB guarantee and pledge credit enhancement result is non-finite".into(),
        ));
    }
    Ok(report)
}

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
    let post_shock_standard_bond_quota_million_yuan = spec.held_cb_par_million_yuan
        * (spec.post_shock_cb_price_yuan / 100.0)
        * spec.post_shock_csdc_conversion_factor;
    let standard_bond_collateral_deficit_million_yuan = (spec
        .outstanding_repo_borrowing_million_yuan
        - post_shock_standard_bond_quota_million_yuan)
        .max(0.0);
    let unbuffered_margin_shortfall_million_yuan = (standard_bond_collateral_deficit_million_yuan
        - spec.available_cash_margin_buffer_million_yuan)
        .max(0.0);
    let effective_cash_release_per_yuan_sold =
        (1.0 - spec.post_shock_csdc_conversion_factor).max(0.10);
    let forced_cb_liquidation_market_value_million_yuan =
        unbuffered_margin_shortfall_million_yuan / effective_cash_release_per_yuan_sold;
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

/// Inputs for a Chinese convertible-bond collective claim under the Supreme
/// People's Court misrepresentation-loss framework.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpcBondDisputeCollectiveClaimSpec {
    pub holder_cb_par_principal_yuan: f64,
    pub acquisition_dirty_price_per_100: f64,
    pub post_disclosure_benchmark_price_per_100: f64,
    pub insolvent_issuer_direct_recovery_rate_of_par: f64,
    pub spc_systemic_market_risk_deduction_ratio: f64,
    pub lead_underwriter_joint_liability_cap_ratio: f64,
    pub auditor_and_rating_joint_liability_cap_ratio: f64,
    pub trustee_collective_litigation_fee_rate: f64,
    pub expected_litigation_collection_years: f64,
    pub annual_litigation_discount_rate: f64,
}

impl CbSpcBondDisputeCollectiveClaimSpec {
    /// Build a collective-claim specification from the resolved CB analytics
    /// bridge, using its effective dirty price as the post-disclosure market
    /// benchmark.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        holder_cb_par_principal_yuan: f64,
        acquisition_dirty_price_per_100: f64,
        insolvent_issuer_direct_recovery_rate_of_par: f64,
        spc_systemic_market_risk_deduction_ratio: f64,
        lead_underwriter_joint_liability_cap_ratio: f64,
        auditor_and_rating_joint_liability_cap_ratio: f64,
        trustee_collective_litigation_fee_rate: f64,
        expected_litigation_collection_years: f64,
        annual_litigation_discount_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            holder_cb_par_principal_yuan,
            acquisition_dirty_price_per_100,
            post_disclosure_benchmark_price_per_100: bridge
                .effective_dirty_price_per_100
                .min(acquisition_dirty_price_per_100),
            insolvent_issuer_direct_recovery_rate_of_par,
            spc_systemic_market_risk_deduction_ratio,
            lead_underwriter_joint_liability_cap_ratio,
            auditor_and_rating_joint_liability_cap_ratio,
            trustee_collective_litigation_fee_rate,
            expected_litigation_collection_years,
            annual_litigation_discount_rate,
        };
        validate_cb_spc_bond_dispute_collective_claim_spec(&candidate)?;
        Ok(candidate)
    }
}

/// Recovery and intermediary-liability outputs for a Chinese CB collective
/// misrepresentation claim.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpcBondDisputeCollectiveClaimReport {
    pub gross_price_drop_claim_yuan: f64,
    pub issuer_direct_payout_yuan: f64,
    pub unrecovered_principal_shortfall_yuan: f64,
    pub compensable_misrepresentation_loss_base_yuan: f64,
    pub combined_intermediary_joint_liability_cap_ratio: f64,
    pub third_party_intermediary_compensation_yuan: f64,
    pub net_discounted_total_recovery_per_100_par_yuan: f64,
    pub litigation_incremental_uplift_per_100_par_yuan: f64,
    pub is_collective_litigation_net_accretive: bool,
}

fn validate_cb_spc_bond_dispute_collective_claim_spec(
    spec: &CbSpcBondDisputeCollectiveClaimSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.holder_cb_par_principal_yuan,
        spec.acquisition_dirty_price_per_100,
        spec.post_disclosure_benchmark_price_per_100,
        spec.insolvent_issuer_direct_recovery_rate_of_par,
        spec.spc_systemic_market_risk_deduction_ratio,
        spec.lead_underwriter_joint_liability_cap_ratio,
        spec.auditor_and_rating_joint_liability_cap_ratio,
        spec.trustee_collective_litigation_fee_rate,
        spec.expected_litigation_collection_years,
        spec.annual_litigation_discount_rate,
    ];
    let valid = all_finite(&finite)
        && spec.holder_cb_par_principal_yuan > 0.0
        && spec.acquisition_dirty_price_per_100 > 0.0
        && spec.acquisition_dirty_price_per_100 <= 300.0
        && spec.post_disclosure_benchmark_price_per_100 > 0.0
        && spec.post_disclosure_benchmark_price_per_100 <= spec.acquisition_dirty_price_per_100
        && (0.0..=1.0).contains(&spec.insolvent_issuer_direct_recovery_rate_of_par)
        && (0.0..=0.90).contains(&spec.spc_systemic_market_risk_deduction_ratio)
        && (0.0..=1.0).contains(&spec.lead_underwriter_joint_liability_cap_ratio)
        && (0.0..=1.0).contains(&spec.auditor_and_rating_joint_liability_cap_ratio)
        && (0.0..0.30).contains(&spec.trustee_collective_litigation_fee_rate)
        && spec.expected_litigation_collection_years > 0.0
        && spec.expected_litigation_collection_years <= 10.0
        && (0.0..=0.30).contains(&spec.annual_litigation_discount_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid SPC collective claim input".into(),
        ));
    }
    Ok(())
}

/// Evaluate gross price-drop loss, issuer recovery, and capped intermediary
/// compensation for a Chinese CB collective representative action.
pub fn evaluate_cb_spc_bond_dispute_collective_claim(
    spec: &CbSpcBondDisputeCollectiveClaimSpec,
) -> Result<CbSpcBondDisputeCollectiveClaimReport, crate::errors::CcbError> {
    validate_cb_spc_bond_dispute_collective_claim_spec(spec)?;
    let units_of_100_par = spec.holder_cb_par_principal_yuan / 100.0;
    let gross_price_drop_claim_yuan = units_of_100_par
        * (spec.acquisition_dirty_price_per_100 - spec.post_disclosure_benchmark_price_per_100);
    let issuer_direct_payout_yuan =
        spec.holder_cb_par_principal_yuan * spec.insolvent_issuer_direct_recovery_rate_of_par;
    let unrecovered_principal_shortfall_yuan =
        (units_of_100_par * spec.acquisition_dirty_price_per_100 - issuer_direct_payout_yuan)
            .max(0.0);
    let compensable_misrepresentation_loss_base_yuan = gross_price_drop_claim_yuan
        .min(unrecovered_principal_shortfall_yuan)
        * (1.0 - spec.spc_systemic_market_risk_deduction_ratio);
    let combined_intermediary_joint_liability_cap_ratio = (spec
        .lead_underwriter_joint_liability_cap_ratio
        + spec.auditor_and_rating_joint_liability_cap_ratio)
        .min(1.0);
    let third_party_intermediary_compensation_yuan = compensable_misrepresentation_loss_base_yuan
        * combined_intermediary_joint_liability_cap_ratio;
    let litigation_discount_factor =
        (-spec.annual_litigation_discount_rate * spec.expected_litigation_collection_years).exp();
    let net_litigation_recovery_yuan = issuer_direct_payout_yuan
        + third_party_intermediary_compensation_yuan
            * (1.0 - spec.trustee_collective_litigation_fee_rate)
            * litigation_discount_factor;
    let net_discounted_total_recovery_per_100_par_yuan =
        100.0 * net_litigation_recovery_yuan / spec.holder_cb_par_principal_yuan;
    let litigation_incremental_uplift_per_100_par_yuan =
        net_discounted_total_recovery_per_100_par_yuan
            - 100.0 * spec.insolvent_issuer_direct_recovery_rate_of_par;
    let report = CbSpcBondDisputeCollectiveClaimReport {
        gross_price_drop_claim_yuan,
        issuer_direct_payout_yuan,
        unrecovered_principal_shortfall_yuan,
        compensable_misrepresentation_loss_base_yuan,
        combined_intermediary_joint_liability_cap_ratio,
        third_party_intermediary_compensation_yuan,
        net_discounted_total_recovery_per_100_par_yuan,
        litigation_incremental_uplift_per_100_par_yuan,
        is_collective_litigation_net_accretive: litigation_incremental_uplift_per_100_par_yuan
            > 0.0,
    };
    let values = [
        report.gross_price_drop_claim_yuan,
        report.issuer_direct_payout_yuan,
        report.unrecovered_principal_shortfall_yuan,
        report.compensable_misrepresentation_loss_base_yuan,
        report.combined_intermediary_joint_liability_cap_ratio,
        report.third_party_intermediary_compensation_yuan,
        report.net_discounted_total_recovery_per_100_par_yuan,
        report.litigation_incremental_uplift_per_100_par_yuan,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "SPC collective claim result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Two-tier collateral maintenance inputs for an exchangeable bond (EB).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondCollateralMaintenanceSpec {
    pub outstanding_eb_principal_million_yuan: f64,
    pub unpaid_accrued_interest_million_yuan: f64,
    pub pledged_shares_million: f64,
    pub current_underlying_stock_price_yuan: f64,
    pub additional_cash_collateral_million_yuan: f64,
    pub warning_maintenance_ratio: f64,
    pub replenishment_trigger_ratio: f64,
    pub target_post_replenishment_ratio: f64,
    pub excess_release_threshold_ratio: f64,
}

impl CbExchangeableBondCollateralMaintenanceSpec {
    /// Resolve principal and spot while retaining the two-tier maintenance schema.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        unpaid_accrued_interest_million_yuan: f64,
        pledged_shares_million: f64,
        additional_cash_collateral_million_yuan: f64,
        warning_maintenance_ratio: f64,
        replenishment_trigger_ratio: f64,
        target_post_replenishment_ratio: f64,
        excess_release_threshold_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _ = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            outstanding_eb_principal_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 50_000.0),
            unpaid_accrued_interest_million_yuan,
            pledged_shares_million,
            current_underlying_stock_price_yuan: ctx.market.spot.clamp(1.0, 500.0),
            additional_cash_collateral_million_yuan,
            warning_maintenance_ratio,
            replenishment_trigger_ratio,
            target_post_replenishment_ratio,
            excess_release_threshold_ratio,
        };
        let _ = evaluate_cb_exchangeable_bond_collateral_maintenance_and_release(&spec)?;
        Ok(spec)
    }
}

/// Maintenance, replenishment, and excess-release actions for an exchangeable
/// bond collateral pool.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondCollateralMaintenanceReport {
    pub total_secured_obligation_million_yuan: f64,
    pub total_collateral_market_value_million_yuan: f64,
    pub current_collateral_maintenance_ratio: f64,
    pub is_below_warning_line: bool,
    pub is_replenishment_triggered: bool,
    pub required_top_up_collateral_million_yuan: f64,
    pub required_top_up_shares_million: f64,
    pub releasable_excess_shares_million: f64,
}

/// Evaluate warning-line replenishment and above-threshold excess collateral
/// release for a two-tier exchangeable-bond collateral arrangement.
pub fn evaluate_cb_exchangeable_bond_collateral_maintenance_and_release(
    spec: &CbExchangeableBondCollateralMaintenanceSpec,
) -> Result<CbExchangeableBondCollateralMaintenanceReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_eb_principal_million_yuan,
        spec.unpaid_accrued_interest_million_yuan,
        spec.pledged_shares_million,
        spec.current_underlying_stock_price_yuan,
        spec.additional_cash_collateral_million_yuan,
        spec.warning_maintenance_ratio,
        spec.replenishment_trigger_ratio,
        spec.target_post_replenishment_ratio,
        spec.excess_release_threshold_ratio,
    ];
    let valid = all_finite(&finite_fields)
        && (10.0..=50_000.0).contains(&spec.outstanding_eb_principal_million_yuan)
        && (0.0..=5_000.0).contains(&spec.unpaid_accrued_interest_million_yuan)
        && (1.0..=10_000.0).contains(&spec.pledged_shares_million)
        && (1.0..=500.0).contains(&spec.current_underlying_stock_price_yuan)
        && (0.0..=10_000.0).contains(&spec.additional_cash_collateral_million_yuan)
        && (1.05..=2.00).contains(&spec.replenishment_trigger_ratio)
        && (1.10..=2.20).contains(&spec.warning_maintenance_ratio)
        && spec.warning_maintenance_ratio >= spec.replenishment_trigger_ratio
        && (1.15..=2.50).contains(&spec.target_post_replenishment_ratio)
        && spec.target_post_replenishment_ratio >= spec.warning_maintenance_ratio
        && (1.30..=3.00).contains(&spec.excess_release_threshold_ratio)
        && spec.excess_release_threshold_ratio > spec.target_post_replenishment_ratio;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable-bond collateral maintenance input is invalid".into(),
        ));
    }

    let total_secured_obligation_million_yuan =
        spec.outstanding_eb_principal_million_yuan + spec.unpaid_accrued_interest_million_yuan;
    let total_collateral_market_value_million_yuan = spec.pledged_shares_million
        * spec.current_underlying_stock_price_yuan
        + spec.additional_cash_collateral_million_yuan;
    let current_collateral_maintenance_ratio =
        total_collateral_market_value_million_yuan / total_secured_obligation_million_yuan;
    let is_below_warning_line =
        current_collateral_maintenance_ratio < spec.warning_maintenance_ratio;
    let is_replenishment_triggered =
        current_collateral_maintenance_ratio < spec.replenishment_trigger_ratio;
    let required_top_up_collateral_million_yuan = if is_replenishment_triggered {
        (spec.target_post_replenishment_ratio * total_secured_obligation_million_yuan
            - total_collateral_market_value_million_yuan)
            .max(0.0)
    } else {
        0.0
    };
    let required_top_up_shares_million =
        required_top_up_collateral_million_yuan / spec.current_underlying_stock_price_yuan;
    let releasable_excess_value_million_yuan = (total_collateral_market_value_million_yuan
        - spec.excess_release_threshold_ratio * total_secured_obligation_million_yuan)
        .max(0.0);
    let releasable_excess_shares_million = (releasable_excess_value_million_yuan
        / spec.current_underlying_stock_price_yuan)
        .min(spec.pledged_shares_million);
    let report = CbExchangeableBondCollateralMaintenanceReport {
        total_secured_obligation_million_yuan,
        total_collateral_market_value_million_yuan,
        current_collateral_maintenance_ratio,
        is_below_warning_line,
        is_replenishment_triggered,
        required_top_up_collateral_million_yuan,
        required_top_up_shares_million,
        releasable_excess_shares_million,
    };
    let numeric_fields = [
        report.total_secured_obligation_million_yuan,
        report.total_collateral_market_value_million_yuan,
        report.current_collateral_maintenance_ratio,
        report.required_top_up_collateral_million_yuan,
        report.required_top_up_shares_million,
        report.releasable_excess_shares_million,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable-bond collateral maintenance result is non-finite".into(),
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

/// Inputs for a court-supervised Chinese convertible-bond bankruptcy
/// reorganization recovery waterfall.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankruptcyReorganizationWaterfallSpec {
    pub investor_claim_principal_and_interest_yuan: f64,
    pub small_claim_full_cash_cap_yuan: f64,
    pub excess_claim_retained_debt_weight: f64,
    pub retained_debt_coupon_rate: f64,
    pub retained_debt_extension_years: f64,
    pub post_reorg_credit_discount_yield: f64,
    pub judicial_debt_to_equity_offset_price_yuan: f64,
    pub expected_post_reorg_stock_price_yuan: f64,
}

impl CbBankruptcyReorganizationWaterfallSpec {
    /// Construct a recovery specification from the resolved CB context and
    /// accrued interest bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        held_cb_par_yuan: f64,
        small_claim_full_cash_cap_yuan: f64,
        excess_claim_retained_debt_weight: f64,
        retained_debt_coupon_rate: f64,
        retained_debt_extension_years: f64,
        post_reorg_credit_discount_yield: f64,
        judicial_debt_to_equity_offset_price_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            investor_claim_principal_and_interest_yuan: held_cb_par_yuan
                * ((100.0 + bridge.accrued_interest_per_100) / 100.0),
            small_claim_full_cash_cap_yuan,
            excess_claim_retained_debt_weight,
            retained_debt_coupon_rate,
            retained_debt_extension_years,
            post_reorg_credit_discount_yield,
            judicial_debt_to_equity_offset_price_yuan,
            expected_post_reorg_stock_price_yuan: ctx.market.spot,
        };
        if !cb_bankruptcy_reorganization_waterfall_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB bankruptcy reorganization waterfall input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Present-value and mark-to-market recovery outputs for the reorganization
/// settlement waterfall.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankruptcyReorganizationWaterfallReport {
    pub immediate_cash_tranche_recovery_yuan: f64,
    pub excess_claim_subject_to_haircut_yuan: f64,
    pub retained_debt_present_value_yuan: f64,
    pub allotted_debt_swap_shares: f64,
    pub debt_swap_equity_market_value_yuan: f64,
    pub total_economic_recovery_value_yuan: f64,
    pub blended_economic_recovery_rate: f64,
    pub implied_fair_cb_price_per_100: f64,
}

fn cb_bankruptcy_reorganization_waterfall_inputs_valid(
    spec: &CbBankruptcyReorganizationWaterfallSpec,
) -> bool {
    let finite_fields = [
        spec.investor_claim_principal_and_interest_yuan,
        spec.small_claim_full_cash_cap_yuan,
        spec.excess_claim_retained_debt_weight,
        spec.retained_debt_coupon_rate,
        spec.retained_debt_extension_years,
        spec.post_reorg_credit_discount_yield,
        spec.judicial_debt_to_equity_offset_price_yuan,
        spec.expected_post_reorg_stock_price_yuan,
    ];
    all_finite(&finite_fields)
        && spec.investor_claim_principal_and_interest_yuan > 0.0
        && spec.small_claim_full_cash_cap_yuan >= 0.0
        && (0.0..=1.0).contains(&spec.excess_claim_retained_debt_weight)
        && (0.0..=0.15).contains(&spec.retained_debt_coupon_rate)
        && spec.retained_debt_extension_years > 0.0
        && spec.retained_debt_extension_years <= 15.0
        && spec.post_reorg_credit_discount_yield > 0.0
        && spec.post_reorg_credit_discount_yield <= 0.35
        && spec.judicial_debt_to_equity_offset_price_yuan > 0.0
        && spec.expected_post_reorg_stock_price_yuan > 0.0
}

/// Evaluate the cash, retained-debt, and debt-for-equity recovery waterfall.
pub fn evaluate_cb_bankruptcy_reorganization_debt_equity_waterfall(
    spec: &CbBankruptcyReorganizationWaterfallSpec,
) -> Result<CbBankruptcyReorganizationWaterfallReport, crate::errors::CcbError> {
    if !cb_bankruptcy_reorganization_waterfall_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bankruptcy reorganization waterfall input is invalid".into(),
        ));
    }

    let immediate_cash_tranche_recovery_yuan = spec
        .investor_claim_principal_and_interest_yuan
        .min(spec.small_claim_full_cash_cap_yuan);
    let excess_claim_subject_to_haircut_yuan = (spec.investor_claim_principal_and_interest_yuan
        - immediate_cash_tranche_recovery_yuan)
        .max(0.0);
    let retained_debt_par_yuan =
        excess_claim_subject_to_haircut_yuan * spec.excess_claim_retained_debt_weight;
    let y = spec.post_reorg_credit_discount_yield;
    let t = spec.retained_debt_extension_years;
    let df_retained = (-y * t).exp();
    let annuity_factor = -(-y * t).exp_m1() / y;
    let retained_debt_present_value_yuan =
        retained_debt_par_yuan * (spec.retained_debt_coupon_rate * annuity_factor + df_retained);
    let equity_swap_claim_yuan =
        excess_claim_subject_to_haircut_yuan * (1.0 - spec.excess_claim_retained_debt_weight);
    let allotted_debt_swap_shares =
        equity_swap_claim_yuan / spec.judicial_debt_to_equity_offset_price_yuan;
    let debt_swap_equity_market_value_yuan =
        allotted_debt_swap_shares * spec.expected_post_reorg_stock_price_yuan;
    let total_economic_recovery_value_yuan = immediate_cash_tranche_recovery_yuan
        + retained_debt_present_value_yuan
        + debt_swap_equity_market_value_yuan;
    let blended_economic_recovery_rate =
        total_economic_recovery_value_yuan / spec.investor_claim_principal_and_interest_yuan;
    let implied_fair_cb_price_per_100 = 100.0 * blended_economic_recovery_rate;
    let report = CbBankruptcyReorganizationWaterfallReport {
        immediate_cash_tranche_recovery_yuan,
        excess_claim_subject_to_haircut_yuan,
        retained_debt_present_value_yuan,
        allotted_debt_swap_shares,
        debt_swap_equity_market_value_yuan,
        total_economic_recovery_value_yuan,
        blended_economic_recovery_rate,
        implied_fair_cb_price_per_100,
    };
    let outputs = [
        report.immediate_cash_tranche_recovery_yuan,
        report.excess_claim_subject_to_haircut_yuan,
        report.retained_debt_present_value_yuan,
        report.allotted_debt_swap_shares,
        report.debt_swap_equity_market_value_yuan,
        report.total_economic_recovery_value_yuan,
        report.blended_economic_recovery_rate,
        report.implied_fair_cb_price_per_100,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB bankruptcy reorganization waterfall result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for separating a Chinese convertible-bond sub-risk-free discount
/// into balance-sheet credit stress and liquidity/forced-selling overshoot.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubParCreditVsLiquidityDecompositionSpec {
    pub market_clean_price: f64,
    pub risk_free_bond_floor: f64,
    pub maturity_redemption_price: f64,
    pub remaining_years: f64,
    pub modified_duration_years: f64,
    pub base_credit_spread_bps: f64,
    pub short_term_debt_to_cash_ratio: f64,
    pub major_shareholder_pledge_ratio: f64,
    pub audit_opinion_penalty_bps: f64,
    pub annual_default_hazard_rate: f64,
    pub distressed_recovery_rate_of_par: f64,
    pub target_hurdle_yield: f64,
}

/// Credit, liquidity, survival, and default-adjusted yield decomposition for
/// a sub-par Chinese convertible bond.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSubParCreditVsLiquidityDecompositionReport {
    pub total_sub_rf_discount: f64,
    pub fundamental_credit_spread_bps: f64,
    pub fundamental_credit_bond_floor: f64,
    pub fundamental_credit_discount_component: f64,
    pub residual_liquidity_overshoot_discount: f64,
    pub liquidity_share_of_total_discount: f64,
    pub cumulative_survival_probability: f64,
    pub expected_terminal_payoff: f64,
    pub unadjusted_continuous_ytm: f64,
    pub default_adjusted_expected_ytm: f64,
    pub breakeven_recovery_rate_at_hurdle: f64,
    pub is_golden_pit_liquidity_mispricing: bool,
}

fn validate_cb_sub_par_credit_vs_liquidity_spec(
    spec: &CbSubParCreditVsLiquidityDecompositionSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite = [
        spec.market_clean_price,
        spec.risk_free_bond_floor,
        spec.maturity_redemption_price,
        spec.remaining_years,
        spec.modified_duration_years,
        spec.base_credit_spread_bps,
        spec.short_term_debt_to_cash_ratio,
        spec.major_shareholder_pledge_ratio,
        spec.audit_opinion_penalty_bps,
        spec.annual_default_hazard_rate,
        spec.distressed_recovery_rate_of_par,
        spec.target_hurdle_yield,
    ];
    let valid = all_finite(&finite)
        && spec.market_clean_price > 0.0
        && spec.market_clean_price < 200.0
        && spec.risk_free_bond_floor > 0.0
        && spec.risk_free_bond_floor <= 200.0
        && (100.0..=200.0).contains(&spec.maturity_redemption_price)
        && spec.remaining_years > 0.0
        && spec.remaining_years <= 10.0
        && spec.modified_duration_years > 0.0
        && spec.modified_duration_years <= spec.remaining_years
        && (0.0..=5000.0).contains(&spec.base_credit_spread_bps)
        && (0.0..=50.0).contains(&spec.short_term_debt_to_cash_ratio)
        && (0.0..=1.0).contains(&spec.major_shareholder_pledge_ratio)
        && (0.0..=3000.0).contains(&spec.audit_opinion_penalty_bps)
        && (0.0..=1.0).contains(&spec.annual_default_hazard_rate)
        && (0.0..=1.0).contains(&spec.distressed_recovery_rate_of_par)
        && (-0.50..=1.0).contains(&spec.target_hurdle_yield);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB sub-par credit-versus-liquidity decomposition inputs".into(),
        ));
    }
    Ok(())
}

impl CbSubParCreditVsLiquidityDecompositionSpec {
    /// Build the decomposition inputs from a resolved contract and market
    /// context while preserving the existing bridge field layout.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        risk_free_bond_floor: f64,
        modified_duration_years: f64,
        base_credit_spread_bps: f64,
        short_term_debt_to_cash_ratio: f64,
        major_shareholder_pledge_ratio: f64,
        audit_opinion_penalty_bps: f64,
        annual_default_hazard_rate: f64,
        distressed_recovery_rate_of_par: f64,
        target_hurdle_yield: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let face_per_unit = ctx.contract.spec.spec.face_per_unit;
        if !face_per_unit.is_finite() || face_per_unit <= 0.0 {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "contract face_per_unit must be finite and positive".into(),
            ));
        }
        let accrued = accrued_interest_per_100(ctx.contract);
        let market_clean_price = if let Some(dirty) = ctx.market_dirty_price_per_100 {
            dirty - accrued
        } else if let Some(report) = ctx.valuation_report {
            report.model_price * 100.0 / face_per_unit - accrued
        } else {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "market clean price is unavailable in analytics context".into(),
            ));
        };
        let remaining_years = ((i64::from(ctx.contract.spec.spec.maturity_date.days())
            - i64::from(ctx.contract.valuation_date.days())) as f64
            / 365.0)
            .max(1e-4);
        let spec = Self {
            market_clean_price,
            risk_free_bond_floor,
            maturity_redemption_price: ctx.contract.spec.spec.maturity_redemption_pct,
            remaining_years,
            modified_duration_years,
            base_credit_spread_bps,
            short_term_debt_to_cash_ratio,
            major_shareholder_pledge_ratio,
            audit_opinion_penalty_bps,
            annual_default_hazard_rate,
            distressed_recovery_rate_of_par,
            target_hurdle_yield,
        };
        validate_cb_sub_par_credit_vs_liquidity_spec(&spec)?;
        Ok(spec)
    }
}

/// Evaluate the credit-stress versus liquidity-discount and default-adjusted
/// yield decomposition for a Chinese convertible bond.
pub fn evaluate_cb_sub_par_credit_vs_liquidity_decomposition(
    spec: &CbSubParCreditVsLiquidityDecompositionSpec,
) -> Result<CbSubParCreditVsLiquidityDecompositionReport, crate::errors::CcbError> {
    validate_cb_sub_par_credit_vs_liquidity_spec(spec)?;
    let total_sub_rf_discount = (spec.risk_free_bond_floor - spec.market_clean_price).max(0.0);
    let fundamental_credit_spread_bps = spec.base_credit_spread_bps
        + 50.0 * (spec.short_term_debt_to_cash_ratio - 1.0).max(0.0)
        + 200.0 * (spec.major_shareholder_pledge_ratio - 0.50).max(0.0)
        + spec.audit_opinion_penalty_bps;
    let fundamental_credit_bond_floor = spec.risk_free_bond_floor
        * (-(fundamental_credit_spread_bps / 10_000.0) * spec.modified_duration_years).exp();
    let fundamental_credit_discount_component = (spec.risk_free_bond_floor
        - fundamental_credit_bond_floor)
        .max(0.0)
        .min(total_sub_rf_discount);
    let residual_liquidity_overshoot_discount =
        (total_sub_rf_discount - fundamental_credit_discount_component).max(0.0);
    let liquidity_share_of_total_discount = if total_sub_rf_discount > 1e-12 {
        residual_liquidity_overshoot_discount / total_sub_rf_discount
    } else {
        0.0
    };
    let cumulative_survival_probability =
        (-spec.annual_default_hazard_rate * spec.remaining_years).exp();
    let expected_terminal_payoff = cumulative_survival_probability * spec.maturity_redemption_price
        + (1.0 - cumulative_survival_probability) * (100.0 * spec.distressed_recovery_rate_of_par);
    let unadjusted_continuous_ytm =
        (spec.maturity_redemption_price / spec.market_clean_price).ln() / spec.remaining_years;
    let default_adjusted_expected_ytm = if expected_terminal_payoff > 1e-12 {
        (expected_terminal_payoff / spec.market_clean_price).ln() / spec.remaining_years
    } else {
        -1.0
    };
    let required_expected_payoff =
        spec.market_clean_price * (spec.target_hurdle_yield * spec.remaining_years).exp();
    let default_probability = 1.0 - cumulative_survival_probability;
    let breakeven_recovery_rate_at_hurdle = if default_probability <= 1e-12 {
        0.0
    } else {
        ((required_expected_payoff
            - cumulative_survival_probability * spec.maturity_redemption_price)
            / (100.0 * default_probability))
            .clamp(0.0, 1.0)
    };
    let is_golden_pit_liquidity_mispricing = spec.market_clean_price
        < fundamental_credit_bond_floor
        && liquidity_share_of_total_discount >= 0.35
        && default_adjusted_expected_ytm >= spec.target_hurdle_yield
        && spec.major_shareholder_pledge_ratio <= 0.70
        && spec.audit_opinion_penalty_bps == 0.0;
    let report = CbSubParCreditVsLiquidityDecompositionReport {
        total_sub_rf_discount,
        fundamental_credit_spread_bps,
        fundamental_credit_bond_floor,
        fundamental_credit_discount_component,
        residual_liquidity_overshoot_discount,
        liquidity_share_of_total_discount,
        cumulative_survival_probability,
        expected_terminal_payoff,
        unadjusted_continuous_ytm,
        default_adjusted_expected_ytm,
        breakeven_recovery_rate_at_hurdle,
        is_golden_pit_liquidity_mispricing,
    };
    let values = [
        report.total_sub_rf_discount,
        report.fundamental_credit_spread_bps,
        report.fundamental_credit_bond_floor,
        report.fundamental_credit_discount_component,
        report.residual_liquidity_overshoot_discount,
        report.liquidity_share_of_total_discount,
        report.cumulative_survival_probability,
        report.expected_terminal_payoff,
        report.unadjusted_continuous_ytm,
        report.default_adjusted_expected_ytm,
        report.breakeven_recovery_rate_at_hurdle,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sub-par credit-versus-liquidity result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a CRMW-protected, repo-financed synthetic convertible-bond
/// asset swap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrmwSyntheticAssetSwapSpec {
    pub cb_dirty_price_per_100: f64,
    pub cb_promised_ytm_annual: f64,
    pub remaining_maturity_years: f64,
    pub crmw_protection_notional_ratio: f64,
    pub crmw_upfront_fee_bps: f64,
    pub crmw_running_spread_bps: f64,
    pub repo_funding_rate_annual: f64,
    pub csdc_repo_pledge_haircut_ratio: f64,
    pub embedded_equity_call_value_per_100: f64,
    pub unhedged_default_recovery_rate: f64,
}

impl CbCrmwSyntheticAssetSwapSpec {
    /// Construct the synthetic asset-swap inputs from the resolved CB
    /// contract/market bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_promised_ytm_annual: f64,
        crmw_protection_notional_ratio: f64,
        crmw_upfront_fee_bps: f64,
        crmw_running_spread_bps: f64,
        repo_funding_rate_annual: f64,
        csdc_repo_pledge_haircut_ratio: f64,
        unhedged_default_recovery_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            cb_promised_ytm_annual,
            remaining_maturity_years: bridge.remaining_maturity_years.clamp(0.05, 10.0),
            crmw_protection_notional_ratio,
            crmw_upfront_fee_bps,
            crmw_running_spread_bps,
            repo_funding_rate_annual,
            csdc_repo_pledge_haircut_ratio,
            embedded_equity_call_value_per_100: (bridge.effective_dirty_price_per_100
                - bridge.engine_bond_floor_per_100)
                .clamp(0.0, 200.0),
            unhedged_default_recovery_rate,
        };
        if !cb_crmw_synthetic_asset_swap_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CRMW synthetic asset-swap input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Results for a CRMW-protected, repo-financed synthetic asset swap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrmwSyntheticAssetSwapReport {
    pub annualized_crmw_protection_cost_rate: f64,
    pub unlevered_credit_hedged_net_carry_rate: f64,
    pub self_funded_equity_margin_per_100: f64,
    pub levered_credit_hedged_carry_roe: f64,
    pub default_event_net_payout_per_100: f64,
    pub default_jump_to_par_windfall_per_100: f64,
    pub synthetic_package_economic_surplus_per_100: f64,
    pub is_negative_basis_arbitrage_locked: bool,
}

fn cb_crmw_synthetic_asset_swap_inputs_valid(spec: &CbCrmwSyntheticAssetSwapSpec) -> bool {
    let finite_fields = [
        spec.cb_dirty_price_per_100,
        spec.cb_promised_ytm_annual,
        spec.remaining_maturity_years,
        spec.crmw_protection_notional_ratio,
        spec.crmw_upfront_fee_bps,
        spec.crmw_running_spread_bps,
        spec.repo_funding_rate_annual,
        spec.csdc_repo_pledge_haircut_ratio,
        spec.embedded_equity_call_value_per_100,
        spec.unhedged_default_recovery_rate,
    ];
    all_finite(&finite_fields)
        && spec.cb_dirty_price_per_100 > 0.0
        && spec.cb_dirty_price_per_100 <= 300.0
        && (-0.20..=1.0).contains(&spec.cb_promised_ytm_annual)
        && spec.remaining_maturity_years > 0.0
        && spec.remaining_maturity_years <= 10.0
        && spec.crmw_protection_notional_ratio > 0.0
        && spec.crmw_protection_notional_ratio <= 1.0
        && (0.0..=2_000.0).contains(&spec.crmw_upfront_fee_bps)
        && (0.0..=2_000.0).contains(&spec.crmw_running_spread_bps)
        && (0.0..=0.25).contains(&spec.repo_funding_rate_annual)
        && spec.csdc_repo_pledge_haircut_ratio > 0.0
        && spec.csdc_repo_pledge_haircut_ratio < 1.0
        && (0.0..=200.0).contains(&spec.embedded_equity_call_value_per_100)
        && (0.0..=1.0).contains(&spec.unhedged_default_recovery_rate)
}

/// Evaluate CRMW protection cost, repo leverage, and default jump-to-par
/// economics for a synthetic convertible asset swap.
pub fn evaluate_cb_crmw_synthetic_asset_swap(
    spec: &CbCrmwSyntheticAssetSwapSpec,
) -> Result<CbCrmwSyntheticAssetSwapReport, crate::errors::CcbError> {
    if !cb_crmw_synthetic_asset_swap_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CRMW synthetic asset-swap input is invalid".into(),
        ));
    }
    let annualized_crmw_protection_cost_rate =
        (spec.crmw_upfront_fee_bps / spec.remaining_maturity_years + spec.crmw_running_spread_bps)
            * 1e-4
            * spec.crmw_protection_notional_ratio;
    let unlevered_credit_hedged_net_carry_rate =
        spec.cb_promised_ytm_annual - annualized_crmw_protection_cost_rate;
    let repo_borrowed_cash_per_100 =
        spec.cb_dirty_price_per_100 * (1.0 - spec.csdc_repo_pledge_haircut_ratio);
    let self_funded_equity_margin_per_100 =
        spec.cb_dirty_price_per_100 * spec.csdc_repo_pledge_haircut_ratio;
    let levered_credit_hedged_carry_roe = (spec.cb_dirty_price_per_100
        * unlevered_credit_hedged_net_carry_rate
        - repo_borrowed_cash_per_100 * spec.repo_funding_rate_annual)
        / self_funded_equity_margin_per_100;
    let default_event_net_payout_per_100 = 100.0
        * (spec.crmw_protection_notional_ratio
            + (1.0 - spec.crmw_protection_notional_ratio) * spec.unhedged_default_recovery_rate);
    let default_jump_to_par_windfall_per_100 =
        default_event_net_payout_per_100 - spec.cb_dirty_price_per_100;
    let synthetic_package_economic_surplus_per_100 = spec.embedded_equity_call_value_per_100
        + spec.cb_dirty_price_per_100
            * unlevered_credit_hedged_net_carry_rate
            * spec.remaining_maturity_years;
    let report = CbCrmwSyntheticAssetSwapReport {
        annualized_crmw_protection_cost_rate,
        unlevered_credit_hedged_net_carry_rate,
        self_funded_equity_margin_per_100,
        levered_credit_hedged_carry_roe,
        default_event_net_payout_per_100,
        default_jump_to_par_windfall_per_100,
        synthetic_package_economic_surplus_per_100,
        is_negative_basis_arbitrage_locked: unlevered_credit_hedged_net_carry_rate > 0.0
            && default_jump_to_par_windfall_per_100 >= 0.0,
    };
    let numeric_fields = [
        report.annualized_crmw_protection_cost_rate,
        report.unlevered_credit_hedged_net_carry_rate,
        report.self_funded_equity_margin_per_100,
        report.levered_credit_hedged_carry_roe,
        report.default_event_net_payout_per_100,
        report.default_jump_to_par_windfall_per_100,
        report.synthetic_package_economic_surplus_per_100,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CRMW synthetic asset-swap result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderPledgeResetGameSpec {
    pub total_common_shares_million: f64,
    pub controller_ownership_fraction: f64,
    pub controller_pledged_share_fraction_of_holdings: f64,
    pub controller_pledge_loan_balance_million_yuan: f64,
    pub broker_margin_call_coverage_ratio: f64,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub proposed_reset_conversion_price_yuan: f64,
    pub outstanding_cb_par_million_yuan: f64,
    pub minimum_control_retention_ownership_floor: f64,
}

impl CbControllingShareholderPledgeResetGameSpec {
    /// Combine current contract terms with caller-supplied ownership and pledge assumptions.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        total_common_shares_million: f64,
        controller_ownership_fraction: f64,
        controller_pledged_share_fraction_of_holdings: f64,
        controller_pledge_loan_balance_million_yuan: f64,
        broker_margin_call_coverage_ratio: f64,
        proposed_reset_conversion_price_yuan: f64,
        minimum_control_retention_ownership_floor: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            total_common_shares_million,
            controller_ownership_fraction,
            controller_pledged_share_fraction_of_holdings,
            controller_pledge_loan_balance_million_yuan,
            broker_margin_call_coverage_ratio,
            current_stock_price_yuan: ctx.market.spot,
            current_conversion_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date),
            proposed_reset_conversion_price_yuan,
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 50_000.0),
            minimum_control_retention_ownership_floor,
        };
        evaluate_cb_controlling_shareholder_pledge_and_reset_game(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderPledgeResetGameReport {
    pub controller_pledged_shares_million: f64,
    pub current_pledge_collateral_coverage_ratio: f64,
    pub margin_call_trigger_stock_price_yuan: f64,
    pub stock_distance_to_margin_call_pct: f64,
    pub pre_reset_full_conversion_controller_stake: f64,
    pub post_reset_full_conversion_controller_stake: f64,
    pub additional_controller_dilution_from_reset: f64,
    pub minimum_conversion_price_preserving_control_yuan: f64,
    pub is_forced_reset_incentive_aligned_and_control_safe: bool,
}

pub fn evaluate_cb_controlling_shareholder_pledge_and_reset_game(
    spec: &CbControllingShareholderPledgeResetGameSpec,
) -> Result<CbControllingShareholderPledgeResetGameReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.total_common_shares_million,
        spec.controller_ownership_fraction,
        spec.controller_pledged_share_fraction_of_holdings,
        spec.controller_pledge_loan_balance_million_yuan,
        spec.broker_margin_call_coverage_ratio,
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.proposed_reset_conversion_price_yuan,
        spec.outstanding_cb_par_million_yuan,
        spec.minimum_control_retention_ownership_floor,
    ];
    let valid = all_finite(&finite_fields)
        && (10.0..=500_000.0).contains(&spec.total_common_shares_million)
        && (0.10..=0.90).contains(&spec.controller_ownership_fraction)
        && (0.05..=1.0).contains(&spec.controller_pledged_share_fraction_of_holdings)
        && (5.0..=100_000.0).contains(&spec.controller_pledge_loan_balance_million_yuan)
        && (1.10..=2.00).contains(&spec.broker_margin_call_coverage_ratio)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (0.5..=500.0).contains(&spec.current_conversion_price_yuan)
        && (0.5..=500.0).contains(&spec.proposed_reset_conversion_price_yuan)
        && spec.proposed_reset_conversion_price_yuan <= spec.current_conversion_price_yuan
        && (10.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (0.05..=0.75).contains(&spec.minimum_control_retention_ownership_floor)
        && spec.minimum_control_retention_ownership_floor < spec.controller_ownership_fraction;
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb controlling shareholder pledge reset game spec".to_string(),
        ));
    }

    let controller_pledged_shares_million = spec.total_common_shares_million
        * spec.controller_ownership_fraction
        * spec.controller_pledged_share_fraction_of_holdings;
    let current_pledge_collateral_coverage_ratio = (controller_pledged_shares_million
        * spec.current_stock_price_yuan)
        / spec.controller_pledge_loan_balance_million_yuan;
    let margin_call_trigger_stock_price_yuan = (spec.controller_pledge_loan_balance_million_yuan
        * spec.broker_margin_call_coverage_ratio)
        / controller_pledged_shares_million;
    let stock_distance_to_margin_call_pct = (spec.current_stock_price_yuan
        - margin_call_trigger_stock_price_yuan)
        / spec.current_stock_price_yuan;
    let pre_reset_new_shares =
        spec.outstanding_cb_par_million_yuan / spec.current_conversion_price_yuan;
    let post_reset_new_shares =
        spec.outstanding_cb_par_million_yuan / spec.proposed_reset_conversion_price_yuan;
    let controller_shares = spec.total_common_shares_million * spec.controller_ownership_fraction;
    let pre_reset_full_conversion_controller_stake =
        controller_shares / (spec.total_common_shares_million + pre_reset_new_shares);
    let post_reset_full_conversion_controller_stake =
        controller_shares / (spec.total_common_shares_million + post_reset_new_shares);
    let additional_controller_dilution_from_reset =
        pre_reset_full_conversion_controller_stake - post_reset_full_conversion_controller_stake;
    let minimum_conversion_price_preserving_control_yuan = (spec.outstanding_cb_par_million_yuan
        * spec.minimum_control_retention_ownership_floor)
        / (spec.total_common_shares_million
            * (spec.controller_ownership_fraction
                - spec.minimum_control_retention_ownership_floor)
                .max(1e-4));
    let report = CbControllingShareholderPledgeResetGameReport {
        controller_pledged_shares_million,
        current_pledge_collateral_coverage_ratio,
        margin_call_trigger_stock_price_yuan,
        stock_distance_to_margin_call_pct,
        pre_reset_full_conversion_controller_stake,
        post_reset_full_conversion_controller_stake,
        additional_controller_dilution_from_reset,
        minimum_conversion_price_preserving_control_yuan,
        is_forced_reset_incentive_aligned_and_control_safe: current_pledge_collateral_coverage_ratio
            < 1.80
            && post_reset_full_conversion_controller_stake
                >= spec.minimum_control_retention_ownership_floor
            && spec.proposed_reset_conversion_price_yuan < spec.current_conversion_price_yuan,
    };
    let numeric_fields = [
        report.controller_pledged_shares_million,
        report.current_pledge_collateral_coverage_ratio,
        report.margin_call_trigger_stock_price_yuan,
        report.stock_distance_to_margin_call_pct,
        report.pre_reset_full_conversion_controller_stake,
        report.post_reset_full_conversion_controller_stake,
        report.additional_controller_dilution_from_reset,
        report.minimum_conversion_price_preserving_control_yuan,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb controlling shareholder pledge reset game spec".to_string(),
        ));
    }
    Ok(report)
}

/// Joint-and-several guarantee and first-priority collateral recovery inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditEnhancementGuaranteeValuationSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub issuer_standalone_default_prob_annual: f64,
    pub guarantor_default_prob_annual: f64,
    pub issuer_guarantor_default_correlation: f64,
    pub issuer_unsecured_recovery_rate: f64,
    pub pledged_collateral_market_value_million_yuan: f64,
    pub collateral_distressed_liquidation_haircut: f64,
    pub unenhanced_pure_bond_floor_per_100: f64,
    pub remaining_maturity_years: f64,
}

impl CbCreditEnhancementGuaranteeValuationSpec {
    /// Bridge the floor and maturity, retaining the existing resolved-principal
    /// proxy convention. The core state is per unit, not issue-level million-yuan
    /// par; callers with issue data should replace the explicit outstanding par.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        issuer_standalone_default_prob_annual: f64,
        guarantor_default_prob_annual: f64,
        issuer_guarantor_default_correlation: f64,
        issuer_unsecured_recovery_rate: f64,
        pledged_collateral_market_value_million_yuan: f64,
        collateral_distressed_liquidation_haircut: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(10.0, 50_000.0),
            issuer_standalone_default_prob_annual,
            guarantor_default_prob_annual,
            issuer_guarantor_default_correlation,
            issuer_unsecured_recovery_rate,
            pledged_collateral_market_value_million_yuan,
            collateral_distressed_liquidation_haircut,
            unenhanced_pure_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 104.0),
            remaining_maturity_years: bridge.remaining_maturity_years.clamp(0.10, 6.0),
        };
        evaluate_cb_credit_enhancement_guarantee_and_pledge_uplift(&spec)?;
        Ok(spec)
    }
}

/// Correlated-default loss reduction, secured recovery, and bond-floor uplift.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCreditEnhancementGuaranteeValuationReport {
    pub joint_issuer_guarantor_default_prob_annual: f64,
    pub default_probability_reduction_factor: f64,
    pub distressed_collateral_coverage_ratio: f64,
    pub enhanced_loss_given_default_rate: f64,
    pub annual_credit_spread_compression_bps: f64,
    pub guarantee_bond_floor_uplift_per_100: f64,
    pub enhanced_pure_bond_floor_per_100: f64,
    pub qualifies_for_rating_notch_upgrade: bool,
}

/// Apply the specified clipped Lucas Bernoulli joint-default approximation and
/// collateral-first recovery waterfall. The rating flag is a scenario screen,
/// not a rating-agency decision or a guarantee-enforceability determination.
pub fn evaluate_cb_credit_enhancement_guarantee_and_pledge_uplift(
    spec: &CbCreditEnhancementGuaranteeValuationSpec,
) -> Result<CbCreditEnhancementGuaranteeValuationReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_cb_par_million_yuan,
        spec.issuer_standalone_default_prob_annual,
        spec.guarantor_default_prob_annual,
        spec.issuer_guarantor_default_correlation,
        spec.issuer_unsecured_recovery_rate,
        spec.pledged_collateral_market_value_million_yuan,
        spec.collateral_distressed_liquidation_haircut,
        spec.unenhanced_pure_bond_floor_per_100,
        spec.remaining_maturity_years,
    ];
    let valid = all_finite(&finite_fields)
        && (10.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (0.0005..=0.50).contains(&spec.issuer_standalone_default_prob_annual)
        && (0.0..=spec.issuer_standalone_default_prob_annual)
            .contains(&spec.guarantor_default_prob_annual)
        && (-0.20..=0.95).contains(&spec.issuer_guarantor_default_correlation)
        && (0.0..=0.90).contains(&spec.issuer_unsecured_recovery_rate)
        && (0.0..=100_000.0).contains(&spec.pledged_collateral_market_value_million_yuan)
        && (0.0..=0.90).contains(&spec.collateral_distressed_liquidation_haircut)
        && (40.0..=105.0).contains(&spec.unenhanced_pure_bond_floor_per_100)
        && (0.05..=6.0).contains(&spec.remaining_maturity_years);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb credit enhancement guarantee valuation spec".to_string(),
        ));
    }

    let p_i = spec.issuer_standalone_default_prob_annual;
    let p_g = spec.guarantor_default_prob_annual;
    let rho = spec.issuer_guarantor_default_correlation;
    let joint_issuer_guarantor_default_prob_annual =
        (p_i * p_g + rho * (p_i * (1.0 - p_i) * p_g * (1.0 - p_g)).sqrt()).clamp(0.0, p_i);
    let default_probability_reduction_factor =
        1.0 - joint_issuer_guarantor_default_prob_annual / p_i;
    let distressed_collateral_coverage_ratio = (spec.pledged_collateral_market_value_million_yuan
        * (1.0 - spec.collateral_distressed_liquidation_haircut))
        / spec.outstanding_cb_par_million_yuan;
    let total_recovery = (distressed_collateral_coverage_ratio
        + (1.0 - distressed_collateral_coverage_ratio.min(1.0))
            * spec.issuer_unsecured_recovery_rate)
        .min(1.0);
    let unenhanced_lgd = 1.0 - spec.issuer_unsecured_recovery_rate;
    let enhanced_loss_given_default_rate = 1.0 - total_recovery;
    let annual_credit_spread_compression_bps = (p_i * unenhanced_lgd
        - joint_issuer_guarantor_default_prob_annual * enhanced_loss_given_default_rate)
        * 10_000.0;
    let enhanced_pure_bond_floor_per_100 = (spec.unenhanced_pure_bond_floor_per_100
        * (annual_credit_spread_compression_bps * 1e-4 * spec.remaining_maturity_years).exp())
    .min(105.0);
    let guarantee_bond_floor_uplift_per_100 =
        enhanced_pure_bond_floor_per_100 - spec.unenhanced_pure_bond_floor_per_100;
    let qualifies_for_rating_notch_upgrade = annual_credit_spread_compression_bps >= 50.0
        || distressed_collateral_coverage_ratio >= 1.20;
    let report = CbCreditEnhancementGuaranteeValuationReport {
        joint_issuer_guarantor_default_prob_annual,
        default_probability_reduction_factor,
        distressed_collateral_coverage_ratio,
        enhanced_loss_given_default_rate,
        annual_credit_spread_compression_bps,
        guarantee_bond_floor_uplift_per_100,
        enhanced_pure_bond_floor_per_100,
        qualifies_for_rating_notch_upgrade,
    };
    if [
        report.joint_issuer_guarantor_default_prob_annual,
        report.default_probability_reduction_factor,
        report.distressed_collateral_coverage_ratio,
        report.enhanced_loss_given_default_rate,
        report.annual_credit_spread_compression_bps,
        report.guarantee_bond_floor_uplift_per_100,
        report.enhanced_pure_bond_floor_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb credit enhancement guarantee valuation spec".to_string(),
        ));
    }
    Ok(report)
}

/// Same-underlying CB new-share dilution versus EB existing pledged-share exchange.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDualInstrumentCbVsEbArbitrageSpec {
    pub underlying_stock_price_yuan: f64,
    pub cb_dirty_price_per_100: f64,
    pub cb_conversion_price_yuan: f64,
    pub cb_bond_floor_per_100: f64,
    pub cb_outstanding_par_million_yuan: f64,
    pub eb_dirty_price_per_100: f64,
    pub eb_exchange_price_yuan: f64,
    pub eb_bond_floor_per_100: f64,
    pub listed_company_total_shares_million: f64,
    pub round_trip_pair_execution_cost_bps: f64,
}

impl CbDualInstrumentCbVsEbArbitrageSpec {
    /// Bridge prices and floor using the existing resolved-principal proxy
    /// convention. The core state holds per-unit principal, not issue-level
    /// million-yuan par; replace the explicit outstanding par with issue data.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        eb_dirty_price_per_100: f64,
        eb_exchange_price_yuan: f64,
        eb_bond_floor_per_100: f64,
        listed_company_total_shares_million: f64,
        round_trip_pair_execution_cost_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let spec = Self {
            underlying_stock_price_yuan: ctx.market.spot,
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            cb_conversion_price_yuan,
            cb_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 120.0),
            cb_outstanding_par_million_yuan: ctx.contract.state.outstanding_principal.max(10.0),
            eb_dirty_price_per_100,
            eb_exchange_price_yuan,
            eb_bond_floor_per_100,
            listed_company_total_shares_million,
            round_trip_pair_execution_cost_bps,
        };
        let _ = evaluate_cb_dual_instrument_cb_vs_eb_capital_structure_arbitrage(&spec)?;
        Ok(spec)
    }
}

/// Dilution-adjusted premium spread, parity hedge, and friction-net relative value.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDualInstrumentCbVsEbArbitrageReport {
    pub cb_undiluted_parity_per_100: f64,
    pub cb_dilution_adjusted_parity_per_100: f64,
    pub eb_non_dilutive_parity_per_100: f64,
    pub cb_effective_conversion_premium_rate: f64,
    pub eb_effective_exchange_premium_rate: f64,
    pub cb_minus_eb_premium_spread_bps: f64,
    pub bond_floor_cushion_differential_per_100: f64,
    pub parity_neutral_eb_to_cb_hedge_ratio: f64,
    pub net_capital_structure_arbitrage_edge_bps: f64,
    pub recommends_long_eb_short_cb_convergence: bool,
}

/// Compare a listed-company CB with a shareholder EB on the same A-share.
/// Only CB conversion adds shares; EB exchange transfers existing pledged
/// shares. The directional flag is a premium-convergence screen, not a claim
/// that borrow, credit, collateral, or contractual risks are eliminated.
pub fn evaluate_cb_dual_instrument_cb_vs_eb_capital_structure_arbitrage(
    spec: &CbDualInstrumentCbVsEbArbitrageSpec,
) -> Result<CbDualInstrumentCbVsEbArbitrageReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.underlying_stock_price_yuan,
        spec.cb_dirty_price_per_100,
        spec.cb_conversion_price_yuan,
        spec.cb_bond_floor_per_100,
        spec.cb_outstanding_par_million_yuan,
        spec.eb_dirty_price_per_100,
        spec.eb_exchange_price_yuan,
        spec.eb_bond_floor_per_100,
        spec.listed_company_total_shares_million,
        spec.round_trip_pair_execution_cost_bps,
    ];
    let valid = all_finite(&finite_fields)
        && (0.5..=500.0).contains(&spec.underlying_stock_price_yuan)
        && (50.0..=300.0).contains(&spec.cb_dirty_price_per_100)
        && (0.5..=500.0).contains(&spec.cb_conversion_price_yuan)
        && (40.0..=130.0).contains(&spec.cb_bond_floor_per_100)
        && (10.0..=50_000.0).contains(&spec.cb_outstanding_par_million_yuan)
        && (50.0..=300.0).contains(&spec.eb_dirty_price_per_100)
        && (0.5..=500.0).contains(&spec.eb_exchange_price_yuan)
        && (40.0..=130.0).contains(&spec.eb_bond_floor_per_100)
        && (10.0..=500_000.0).contains(&spec.listed_company_total_shares_million)
        && (0.0..=300.0).contains(&spec.round_trip_pair_execution_cost_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb dual instrument cb vs eb arbitrage spec".to_string(),
        ));
    }

    let cb_new_shares_million =
        spec.cb_outstanding_par_million_yuan / spec.cb_conversion_price_yuan;
    let cb_dilution_ratio = cb_new_shares_million / spec.listed_company_total_shares_million;
    let cb_undiluted_parity_per_100 =
        (100.0 / spec.cb_conversion_price_yuan) * spec.underlying_stock_price_yuan;
    let cb_dilution_adjusted_parity_per_100 =
        cb_undiluted_parity_per_100 / (1.0 + cb_dilution_ratio);
    let eb_non_dilutive_parity_per_100 =
        (100.0 / spec.eb_exchange_price_yuan) * spec.underlying_stock_price_yuan;
    let cb_effective_conversion_premium_rate = (spec.cb_dirty_price_per_100
        - cb_dilution_adjusted_parity_per_100)
        / cb_dilution_adjusted_parity_per_100;
    let eb_effective_exchange_premium_rate = (spec.eb_dirty_price_per_100
        - eb_non_dilutive_parity_per_100)
        / eb_non_dilutive_parity_per_100;
    let cb_minus_eb_premium_spread_bps =
        (cb_effective_conversion_premium_rate - eb_effective_exchange_premium_rate) * 10_000.0;
    let bond_floor_cushion_differential_per_100 =
        spec.eb_bond_floor_per_100 - spec.cb_bond_floor_per_100;
    let parity_neutral_eb_to_cb_hedge_ratio =
        cb_dilution_adjusted_parity_per_100 / eb_non_dilutive_parity_per_100;
    let net_capital_structure_arbitrage_edge_bps =
        (cb_minus_eb_premium_spread_bps.abs() - spec.round_trip_pair_execution_cost_bps).max(0.0);
    let recommends_long_eb_short_cb_convergence =
        cb_minus_eb_premium_spread_bps > spec.round_trip_pair_execution_cost_bps;
    if [
        cb_undiluted_parity_per_100,
        cb_dilution_adjusted_parity_per_100,
        eb_non_dilutive_parity_per_100,
        cb_effective_conversion_premium_rate,
        eb_effective_exchange_premium_rate,
        cb_minus_eb_premium_spread_bps,
        bond_floor_cushion_differential_per_100,
        parity_neutral_eb_to_cb_hedge_ratio,
        net_capital_structure_arbitrage_edge_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb dual instrument cb vs eb arbitrage spec".to_string(),
        ));
    }
    Ok(CbDualInstrumentCbVsEbArbitrageReport {
        cb_undiluted_parity_per_100,
        cb_dilution_adjusted_parity_per_100,
        eb_non_dilutive_parity_per_100,
        cb_effective_conversion_premium_rate,
        eb_effective_exchange_premium_rate,
        cb_minus_eb_premium_spread_bps,
        bond_floor_cushion_differential_per_100,
        parity_neutral_eb_to_cb_hedge_ratio,
        net_capital_structure_arbitrage_edge_bps,
        recommends_long_eb_short_cb_convergence,
    })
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

/// Contractual cross-default terms and a simplified unsecured enforcement
/// scenario, with trustee/court expenses paid before pari-passu claims.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderTrusteeEnforcementWaterfallSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub unpaid_accrued_interest_million_yuan: f64,
    pub audited_net_assets_million_yuan: f64,
    pub external_defaulted_debt_million_yuan: f64,
    pub cross_default_monetary_floor_million_yuan: f64,
    pub cross_default_net_asset_ratio_threshold: f64,
    pub acceleration_vote_support_ratio_of_outstanding: f64,
    pub attachable_asset_pool_million_yuan: f64,
    pub pari_passu_other_unsecured_claims_million_yuan: f64,
    pub asset_dissipation_rate_during_grace_window: f64,
    pub trustee_and_court_enforcement_cost_rate: f64,
}

impl CbBondholderTrusteeEnforcementWaterfallSpec {
    /// Bridge accrued interest and the resolved-principal proxy. The core state
    /// is per-unit principal; replace the proxy with issue-level million-yuan
    /// exposure when applying the waterfall to an actual enforcement scenario.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        audited_net_assets_million_yuan: f64,
        external_defaulted_debt_million_yuan: f64,
        cross_default_monetary_floor_million_yuan: f64,
        cross_default_net_asset_ratio_threshold: f64,
        acceleration_vote_support_ratio_of_outstanding: f64,
        attachable_asset_pool_million_yuan: f64,
        pari_passu_other_unsecured_claims_million_yuan: f64,
        asset_dissipation_rate_during_grace_window: f64,
        trustee_and_court_enforcement_cost_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let outstanding_cb_par_million_yuan = ctx.contract.state.outstanding_principal.max(10.0);
        let unpaid_accrued_interest_million_yuan =
            outstanding_cb_par_million_yuan * (bridge.accrued_interest_per_100.max(0.0) / 100.0);
        let spec = Self {
            outstanding_cb_par_million_yuan,
            unpaid_accrued_interest_million_yuan,
            audited_net_assets_million_yuan,
            external_defaulted_debt_million_yuan,
            cross_default_monetary_floor_million_yuan,
            cross_default_net_asset_ratio_threshold,
            acceleration_vote_support_ratio_of_outstanding,
            attachable_asset_pool_million_yuan,
            pari_passu_other_unsecured_claims_million_yuan,
            asset_dissipation_rate_during_grace_window,
            trustee_and_court_enforcement_cost_rate,
        };
        let _ = evaluate_cb_bondholder_trustee_enforcement_waterfall(&spec)?;
        Ok(spec)
    }
}

/// Acceleration, preserved assets, priority fees, and capped CB recovery.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderTrusteeEnforcementWaterfallReport {
    pub effective_cross_default_trigger_threshold_million_yuan: f64,
    pub is_cross_default_clause_breached: bool,
    pub is_acceleration_declaration_effective: bool,
    pub post_dissipation_preserved_asset_pool_million_yuan: f64,
    pub first_priority_trustee_and_court_fee_million_yuan: f64,
    pub net_distributable_pool_for_unsecured_claims_million_yuan: f64,
    pub cb_pari_passu_claim_share: f64,
    pub cb_net_enforcement_recovery_million_yuan: f64,
    pub cb_implied_recovery_per_100_par_yuan: f64,
}

/// Evaluate the supplied cross-default/vote rules and preservation waterfall.
/// Acceleration halves assumed dissipation; this is a scenario assumption,
/// not a prediction of court timing or a universal statutory recovery rule.
pub fn evaluate_cb_bondholder_trustee_enforcement_waterfall(
    spec: &CbBondholderTrusteeEnforcementWaterfallSpec,
) -> Result<CbBondholderTrusteeEnforcementWaterfallReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.outstanding_cb_par_million_yuan,
        spec.unpaid_accrued_interest_million_yuan,
        spec.audited_net_assets_million_yuan,
        spec.external_defaulted_debt_million_yuan,
        spec.cross_default_monetary_floor_million_yuan,
        spec.cross_default_net_asset_ratio_threshold,
        spec.acceleration_vote_support_ratio_of_outstanding,
        spec.attachable_asset_pool_million_yuan,
        spec.pari_passu_other_unsecured_claims_million_yuan,
        spec.asset_dissipation_rate_during_grace_window,
        spec.trustee_and_court_enforcement_cost_rate,
    ];
    let valid = all_finite(&finite_fields)
        && spec.outstanding_cb_par_million_yuan > 0.0
        && spec.unpaid_accrued_interest_million_yuan >= 0.0
        && spec.audited_net_assets_million_yuan > 0.0
        && spec.external_defaulted_debt_million_yuan >= 0.0
        && spec.cross_default_monetary_floor_million_yuan > 0.0
        && (0.0..=0.50).contains(&spec.cross_default_net_asset_ratio_threshold)
        && spec.cross_default_net_asset_ratio_threshold > 0.0
        && (0.0..=1.0).contains(&spec.acceleration_vote_support_ratio_of_outstanding)
        && spec.attachable_asset_pool_million_yuan >= 0.0
        && spec.pari_passu_other_unsecured_claims_million_yuan >= 0.0
        && (0.0..1.0).contains(&spec.asset_dissipation_rate_during_grace_window)
        && (0.0..=0.25).contains(&spec.trustee_and_court_enforcement_cost_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB trustee enforcement waterfall input is invalid".into(),
        ));
    }
    let effective_cross_default_trigger_threshold_million_yuan = spec
        .cross_default_monetary_floor_million_yuan
        .max(spec.cross_default_net_asset_ratio_threshold * spec.audited_net_assets_million_yuan);
    let is_cross_default_clause_breached = spec.external_defaulted_debt_million_yuan
        >= effective_cross_default_trigger_threshold_million_yuan;
    let is_acceleration_declaration_effective = is_cross_default_clause_breached
        && spec.acceleration_vote_support_ratio_of_outstanding >= 0.50;
    let effective_dissipation = if is_acceleration_declaration_effective {
        0.50 * spec.asset_dissipation_rate_during_grace_window
    } else {
        spec.asset_dissipation_rate_during_grace_window
    };
    let post_dissipation_preserved_asset_pool_million_yuan =
        spec.attachable_asset_pool_million_yuan * (1.0 - effective_dissipation);
    let first_priority_trustee_and_court_fee_million_yuan =
        post_dissipation_preserved_asset_pool_million_yuan
            * spec.trustee_and_court_enforcement_cost_rate;
    let net_distributable_pool_for_unsecured_claims_million_yuan =
        (post_dissipation_preserved_asset_pool_million_yuan
            - first_priority_trustee_and_court_fee_million_yuan)
            .max(0.0);
    let cb_claim = spec.outstanding_cb_par_million_yuan + spec.unpaid_accrued_interest_million_yuan;
    let total_claim = cb_claim + spec.pari_passu_other_unsecured_claims_million_yuan;
    let cb_pari_passu_claim_share = cb_claim / total_claim;
    let cb_net_enforcement_recovery_million_yuan = cb_claim
        .min(net_distributable_pool_for_unsecured_claims_million_yuan * cb_pari_passu_claim_share);
    let cb_implied_recovery_per_100_par_yuan =
        100.0 * (cb_net_enforcement_recovery_million_yuan / spec.outstanding_cb_par_million_yuan);
    let report = CbBondholderTrusteeEnforcementWaterfallReport {
        effective_cross_default_trigger_threshold_million_yuan,
        is_cross_default_clause_breached,
        is_acceleration_declaration_effective,
        post_dissipation_preserved_asset_pool_million_yuan,
        first_priority_trustee_and_court_fee_million_yuan,
        net_distributable_pool_for_unsecured_claims_million_yuan,
        cb_pari_passu_claim_share,
        cb_net_enforcement_recovery_million_yuan,
        cb_implied_recovery_per_100_par_yuan,
    };
    if [
        report.effective_cross_default_trigger_threshold_million_yuan,
        report.post_dissipation_preserved_asset_pool_million_yuan,
        report.first_priority_trustee_and_court_fee_million_yuan,
        report.net_distributable_pool_for_unsecured_claims_million_yuan,
        report.cb_pari_passu_claim_share,
        report.cb_net_enforcement_recovery_million_yuan,
        report.cb_implied_recovery_per_100_par_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB trustee enforcement waterfall result is non-finite".into(),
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

/// Creditor-account waterfall under a supplied judicial restructuring plan.
/// The small-claim cash tier is a scenario assumption, not a statutory guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionSpec {
    /// Total positive face-plus-accrued confirmed claim in one securities account.
    pub creditor_total_confirmed_claim_yuan: f64,
    /// Positive distressed dirty entry price per 100 face value.
    pub distressed_cb_entry_price_per_100_yuan: f64,
    /// Confirmed claim per 100 face value, at least 100 yuan.
    pub confirmed_claim_per_100_face_yuan: f64,
    /// Non-negative full-cash protection threshold per creditor account.
    pub small_claim_full_cash_threshold_yuan: f64,
    /// Immediate cash fraction of the excess claim, in [0, 1].
    pub excess_claim_immediate_cash_ratio: f64,
    /// Retained debt fraction of the excess claim, in [0, 1].
    pub excess_claim_retained_debt_ratio: f64,
    /// Present-value factor on retained debt, in (0, 1].
    pub retained_debt_pv_recovery_factor: f64,
    /// Positive judicial debt-to-equity conversion price in yuan per share.
    pub court_plan_debt_to_equity_price_yuan: f64,
    /// Positive expected stock price upon receipt of the restructuring shares.
    pub expected_post_reorg_stock_price_yuan: f64,
}

impl CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionSpec {
    /// Use the effective dirty quote and a par-plus-nonnegative-accrued claim
    /// per 100. Account claims and court-plan assumptions remain explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        creditor_total_confirmed_claim_yuan: f64,
        small_claim_full_cash_threshold_yuan: f64,
        excess_claim_immediate_cash_ratio: f64,
        excess_claim_retained_debt_ratio: f64,
        retained_debt_pv_recovery_factor: f64,
        court_plan_debt_to_equity_price_yuan: f64,
        expected_post_reorg_stock_price_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            creditor_total_confirmed_claim_yuan,
            distressed_cb_entry_price_per_100_yuan: bridge.effective_dirty_price_per_100,
            confirmed_claim_per_100_face_yuan: 100.0 + bridge.accrued_interest_per_100.max(0.0),
            small_claim_full_cash_threshold_yuan,
            excess_claim_immediate_cash_ratio,
            excess_claim_retained_debt_ratio,
            retained_debt_pv_recovery_factor,
            court_plan_debt_to_equity_price_yuan,
            expected_post_reorg_stock_price_yuan,
        };
        evaluate_cb_judicial_restructuring_debt_to_equity_and_small_holder_cash_protection(
            &candidate,
        )?;
        Ok(candidate)
    }
}

/// Cash, retained-debt PV, and marked-to-market equity recoveries by claim tier.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionReport {
    pub small_tier_protected_cash_yuan: f64,
    pub excess_tier_claim_amount_yuan: f64,
    pub excess_tier_immediate_cash_yuan: f64,
    pub excess_tier_retained_debt_pv_yuan: f64,
    pub excess_tier_debt_to_equity_shares: f64,
    pub excess_tier_equity_market_value_yuan: f64,
    pub excess_tier_economic_recovery_rate: f64,
    pub total_creditor_economic_recovery_yuan: f64,
    pub effective_recovery_per_100_face_yuan: f64,
    pub small_holder_vs_institutional_recovery_spread_per_100_yuan: f64,
    pub distressed_entry_net_return_ratio: f64,
}

/// Value the excess tier economically rather than at the court's share issue price.
pub fn evaluate_cb_judicial_restructuring_debt_to_equity_and_small_holder_cash_protection(
    spec: &CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionSpec,
) -> Result<
    CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
        "invalid cb judicial restructuring debt to equity and small holder cash protection spec".to_string(),
    )
    };
    if [
        spec.creditor_total_confirmed_claim_yuan,
        spec.distressed_cb_entry_price_per_100_yuan,
        spec.confirmed_claim_per_100_face_yuan,
        spec.small_claim_full_cash_threshold_yuan,
        spec.excess_claim_immediate_cash_ratio,
        spec.excess_claim_retained_debt_ratio,
        spec.retained_debt_pv_recovery_factor,
        spec.court_plan_debt_to_equity_price_yuan,
        spec.expected_post_reorg_stock_price_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.creditor_total_confirmed_claim_yuan <= 0.0
        || spec.distressed_cb_entry_price_per_100_yuan <= 0.0
        || spec.confirmed_claim_per_100_face_yuan < 100.0
        || spec.small_claim_full_cash_threshold_yuan < 0.0
        || !(0.0..=1.0).contains(&spec.excess_claim_immediate_cash_ratio)
        || !(0.0..=1.0).contains(&spec.excess_claim_retained_debt_ratio)
        || spec.excess_claim_immediate_cash_ratio + spec.excess_claim_retained_debt_ratio
            > 1.0 + 1e-12
        || spec.retained_debt_pv_recovery_factor <= 0.0
        || spec.retained_debt_pv_recovery_factor > 1.0
        || spec.court_plan_debt_to_equity_price_yuan <= 0.0
        || spec.expected_post_reorg_stock_price_yuan <= 0.0
    {
        return Err(invalid());
    }
    let small_tier_protected_cash_yuan = spec
        .creditor_total_confirmed_claim_yuan
        .min(spec.small_claim_full_cash_threshold_yuan);
    let excess_tier_claim_amount_yuan = (spec.creditor_total_confirmed_claim_yuan
        - spec.small_claim_full_cash_threshold_yuan)
        .max(0.0);
    let debt_to_equity_ratio =
        (1.0 - spec.excess_claim_immediate_cash_ratio - spec.excess_claim_retained_debt_ratio)
            .max(0.0);
    let excess_tier_immediate_cash_yuan =
        excess_tier_claim_amount_yuan * spec.excess_claim_immediate_cash_ratio;
    let excess_tier_retained_debt_pv_yuan = excess_tier_claim_amount_yuan
        * spec.excess_claim_retained_debt_ratio
        * spec.retained_debt_pv_recovery_factor;
    let excess_tier_debt_to_equity_shares = excess_tier_claim_amount_yuan * debt_to_equity_ratio
        / spec.court_plan_debt_to_equity_price_yuan;
    let excess_tier_equity_market_value_yuan =
        excess_tier_debt_to_equity_shares * spec.expected_post_reorg_stock_price_yuan;
    let excess_tier_economic_recovery_rate = spec.excess_claim_immediate_cash_ratio
        + spec.excess_claim_retained_debt_ratio * spec.retained_debt_pv_recovery_factor
        + debt_to_equity_ratio
            * (spec.expected_post_reorg_stock_price_yuan
                / spec.court_plan_debt_to_equity_price_yuan);
    let total_creditor_economic_recovery_yuan = small_tier_protected_cash_yuan
        + excess_tier_immediate_cash_yuan
        + excess_tier_retained_debt_pv_yuan
        + excess_tier_equity_market_value_yuan;
    let blended_recovery_rate =
        total_creditor_economic_recovery_yuan / spec.creditor_total_confirmed_claim_yuan;
    let effective_recovery_per_100_face_yuan =
        blended_recovery_rate * spec.confirmed_claim_per_100_face_yuan;
    let small_holder_vs_institutional_recovery_spread_per_100_yuan =
        (1.0 - excess_tier_economic_recovery_rate) * spec.confirmed_claim_per_100_face_yuan;
    let distressed_entry_net_return_ratio = (effective_recovery_per_100_face_yuan
        - spec.distressed_cb_entry_price_per_100_yuan)
        / spec.distressed_cb_entry_price_per_100_yuan;
    let report = CbJudicialRestructuringDebtToEquityAndSmallHolderCashProtectionReport {
        small_tier_protected_cash_yuan,
        excess_tier_claim_amount_yuan,
        excess_tier_immediate_cash_yuan,
        excess_tier_retained_debt_pv_yuan,
        excess_tier_debt_to_equity_shares,
        excess_tier_equity_market_value_yuan,
        excess_tier_economic_recovery_rate,
        total_creditor_economic_recovery_yuan,
        effective_recovery_per_100_face_yuan,
        small_holder_vs_institutional_recovery_spread_per_100_yuan,
        distressed_entry_net_return_ratio,
    };
    if [
        report.small_tier_protected_cash_yuan,
        report.excess_tier_claim_amount_yuan,
        report.excess_tier_immediate_cash_yuan,
        report.excess_tier_retained_debt_pv_yuan,
        report.excess_tier_debt_to_equity_shares,
        report.excess_tier_equity_market_value_yuan,
        report.excess_tier_economic_recovery_rate,
        report.total_creditor_economic_recovery_yuan,
        report.effective_recovery_per_100_face_yuan,
        report.small_holder_vs_institutional_recovery_spread_per_100_yuan,
        report.distressed_entry_net_return_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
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

/// Supplied covenant thresholds and recovery scenarios, not a determination
/// of enforceability, meeting quorum or the terms of any particular indenture.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossDefaultAccelerationCovenantAndCureWaiverGameSpec {
    pub overdue_external_debt_million_yuan: f64,
    pub issuer_audited_net_assets_million_yuan: f64,
    pub cross_default_monetary_threshold_million_yuan: f64,
    pub cross_default_net_asset_ratio_threshold: f64,
    pub grace_period_cure_probability: f64,
    pub current_distressed_cb_dirty_price_per_100: f64,
    pub immediate_acceleration_pari_passu_recovery_per_100: f64,
    pub acceleration_enforcement_legal_discount_factor: f64,
    pub issuer_waiver_collateral_uplift_per_100: f64,
    pub issuer_waiver_reset_option_sweetener_per_100: f64,
    pub post_waiver_survival_probability: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossDefaultAccelerationCovenantAndCureWaiverGameReport {
    pub effective_cross_default_trigger_threshold_million_yuan: f64,
    pub overdue_to_threshold_multiple: f64,
    pub breaches_cross_default_covenant: bool,
    pub uncured_event_of_default_probability: f64,
    pub net_acceleration_present_value_per_100: f64,
    pub conditional_waiver_package_expected_value_per_100: f64,
    pub waiver_vs_acceleration_surplus_per_100: f64,
    pub equilibrium_expected_cb_recovery_value_per_100: f64,
    pub recommends_conditional_waiver_over_acceleration: bool,
}

/// Compare acceleration with a conditional waiver and probability-weight the
/// selected default branch against cure only when the supplied covenant is breached.
pub fn evaluate_cb_cross_default_acceleration_covenant_and_cure_waiver_game(
    spec: &CbCrossDefaultAccelerationCovenantAndCureWaiverGameSpec,
) -> Result<CbCrossDefaultAccelerationCovenantAndCureWaiverGameReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB cross-default acceleration covenant and cure waiver game input is invalid".into(),
        )
    };
    let valid = [
        spec.overdue_external_debt_million_yuan,
        spec.issuer_audited_net_assets_million_yuan,
        spec.cross_default_monetary_threshold_million_yuan,
        spec.cross_default_net_asset_ratio_threshold,
        spec.grace_period_cure_probability,
        spec.current_distressed_cb_dirty_price_per_100,
        spec.immediate_acceleration_pari_passu_recovery_per_100,
        spec.acceleration_enforcement_legal_discount_factor,
        spec.issuer_waiver_collateral_uplift_per_100,
        spec.issuer_waiver_reset_option_sweetener_per_100,
        spec.post_waiver_survival_probability,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.0..=50_000.0).contains(&spec.overdue_external_debt_million_yuan)
        && (50.0..=500_000.0).contains(&spec.issuer_audited_net_assets_million_yuan)
        && (5.0..=5_000.0).contains(&spec.cross_default_monetary_threshold_million_yuan)
        && (0.01..=0.25).contains(&spec.cross_default_net_asset_ratio_threshold)
        && (0.0..=1.0).contains(&spec.grace_period_cure_probability)
        && (20.0..=130.0).contains(&spec.current_distressed_cb_dirty_price_per_100)
        && (5.0..=100.0).contains(&spec.immediate_acceleration_pari_passu_recovery_per_100)
        && (0.30..=1.0).contains(&spec.acceleration_enforcement_legal_discount_factor)
        && (0.0..=40.0).contains(&spec.issuer_waiver_collateral_uplift_per_100)
        && (0.0..=40.0).contains(&spec.issuer_waiver_reset_option_sweetener_per_100)
        && (0.05..=1.0).contains(&spec.post_waiver_survival_probability);
    if !valid {
        return Err(invalid());
    }
    let effective_cross_default_trigger_threshold_million_yuan =
        spec.cross_default_monetary_threshold_million_yuan.min(
            spec.issuer_audited_net_assets_million_yuan
                * spec.cross_default_net_asset_ratio_threshold,
        );
    let overdue_to_threshold_multiple = spec.overdue_external_debt_million_yuan
        / effective_cross_default_trigger_threshold_million_yuan;
    let breaches_cross_default_covenant = spec.overdue_external_debt_million_yuan
        >= effective_cross_default_trigger_threshold_million_yuan;
    let uncured_event_of_default_probability = if breaches_cross_default_covenant {
        1.0 - spec.grace_period_cure_probability
    } else {
        0.0
    };
    let net_acceleration_present_value_per_100 = spec
        .immediate_acceleration_pari_passu_recovery_per_100
        * spec.acceleration_enforcement_legal_discount_factor;
    let waiver_surviving_value = spec.current_distressed_cb_dirty_price_per_100
        + spec.issuer_waiver_collateral_uplift_per_100
        + spec.issuer_waiver_reset_option_sweetener_per_100;
    let conditional_waiver_package_expected_value_per_100 = spec.post_waiver_survival_probability
        * waiver_surviving_value
        + (1.0 - spec.post_waiver_survival_probability)
            * (net_acceleration_present_value_per_100
                + 0.5 * spec.issuer_waiver_collateral_uplift_per_100);
    let waiver_vs_acceleration_surplus_per_100 =
        conditional_waiver_package_expected_value_per_100 - net_acceleration_present_value_per_100;
    let optimal_default_branch_value = conditional_waiver_package_expected_value_per_100
        .max(net_acceleration_present_value_per_100);
    let cured_branch_value = (spec.current_distressed_cb_dirty_price_per_100 + 8.0).min(105.0);
    let equilibrium_expected_cb_recovery_value_per_100 = if breaches_cross_default_covenant {
        (1.0 - uncured_event_of_default_probability) * cured_branch_value
            + uncured_event_of_default_probability * optimal_default_branch_value
    } else {
        spec.current_distressed_cb_dirty_price_per_100
    };
    let recommends_conditional_waiver_over_acceleration =
        breaches_cross_default_covenant && waiver_vs_acceleration_surplus_per_100 > 0.0;
    let report = CbCrossDefaultAccelerationCovenantAndCureWaiverGameReport {
        effective_cross_default_trigger_threshold_million_yuan,
        overdue_to_threshold_multiple,
        breaches_cross_default_covenant,
        uncured_event_of_default_probability,
        net_acceleration_present_value_per_100,
        conditional_waiver_package_expected_value_per_100,
        waiver_vs_acceleration_surplus_per_100,
        equilibrium_expected_cb_recovery_value_per_100,
        recommends_conditional_waiver_over_acceleration,
    };
    if ![
        report.effective_cross_default_trigger_threshold_million_yuan,
        report.overdue_to_threshold_multiple,
        report.uncured_event_of_default_probability,
        report.net_acceleration_present_value_per_100,
        report.conditional_waiver_package_expected_value_per_100,
        report.waiver_vs_acceleration_surplus_per_100,
        report.equilibrium_expected_cb_recovery_value_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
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

/// Supplied cross-default, meeting and pari-passu asset-preservation scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub accrued_coupon_and_overdue_penalty_per_100: f64,
    pub issuer_cross_default_debt_amount_million_yuan: f64,
    pub prospectus_cross_default_threshold_million_yuan: f64,
    pub bondholder_meeting_attendance_par_ratio: f64,
    pub affirmative_acceleration_vote_ratio_of_present: f64,
    pub issuer_total_unencumbered_realizable_assets_million_yuan: f64,
    pub competing_pari_passu_unsecured_debt_million_yuan: f64,
    pub trustee_property_preservation_freeze_capture_ratio: f64,
    pub passive_unpreserved_asset_dissipation_ratio: f64,
    pub trustee_litigation_and_preservation_cost_ratio: f64,
    pub discount_rate_over_resolution_horizon: f64,
    pub expected_resolution_horizon_years: f64,
}

impl CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        overdue_penalty_per_100: f64,
        issuer_cross_default_debt_amount_million_yuan: f64,
        prospectus_cross_default_threshold_million_yuan: f64,
        bondholder_meeting_attendance_par_ratio: f64,
        affirmative_acceleration_vote_ratio_of_present: f64,
        issuer_total_unencumbered_realizable_assets_million_yuan: f64,
        competing_pari_passu_unsecured_debt_million_yuan: f64,
        trustee_property_preservation_freeze_capture_ratio: f64,
        passive_unpreserved_asset_dissipation_ratio: f64,
        trustee_litigation_and_preservation_cost_ratio: f64,
        discount_rate_over_resolution_horizon: f64,
        expected_resolution_horizon_years: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let outstanding_cb_par_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(10.0, 50_000.0);
        let accrued_coupon_and_overdue_penalty_per_100 = (bridge.accrued_interest_per_100.max(0.0)
            + overdue_penalty_per_100.max(0.0))
        .clamp(0.0, 30.0);
        Ok(Self {
            outstanding_cb_par_million_yuan,
            accrued_coupon_and_overdue_penalty_per_100,
            issuer_cross_default_debt_amount_million_yuan,
            prospectus_cross_default_threshold_million_yuan,
            bondholder_meeting_attendance_par_ratio,
            affirmative_acceleration_vote_ratio_of_present,
            issuer_total_unencumbered_realizable_assets_million_yuan,
            competing_pari_passu_unsecured_debt_million_yuan,
            trustee_property_preservation_freeze_capture_ratio,
            passive_unpreserved_asset_dissipation_ratio,
            trustee_litigation_and_preservation_cost_ratio,
            discount_rate_over_resolution_horizon,
            expected_resolution_horizon_years,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimReport {
    pub total_accelerated_cb_claim_million_yuan: f64,
    pub total_pari_passu_unsecured_claim_pool_million_yuan: f64,
    pub cb_share_of_unsecured_claim_pool_ratio: f64,
    pub preserved_distributable_asset_pool_million_yuan: f64,
    pub unpreserved_dissipated_asset_pool_million_yuan: f64,
    pub active_preservation_gross_recovery_per_100: f64,
    pub active_preservation_discounted_net_recovery_per_100: f64,
    pub passive_unpreserved_discounted_recovery_per_100: f64,
    pub trustee_preservation_recovery_uplift_per_100: f64,
    pub triggers_prospectus_cross_default_clause: bool,
    pub passes_bondholder_meeting_acceleration_resolution: bool,
}

/// Compare capped pari-passu recoveries; the uplift may be negative after costs.
/// Trigger flags do not gate the scenario valuations. Grace periods, court orders
/// and enforceable creditor priority are not determined by this numerical model.
pub fn evaluate_cb_trustee_default_cross_acceleration_and_solvency_preservation_claim(
    spec: &CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimSpec,
) -> Result<
    CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimReport,
    crate::errors::CcbError,
> {
    let domains = [
        (spec.outstanding_cb_par_million_yuan, 10.0, 50_000.0),
        (spec.accrued_coupon_and_overdue_penalty_per_100, 0.0, 30.0),
        (
            spec.issuer_cross_default_debt_amount_million_yuan,
            0.0,
            100_000.0,
        ),
        (
            spec.prospectus_cross_default_threshold_million_yuan,
            5.0,
            10_000.0,
        ),
        (spec.bondholder_meeting_attendance_par_ratio, 0.0, 1.0),
        (
            spec.affirmative_acceleration_vote_ratio_of_present,
            0.0,
            1.0,
        ),
        (
            spec.issuer_total_unencumbered_realizable_assets_million_yuan,
            0.0,
            100_000.0,
        ),
        (
            spec.competing_pari_passu_unsecured_debt_million_yuan,
            0.0,
            200_000.0,
        ),
        (
            spec.trustee_property_preservation_freeze_capture_ratio,
            0.10,
            1.0,
        ),
        (spec.passive_unpreserved_asset_dissipation_ratio, 0.0, 0.90),
        (
            spec.trustee_litigation_and_preservation_cost_ratio,
            0.0,
            0.15,
        ),
        (spec.discount_rate_over_resolution_horizon, 0.01, 0.30),
        (spec.expected_resolution_horizon_years, 0.25, 5.0),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB trustee cross-acceleration and preservation claim specification".into(),
        ));
    }
    let claim_per_100 = 100.0 + spec.accrued_coupon_and_overdue_penalty_per_100;
    let total_accelerated_cb_claim_million_yuan =
        spec.outstanding_cb_par_million_yuan * (claim_per_100 / 100.0);
    let total_pari_passu_unsecured_claim_pool_million_yuan = total_accelerated_cb_claim_million_yuan
        + spec.competing_pari_passu_unsecured_debt_million_yuan;
    let cb_share_of_unsecured_claim_pool_ratio = total_accelerated_cb_claim_million_yuan
        / total_pari_passu_unsecured_claim_pool_million_yuan;
    let preserved_distributable_asset_pool_million_yuan = spec
        .issuer_total_unencumbered_realizable_assets_million_yuan
        * spec.trustee_property_preservation_freeze_capture_ratio;
    let unpreserved_dissipated_asset_pool_million_yuan = spec
        .issuer_total_unencumbered_realizable_assets_million_yuan
        * (1.0 - spec.passive_unpreserved_asset_dissipation_ratio);
    let active_cb_gross_recovery_million = (preserved_distributable_asset_pool_million_yuan
        * cb_share_of_unsecured_claim_pool_ratio)
        .min(total_accelerated_cb_claim_million_yuan);
    let active_preservation_gross_recovery_per_100 =
        100.0 * active_cb_gross_recovery_million / spec.outstanding_cb_par_million_yuan;
    let df = (-spec.discount_rate_over_resolution_horizon * spec.expected_resolution_horizon_years)
        .exp();
    let active_preservation_discounted_net_recovery_per_100 =
        active_preservation_gross_recovery_per_100
            * (1.0 - spec.trustee_litigation_and_preservation_cost_ratio)
            * df;
    let passive_cb_recovery_million = (unpreserved_dissipated_asset_pool_million_yuan
        * cb_share_of_unsecured_claim_pool_ratio)
        .min(total_accelerated_cb_claim_million_yuan);
    let passive_unpreserved_discounted_recovery_per_100 =
        (100.0 * passive_cb_recovery_million / spec.outstanding_cb_par_million_yuan) * df;
    let trustee_preservation_recovery_uplift_per_100 =
        active_preservation_discounted_net_recovery_per_100
            - passive_unpreserved_discounted_recovery_per_100;
    let triggers_prospectus_cross_default_clause = spec
        .issuer_cross_default_debt_amount_million_yuan
        >= spec.prospectus_cross_default_threshold_million_yuan;
    let passes_bondholder_meeting_acceleration_resolution = triggers_prospectus_cross_default_clause
        && spec.bondholder_meeting_attendance_par_ratio >= 0.50
        && spec.affirmative_acceleration_vote_ratio_of_present > 0.50;
    let report = CbTrusteeDefaultCrossAccelerationAndSolvencyPreservationClaimReport {
        total_accelerated_cb_claim_million_yuan,
        total_pari_passu_unsecured_claim_pool_million_yuan,
        cb_share_of_unsecured_claim_pool_ratio,
        preserved_distributable_asset_pool_million_yuan,
        unpreserved_dissipated_asset_pool_million_yuan,
        active_preservation_gross_recovery_per_100,
        active_preservation_discounted_net_recovery_per_100,
        passive_unpreserved_discounted_recovery_per_100,
        trustee_preservation_recovery_uplift_per_100,
        triggers_prospectus_cross_default_clause,
        passes_bondholder_meeting_acceleration_resolution,
    };
    if [
        report.total_accelerated_cb_claim_million_yuan,
        report.total_pari_passu_unsecured_claim_pool_million_yuan,
        report.cb_share_of_unsecured_claim_pool_ratio,
        report.preserved_distributable_asset_pool_million_yuan,
        report.unpreserved_dissipated_asset_pool_million_yuan,
        report.active_preservation_gross_recovery_per_100,
        report.active_preservation_discounted_net_recovery_per_100,
        report.passive_unpreserved_discounted_recovery_per_100,
        report.trustee_preservation_recovery_uplift_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB trustee cross-acceleration and preservation claim result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Trustee risk and early-sweep scenario. Cash and enforceable support must be
/// non-overlapping amounts supplied by the caller, not inferred legal rights.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementSpec {
    pub maturing_or_puttable_cb_par_million_yuan: f64,
    pub scheduled_coupon_and_redemption_premium_per_100: f64,
    pub solvency_special_account_swept_balance_million_yuan: f64,
    pub issuer_unrestricted_liquid_cash_million_yuan: f64,
    pub days_until_next_coupon_or_redemption_payment: usize,
    pub contractual_early_sweep_lead_days: usize,
    pub issuer_interest_coverage_ebitda_multiple: f64,
    pub controlling_shareholder_pledge_and_freeze_ratio: f64,
    pub guarantor_enforceable_liquidity_support_million_yuan: f64,
    pub has_missed_prior_coupon_or_put_settlement: bool,
}

impl CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementSpec {
    /// Map core principal into the existing cash-sweep schema. Assume a 5-per-100
    /// premium and 45% funding of the resulting obligation, without inferring
    /// collateral enforceability, shareholder freezes or a missed settlement.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let upcoming_cb_repayment_obligation_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(10.0, 50_000.0);
        let scheduled_coupon_and_redemption_premium_per_100 = 5.0;
        let spec = Self {
            maturing_or_puttable_cb_par_million_yuan: upcoming_cb_repayment_obligation_million_yuan,
            scheduled_coupon_and_redemption_premium_per_100,
            solvency_special_account_swept_balance_million_yuan:
                upcoming_cb_repayment_obligation_million_yuan
                    * (1.0 + scheduled_coupon_and_redemption_premium_per_100 / 100.0)
                    * 0.45,
            issuer_unrestricted_liquid_cash_million_yuan:
                (upcoming_cb_repayment_obligation_million_yuan * 0.55).clamp(5.0, 50_000.0),
            days_until_next_coupon_or_redemption_payment: 12,
            contractual_early_sweep_lead_days: 15,
            issuer_interest_coverage_ebitda_multiple: 1.25,
            controlling_shareholder_pledge_and_freeze_ratio: 0.0,
            guarantor_enforceable_liquidity_support_million_yuan: 0.0,
            has_missed_prior_coupon_or_put_settlement: false,
        };
        let _ =
            evaluate_cb_bondholder_trustee_early_intervention_and_credit_risk_management(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementReport {
    pub total_upcoming_solvency_obligation_million_yuan: f64,
    pub solvency_account_sweep_completion_ratio: f64,
    pub solvency_account_funding_shortfall_million_yuan: f64,
    pub all_in_issuer_and_guarantor_liquidity_coverage_ratio: f64,
    pub uncovered_default_exposure_million_yuan: f64,
    pub implied_shortfall_credit_spread_penalty_bps: f64,
    pub regulatory_credit_risk_tier_code: u8,
    pub breaches_early_solvency_sweep_covenant: bool,
    pub requires_trustee_adhoc_report_and_onsite_inspection: bool,
}

/// Apply the supplied four-tier waterfall and liquidity-penalty proxy; this is
/// not a regulatory determination, reporting workflow or cash-sweep instruction.
pub fn evaluate_cb_bondholder_trustee_early_intervention_and_credit_risk_management(
    spec: &CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementSpec,
) -> Result<
    CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementReport,
    crate::errors::CcbError,
> {
    let domains = [
        (
            spec.maturing_or_puttable_cb_par_million_yuan,
            10.0,
            50_000.0,
        ),
        (
            spec.scheduled_coupon_and_redemption_premium_per_100,
            0.5,
            30.0,
        ),
        (
            spec.solvency_special_account_swept_balance_million_yuan,
            0.0,
            100_000.0,
        ),
        (
            spec.issuer_unrestricted_liquid_cash_million_yuan,
            0.0,
            100_000.0,
        ),
        (spec.issuer_interest_coverage_ebitda_multiple, -20.0, 50.0),
        (
            spec.controlling_shareholder_pledge_and_freeze_ratio,
            0.0,
            1.0,
        ),
        (
            spec.guarantor_enforceable_liquidity_support_million_yuan,
            0.0,
            100_000.0,
        ),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
        || !(1..=180).contains(&spec.days_until_next_coupon_or_redemption_payment)
        || !(3..=30).contains(&spec.contractual_early_sweep_lead_days)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB trustee early intervention and credit risk management specification".into(),
        ));
    }
    let total_upcoming_solvency_obligation_million_yuan = spec
        .maturing_or_puttable_cb_par_million_yuan
        * (1.0 + spec.scheduled_coupon_and_redemption_premium_per_100 / 100.0);
    let solvency_account_sweep_completion_ratio = (spec
        .solvency_special_account_swept_balance_million_yuan
        / total_upcoming_solvency_obligation_million_yuan)
        .min(1.0);
    let solvency_account_funding_shortfall_million_yuan =
        (total_upcoming_solvency_obligation_million_yuan
            - spec.solvency_special_account_swept_balance_million_yuan)
            .max(0.0);
    let total_available_liquidity_million = spec
        .solvency_special_account_swept_balance_million_yuan
        + spec.issuer_unrestricted_liquid_cash_million_yuan
        + spec.guarantor_enforceable_liquidity_support_million_yuan;
    let all_in_issuer_and_guarantor_liquidity_coverage_ratio =
        total_available_liquidity_million / total_upcoming_solvency_obligation_million_yuan;
    let uncovered_default_exposure_million_yuan = (total_upcoming_solvency_obligation_million_yuan
        - total_available_liquidity_million)
        .max(0.0);
    let breaches_early_solvency_sweep_covenant = spec.days_until_next_coupon_or_redemption_payment
        <= spec.contractual_early_sweep_lead_days
        && solvency_account_sweep_completion_ratio < 1.0 - 1e-9;
    let regulatory_credit_risk_tier_code = if spec.has_missed_prior_coupon_or_put_settlement {
        4
    } else if all_in_issuer_and_guarantor_liquidity_coverage_ratio < 1.0
        || breaches_early_solvency_sweep_covenant
        || (spec.issuer_interest_coverage_ebitda_multiple < 0.0
            && spec.controlling_shareholder_pledge_and_freeze_ratio >= 0.80)
    {
        3
    } else if spec.issuer_interest_coverage_ebitda_multiple < 1.5
        || spec.controlling_shareholder_pledge_and_freeze_ratio >= 0.50
        || solvency_account_sweep_completion_ratio < 0.50
    {
        2
    } else {
        1
    };
    let requires_trustee_adhoc_report_and_onsite_inspection =
        regulatory_credit_risk_tier_code >= 3 || breaches_early_solvency_sweep_covenant;
    let shortfall_ratio = 1.0 - all_in_issuer_and_guarantor_liquidity_coverage_ratio.min(1.0);
    let implied_shortfall_credit_spread_penalty_bps = 2_000.0 * shortfall_ratio
        + if breaches_early_solvency_sweep_covenant {
            250.0
        } else {
            0.0
        }
        + if spec.has_missed_prior_coupon_or_put_settlement {
            1_500.0
        } else {
            0.0
        };
    let report = CbBondholderTrusteeEarlyInterventionAndCreditRiskManagementReport {
        total_upcoming_solvency_obligation_million_yuan,
        solvency_account_sweep_completion_ratio,
        solvency_account_funding_shortfall_million_yuan,
        all_in_issuer_and_guarantor_liquidity_coverage_ratio,
        uncovered_default_exposure_million_yuan,
        implied_shortfall_credit_spread_penalty_bps,
        regulatory_credit_risk_tier_code,
        breaches_early_solvency_sweep_covenant,
        requires_trustee_adhoc_report_and_onsite_inspection,
    };
    if [
        report.total_upcoming_solvency_obligation_million_yuan,
        report.solvency_account_sweep_completion_ratio,
        report.solvency_account_funding_shortfall_million_yuan,
        report.all_in_issuer_and_guarantor_liquidity_coverage_ratio,
        report.uncovered_default_exposure_million_yuan,
        report.implied_shortfall_credit_spread_penalty_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB trustee early intervention and credit risk management result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Reset-vote counterfactuals with CB-holder abstention and pledge pressure.
/// Minority opposition enters the eligible pool, not an additional legal veto.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainSpec {
    pub controlling_shareholder_equity_stake_ratio: f64,
    pub controlling_shareholder_still_holds_cb: bool,
    pub non_controlling_cb_holder_equity_stake_ratio: f64,
    pub minority_non_cb_shareholder_turnout_ratio: f64,
    pub minority_shareholder_opposition_rate_ratio: f64,
    pub controlling_shareholder_pledged_shares_collateral_coverage_ratio: f64,
    pub pledge_margin_call_liquidation_line_ratio: f64,
    pub current_stock_price_yuan: f64,
    pub current_conversion_price_yuan: f64,
    pub proposed_reset_conversion_price_yuan: f64,
    /// Validated scenario quote; the prescribed urgency score uses parity uplift.
    pub pre_reset_cb_dirty_price_per_100: f64,
}

impl CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainSpec {
    /// Construct a validated reset-vote and pledge-pressure scenario.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date)
            .clamp(1.0, 500.0);
        let current_stock_price_yuan = ctx.market.spot.clamp(1.0, 500.0);
        let proposed_reset_conversion_price_yuan = (current_conversion_price_yuan * 0.82)
            .max(current_stock_price_yuan * 1.02)
            .min(current_conversion_price_yuan)
            .clamp(0.5, 500.0);
        let spec = Self {
            controlling_shareholder_equity_stake_ratio: 0.34,
            controlling_shareholder_still_holds_cb: true,
            non_controlling_cb_holder_equity_stake_ratio: 0.08,
            minority_non_cb_shareholder_turnout_ratio: 0.28,
            minority_shareholder_opposition_rate_ratio: 0.38,
            controlling_shareholder_pledged_shares_collateral_coverage_ratio: 1.32,
            pledge_margin_call_liquidation_line_ratio: 1.35,
            current_stock_price_yuan,
            current_conversion_price_yuan,
            proposed_reset_conversion_price_yuan,
            pre_reset_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(60.0, 220.0),
        };
        let _ = evaluate_cb_related_party_transaction_abstention_and_controlling_shareholder_reset_pledge_chain(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainReport {
    pub eligible_voting_equity_pool_if_abstaining_ratio: f64,
    pub eligible_voting_equity_pool_if_cb_cleared_ratio: f64,
    pub approval_share_under_mandatory_abstention_ratio: f64,
    pub approval_share_if_controlling_clears_cb_first_ratio: f64,
    pub passes_two_thirds_supermajority_under_current_holdings: bool,
    pub passes_two_thirds_supermajority_if_cb_cleared: bool,
    pub is_pledge_margin_call_breached: bool,
    pub parity_uplift_from_reset_per_100_yuan: f64,
    pub controlling_shareholder_reset_urgency_score: f64,
}

pub fn evaluate_cb_related_party_transaction_abstention_and_controlling_shareholder_reset_pledge_chain(
    spec: &CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainSpec,
) -> Result<
    CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.controlling_shareholder_equity_stake_ratio,
        spec.non_controlling_cb_holder_equity_stake_ratio,
        spec.minority_non_cb_shareholder_turnout_ratio,
        spec.minority_shareholder_opposition_rate_ratio,
        spec.controlling_shareholder_pledged_shares_collateral_coverage_ratio,
        spec.pledge_margin_call_liquidation_line_ratio,
        spec.current_stock_price_yuan,
        spec.current_conversion_price_yuan,
        spec.proposed_reset_conversion_price_yuan,
        spec.pre_reset_cb_dirty_price_per_100,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "related party abstention and reset pledge chain spec contains non-finite values"
                .into(),
        ));
    }
    if !(0.05..=0.80).contains(&spec.controlling_shareholder_equity_stake_ratio)
        || !(0.0..=0.30).contains(&spec.non_controlling_cb_holder_equity_stake_ratio)
        || spec.controlling_shareholder_equity_stake_ratio
            + spec.non_controlling_cb_holder_equity_stake_ratio
            >= 0.95
        || !(0.05..=1.0).contains(&spec.minority_non_cb_shareholder_turnout_ratio)
        || !(0.0..=1.0).contains(&spec.minority_shareholder_opposition_rate_ratio)
        || !(0.80..=4.00)
            .contains(&spec.controlling_shareholder_pledged_shares_collateral_coverage_ratio)
        || !(1.10..=2.00).contains(&spec.pledge_margin_call_liquidation_line_ratio)
        || !(0.5..=500.0).contains(&spec.current_stock_price_yuan)
        || !(0.5..=500.0).contains(&spec.current_conversion_price_yuan)
        || !(0.5..=spec.current_conversion_price_yuan)
            .contains(&spec.proposed_reset_conversion_price_yuan)
        || !(50.0..=250.0).contains(&spec.pre_reset_cb_dirty_price_per_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "related party abstention and reset pledge chain spec failed domain validation".into(),
        ));
    }

    let minority_non_cb_pool = (1.0
        - spec.controlling_shareholder_equity_stake_ratio
        - spec.non_controlling_cb_holder_equity_stake_ratio)
        .max(0.01);
    let attending_minority_votes =
        minority_non_cb_pool * spec.minority_non_cb_shareholder_turnout_ratio;
    let supporting_minority_votes =
        attending_minority_votes * (1.0 - spec.minority_shareholder_opposition_rate_ratio);
    let eligible_voting_equity_pool_if_abstaining_ratio = attending_minority_votes;
    let eligible_voting_equity_pool_if_cb_cleared_ratio =
        spec.controlling_shareholder_equity_stake_ratio + attending_minority_votes;
    let approval_share_under_mandatory_abstention_ratio =
        1.0 - spec.minority_shareholder_opposition_rate_ratio;
    let approval_share_if_controlling_clears_cb_first_ratio =
        (spec.controlling_shareholder_equity_stake_ratio + supporting_minority_votes)
            / eligible_voting_equity_pool_if_cb_cleared_ratio;
    let effective_current_approval_ratio = if spec.controlling_shareholder_still_holds_cb {
        approval_share_under_mandatory_abstention_ratio
    } else {
        approval_share_if_controlling_clears_cb_first_ratio
    };
    let supermajority_threshold = 2.0 / 3.0;
    let passes_two_thirds_supermajority_under_current_holdings =
        effective_current_approval_ratio >= supermajority_threshold;
    let passes_two_thirds_supermajority_if_cb_cleared =
        approval_share_if_controlling_clears_cb_first_ratio >= supermajority_threshold;
    let is_pledge_margin_call_breached = spec
        .controlling_shareholder_pledged_shares_collateral_coverage_ratio
        <= spec.pledge_margin_call_liquidation_line_ratio;
    let pre_reset_parity =
        (100.0 / spec.current_conversion_price_yuan) * spec.current_stock_price_yuan;
    let post_reset_parity =
        (100.0 / spec.proposed_reset_conversion_price_yuan) * spec.current_stock_price_yuan;
    let parity_uplift_from_reset_per_100_yuan = (post_reset_parity - pre_reset_parity).max(0.0);
    let pledge_shortfall_ratio = ((spec.pledge_margin_call_liquidation_line_ratio
        - spec.controlling_shareholder_pledged_shares_collateral_coverage_ratio)
        / spec.pledge_margin_call_liquidation_line_ratio)
        .clamp(0.0, 1.0);
    let controlling_shareholder_reset_urgency_score = (0.60 * pledge_shortfall_ratio
        + 0.40 * (parity_uplift_from_reset_per_100_yuan / 100.0).clamp(0.0, 1.0))
    .clamp(0.0, 1.0);

    let report =
        CbRelatedPartyTransactionAbstentionAndControllingShareholderResetPledgeChainReport {
            eligible_voting_equity_pool_if_abstaining_ratio,
            eligible_voting_equity_pool_if_cb_cleared_ratio,
            approval_share_under_mandatory_abstention_ratio,
            approval_share_if_controlling_clears_cb_first_ratio,
            passes_two_thirds_supermajority_under_current_holdings,
            passes_two_thirds_supermajority_if_cb_cleared,
            is_pledge_margin_call_breached,
            parity_uplift_from_reset_per_100_yuan,
            controlling_shareholder_reset_urgency_score,
        };
    let report_fields = [
        report.eligible_voting_equity_pool_if_abstaining_ratio,
        report.eligible_voting_equity_pool_if_cb_cleared_ratio,
        report.approval_share_under_mandatory_abstention_ratio,
        report.approval_share_if_controlling_clears_cb_first_ratio,
        report.parity_uplift_from_reset_per_100_yuan,
        report.controlling_shareholder_reset_urgency_score,
    ];
    if !all_finite(&report_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "related party abstention and reset pledge chain report contains non-finite outputs"
                .into(),
        ));
    }
    Ok(report)
}

/// Trust-account EB collateral and shareholder top-up capacity scenario.
/// Warning, mandatory and target ratios are supplied covenant assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerSpec {
    pub outstanding_eb_principal_and_interest_million_yuan: f64,
    pub pledged_shares_in_trust_account_million: f64,
    pub cash_collateral_in_trust_account_million_yuan: f64,
    pub current_underlying_stock_price_yuan: f64,
    pub current_exchange_price_yuan: f64,
    pub shareholder_unencumbered_free_shares_million: f64,
    pub shareholder_available_cash_million_yuan: f64,
    pub warning_coverage_ratio_threshold: f64,
    pub mandatory_top_up_coverage_ratio_threshold: f64,
    pub post_top_up_target_coverage_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerReport {
    pub current_collateral_market_value_million_yuan: f64,
    pub current_maintenance_coverage_ratio: f64,
    pub collateral_top_up_shortfall_million_yuan: f64,
    pub required_additional_pledged_shares_million: f64,
    pub unencumbered_share_top_up_sufficiency_ratio: f64,
    pub cash_plus_share_total_top_up_capacity_million_yuan: f64,
    pub forced_exchange_price_downward_reset_target_yuan: f64,
    pub forced_collateral_liquidation_hazard_score: f64,
    pub top_up_breach_or_forced_exchange_reset_imminent: bool,
}

impl CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let outstanding_eb_principal_and_interest_million_yuan = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(50.0, 10_000.0);
        let current_underlying_stock_price_yuan = ctx.market.spot.clamp(2.0, 250.0);
        let pledged_shares_in_trust_account_million =
            ((outstanding_eb_principal_and_interest_million_yuan * 1.24)
                / current_underlying_stock_price_yuan)
                .clamp(2.0, 5_000.0);
        let spec = Self {
            outstanding_eb_principal_and_interest_million_yuan,
            current_underlying_stock_price_yuan,
            current_exchange_price_yuan: ctx
                .contract
                .current_conversion_price_on(ctx.contract.valuation_date)
                .clamp(2.5, 280.0),
            pledged_shares_in_trust_account_million,
            cash_collateral_in_trust_account_million_yuan: 15.0,
            shareholder_unencumbered_free_shares_million: (pledged_shares_in_trust_account_million
                * 0.12)
                .clamp(0.5, 1_000.0),
            shareholder_available_cash_million_yuan: 40.0,
            warning_coverage_ratio_threshold: 1.50,
            mandatory_top_up_coverage_ratio_threshold: 1.30,
            post_top_up_target_coverage_ratio: 1.50,
        };
        let _ =
            evaluate_cb_exchangeable_bond_pledged_share_maintenance_coverage_and_top_up_trigger(
                &spec,
            )?;
        Ok(spec)
    }
}

/// Compute the mandatory-breach top-up and capped liquidation score. The warning
/// ratio is validated but does not independently trigger a top-up in this model;
/// the reset target is indicative, not an assertion of contractual reset rights.
pub fn evaluate_cb_exchangeable_bond_pledged_share_maintenance_coverage_and_top_up_trigger(
    spec: &CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerSpec,
) -> Result<
    CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.outstanding_eb_principal_and_interest_million_yuan,
        spec.pledged_shares_in_trust_account_million,
        spec.cash_collateral_in_trust_account_million_yuan,
        spec.current_underlying_stock_price_yuan,
        spec.current_exchange_price_yuan,
        spec.shareholder_unencumbered_free_shares_million,
        spec.shareholder_available_cash_million_yuan,
        spec.warning_coverage_ratio_threshold,
        spec.mandatory_top_up_coverage_ratio_threshold,
        spec.post_top_up_target_coverage_ratio,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "all exchangeable bond pledged share coverage inputs must be finite".into(),
        ));
    }
    if !(10.0..=50_000.0).contains(&spec.outstanding_eb_principal_and_interest_million_yuan)
        || !(1.0..=10_000.0).contains(&spec.pledged_shares_in_trust_account_million)
        || !(0.0..=10_000.0).contains(&spec.cash_collateral_in_trust_account_million_yuan)
        || !(1.0..=300.0).contains(&spec.current_underlying_stock_price_yuan)
        || !(1.0..=350.0).contains(&spec.current_exchange_price_yuan)
        || !(0.0..=10_000.0).contains(&spec.shareholder_unencumbered_free_shares_million)
        || !(0.0..=20_000.0).contains(&spec.shareholder_available_cash_million_yuan)
        || !(1.10..=2.00).contains(&spec.mandatory_top_up_coverage_ratio_threshold)
        || !(spec.mandatory_top_up_coverage_ratio_threshold..=2.50)
            .contains(&spec.warning_coverage_ratio_threshold)
        || !(spec.mandatory_top_up_coverage_ratio_threshold..=2.50)
            .contains(&spec.post_top_up_target_coverage_ratio)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "exchangeable bond pledged share coverage inputs failed domain validation".into(),
        ));
    }

    let current_collateral_market_value_million_yuan = spec.pledged_shares_in_trust_account_million
        * spec.current_underlying_stock_price_yuan
        + spec.cash_collateral_in_trust_account_million_yuan;
    let current_maintenance_coverage_ratio = current_collateral_market_value_million_yuan
        / spec.outstanding_eb_principal_and_interest_million_yuan;
    let collateral_top_up_shortfall_million_yuan =
        if current_maintenance_coverage_ratio < spec.mandatory_top_up_coverage_ratio_threshold {
            (spec.post_top_up_target_coverage_ratio
                * spec.outstanding_eb_principal_and_interest_million_yuan
                - current_collateral_market_value_million_yuan)
                .max(0.0)
        } else {
            0.0
        };
    let required_additional_pledged_shares_million =
        collateral_top_up_shortfall_million_yuan / spec.current_underlying_stock_price_yuan;
    let unencumbered_share_top_up_sufficiency_ratio =
        if required_additional_pledged_shares_million > 1e-6 {
            (spec.shareholder_unencumbered_free_shares_million
                / required_additional_pledged_shares_million)
                .clamp(0.0, 10.0)
        } else {
            10.0
        };
    let cash_plus_share_total_top_up_capacity_million_yuan = spec
        .shareholder_unencumbered_free_shares_million
        * spec.current_underlying_stock_price_yuan
        + spec.shareholder_available_cash_million_yuan;
    let forced_exchange_price_downward_reset_target_yuan =
        (spec.current_underlying_stock_price_yuan * 1.03).min(spec.current_exchange_price_yuan);
    let coverage_deficit = (spec.mandatory_top_up_coverage_ratio_threshold
        - current_maintenance_coverage_ratio)
        .max(0.0);
    let capacity_deficit_ratio = if collateral_top_up_shortfall_million_yuan > 1e-6 {
        ((collateral_top_up_shortfall_million_yuan
            - cash_plus_share_total_top_up_capacity_million_yuan)
            / collateral_top_up_shortfall_million_yuan)
            .clamp(0.0, 1.0)
    } else {
        0.0
    };
    let forced_collateral_liquidation_hazard_score =
        (coverage_deficit * 1.8 + capacity_deficit_ratio * 0.65).clamp(0.0, 1.0);
    let top_up_breach_or_forced_exchange_reset_imminent = current_maintenance_coverage_ratio
        < spec.mandatory_top_up_coverage_ratio_threshold
        || forced_collateral_liquidation_hazard_score >= 0.35;

    let report = CbExchangeableBondPledgedShareMaintenanceCoverageAndTopUpTriggerReport {
        current_collateral_market_value_million_yuan,
        current_maintenance_coverage_ratio,
        collateral_top_up_shortfall_million_yuan,
        required_additional_pledged_shares_million,
        unencumbered_share_top_up_sufficiency_ratio,
        cash_plus_share_total_top_up_capacity_million_yuan,
        forced_exchange_price_downward_reset_target_yuan,
        forced_collateral_liquidation_hazard_score,
        top_up_breach_or_forced_exchange_reset_imminent,
    };
    if [
        report.current_collateral_market_value_million_yuan,
        report.current_maintenance_coverage_ratio,
        report.collateral_top_up_shortfall_million_yuan,
        report.required_additional_pledged_shares_million,
        report.unencumbered_share_top_up_sufficiency_ratio,
        report.cash_plus_share_total_top_up_capacity_million_yuan,
        report.forced_exchange_price_downward_reset_target_yuan,
        report.forced_collateral_liquidation_hazard_score,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite output in evaluate_cb_exchangeable_bond_pledged_share_maintenance_coverage_and_top_up_trigger".into(),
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

/// Trust-collateral maintenance scenario. The optional disposal cap is an input
/// assumption, not a determination of a shareholder's regulatory eligibility.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationSpec {
    pub eb_claim_principal_and_interest_million_yuan: f64,
    pub pledged_trust_shares_million: f64,
    pub unencumbered_shareholder_shares_million: f64,
    pub total_company_shares_million: f64,
    pub current_stock_spot_price_yuan: f64,
    pub maintenance_top_up_coverage_ratio: f64,
    pub forced_liquidation_coverage_ratio: f64,
    pub disposal_fire_sale_discount_rate: f64,
    pub subject_to_csrc_90day_three_pct_disposal_cap: bool,
}

impl CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pledged_trust_shares_million: f64,
        unencumbered_shareholder_shares_million: f64,
        total_company_shares_million: f64,
        maintenance_top_up_coverage_ratio: f64,
        forced_liquidation_coverage_ratio: f64,
        disposal_fire_sale_discount_rate: f64,
        subject_to_csrc_90day_three_pct_disposal_cap: bool,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let claim_factor = (100.0 + bridge.accrued_interest_per_100.max(0.0)) / 100.0;
        let spec = Self {
            eb_claim_principal_and_interest_million_yuan: (ctx
                .contract
                .state
                .outstanding_principal
                * claim_factor)
                .clamp(10.0, 50_000.0),
            pledged_trust_shares_million,
            unencumbered_shareholder_shares_million,
            total_company_shares_million,
            current_stock_spot_price_yuan: ctx.market.spot,
            maintenance_top_up_coverage_ratio,
            forced_liquidation_coverage_ratio,
            disposal_fire_sale_discount_rate,
            subject_to_csrc_90day_three_pct_disposal_cap,
        };
        evaluate_cb_exchangeable_bond_trust_pledge_maintenance_and_forced_liquidation(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationReport {
    pub current_trust_collateral_value_million_yuan: f64,
    pub pre_cure_collateral_coverage_ratio: f64,
    pub required_top_up_shares_million: f64,
    pub post_cure_collateral_coverage_ratio: f64,
    pub triggers_trustee_forced_liquidation: bool,
    pub immediate_90day_disposable_shares_million: f64,
    pub immediate_90day_disposal_proceeds_million_yuan: f64,
    pub total_collateral_liquidation_value_million_yuan: f64,
    pub residual_parent_deficiency_claim_million_yuan: f64,
    pub implied_collateral_recovery_per_100_claim: f64,
}

/// Apply the available-share cure before checking liquidation. Disposal and
/// recovery values are hypothetical even when liquidation is not triggered;
/// full collateral recovery is distinct from the immediate 90-day proceeds.
pub fn evaluate_cb_exchangeable_bond_trust_pledge_maintenance_and_forced_liquidation(
    spec: &CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationSpec,
) -> Result<
    CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB exchangeable bond trust pledge maintenance and forced liquidation input is invalid"
                .into(),
        )
    };
    if [
        spec.eb_claim_principal_and_interest_million_yuan,
        spec.pledged_trust_shares_million,
        spec.unencumbered_shareholder_shares_million,
        spec.total_company_shares_million,
        spec.current_stock_spot_price_yuan,
        spec.maintenance_top_up_coverage_ratio,
        spec.forced_liquidation_coverage_ratio,
        spec.disposal_fire_sale_discount_rate,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.eb_claim_principal_and_interest_million_yuan <= 0.0
        || spec.eb_claim_principal_and_interest_million_yuan > 50_000.0
        || spec.pledged_trust_shares_million <= 0.0
        || spec.pledged_trust_shares_million > 50_000.0
        || !(0.0..=50_000.0).contains(&spec.unencumbered_shareholder_shares_million)
        || spec.total_company_shares_million
            < spec.pledged_trust_shares_million + spec.unencumbered_shareholder_shares_million
        || spec.current_stock_spot_price_yuan <= 0.0
        || spec.current_stock_spot_price_yuan > 2_000.0
        || !(1.05..=2.00).contains(&spec.maintenance_top_up_coverage_ratio)
        || !(0.90..spec.maintenance_top_up_coverage_ratio)
            .contains(&spec.forced_liquidation_coverage_ratio)
        || !(0.0..=0.35).contains(&spec.disposal_fire_sale_discount_rate)
    {
        return Err(invalid());
    }
    let current_trust_collateral_value_million_yuan =
        spec.pledged_trust_shares_million * spec.current_stock_spot_price_yuan;
    let pre_cure_collateral_coverage_ratio = current_trust_collateral_value_million_yuan
        / spec.eb_claim_principal_and_interest_million_yuan;
    let target_collateral_value =
        spec.eb_claim_principal_and_interest_million_yuan * spec.maintenance_top_up_coverage_ratio;
    let required_top_up_shares_million =
        (target_collateral_value - current_trust_collateral_value_million_yuan).max(0.0)
            / spec.current_stock_spot_price_yuan;
    let actual_top_up_shares =
        required_top_up_shares_million.min(spec.unencumbered_shareholder_shares_million);
    let total_post_cure_shares = spec.pledged_trust_shares_million + actual_top_up_shares;
    let post_cure_collateral_value = total_post_cure_shares * spec.current_stock_spot_price_yuan;
    let post_cure_collateral_coverage_ratio =
        post_cure_collateral_value / spec.eb_claim_principal_and_interest_million_yuan;
    let triggers_trustee_forced_liquidation =
        post_cure_collateral_coverage_ratio < spec.forced_liquidation_coverage_ratio - 1e-12;
    let immediate_90day_disposable_shares_million =
        if spec.subject_to_csrc_90day_three_pct_disposal_cap {
            total_post_cure_shares.min(0.03 * spec.total_company_shares_million)
        } else {
            total_post_cure_shares
        };
    let net_liquidation_price =
        spec.current_stock_spot_price_yuan * (1.0 - spec.disposal_fire_sale_discount_rate);
    let immediate_90day_disposal_proceeds_million_yuan =
        immediate_90day_disposable_shares_million * net_liquidation_price;
    let total_collateral_liquidation_value_million_yuan =
        total_post_cure_shares * net_liquidation_price;
    let residual_parent_deficiency_claim_million_yuan = (spec
        .eb_claim_principal_and_interest_million_yuan
        - total_collateral_liquidation_value_million_yuan)
        .max(0.0);
    let implied_collateral_recovery_per_100_claim = (100.0
        * total_collateral_liquidation_value_million_yuan
        / spec.eb_claim_principal_and_interest_million_yuan)
        .clamp(0.0, 100.0);
    let report = CbExchangeableBondTrustPledgeMaintenanceAndForcedLiquidationReport {
        current_trust_collateral_value_million_yuan,
        pre_cure_collateral_coverage_ratio,
        required_top_up_shares_million,
        post_cure_collateral_coverage_ratio,
        triggers_trustee_forced_liquidation,
        immediate_90day_disposable_shares_million,
        immediate_90day_disposal_proceeds_million_yuan,
        total_collateral_liquidation_value_million_yuan,
        residual_parent_deficiency_claim_million_yuan,
        implied_collateral_recovery_per_100_claim,
    };
    if [
        report.current_trust_collateral_value_million_yuan,
        report.pre_cure_collateral_coverage_ratio,
        report.required_top_up_shares_million,
        report.post_cure_collateral_coverage_ratio,
        report.immediate_90day_disposable_shares_million,
        report.immediate_90day_disposal_proceeds_million_yuan,
        report.total_collateral_liquidation_value_million_yuan,
        report.residual_parent_deficiency_claim_million_yuan,
        report.implied_collateral_recovery_per_100_claim,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Stylized credit-protection basis scenario. AAA floor and mismatch haircut
/// are supplied valuations, not a guarantee that CRMW eliminates every risk.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageSpec {
    pub cb_dirty_price_per_100: f64,
    pub unprotected_risky_bond_floor_per_100: f64,
    pub aaa_protected_bond_floor_per_100: f64,
    pub crmw_notional_coverage_ratio: f64,
    pub crmw_protection_pv_cost_per_100_notional: f64,
    pub tenor_and_put_mismatch_basis_haircut: f64,
    pub embedded_equity_option_fair_value_per_100: f64,
    pub holding_horizon_years: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageReport {
    pub effective_protected_floor_uplift_per_100: f64,
    pub synthetic_protected_bond_floor_per_100: f64,
    pub total_cb_plus_crmw_package_cost_per_100: f64,
    pub max_downside_to_synthetic_floor_per_100: f64,
    pub implied_synthetic_call_option_cost_per_100: f64,
    pub net_synthetic_arbitrage_edge_per_100: f64,
    pub annualized_arbitrage_edge_bps: f64,
    pub is_crmw_cb_basis_arbitrage_attractive: bool,
}

/// Compare the protected floor plus supplied equity-option fair value with
/// package cost. The annualized edge is simple, not compounded or executable
/// net profit after funding, trading costs and protection-provider risk.
pub fn evaluate_cb_nafmii_crmw_credit_protection_and_synthetic_convertible_floor_arbitrage(
    spec: &CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageSpec,
) -> Result<
    CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB NAFMII CRMW credit protection and synthetic convertible floor arbitrage input is invalid"
                .into(),
        )
    };
    if [
        spec.cb_dirty_price_per_100,
        spec.unprotected_risky_bond_floor_per_100,
        spec.aaa_protected_bond_floor_per_100,
        spec.crmw_notional_coverage_ratio,
        spec.crmw_protection_pv_cost_per_100_notional,
        spec.tenor_and_put_mismatch_basis_haircut,
        spec.embedded_equity_option_fair_value_per_100,
        spec.holding_horizon_years,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.cb_dirty_price_per_100 <= 30.0
        || spec.cb_dirty_price_per_100 > 130.0
        || spec.unprotected_risky_bond_floor_per_100 <= 20.0
        || spec.unprotected_risky_bond_floor_per_100 > spec.cb_dirty_price_per_100
        || !(spec.unprotected_risky_bond_floor_per_100..=130.0)
            .contains(&spec.aaa_protected_bond_floor_per_100)
        || spec.crmw_notional_coverage_ratio <= 0.0
        || spec.crmw_notional_coverage_ratio > 1.0
        || spec.crmw_protection_pv_cost_per_100_notional <= 0.0
        || spec.crmw_protection_pv_cost_per_100_notional > 40.0
        || !(0.0..=0.50).contains(&spec.tenor_and_put_mismatch_basis_haircut)
        || !(0.0..=100.0).contains(&spec.embedded_equity_option_fair_value_per_100)
        || spec.holding_horizon_years <= 0.10
        || spec.holding_horizon_years > 6.0
    {
        return Err(invalid());
    }
    let raw_floor_spread =
        spec.aaa_protected_bond_floor_per_100 - spec.unprotected_risky_bond_floor_per_100;
    let effective_protected_floor_uplift_per_100 = raw_floor_spread
        * spec.crmw_notional_coverage_ratio
        * (1.0 - spec.tenor_and_put_mismatch_basis_haircut);
    let synthetic_protected_bond_floor_per_100 =
        spec.unprotected_risky_bond_floor_per_100 + effective_protected_floor_uplift_per_100;
    let crmw_cost_per_100 =
        spec.crmw_notional_coverage_ratio * spec.crmw_protection_pv_cost_per_100_notional;
    let total_cb_plus_crmw_package_cost_per_100 = spec.cb_dirty_price_per_100 + crmw_cost_per_100;
    let max_downside_to_synthetic_floor_per_100 =
        (total_cb_plus_crmw_package_cost_per_100 - synthetic_protected_bond_floor_per_100).max(0.0);
    let implied_synthetic_call_option_cost_per_100 =
        total_cb_plus_crmw_package_cost_per_100 - synthetic_protected_bond_floor_per_100;
    let net_synthetic_arbitrage_edge_per_100 = (synthetic_protected_bond_floor_per_100
        + spec.embedded_equity_option_fair_value_per_100)
        - total_cb_plus_crmw_package_cost_per_100;
    let annualized_arbitrage_edge_bps = 10_000.0
        * (net_synthetic_arbitrage_edge_per_100 / total_cb_plus_crmw_package_cost_per_100)
        / spec.holding_horizon_years;
    let is_crmw_cb_basis_arbitrage_attractive = net_synthetic_arbitrage_edge_per_100 > 0.0;
    let report = CbNafmiiCrmwCreditProtectionAndSyntheticConvertibleFloorArbitrageReport {
        effective_protected_floor_uplift_per_100,
        synthetic_protected_bond_floor_per_100,
        total_cb_plus_crmw_package_cost_per_100,
        max_downside_to_synthetic_floor_per_100,
        implied_synthetic_call_option_cost_per_100,
        net_synthetic_arbitrage_edge_per_100,
        annualized_arbitrage_edge_bps,
        is_crmw_cb_basis_arbitrage_attractive,
    };
    if [
        report.effective_protected_floor_uplift_per_100,
        report.synthetic_protected_bond_floor_per_100,
        report.total_cb_plus_crmw_package_cost_per_100,
        report.max_downside_to_synthetic_floor_per_100,
        report.implied_synthetic_call_option_cost_per_100,
        report.net_synthetic_arbitrage_edge_per_100,
        report.annualized_arbitrage_edge_bps,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Senior/junior trust coverage and diversion diagnostics for a supplied CB portfolio.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerSpec {
    pub cb_portfolio_par_million_cny: f64,
    pub cb_portfolio_market_price_100: f64,
    pub portfolio_weighted_coupon_and_carry_rate: f64,
    pub senior_tranche_principal_million_cny: f64,
    pub junior_tranche_initial_principal_million_cny: f64,
    pub senior_tranche_promised_coupon_rate: f64,
    pub trust_management_and_custody_fee_rate: f64,
    pub min_overcollateralization_trigger_ratio: f64,
    pub min_interest_coverage_trigger_ratio: f64,
    pub expected_annual_portfolio_price_return: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerReport {
    pub portfolio_market_nav_million_cny: f64,
    pub current_overcollateralization_ratio: f64,
    pub annual_gross_portfolio_income_million_cny: f64,
    pub senior_interest_and_trust_fee_hurdle_million_cny: f64,
    pub current_interest_coverage_ratio: f64,
    pub oc_or_ic_diversion_triggered: bool,
    pub senior_principal_diversion_paydown_million_cny: f64,
    pub junior_tranche_current_nav_million_cny: f64,
    pub effective_leverage_ratio: f64,
    pub junior_tranche_expected_roe: f64,
}

pub fn evaluate_cb_special_purpose_trust_cbo_senior_junior_tranche_waterfall_and_default_trigger(
    spec: &CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerSpec,
) -> Result<
    CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "CB trust tranche waterfall inputs or results are invalid".into(),
        )
    };
    if [
        spec.cb_portfolio_par_million_cny,
        spec.cb_portfolio_market_price_100,
        spec.portfolio_weighted_coupon_and_carry_rate,
        spec.senior_tranche_principal_million_cny,
        spec.junior_tranche_initial_principal_million_cny,
        spec.senior_tranche_promised_coupon_rate,
        spec.trust_management_and_custody_fee_rate,
        spec.min_overcollateralization_trigger_ratio,
        spec.min_interest_coverage_trigger_ratio,
        spec.expected_annual_portfolio_price_return,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.cb_portfolio_par_million_cny <= 0.0
        || spec.cb_portfolio_market_price_100 <= 0.0
        || !(0.0..0.30).contains(&spec.portfolio_weighted_coupon_and_carry_rate)
        || spec.senior_tranche_principal_million_cny <= 0.0
        || spec.senior_tranche_principal_million_cny
            >= spec.cb_portfolio_par_million_cny
                * (spec.cb_portfolio_market_price_100 / 100.0)
                * 1.5
        || spec.junior_tranche_initial_principal_million_cny <= 0.0
        || !(0.0..0.20).contains(&spec.senior_tranche_promised_coupon_rate)
        || spec.senior_tranche_promised_coupon_rate <= 0.0
        || !(0.0..0.05).contains(&spec.trust_management_and_custody_fee_rate)
        || !(1.0..=3.0).contains(&spec.min_overcollateralization_trigger_ratio)
        || spec.min_overcollateralization_trigger_ratio <= 1.0
        || !(0.5..=3.0).contains(&spec.min_interest_coverage_trigger_ratio)
        || !(-1.0..2.0).contains(&spec.expected_annual_portfolio_price_return)
    {
        return Err(invalid());
    }

    let portfolio_market_nav_million_cny =
        spec.cb_portfolio_par_million_cny * (spec.cb_portfolio_market_price_100 / 100.0);
    let current_overcollateralization_ratio =
        portfolio_market_nav_million_cny / spec.senior_tranche_principal_million_cny;
    let annual_gross_portfolio_income_million_cny = spec.cb_portfolio_par_million_cny
        * spec.portfolio_weighted_coupon_and_carry_rate
        + portfolio_market_nav_million_cny * spec.expected_annual_portfolio_price_return.max(0.0);
    let senior_interest_and_trust_fee_hurdle_million_cny =
        spec.senior_tranche_principal_million_cny * spec.senior_tranche_promised_coupon_rate
            + portfolio_market_nav_million_cny * spec.trust_management_and_custody_fee_rate;
    let current_interest_coverage_ratio = annual_gross_portfolio_income_million_cny
        / senior_interest_and_trust_fee_hurdle_million_cny;
    let oc_or_ic_diversion_triggered = current_overcollateralization_ratio
        < spec.min_overcollateralization_trigger_ratio
        || current_interest_coverage_ratio < spec.min_interest_coverage_trigger_ratio;
    let senior_principal_diversion_paydown_million_cny =
        if current_overcollateralization_ratio < spec.min_overcollateralization_trigger_ratio {
            (spec.senior_tranche_principal_million_cny
                - portfolio_market_nav_million_cny / spec.min_overcollateralization_trigger_ratio)
                .max(0.0)
        } else {
            0.0
        };
    let junior_tranche_current_nav_million_cny =
        (portfolio_market_nav_million_cny - spec.senior_tranche_principal_million_cny).max(0.0);
    let effective_leverage_ratio = spec.senior_tranche_principal_million_cny
        / junior_tranche_current_nav_million_cny.max(1e-6);
    let net_jun_profit = portfolio_market_nav_million_cny
        * spec.expected_annual_portfolio_price_return
        + spec.cb_portfolio_par_million_cny * spec.portfolio_weighted_coupon_and_carry_rate
        - senior_interest_and_trust_fee_hurdle_million_cny;
    let junior_tranche_expected_roe =
        net_jun_profit / spec.junior_tranche_initial_principal_million_cny;
    let report = CbSpecialPurposeTrustCboSeniorJuniorTrancheWaterfallAndDefaultTriggerReport {
        portfolio_market_nav_million_cny,
        current_overcollateralization_ratio,
        annual_gross_portfolio_income_million_cny,
        senior_interest_and_trust_fee_hurdle_million_cny,
        current_interest_coverage_ratio,
        oc_or_ic_diversion_triggered,
        senior_principal_diversion_paydown_million_cny,
        junior_tranche_current_nav_million_cny,
        effective_leverage_ratio,
        junior_tranche_expected_roe,
    };
    if [
        report.portfolio_market_nav_million_cny,
        report.current_overcollateralization_ratio,
        report.annual_gross_portfolio_income_million_cny,
        report.senior_interest_and_trust_fee_hurdle_million_cny,
        report.current_interest_coverage_ratio,
        report.senior_principal_diversion_paydown_million_cny,
        report.junior_tranche_current_nav_million_cny,
        report.effective_leverage_ratio,
        report.junior_tranche_expected_roe,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied swap-facility funding and buyback re-lending support assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPbocSfisfSwapAndBuybackRelendingSupportSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub current_cb_bond_floor_per_100: f64,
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

/// Supplied judicial-auction scenarios and option decay during a control freeze.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderJudicialFreezeAuctionAndResetParalysisSpec {
    pub controller_frozen_share_of_holdings: f64,
    pub auction_reserve_discount_to_ma20: f64,
    pub freeze_resolution_horizon_years: f64,
    pub judicial_auction_clearing_probability: f64,
    pub distressed_bond_floor_per_100: f64,
    pub white_knight_rerated_bond_floor_per_100: f64,
    pub unparalyzed_reset_and_call_option_per_100: f64,
    pub failed_auction_secondary_haircut_rate: f64,
    pub current_cb_market_price_per_100: f64,
    pub option_time_decay_rate_during_freeze: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbControllingShareholderJudicialFreezeAuctionAndResetParalysisReport {
    pub triggers_mandatory_control_instability_alert: bool,
    pub board_reset_paralysis_survival_factor: f64,
    pub post_auction_success_cb_value_per_100: f64,
    pub post_auction_failure_cb_value_per_100: f64,
    pub white_knight_credit_floor_uplift_per_100: f64,
    pub reset_paralysis_option_value_loss_per_100: f64,
    pub probability_weighted_expected_cb_value_per_100: f64,
    pub distressed_control_change_expected_return_pct: f64,
}

pub fn evaluate_cb_controlling_shareholder_judicial_freeze_auction_and_reset_paralysis(
    spec: &CbControllingShareholderJudicialFreezeAuctionAndResetParalysisSpec,
) -> Result<
    CbControllingShareholderJudicialFreezeAuctionAndResetParalysisReport,
    crate::errors::CcbError,
> {
    if [
        spec.controller_frozen_share_of_holdings,
        spec.auction_reserve_discount_to_ma20,
        spec.freeze_resolution_horizon_years,
        spec.judicial_auction_clearing_probability,
        spec.distressed_bond_floor_per_100,
        spec.white_knight_rerated_bond_floor_per_100,
        spec.unparalyzed_reset_and_call_option_per_100,
        spec.failed_auction_secondary_haircut_rate,
        spec.current_cb_market_price_per_100,
        spec.option_time_decay_rate_during_freeze,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || !(0.10..=1.0).contains(&spec.controller_frozen_share_of_holdings)
        || !(0.10..=0.44).contains(&spec.auction_reserve_discount_to_ma20)
        || !(0.10..=3.0).contains(&spec.freeze_resolution_horizon_years)
        || !(0.05..=0.95).contains(&spec.judicial_auction_clearing_probability)
        || !(40.0..=105.0).contains(&spec.distressed_bond_floor_per_100)
        || !(spec.distressed_bond_floor_per_100..=125.0)
            .contains(&spec.white_knight_rerated_bond_floor_per_100)
        || !(2.0..=60.0).contains(&spec.unparalyzed_reset_and_call_option_per_100)
        || !(0.05..=0.40).contains(&spec.failed_auction_secondary_haircut_rate)
        || !(40.0..=200.0).contains(&spec.current_cb_market_price_per_100)
        || !(0.05..=0.80).contains(&spec.option_time_decay_rate_during_freeze)
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid controlling-shareholder judicial freeze and auction inputs".into(),
        ));
    }
    let triggers_mandatory_control_instability_alert = spec.controller_frozen_share_of_holdings
        >= 0.50
        || spec.auction_reserve_discount_to_ma20 >= 0.20;
    let board_reset_paralysis_survival_factor = (-spec.option_time_decay_rate_during_freeze
        * spec.freeze_resolution_horizon_years
        * spec.controller_frozen_share_of_holdings)
        .exp();
    let reset_paralysis_option_value_loss_per_100 = spec.unparalyzed_reset_and_call_option_per_100
        * (1.0 - board_reset_paralysis_survival_factor);
    let white_knight_credit_floor_uplift_per_100 =
        spec.white_knight_rerated_bond_floor_per_100 - spec.distressed_bond_floor_per_100;
    let post_auction_success_cb_value_per_100 = spec.white_knight_rerated_bond_floor_per_100
        + spec.unparalyzed_reset_and_call_option_per_100 * board_reset_paralysis_survival_factor;
    let post_auction_failure_cb_value_per_100 = spec.distressed_bond_floor_per_100
        * (1.0 - spec.failed_auction_secondary_haircut_rate)
        + 0.25
            * spec.unparalyzed_reset_and_call_option_per_100
            * board_reset_paralysis_survival_factor;
    let probability_weighted_expected_cb_value_per_100 = spec.judicial_auction_clearing_probability
        * post_auction_success_cb_value_per_100
        + (1.0 - spec.judicial_auction_clearing_probability)
            * post_auction_failure_cb_value_per_100;
    let distressed_control_change_expected_return_pct =
        probability_weighted_expected_cb_value_per_100 / spec.current_cb_market_price_per_100 - 1.0;
    Ok(
        CbControllingShareholderJudicialFreezeAuctionAndResetParalysisReport {
            triggers_mandatory_control_instability_alert,
            board_reset_paralysis_survival_factor,
            post_auction_success_cb_value_per_100,
            post_auction_failure_cb_value_per_100,
            white_knight_credit_floor_uplift_per_100,
            reset_paralysis_option_value_loss_per_100,
            probability_weighted_expected_cb_value_per_100,
            distressed_control_change_expected_return_pct,
        },
    )
}
