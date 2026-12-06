//! Convertible index construction and attribution, weight caps, constituent rebalance flows, conversion equity-index free-float jumps, and green/ESG labeled issuance inclusion analytics.

use crate::analytics::common::all_finite;
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};

/// Weighting conventions used by Chinese convertible-bond index families.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CbIndexWeightingScheme {
    OutstandingMarketValue,
    EqualWeight,
    InverseDoubleLow,
    BalancedParityWindow { min_parity: f64, max_parity: f64 },
}

/// Point-in-time observations needed to construct an index constituent and
/// attribute its dirty-price return.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbIndexConstituentSpec {
    pub bond_id: String,
    pub previous_outstanding_par: f64,
    pub current_outstanding_par: f64,
    pub previous_clean_price: f64,
    pub current_clean_price: f64,
    pub previous_accrued_interest: f64,
    pub current_accrued_interest: f64,
    pub coupon_paid_per_100: f64,
    pub previous_parity: f64,
    pub current_parity: f64,
    pub previous_bond_floor: f64,
    pub current_bond_floor: f64,
    pub previous_delta: f64,
    pub previous_weight: Option<f64>,
    pub redemption_notice_active: bool,
}

/// Index weight and four-factor return attribution for one constituent.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbIndexConstituentWeight {
    pub bond_id: String,
    pub uncapped_weight: f64,
    pub capped_weight: f64,
    pub double_low_score: f64,
    pub total_return: f64,
    pub coupon_and_accrual_return: f64,
    pub bond_floor_pull_return: f64,
    pub equity_delta_return: f64,
    pub valuation_premium_return: f64,
}

/// Snapshot-level Chinese convertible-bond index report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbIndexSnapshotReport {
    pub base_index_level: f64,
    pub current_index_level: f64,
    pub index_total_return: f64,
    pub index_coupon_and_accrual_return: f64,
    pub index_bond_floor_pull_return: f64,
    pub index_equity_delta_return: f64,
    pub index_valuation_premium_return: f64,
    pub one_way_turnover: f64,
    pub effective_constituent_count: f64,
    pub weighted_average_double_low: f64,
    pub constituents: Vec<CbIndexConstituentWeight>,
}

fn cap_cb_index_weights(raw_scores: &[f64], eligible: &[bool], cap: f64) -> Vec<f64> {
    let mut weights = vec![0.0; raw_scores.len()];
    let mut active = eligible.to_vec();
    let mut active_count = active.iter().filter(|value| **value).count();
    let mut remaining: f64 = 1.0;
    let mut remaining_score = raw_scores
        .iter()
        .zip(eligible.iter())
        .filter_map(|(score, is_eligible)| is_eligible.then_some(*score))
        .sum::<f64>();

    while active_count > 0 {
        if !remaining.is_finite() || remaining <= 0.0 {
            break;
        }
        if !remaining_score.is_finite() || remaining_score <= 0.0 {
            let equal = remaining / active_count as f64;
            for (index, is_active) in active.iter_mut().enumerate() {
                if *is_active {
                    weights[index] = equal.min(cap);
                    *is_active = false;
                }
            }
            break;
        }
        let mut violators = Vec::new();
        for (index, is_active) in active.iter().enumerate() {
            if *is_active {
                let proposed = remaining * raw_scores[index] / remaining_score;
                if proposed > cap {
                    violators.push(index);
                }
            }
        }
        if violators.is_empty() {
            for (index, is_active) in active.iter().enumerate() {
                if *is_active {
                    weights[index] = remaining * raw_scores[index] / remaining_score;
                }
            }
            break;
        }
        for index in violators {
            if active[index] {
                weights[index] = cap;
                active[index] = false;
                active_count -= 1;
                remaining -= cap;
                remaining_score -= raw_scores[index];
            }
        }
    }

    // Correct only the final floating-point residue.  The cap feasibility
    // check performed by the public routine guarantees that there is room for
    // this adjustment without changing the water-filling solution.
    let mut residual = 1.0 - weights.iter().sum::<f64>();
    if residual.abs() > 1e-15 {
        if residual > 0.0 {
            for (index, is_eligible) in eligible.iter().enumerate() {
                if !*is_eligible {
                    continue;
                }
                let room = (cap + 1e-14 - weights[index]).max(0.0);
                let add = residual.min(room);
                weights[index] += add;
                residual -= add;
                if residual.abs() <= 1e-15 {
                    break;
                }
            }
        } else {
            for (index, is_eligible) in eligible.iter().enumerate() {
                if !*is_eligible {
                    continue;
                }
                let remove = (-residual).min(weights[index]);
                weights[index] -= remove;
                residual += remove;
                if residual.abs() <= 1e-15 {
                    break;
                }
            }
        }
    }
    weights
}

/// Construct a deterministic Chinese convertible-bond index and decompose
/// each constituent's dirty return into carry, bond-floor, equity-delta, and
/// valuation-premium components.
pub fn build_and_attribute_cb_index(
    constituents: &[CbIndexConstituentSpec],
    scheme: CbIndexWeightingScheme,
    max_constituent_weight: f64,
    exclude_redemption_notice: bool,
    base_index_level: f64,
) -> Result<CbIndexSnapshotReport, crate::errors::CcbError> {
    if constituents.is_empty() {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "CB index requires at least one constituent".into(),
        ));
    }
    if !max_constituent_weight.is_finite()
        || !(0.0..=1.0).contains(&max_constituent_weight)
        || max_constituent_weight <= 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "max_constituent_weight must be finite and in (0, 1]".into(),
        ));
    }
    if !base_index_level.is_finite() || base_index_level <= 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "base_index_level must be finite and positive".into(),
        ));
    }
    if let CbIndexWeightingScheme::BalancedParityWindow {
        min_parity,
        max_parity,
    } = scheme
        && (!min_parity.is_finite()
            || !max_parity.is_finite()
            || min_parity <= 0.0
            || max_parity <= min_parity)
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "balanced parity window must be finite, positive, and ordered".into(),
        ));
    }

    for constituent in constituents {
        let finite = [
            constituent.previous_outstanding_par,
            constituent.current_outstanding_par,
            constituent.previous_clean_price,
            constituent.current_clean_price,
            constituent.previous_accrued_interest,
            constituent.current_accrued_interest,
            constituent.coupon_paid_per_100,
            constituent.previous_parity,
            constituent.current_parity,
            constituent.previous_bond_floor,
            constituent.current_bond_floor,
            constituent.previous_delta,
        ]
        .iter()
        .all(|value| value.is_finite());
        let previous_weight_valid = constituent
            .previous_weight
            .is_none_or(|weight| weight.is_finite() && weight >= 0.0);
        if constituent.bond_id.is_empty()
            || !finite
            || !previous_weight_valid
            || constituent.previous_outstanding_par <= 0.0
            || constituent.current_outstanding_par <= 0.0
            || constituent.previous_clean_price <= 0.0
            || constituent.current_clean_price <= 0.0
            || constituent.previous_accrued_interest < 0.0
            || constituent.current_accrued_interest < 0.0
            || constituent.coupon_paid_per_100 < 0.0
            || constituent.previous_parity <= 0.0
            || constituent.current_parity <= 0.0
            || constituent.previous_bond_floor <= 0.0
            || constituent.current_bond_floor <= 0.0
            || !(0.0..=2.0).contains(&constituent.previous_delta)
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "CB index constituent fields are outside their finite domain".into(),
            ));
        }
    }

    let eligible = constituents
        .iter()
        .map(|constituent| {
            let redemption_ok = !exclude_redemption_notice || !constituent.redemption_notice_active;
            let parity_ok = match scheme {
                CbIndexWeightingScheme::BalancedParityWindow {
                    min_parity,
                    max_parity,
                } => {
                    constituent.current_parity >= min_parity
                        && constituent.current_parity <= max_parity
                }
                _ => true,
            };
            redemption_ok && parity_ok
        })
        .collect::<Vec<_>>();
    let eligible_count = eligible.iter().filter(|value| **value).count();
    if eligible_count == 0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "CB index has no eligible constituents".into(),
        ));
    }
    if max_constituent_weight * (eligible_count as f64) < 1.0 - 1e-12 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "constituent cap cannot accommodate the eligible universe".into(),
        ));
    }

    let mut double_low_scores = Vec::with_capacity(constituents.len());
    let mut raw_scores = Vec::with_capacity(constituents.len());
    for (constituent, is_eligible) in constituents.iter().zip(eligible.iter().copied()) {
        let double_low_score = constituent.current_clean_price
            + 100.0 * (constituent.current_clean_price / constituent.current_parity - 1.0);
        if !double_low_score.is_finite() {
            return Err(crate::errors::CbPricingError::NonFiniteResult);
        }
        double_low_scores.push(double_low_score);
        let raw = if !is_eligible {
            0.0
        } else {
            match scheme {
                CbIndexWeightingScheme::OutstandingMarketValue => {
                    constituent.current_outstanding_par
                        * (constituent.current_clean_price + constituent.current_accrued_interest)
                        / 100.0
                }
                CbIndexWeightingScheme::EqualWeight => 1.0,
                CbIndexWeightingScheme::InverseDoubleLow => 1.0 / double_low_score.max(50.0),
                CbIndexWeightingScheme::BalancedParityWindow { .. } => {
                    1.0 / (constituent.current_clean_price / constituent.current_parity - 1.0)
                        .abs()
                        .max(0.05)
                }
            }
        };
        if !raw.is_finite() || (is_eligible && raw <= 0.0) {
            return Err(crate::errors::CbPricingError::NonFiniteResult);
        }
        raw_scores.push(raw);
    }
    let raw_sum = raw_scores.iter().sum::<f64>();
    if !raw_sum.is_finite() || raw_sum <= 0.0 {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    let uncapped_weights = raw_scores
        .iter()
        .map(|score| *score / raw_sum)
        .collect::<Vec<_>>();
    let capped_weights = cap_cb_index_weights(&raw_scores, &eligible, max_constituent_weight);

    let supplied_previous_sum = constituents
        .iter()
        .filter_map(|constituent| constituent.previous_weight)
        .sum::<f64>();
    let normalize_supplied_previous = constituents
        .iter()
        .all(|constituent| constituent.previous_weight.is_some())
        && supplied_previous_sum.is_finite()
        && supplied_previous_sum > 0.0;
    let previous_weights = constituents
        .iter()
        .enumerate()
        .map(|(index, constituent)| {
            constituent
                .previous_weight
                .map_or(capped_weights[index], |weight| {
                    if normalize_supplied_previous {
                        weight / supplied_previous_sum
                    } else {
                        capped_weights[index]
                    }
                })
        })
        .collect::<Vec<_>>();

    let mut reports = Vec::with_capacity(constituents.len());
    let mut index_total_return = 0.0;
    let mut index_coupon_and_accrual_return = 0.0;
    let mut index_bond_floor_pull_return = 0.0;
    let mut index_equity_delta_return = 0.0;
    let mut index_valuation_premium_return = 0.0;
    let mut one_way_turnover = 0.0;
    let mut weighted_average_double_low = 0.0;
    let mut capped_square_sum = 0.0;
    for index in 0..constituents.len() {
        let constituent = &constituents[index];
        let previous_dirty =
            constituent.previous_clean_price + constituent.previous_accrued_interest;
        let current_dirty = constituent.current_clean_price + constituent.current_accrued_interest;
        if !previous_dirty.is_finite() || previous_dirty <= 0.0 || !current_dirty.is_finite() {
            return Err(crate::errors::CbPricingError::NonFiniteResult);
        }
        let total_return =
            (current_dirty + constituent.coupon_paid_per_100 - previous_dirty) / previous_dirty;
        let coupon_and_accrual_return = (constituent.current_accrued_interest
            - constituent.previous_accrued_interest
            + constituent.coupon_paid_per_100)
            / previous_dirty;
        let bond_floor_pull_return =
            (constituent.current_bond_floor - constituent.previous_bond_floor) / previous_dirty;
        let equity_delta_return = constituent.previous_delta
            * (constituent.current_parity - constituent.previous_parity)
            / previous_dirty;
        let valuation_premium_return = total_return
            - (coupon_and_accrual_return + bond_floor_pull_return + equity_delta_return);
        let values = [
            total_return,
            coupon_and_accrual_return,
            bond_floor_pull_return,
            equity_delta_return,
            valuation_premium_return,
        ];
        if !all_finite(&values) {
            return Err(crate::errors::CbPricingError::NonFiniteResult);
        }
        let previous_weight = previous_weights[index];
        index_total_return += previous_weight * total_return;
        index_coupon_and_accrual_return += previous_weight * coupon_and_accrual_return;
        index_bond_floor_pull_return += previous_weight * bond_floor_pull_return;
        index_equity_delta_return += previous_weight * equity_delta_return;
        index_valuation_premium_return += previous_weight * valuation_premium_return;
        one_way_turnover += (capped_weights[index] - previous_weight).abs();
        weighted_average_double_low += capped_weights[index] * double_low_scores[index];
        capped_square_sum += capped_weights[index] * capped_weights[index];
        reports.push(CbIndexConstituentWeight {
            bond_id: constituent.bond_id.clone(),
            uncapped_weight: uncapped_weights[index],
            capped_weight: capped_weights[index],
            double_low_score: double_low_scores[index],
            total_return,
            coupon_and_accrual_return,
            bond_floor_pull_return,
            equity_delta_return,
            valuation_premium_return,
        });
    }
    let current_index_level = base_index_level * (1.0 + index_total_return);
    one_way_turnover *= 0.5;
    let effective_constituent_count = 1.0 / capped_square_sum;
    let all_outputs = [
        index_total_return,
        index_coupon_and_accrual_return,
        index_bond_floor_pull_return,
        index_equity_delta_return,
        index_valuation_premium_return,
        current_index_level,
        one_way_turnover,
        effective_constituent_count,
        weighted_average_double_low,
    ];
    if !all_finite(&all_outputs) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(CbIndexSnapshotReport {
        base_index_level,
        current_index_level,
        index_total_return,
        index_coupon_and_accrual_return,
        index_bond_floor_pull_return,
        index_equity_delta_return,
        index_valuation_premium_return,
        one_way_turnover,
        effective_constituent_count,
        weighted_average_double_low,
        constituents: reports,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPortfolioRebalanceConstituentRow {
    pub outstanding_par_amount_million_cny: f64,
    pub current_weight: f64,
    pub period_return: f64,
    pub annualized_volatility: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbPortfolioRebalanceHarvestSpec {
    pub constituents: Vec<CbPortfolioRebalanceConstituentRow>,
    pub average_pairwise_correlation: f64,
    pub rebalance_horizon_years: f64,
    pub one_way_transaction_cost_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPortfolioRebalanceHarvestReport {
    pub cap_weight_herfindahl_concentration_index: f64,
    pub equal_weight_herfindahl_concentration_index: f64,
    pub equal_weight_period_return: f64,
    pub cap_weight_period_return: f64,
    pub one_way_turnover_to_equal_weight: f64,
    pub one_way_turnover_to_cap_weight: f64,
    pub theoretical_volatility_harvest_bonus: f64,
    pub equal_weight_rebalance_transaction_cost: f64,
    pub net_rebalance_harvest_edge: f64,
}

pub fn evaluate_cb_equal_vs_cap_weight_rebalance_and_volatility_harvest(
    spec: &CbPortfolioRebalanceHarvestSpec,
) -> Result<CbPortfolioRebalanceHarvestReport, crate::errors::CcbError> {
    if spec.constituents.len() < 2 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "portfolio rebalance analysis requires at least two constituents".into(),
        ));
    }
    if spec.constituents.iter().any(|row| {
        !row.outstanding_par_amount_million_cny.is_finite()
            || row.outstanding_par_amount_million_cny <= 0.0
            || !row.current_weight.is_finite()
            || !(0.0..=1.0).contains(&row.current_weight)
            || !row.period_return.is_finite()
            || !(row.period_return > -0.95 && row.period_return <= 5.0)
            || !row.annualized_volatility.is_finite()
            || !(row.annualized_volatility > 0.0 && row.annualized_volatility <= 3.0)
    }) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "portfolio constituent inputs are outside their domains".into(),
        ));
    }
    let current_weight_sum = spec
        .constituents
        .iter()
        .map(|row| row.current_weight)
        .sum::<f64>();
    if !current_weight_sum.is_finite() || (current_weight_sum - 1.0).abs() > 1e-9 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "portfolio constituent weights must sum to one".into(),
        ));
    }
    if !spec.average_pairwise_correlation.is_finite()
        || !(spec.average_pairwise_correlation > -0.5 && spec.average_pairwise_correlation < 1.0)
        || !spec.rebalance_horizon_years.is_finite()
        || !(spec.rebalance_horizon_years > 0.0 && spec.rebalance_horizon_years <= 5.0)
        || !spec.one_way_transaction_cost_bps.is_finite()
        || !(0.0..=200.0).contains(&spec.one_way_transaction_cost_bps)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "portfolio rebalance parameters are outside their domains".into(),
        ));
    }

    let n = spec.constituents.len() as f64;
    let eq_w = 1.0 / n;
    let total_par = spec
        .constituents
        .iter()
        .map(|row| row.outstanding_par_amount_million_cny)
        .sum::<f64>();
    if !total_par.is_finite() || total_par <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "portfolio outstanding par total must be finite and positive".into(),
        ));
    }
    let cap_weights = spec
        .constituents
        .iter()
        .map(|row| row.outstanding_par_amount_million_cny / total_par)
        .collect::<Vec<_>>();
    if !all_finite(&cap_weights) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "portfolio cap weights must be finite".into(),
        ));
    }
    let cap_weight_herfindahl_concentration_index = cap_weights
        .iter()
        .map(|weight| weight * weight)
        .sum::<f64>();
    let equal_weight_herfindahl_concentration_index = eq_w;
    let equal_weight_period_return = spec
        .constituents
        .iter()
        .map(|row| eq_w * row.period_return)
        .sum::<f64>();
    let cap_weight_period_return = spec
        .constituents
        .iter()
        .zip(cap_weights.iter())
        .map(|(row, weight)| weight * row.period_return)
        .sum::<f64>();
    let gross_growth_sum = spec
        .constituents
        .iter()
        .map(|row| row.current_weight * (1.0 + row.period_return))
        .sum::<f64>();
    if !gross_growth_sum.is_finite() || gross_growth_sum <= 0.0 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "portfolio gross growth sum must be finite and positive".into(),
        ));
    }
    let drifted_weights = spec
        .constituents
        .iter()
        .map(|row| row.current_weight * (1.0 + row.period_return) / gross_growth_sum)
        .collect::<Vec<_>>();
    if !all_finite(&drifted_weights) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "portfolio drifted weights must be finite".into(),
        ));
    }
    let one_way_turnover_to_equal_weight = 0.5
        * drifted_weights
            .iter()
            .map(|weight| (weight - eq_w).abs())
            .sum::<f64>();
    let one_way_turnover_to_cap_weight = 0.5
        * drifted_weights
            .iter()
            .zip(cap_weights.iter())
            .map(|(drifted, cap)| (drifted - cap).abs())
            .sum::<f64>();
    let average_constituent_variance = spec
        .constituents
        .iter()
        .map(|row| eq_w * row.annualized_volatility * row.annualized_volatility)
        .sum::<f64>();
    let average_constituent_volatility = spec
        .constituents
        .iter()
        .map(|row| eq_w * row.annualized_volatility)
        .sum::<f64>();
    let equal_weight_portfolio_variance = eq_w * average_constituent_variance
        + (1.0 - eq_w)
            * spec.average_pairwise_correlation
            * average_constituent_volatility
            * average_constituent_volatility;
    let theoretical_volatility_harvest_bonus = 0.5
        * (average_constituent_variance - equal_weight_portfolio_variance).max(0.0)
        * spec.rebalance_horizon_years;
    let equal_weight_rebalance_transaction_cost =
        2.0 * one_way_turnover_to_equal_weight * (spec.one_way_transaction_cost_bps * 1e-4);
    let net_rebalance_harvest_edge =
        theoretical_volatility_harvest_bonus - equal_weight_rebalance_transaction_cost;
    let report = CbPortfolioRebalanceHarvestReport {
        cap_weight_herfindahl_concentration_index,
        equal_weight_herfindahl_concentration_index,
        equal_weight_period_return,
        cap_weight_period_return,
        one_way_turnover_to_equal_weight,
        one_way_turnover_to_cap_weight,
        theoretical_volatility_harvest_bonus,
        equal_weight_rebalance_transaction_cost,
        net_rebalance_harvest_edge,
    };
    if [
        report.cap_weight_herfindahl_concentration_index,
        report.equal_weight_herfindahl_concentration_index,
        report.equal_weight_period_return,
        report.cap_weight_period_return,
        report.one_way_turnover_to_equal_weight,
        report.one_way_turnover_to_cap_weight,
        report.theoretical_volatility_harvest_bonus,
        report.equal_weight_rebalance_transaction_cost,
        report.net_rebalance_harvest_edge,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "portfolio rebalance result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIndexEnhancementActiveBudgetSpec {
    pub security_selection_factor_alpha_bps: f64,
    pub active_equity_delta_exposure: f64,
    pub benchmark_equity_return_bps: f64,
    pub benchmark_equity_volatility_bps: f64,
    pub active_spread_duration_tilt_years: f64,
    pub credit_spread_carry_bps_per_year: f64,
    pub idiosyncratic_active_volatility_bps: f64,
    pub annual_one_way_turnover_multiple: f64,
    pub one_way_transaction_cost_bps: f64,
    pub mandate_tracking_error_cap_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIndexEnhancementActiveBudgetReport {
    pub delta_tilt_return_contribution_bps: f64,
    pub duration_carry_tilt_contribution_bps: f64,
    pub gross_active_return_bps: f64,
    pub annual_turnover_transaction_drag_bps: f64,
    pub net_active_return_bps: f64,
    pub ex_ante_tracking_error_bps: f64,
    pub net_information_ratio: f64,
    pub is_within_mandate_tracking_error_budget: bool,
}

pub fn evaluate_cb_index_enhancement_tracking_error_and_information_ratio(
    spec: &CbIndexEnhancementActiveBudgetSpec,
) -> Result<CbIndexEnhancementActiveBudgetReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.security_selection_factor_alpha_bps,
        spec.active_equity_delta_exposure,
        spec.benchmark_equity_return_bps,
        spec.benchmark_equity_volatility_bps,
        spec.active_spread_duration_tilt_years,
        spec.credit_spread_carry_bps_per_year,
        spec.idiosyncratic_active_volatility_bps,
        spec.annual_one_way_turnover_multiple,
        spec.one_way_transaction_cost_bps,
        spec.mandate_tracking_error_cap_bps,
    ];
    let valid = all_finite(&finite_fields)
        && (-1_000.0..=2_500.0).contains(&spec.security_selection_factor_alpha_bps)
        && (-0.30..=0.30).contains(&spec.active_equity_delta_exposure)
        && (-4_000.0..=4_000.0).contains(&spec.benchmark_equity_return_bps)
        && (500.0..=5_000.0).contains(&spec.benchmark_equity_volatility_bps)
        && (-2.0..=2.0).contains(&spec.active_spread_duration_tilt_years)
        && (0.0..=800.0).contains(&spec.credit_spread_carry_bps_per_year)
        && (50.0..=1_500.0).contains(&spec.idiosyncratic_active_volatility_bps)
        && (0.5..=25.0).contains(&spec.annual_one_way_turnover_multiple)
        && (2.0..=80.0).contains(&spec.one_way_transaction_cost_bps)
        && (100.0..=1_500.0).contains(&spec.mandate_tracking_error_cap_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB index enhancement active budget input is invalid".into(),
        ));
    }

    let delta_tilt_return_contribution_bps =
        spec.active_equity_delta_exposure * spec.benchmark_equity_return_bps;
    let duration_carry_tilt_contribution_bps =
        spec.active_spread_duration_tilt_years * spec.credit_spread_carry_bps_per_year;
    let gross_active_return_bps = spec.security_selection_factor_alpha_bps
        + delta_tilt_return_contribution_bps
        + duration_carry_tilt_contribution_bps;
    let annual_turnover_transaction_drag_bps =
        2.0 * spec.annual_one_way_turnover_multiple * spec.one_way_transaction_cost_bps;
    let net_active_return_bps = gross_active_return_bps - annual_turnover_transaction_drag_bps;
    let ex_ante_tracking_error_bps = (spec.idiosyncratic_active_volatility_bps.powi(2)
        + (spec.active_equity_delta_exposure * spec.benchmark_equity_volatility_bps).powi(2))
    .sqrt();
    let net_information_ratio = net_active_return_bps / ex_ante_tracking_error_bps;
    let is_within_mandate_tracking_error_budget =
        ex_ante_tracking_error_bps <= spec.mandate_tracking_error_cap_bps;
    let report = CbIndexEnhancementActiveBudgetReport {
        delta_tilt_return_contribution_bps,
        duration_carry_tilt_contribution_bps,
        gross_active_return_bps,
        annual_turnover_transaction_drag_bps,
        net_active_return_bps,
        ex_ante_tracking_error_bps,
        net_information_ratio,
        is_within_mandate_tracking_error_budget,
    };
    let numeric_fields = [
        report.delta_tilt_return_contribution_bps,
        report.duration_carry_tilt_contribution_bps,
        report.gross_active_return_bps,
        report.annual_turnover_transaction_drag_bps,
        report.net_active_return_bps,
        report.ex_ante_tracking_error_bps,
        report.net_information_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB index enhancement active budget result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for the passive-index rebalance flow generated when a Chinese
/// convertible bond enters or leaves the CSI Convertible Bond Index.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIndexConstituentRebalanceFlowSpec {
    pub is_addition_event: bool,
    pub bond_outstanding_par_million_yuan: f64,
    pub total_index_universe_par_million_yuan: f64,
    pub bond_dirty_price_per_100: f64,
    pub index_weighted_average_dirty_price_per_100: f64,
    pub total_passive_etf_aum_million_yuan: f64,
    pub active_benchmark_hugger_aum_million_yuan: f64,
    pub rebalance_execution_window_days: usize,
    pub bond_average_daily_turnover_million_yuan: f64,
    pub temporary_impact_bps_per_adv: f64,
}

impl CbIndexConstituentRebalanceFlowSpec {
    /// Build index-rebalance inputs from the immutable contract/market bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        is_addition_event: bool,
        bond_outstanding_par_million_yuan: f64,
        total_index_universe_par_million_yuan: f64,
        index_weighted_average_dirty_price_per_100: f64,
        total_passive_etf_aum_million_yuan: f64,
        active_benchmark_hugger_aum_million_yuan: f64,
        rebalance_execution_window_days: usize,
        bond_average_daily_turnover_million_yuan: f64,
        temporary_impact_bps_per_adv: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            is_addition_event,
            bond_outstanding_par_million_yuan,
            total_index_universe_par_million_yuan,
            bond_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            index_weighted_average_dirty_price_per_100,
            total_passive_etf_aum_million_yuan,
            active_benchmark_hugger_aum_million_yuan,
            rebalance_execution_window_days,
            bond_average_daily_turnover_million_yuan,
            temporary_impact_bps_per_adv,
        };
        validate_cb_index_constituent_rebalance_flow_spec(&candidate)?;
        Ok(candidate)
    }
}

/// Estimated passive and benchmark flow, participation, and temporary price
/// pressure for one CSI Convertible Bond Index constituent rebalance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbIndexConstituentRebalanceFlowReport {
    pub constituent_par_weight: f64,
    pub constituent_market_value_weight: f64,
    pub mandatory_passive_flow_million_yuan: f64,
    pub total_benchmark_rebalance_flow_million_yuan: f64,
    pub daily_rebalance_adv_multiple: f64,
    pub expected_rebalance_price_pressure_bps: f64,
    pub expected_post_rebalance_dirty_price_per_100: f64,
}

fn validate_cb_index_constituent_rebalance_flow_spec(
    spec: &CbIndexConstituentRebalanceFlowSpec,
) -> Result<(), crate::errors::CcbError> {
    let finite_fields = [
        spec.bond_outstanding_par_million_yuan,
        spec.total_index_universe_par_million_yuan,
        spec.bond_dirty_price_per_100,
        spec.index_weighted_average_dirty_price_per_100,
        spec.total_passive_etf_aum_million_yuan,
        spec.active_benchmark_hugger_aum_million_yuan,
        spec.bond_average_daily_turnover_million_yuan,
        spec.temporary_impact_bps_per_adv,
    ];
    let valid = all_finite(&finite_fields)
        && spec.bond_outstanding_par_million_yuan > 0.0
        && spec.total_index_universe_par_million_yuan >= spec.bond_outstanding_par_million_yuan
        && spec.bond_dirty_price_per_100 > 0.0
        && spec.bond_dirty_price_per_100 <= 500.0
        && spec.index_weighted_average_dirty_price_per_100 > 0.0
        && spec.index_weighted_average_dirty_price_per_100 <= 500.0
        && spec.total_index_universe_par_million_yuan
            * spec.index_weighted_average_dirty_price_per_100
            >= spec.bond_outstanding_par_million_yuan * spec.bond_dirty_price_per_100
        && spec.total_passive_etf_aum_million_yuan >= 0.0
        && spec.active_benchmark_hugger_aum_million_yuan >= 0.0
        && (1..=30).contains(&spec.rebalance_execution_window_days)
        && spec.bond_average_daily_turnover_million_yuan > 0.0
        && spec.temporary_impact_bps_per_adv >= 0.0
        && spec.temporary_impact_bps_per_adv <= 1_000.0;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB index constituent rebalance-flow input".into(),
        ));
    }
    Ok(())
}

/// Quantify the mechanically induced flow and square-root temporary impact of
/// an index addition or forced deletion.
pub fn evaluate_cb_index_constituent_rebalance_flow(
    spec: &CbIndexConstituentRebalanceFlowSpec,
) -> Result<CbIndexConstituentRebalanceFlowReport, crate::errors::CcbError> {
    validate_cb_index_constituent_rebalance_flow_spec(spec)?;
    let constituent_par_weight =
        spec.bond_outstanding_par_million_yuan / spec.total_index_universe_par_million_yuan;
    let constituent_market_value_weight = spec.bond_outstanding_par_million_yuan
        * spec.bond_dirty_price_per_100
        / (spec.total_index_universe_par_million_yuan
            * spec.index_weighted_average_dirty_price_per_100);
    let direction = if spec.is_addition_event { 1.0 } else { -1.0 };
    let mandatory_passive_flow_million_yuan =
        direction * constituent_market_value_weight * spec.total_passive_etf_aum_million_yuan;
    let total_benchmark_rebalance_flow_million_yuan = direction
        * constituent_market_value_weight
        * (spec.total_passive_etf_aum_million_yuan
            + 0.50 * spec.active_benchmark_hugger_aum_million_yuan);
    let daily_rebalance_adv_multiple = (total_benchmark_rebalance_flow_million_yuan.abs()
        / spec.rebalance_execution_window_days as f64)
        / spec.bond_average_daily_turnover_million_yuan;
    let expected_rebalance_price_pressure_bps =
        direction * spec.temporary_impact_bps_per_adv * daily_rebalance_adv_multiple.sqrt();
    let expected_post_rebalance_dirty_price_per_100 = (spec.bond_dirty_price_per_100
        * (1.0 + expected_rebalance_price_pressure_bps * 1e-4))
        .max(1.0);
    let report = CbIndexConstituentRebalanceFlowReport {
        constituent_par_weight,
        constituent_market_value_weight,
        mandatory_passive_flow_million_yuan,
        total_benchmark_rebalance_flow_million_yuan,
        daily_rebalance_adv_multiple,
        expected_rebalance_price_pressure_bps,
        expected_post_rebalance_dirty_price_per_100,
    };
    let outputs = [
        report.constituent_par_weight,
        report.constituent_market_value_weight,
        report.mandatory_passive_flow_million_yuan,
        report.total_benchmark_rebalance_flow_million_yuan,
        report.daily_rebalance_adv_multiple,
        report.expected_rebalance_price_pressure_bps,
        report.expected_post_rebalance_dirty_price_per_100,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB index constituent rebalance-flow result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Conversion-driven share expansion under a supplied CSI inclusion scenario.
/// The passive flow is a fixed-denominator estimate, not an execution forecast.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionEquityIndexFreeFloatJumpSpec {
    pub pre_conversion_total_shares_million: f64,
    pub pre_conversion_free_float_shares_million: f64,
    pub converted_cb_par_million_yuan: f64,
    pub conversion_price_yuan: f64,
    pub insider_converted_share_fraction: f64,
    pub current_stock_price_yuan: f64,
    pub tracking_equity_etf_total_aum_million_yuan: f64,
    pub index_total_free_float_mcap_million_yuan: f64,
    pub stock_average_daily_turnover_million_yuan: f64,
}

impl CbConversionEquityIndexFreeFloatJumpSpec {
    /// Bridge conversion and stock prices from the validated analytics context.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pre_conversion_total_shares_million: f64,
        pre_conversion_free_float_shares_million: f64,
        converted_cb_par_million_yuan: f64,
        insider_converted_share_fraction: f64,
        tracking_equity_etf_total_aum_million_yuan: f64,
        index_total_free_float_mcap_million_yuan: f64,
        stock_average_daily_turnover_million_yuan: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let conversion_price_yuan = ctx
            .contract
            .current_conversion_price_on(ctx.contract.valuation_date);
        let candidate = Self {
            pre_conversion_total_shares_million,
            pre_conversion_free_float_shares_million,
            converted_cb_par_million_yuan,
            conversion_price_yuan,
            insider_converted_share_fraction,
            current_stock_price_yuan: ctx.market.spot,
            tracking_equity_etf_total_aum_million_yuan,
            index_total_free_float_mcap_million_yuan,
            stock_average_daily_turnover_million_yuan,
        };
        let _ = evaluate_cb_conversion_equity_index_free_float_jump(&candidate)?;
        Ok(candidate)
    }
}

/// Public/insider split, inclusion-factor change, and prospective ETF demand.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbConversionEquityIndexFreeFloatJumpReport {
    pub newly_converted_total_shares_million: f64,
    pub newly_converted_free_float_shares_million: f64,
    pub total_share_expansion_ratio: f64,
    pub triggers_csi_5pct_adhoc_adjustment: bool,
    pub pre_conversion_free_float_ratio: f64,
    pub post_conversion_free_float_ratio: f64,
    pub pre_conversion_csi_inclusion_factor: f64,
    pub post_conversion_csi_inclusion_factor: f64,
    pub triggers_10pct_bracket_step_up: bool,
    pub passive_equity_etf_buying_inflow_million_yuan: f64,
    pub passive_inflow_to_adv_ratio: f64,
}

fn csi_inclusion_factor(ff_ratio: f64) -> f64 {
    if ff_ratio <= 0.15 {
        ((ff_ratio * 100.0 - 1e-12).max(0.0).ceil() / 100.0).clamp(0.01, 0.15)
    } else if ff_ratio <= 0.80 {
        ((ff_ratio * 10.0 - 1e-12).ceil() / 10.0).clamp(0.20, 0.80)
    } else {
        1.0
    }
}

/// Apply the specified step factors and inclusive five-percent adjustment flag.
/// Flow is measured at adjustment, even when the immediate-adjustment flag is false.
pub fn evaluate_cb_conversion_equity_index_free_float_jump(
    spec: &CbConversionEquityIndexFreeFloatJumpSpec,
) -> Result<CbConversionEquityIndexFreeFloatJumpReport, crate::errors::CcbError> {
    let valid = [
        spec.pre_conversion_total_shares_million,
        spec.pre_conversion_free_float_shares_million,
        spec.converted_cb_par_million_yuan,
        spec.conversion_price_yuan,
        spec.insider_converted_share_fraction,
        spec.current_stock_price_yuan,
        spec.tracking_equity_etf_total_aum_million_yuan,
        spec.index_total_free_float_mcap_million_yuan,
        spec.stock_average_daily_turnover_million_yuan,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=500_000.0).contains(&spec.pre_conversion_total_shares_million)
        && (5.0..=500_000.0).contains(&spec.pre_conversion_free_float_shares_million)
        && spec.pre_conversion_free_float_shares_million
            <= spec.pre_conversion_total_shares_million
        && (10.0..=50_000.0).contains(&spec.converted_cb_par_million_yuan)
        && (0.5..=500.0).contains(&spec.conversion_price_yuan)
        && (0.0..=1.0).contains(&spec.insider_converted_share_fraction)
        && (0.5..=500.0).contains(&spec.current_stock_price_yuan)
        && (100.0..=5_000_000.0).contains(&spec.tracking_equity_etf_total_aum_million_yuan)
        && (10_000.0..=100_000_000.0).contains(&spec.index_total_free_float_mcap_million_yuan)
        && (1.0..=50_000.0).contains(&spec.stock_average_daily_turnover_million_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb conversion equity index free float jump spec".into(),
        ));
    }
    let newly_converted_total_shares_million =
        spec.converted_cb_par_million_yuan / spec.conversion_price_yuan;
    let newly_converted_free_float_shares_million =
        newly_converted_total_shares_million * (1.0 - spec.insider_converted_share_fraction);
    let total_share_expansion_ratio =
        newly_converted_total_shares_million / spec.pre_conversion_total_shares_million;
    let triggers_csi_5pct_adhoc_adjustment = total_share_expansion_ratio >= 0.05;
    let pre_conversion_free_float_ratio =
        spec.pre_conversion_free_float_shares_million / spec.pre_conversion_total_shares_million;
    let post_total_shares =
        spec.pre_conversion_total_shares_million + newly_converted_total_shares_million;
    let post_free_float_shares =
        spec.pre_conversion_free_float_shares_million + newly_converted_free_float_shares_million;
    let post_conversion_free_float_ratio = post_free_float_shares / post_total_shares;
    let pre_conversion_csi_inclusion_factor = csi_inclusion_factor(pre_conversion_free_float_ratio);
    let post_conversion_csi_inclusion_factor =
        csi_inclusion_factor(post_conversion_free_float_ratio);
    let triggers_10pct_bracket_step_up =
        (post_conversion_csi_inclusion_factor - pre_conversion_csi_inclusion_factor) >= 0.099;
    let pre_index_included_mcap = spec.pre_conversion_total_shares_million
        * pre_conversion_csi_inclusion_factor
        * spec.current_stock_price_yuan;
    let post_index_included_mcap =
        post_total_shares * post_conversion_csi_inclusion_factor * spec.current_stock_price_yuan;
    let delta_index_weight = ((post_index_included_mcap - pre_index_included_mcap)
        / spec.index_total_free_float_mcap_million_yuan)
        .max(0.0);
    let passive_equity_etf_buying_inflow_million_yuan =
        spec.tracking_equity_etf_total_aum_million_yuan * delta_index_weight;
    let passive_inflow_to_adv_ratio = passive_equity_etf_buying_inflow_million_yuan
        / spec.stock_average_daily_turnover_million_yuan;
    let report = CbConversionEquityIndexFreeFloatJumpReport {
        newly_converted_total_shares_million,
        newly_converted_free_float_shares_million,
        total_share_expansion_ratio,
        triggers_csi_5pct_adhoc_adjustment,
        pre_conversion_free_float_ratio,
        post_conversion_free_float_ratio,
        pre_conversion_csi_inclusion_factor,
        post_conversion_csi_inclusion_factor,
        triggers_10pct_bracket_step_up,
        passive_equity_etf_buying_inflow_million_yuan,
        passive_inflow_to_adv_ratio,
    };
    if [
        report.newly_converted_total_shares_million,
        report.newly_converted_free_float_shares_million,
        report.total_share_expansion_ratio,
        report.pre_conversion_free_float_ratio,
        report.post_conversion_free_float_ratio,
        report.pre_conversion_csi_inclusion_factor,
        report.post_conversion_csi_inclusion_factor,
        report.passive_equity_etf_buying_inflow_million_yuan,
        report.passive_inflow_to_adv_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb conversion equity index free float jump spec".into(),
        ));
    }
    Ok(report)
}

/// Labeled-issuance subsidy and spread-compression scenario inputs.
/// Allocation/KPI thresholds are supplied conventions, not legal certification.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGreenAndSciTechInnovationLabeledIssuanceGreeniumSpec {
    pub issue_par_million_yuan: f64,
    pub unlabeled_pure_bond_floor_per_100: f64,
    pub modified_duration_years: f64,
    pub esg_institutional_greenium_spread_compression_bps: f64,
    pub municipal_annual_interest_subsidy_bps: f64,
    pub municipal_annual_subsidy_cap_million_yuan: f64,
    pub annual_green_verification_and_disclosure_cost_million_yuan: f64,
    pub green_project_allocation_ratio: f64,
    pub statutory_green_allocation_floor_ratio: f64,
    pub realized_carbon_reduction_kpi_completion_ratio: f64,
}

impl CbGreenAndSciTechInnovationLabeledIssuanceGreeniumSpec {
    /// Adapt label assumptions to the existing subsidy/allocation/KPI model.
    /// The sci-tech flag enables the supplied subsidy rate, capped at 100 million
    /// yuan annually. Allocation is investment times retained proceeds; the KPI
    /// proxy is retained proceeds. Full allocation (1.0) is the assumed floor.
    /// Compliant cases use the ESG compression; noncompliant cases use the penalty
    /// as the existing exponential-duration shock proxy. These are compatibility
    /// conventions, not certification rules or a separate spread-repricing model.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        labeled_project_investment_ratio_of_proceeds: f64,
        is_sci_tech_innovation_board_or_label: bool,
        esg_mandate_greenium_yield_compression_bps: f64,
        sci_tech_policy_funding_discount_bps: f64,
        annual_third_party_green_verification_cost_million_yuan: f64,
        proceeds_misallocation_fraction: f64,
        greenwashing_spread_repricing_penalty_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        // Validate even inactive scenario inputs before selecting the proxy.
        if [
            labeled_project_investment_ratio_of_proceeds,
            esg_mandate_greenium_yield_compression_bps,
            sci_tech_policy_funding_discount_bps,
            annual_third_party_green_verification_cost_million_yuan,
            proceeds_misallocation_fraction,
            greenwashing_spread_repricing_penalty_bps,
        ]
        .iter()
        .any(|value| !value.is_finite())
            || !(0.0..=1.0).contains(&labeled_project_investment_ratio_of_proceeds)
            || !(0.0..=150.0).contains(&esg_mandate_greenium_yield_compression_bps)
            || !(0.0..=100.0).contains(&sci_tech_policy_funding_discount_bps)
            || !(0.0..=20.0).contains(&annual_third_party_green_verification_cost_million_yuan)
            || !(0.0..=1.0).contains(&proceeds_misallocation_fraction)
            || !(0.0..=150.0).contains(&greenwashing_spread_repricing_penalty_bps)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB green and sci-tech labeled issuance greenium input is invalid".into(),
            ));
        }
        let green_project_allocation_ratio =
            labeled_project_investment_ratio_of_proceeds * (1.0 - proceeds_misallocation_fraction);
        let realized_carbon_reduction_kpi_completion_ratio = 1.0 - proceeds_misallocation_fraction;
        let complies = green_project_allocation_ratio + 1e-9 >= 1.0
            && realized_carbon_reduction_kpi_completion_ratio >= 0.80;
        let candidate = Self {
            issue_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(50.0, 50_000.0),
            unlabeled_pure_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(60.0, 125.0),
            modified_duration_years: bridge.remaining_maturity_years.clamp(0.20, 6.0),
            esg_institutional_greenium_spread_compression_bps: if complies {
                esg_mandate_greenium_yield_compression_bps
            } else {
                greenwashing_spread_repricing_penalty_bps
            },
            municipal_annual_interest_subsidy_bps: if is_sci_tech_innovation_board_or_label {
                sci_tech_policy_funding_discount_bps
            } else {
                0.0
            },
            municipal_annual_subsidy_cap_million_yuan: 100.0,
            annual_green_verification_and_disclosure_cost_million_yuan:
                annual_third_party_green_verification_cost_million_yuan,
            green_project_allocation_ratio,
            statutory_green_allocation_floor_ratio: 1.0,
            realized_carbon_reduction_kpi_completion_ratio,
        };
        evaluate_cb_green_and_sci_tech_innovation_labeled_issuance_greenium(&candidate)?;
        Ok(candidate)
    }
}

/// Annual net subsidy, labeled floor uplift, and potential label-loss drawdown.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGreenAndSciTechInnovationLabeledIssuanceGreeniumReport {
    pub complies_with_statutory_green_allocation_and_kpi: bool,
    pub gross_annual_municipal_subsidy_million_yuan: f64,
    pub net_annual_issuer_subsidy_benefit_million_yuan: f64,
    pub issuer_effective_financing_cost_reduction_bps: f64,
    pub labeled_green_pure_bond_floor_per_100: f64,
    pub greenium_bond_floor_uplift_per_100: f64,
    pub total_issue_greenium_valuation_premium_million_yuan: f64,
    pub greenwashing_reclassification_valuation_shock_per_100: f64,
    pub triggers_greenwashing_reclassification_and_subsidy_clawback: bool,
}

fn cb_green_and_sci_tech_labeled_greenium_inputs_valid(
    spec: &CbGreenAndSciTechInnovationLabeledIssuanceGreeniumSpec,
) -> bool {
    [
        spec.issue_par_million_yuan,
        spec.unlabeled_pure_bond_floor_per_100,
        spec.modified_duration_years,
        spec.esg_institutional_greenium_spread_compression_bps,
        spec.municipal_annual_interest_subsidy_bps,
        spec.municipal_annual_subsidy_cap_million_yuan,
        spec.annual_green_verification_and_disclosure_cost_million_yuan,
        spec.green_project_allocation_ratio,
        spec.statutory_green_allocation_floor_ratio,
        spec.realized_carbon_reduction_kpi_completion_ratio,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=50_000.0).contains(&spec.issue_par_million_yuan)
        && (60.0..=125.0).contains(&spec.unlabeled_pure_bond_floor_per_100)
        && (0.20..=6.0).contains(&spec.modified_duration_years)
        && (0.0..=150.0).contains(&spec.esg_institutional_greenium_spread_compression_bps)
        && (0.0..=100.0).contains(&spec.municipal_annual_interest_subsidy_bps)
        && (0.0..=100.0).contains(&spec.municipal_annual_subsidy_cap_million_yuan)
        && (0.0..=20.0).contains(&spec.annual_green_verification_and_disclosure_cost_million_yuan)
        && (0.0..=1.0).contains(&spec.green_project_allocation_ratio)
        && (0.50..=1.0).contains(&spec.statutory_green_allocation_floor_ratio)
        && (0.0..=2.0).contains(&spec.realized_carbon_reduction_kpi_completion_ratio)
}

/// Evaluate the requested exponential-duration greenium and annual subsidy screen.
/// Noncompliance removes the subsidy but does not remove assurance costs.
pub fn evaluate_cb_green_and_sci_tech_innovation_labeled_issuance_greenium(
    spec: &CbGreenAndSciTechInnovationLabeledIssuanceGreeniumSpec,
) -> Result<CbGreenAndSciTechInnovationLabeledIssuanceGreeniumReport, crate::errors::CcbError> {
    if !cb_green_and_sci_tech_labeled_greenium_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB green and sci-tech labeled issuance greenium input is invalid".into(),
        ));
    }
    let complies_with_statutory_green_allocation_and_kpi =
        spec.green_project_allocation_ratio + 1e-9 >= spec.statutory_green_allocation_floor_ratio
            && spec.realized_carbon_reduction_kpi_completion_ratio >= 0.80;
    let triggers_greenwashing_reclassification_and_subsidy_clawback =
        !complies_with_statutory_green_allocation_and_kpi;
    let uncapped_subsidy =
        spec.issue_par_million_yuan * (spec.municipal_annual_interest_subsidy_bps * 1e-4);
    let gross_annual_municipal_subsidy_million_yuan =
        if complies_with_statutory_green_allocation_and_kpi {
            uncapped_subsidy.min(spec.municipal_annual_subsidy_cap_million_yuan)
        } else {
            0.0
        };
    let net_annual_issuer_subsidy_benefit_million_yuan = gross_annual_municipal_subsidy_million_yuan
        - spec.annual_green_verification_and_disclosure_cost_million_yuan;
    let issuer_effective_financing_cost_reduction_bps =
        10_000.0 * (net_annual_issuer_subsidy_benefit_million_yuan / spec.issue_par_million_yuan);
    let potential_floor = spec.unlabeled_pure_bond_floor_per_100
        * (spec.esg_institutional_greenium_spread_compression_bps
            * 1e-4
            * spec.modified_duration_years)
            .exp();
    let potential_uplift = potential_floor - spec.unlabeled_pure_bond_floor_per_100;
    let labeled_green_pure_bond_floor_per_100 = if complies_with_statutory_green_allocation_and_kpi
    {
        potential_floor
    } else {
        spec.unlabeled_pure_bond_floor_per_100
    };
    let greenium_bond_floor_uplift_per_100 =
        labeled_green_pure_bond_floor_per_100 - spec.unlabeled_pure_bond_floor_per_100;
    let total_issue_greenium_valuation_premium_million_yuan =
        spec.issue_par_million_yuan * (greenium_bond_floor_uplift_per_100 / 100.0);
    let greenwashing_reclassification_valuation_shock_per_100 =
        if complies_with_statutory_green_allocation_and_kpi {
            0.0
        } else {
            potential_uplift
        };
    let report = CbGreenAndSciTechInnovationLabeledIssuanceGreeniumReport {
        complies_with_statutory_green_allocation_and_kpi,
        gross_annual_municipal_subsidy_million_yuan,
        net_annual_issuer_subsidy_benefit_million_yuan,
        issuer_effective_financing_cost_reduction_bps,
        labeled_green_pure_bond_floor_per_100,
        greenium_bond_floor_uplift_per_100,
        total_issue_greenium_valuation_premium_million_yuan,
        greenwashing_reclassification_valuation_shock_per_100,
        triggers_greenwashing_reclassification_and_subsidy_clawback,
    };
    if [
        report.gross_annual_municipal_subsidy_million_yuan,
        report.net_annual_issuer_subsidy_benefit_million_yuan,
        report.issuer_effective_financing_cost_reduction_bps,
        report.labeled_green_pure_bond_floor_per_100,
        report.greenium_bond_floor_uplift_per_100,
        report.total_issue_greenium_valuation_premium_million_yuan,
        report.greenwashing_reclassification_valuation_shock_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB green and sci-tech labeled issuance greenium result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Single-constituent index scenario. Inclusion threshold, call notice, released
/// weight and cap are caller assumptions, not a live index methodology feed.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCsiConvertibleIndexConstituentWeightCapAndRebalanceFlowSpec {
    pub constituent_remaining_par_million_yuan: f64,
    pub constituent_cb_dirty_price_per_100: f64,
    pub index_min_par_inclusion_threshold_million_yuan: f64,
    pub has_active_mandatory_call_notice: bool,
    pub total_index_constituents_market_value_million_yuan: f64,
    pub pre_rebalance_constituent_index_weight: f64,
    pub single_constituent_weight_cap: f64,
    pub released_mega_cap_exit_index_weight: f64,
    pub tracking_cb_etf_total_aum_million_yuan: f64,
    pub constituent_average_daily_turnover_million_yuan: f64,
    pub rebalance_flow_price_impact_bps_per_adv: f64,
}

impl CbCsiConvertibleIndexConstituentWeightCapAndRebalanceFlowSpec {
    /// Use the bridge dirty quote per 100 face. Issue-level par, actual call
    /// notice status and index/flow assumptions remain explicit scenario inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        constituent_remaining_par_million_yuan: f64,
        index_min_par_inclusion_threshold_million_yuan: f64,
        has_active_mandatory_call_notice: bool,
        total_index_constituents_market_value_million_yuan: f64,
        pre_rebalance_constituent_index_weight: f64,
        single_constituent_weight_cap: f64,
        released_mega_cap_exit_index_weight: f64,
        tracking_cb_etf_total_aum_million_yuan: f64,
        constituent_average_daily_turnover_million_yuan: f64,
        rebalance_flow_price_impact_bps_per_adv: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            constituent_remaining_par_million_yuan,
            constituent_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            index_min_par_inclusion_threshold_million_yuan,
            has_active_mandatory_call_notice,
            total_index_constituents_market_value_million_yuan,
            pre_rebalance_constituent_index_weight,
            single_constituent_weight_cap,
            released_mega_cap_exit_index_weight,
            tracking_cb_etf_total_aum_million_yuan,
            constituent_average_daily_turnover_million_yuan,
            rebalance_flow_price_impact_bps_per_adv,
        };
        let _ = evaluate_cb_csi_convertible_index_constituent_weight_cap_and_rebalance_flow(
            &candidate,
        )?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCsiConvertibleIndexConstituentWeightCapAndRebalanceFlowReport {
    pub constituent_market_value_million_yuan: f64,
    pub triggers_mandatory_index_deletion: bool,
    pub uncapped_post_rebalance_index_weight: f64,
    pub effective_post_rebalance_index_weight: f64,
    pub is_weight_truncated_by_single_constituent_cap: bool,
    pub net_index_weight_change: f64,
    pub passive_cb_etf_rebalance_flow_million_yuan: f64,
    pub passive_rebalance_flow_to_adv_ratio: f64,
    pub expected_rebalance_price_pressure_bps: f64,
}

/// Delete below-threshold/called constituents, otherwise redistribute released
/// weight and cap this constituent. Signed ETF flow drives linear ADV impact;
/// any weight left over by the cap is not redistributed a second time.
pub fn evaluate_cb_csi_convertible_index_constituent_weight_cap_and_rebalance_flow(
    spec: &CbCsiConvertibleIndexConstituentWeightCapAndRebalanceFlowSpec,
) -> Result<CbCsiConvertibleIndexConstituentWeightCapAndRebalanceFlowReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB CSI convertible index constituent weight cap and rebalance flow input is invalid"
                .into(),
        )
    };
    let valid = [
        spec.constituent_remaining_par_million_yuan,
        spec.constituent_cb_dirty_price_per_100,
        spec.index_min_par_inclusion_threshold_million_yuan,
        spec.total_index_constituents_market_value_million_yuan,
        spec.pre_rebalance_constituent_index_weight,
        spec.single_constituent_weight_cap,
        spec.released_mega_cap_exit_index_weight,
        spec.tracking_cb_etf_total_aum_million_yuan,
        spec.constituent_average_daily_turnover_million_yuan,
        spec.rebalance_flow_price_impact_bps_per_adv,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (5.0..=50_000.0).contains(&spec.constituent_remaining_par_million_yuan)
        && (50.0..=400.0).contains(&spec.constituent_cb_dirty_price_per_100)
        && (20.0..=100.0).contains(&spec.index_min_par_inclusion_threshold_million_yuan)
        && (50_000.0..=2_000_000.0)
            .contains(&spec.total_index_constituents_market_value_million_yuan)
        && spec.constituent_remaining_par_million_yuan
            * (spec.constituent_cb_dirty_price_per_100 / 100.0)
            <= spec.total_index_constituents_market_value_million_yuan
        && (0.0..=0.15).contains(&spec.pre_rebalance_constituent_index_weight)
        && (0.02..=0.15).contains(&spec.single_constituent_weight_cap)
        && (0.0..=0.25).contains(&spec.released_mega_cap_exit_index_weight)
        && (1_000.0..=300_000.0).contains(&spec.tracking_cb_etf_total_aum_million_yuan)
        && (1.0..=10_000.0).contains(&spec.constituent_average_daily_turnover_million_yuan)
        && (5.0..=300.0).contains(&spec.rebalance_flow_price_impact_bps_per_adv);
    if !valid {
        return Err(invalid());
    }
    let constituent_market_value_million_yuan = spec.constituent_remaining_par_million_yuan
        * (spec.constituent_cb_dirty_price_per_100 / 100.0);
    let triggers_mandatory_index_deletion = spec.constituent_remaining_par_million_yuan
        < spec.index_min_par_inclusion_threshold_million_yuan
        || spec.has_active_mandatory_call_notice;
    let raw_weight = constituent_market_value_million_yuan
        / spec.total_index_constituents_market_value_million_yuan;
    let uncapped_post_rebalance_index_weight = if triggers_mandatory_index_deletion {
        0.0
    } else {
        raw_weight / (1.0 - spec.released_mega_cap_exit_index_weight)
    };
    let effective_post_rebalance_index_weight =
        uncapped_post_rebalance_index_weight.min(spec.single_constituent_weight_cap);
    let is_weight_truncated_by_single_constituent_cap =
        uncapped_post_rebalance_index_weight > spec.single_constituent_weight_cap;
    let net_index_weight_change =
        effective_post_rebalance_index_weight - spec.pre_rebalance_constituent_index_weight;
    let passive_cb_etf_rebalance_flow_million_yuan =
        spec.tracking_cb_etf_total_aum_million_yuan * net_index_weight_change;
    let passive_rebalance_flow_to_adv_ratio = passive_cb_etf_rebalance_flow_million_yuan
        / spec.constituent_average_daily_turnover_million_yuan;
    let expected_rebalance_price_pressure_bps =
        passive_rebalance_flow_to_adv_ratio * spec.rebalance_flow_price_impact_bps_per_adv;
    let report = CbCsiConvertibleIndexConstituentWeightCapAndRebalanceFlowReport {
        constituent_market_value_million_yuan,
        triggers_mandatory_index_deletion,
        uncapped_post_rebalance_index_weight,
        effective_post_rebalance_index_weight,
        is_weight_truncated_by_single_constituent_cap,
        net_index_weight_change,
        passive_cb_etf_rebalance_flow_million_yuan,
        passive_rebalance_flow_to_adv_ratio,
        expected_rebalance_price_pressure_bps,
    };
    if [
        report.constituent_market_value_million_yuan,
        report.uncapped_post_rebalance_index_weight,
        report.effective_post_rebalance_index_weight,
        report.net_index_weight_change,
        report.passive_cb_etf_rebalance_flow_million_yuan,
        report.passive_rebalance_flow_to_adv_ratio,
        report.expected_rebalance_price_pressure_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Green-proceeds certification, subsidized funding and carbon-price scenario.
/// Allocation thresholds and valuation coefficients are model conventions, not
/// a determination of regulatory eligibility or verified project performance.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGreenAndLowCarbonTransitionSubsidizedCouponAndEsgIndexInclusionSpec {
    pub current_cb_price_yuan: f64,
    pub conventional_pure_bond_floor_yuan: f64,
    pub conversion_value_yuan: f64,
    pub remaining_maturity_years: f64,
    pub green_project_proceeds_allocation_ratio: f64,
    pub minimum_statutory_green_allocation_ratio: f64,
    pub local_government_green_interest_subsidy_bps: f64,
    pub bank_green_mpa_yield_compression_bps: f64,
    pub esg_passive_index_demand_to_float_ratio: f64,
    pub annual_verified_carbon_abatement_million_tons: f64,
    pub current_cea_carbon_price_yuan_per_ton: f64,
    pub baseline_cea_carbon_price_yuan_per_ton: f64,
    pub issuer_total_equity_market_cap_billion_yuan: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbGreenAndLowCarbonTransitionSubsidizedCouponAndEsgIndexInclusionReport {
    pub qualifies_for_certified_green_cb_label: bool,
    pub effective_green_yield_compression_bps: f64,
    pub green_adjusted_pure_bond_floor_yuan: f64,
    pub esg_passive_allocation_valuation_premium_yuan: f64,
    pub annual_incremental_carbon_abatement_value_million_yuan: f64,
    pub carbon_price_driven_parity_uplift_yuan: f64,
    pub green_and_carbon_adjusted_cb_fair_value_yuan: f64,
    pub greenwashing_reclassification_clawback_risk_bps: f64,
    pub green_certification_and_carbon_convexity_active: bool,
}

impl CbGreenAndLowCarbonTransitionSubsidizedCouponAndEsgIndexInclusionSpec {
    /// Use bridge prices and maturity with assumed green-finance scenario inputs.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let current_cb_price_yuan = bridge.effective_dirty_price_per_100.clamp(75.0, 240.0);
        let conventional_pure_bond_floor_yuan = bridge
            .engine_bond_floor_per_100
            .clamp(68.0, current_cb_price_yuan.min(120.0));
        let conversion_value_yuan = bridge.parity_per_100.clamp(25.0, 240.0);
        let remaining_maturity_years = bridge.remaining_maturity_years.clamp(0.5, 6.0);
        let spec = Self {
            current_cb_price_yuan,
            conventional_pure_bond_floor_yuan,
            conversion_value_yuan,
            remaining_maturity_years,
            green_project_proceeds_allocation_ratio: 0.80,
            minimum_statutory_green_allocation_ratio: 0.70,
            local_government_green_interest_subsidy_bps: 30.0,
            bank_green_mpa_yield_compression_bps: 22.0,
            esg_passive_index_demand_to_float_ratio: 0.14,
            annual_verified_carbon_abatement_million_tons: 1.8,
            current_cea_carbon_price_yuan_per_ton: 92.0,
            baseline_cea_carbon_price_yuan_per_ton: 65.0,
            issuer_total_equity_market_cap_billion_yuan: 18.0,
        };
        let _ =
            evaluate_cb_green_and_low_carbon_transition_subsidized_coupon_and_esg_index_inclusion(
                &spec,
            )?;
        Ok(spec)
    }
}

/// Apply certification-gated funding and passive demand, signed carbon parity
/// changes, and a capped reclassification haircut to the observed CB price.
pub fn evaluate_cb_green_and_low_carbon_transition_subsidized_coupon_and_esg_index_inclusion(
    spec: &CbGreenAndLowCarbonTransitionSubsidizedCouponAndEsgIndexInclusionSpec,
) -> Result<
    CbGreenAndLowCarbonTransitionSubsidizedCouponAndEsgIndexInclusionReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.current_cb_price_yuan,
        spec.conventional_pure_bond_floor_yuan,
        spec.conversion_value_yuan,
        spec.remaining_maturity_years,
        spec.green_project_proceeds_allocation_ratio,
        spec.minimum_statutory_green_allocation_ratio,
        spec.local_government_green_interest_subsidy_bps,
        spec.bank_green_mpa_yield_compression_bps,
        spec.esg_passive_index_demand_to_float_ratio,
        spec.annual_verified_carbon_abatement_million_tons,
        spec.current_cea_carbon_price_yuan_per_ton,
        spec.baseline_cea_carbon_price_yuan_per_ton,
        spec.issuer_total_equity_market_cap_billion_yuan,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "all green and low-carbon transition CB inputs must be finite".into(),
        ));
    }
    if !(70.0..=260.0).contains(&spec.current_cb_price_yuan)
        || !(65.0..=125.0).contains(&spec.conventional_pure_bond_floor_yuan)
        || !(20.0..=260.0).contains(&spec.conversion_value_yuan)
        || !(0.25..=6.0).contains(&spec.remaining_maturity_years)
        || !(0.0..=1.0).contains(&spec.green_project_proceeds_allocation_ratio)
        || !(0.50..=1.0).contains(&spec.minimum_statutory_green_allocation_ratio)
        || !(0.0..=150.0).contains(&spec.local_government_green_interest_subsidy_bps)
        || !(0.0..=120.0).contains(&spec.bank_green_mpa_yield_compression_bps)
        || !(0.0..=0.60).contains(&spec.esg_passive_index_demand_to_float_ratio)
        || !(0.0..=100.0).contains(&spec.annual_verified_carbon_abatement_million_tons)
        || !(20.0..=500.0).contains(&spec.current_cea_carbon_price_yuan_per_ton)
        || !(20.0..=300.0).contains(&spec.baseline_cea_carbon_price_yuan_per_ton)
        || !(1.0..=2_000.0).contains(&spec.issuer_total_equity_market_cap_billion_yuan)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "green and low-carbon transition CB inputs failed domain validation".into(),
        ));
    }

    let qualifies_for_certified_green_cb_label = spec.green_project_proceeds_allocation_ratio
        >= spec.minimum_statutory_green_allocation_ratio;
    let effective_green_yield_compression_bps = if qualifies_for_certified_green_cb_label {
        spec.bank_green_mpa_yield_compression_bps
            + 0.35 * spec.local_government_green_interest_subsidy_bps
    } else {
        0.0
    };
    let effective_duration = (spec.remaining_maturity_years * 0.88).clamp(0.20, 5.5);
    let green_adjusted_pure_bond_floor_yuan = spec.conventional_pure_bond_floor_yuan
        * (1.0 + (effective_green_yield_compression_bps * 1e-4) * effective_duration);
    let esg_passive_allocation_valuation_premium_yuan = if qualifies_for_certified_green_cb_label {
        spec.current_cb_price_yuan * (0.045 * spec.esg_passive_index_demand_to_float_ratio)
    } else {
        0.0
    };
    let cea_price_spread =
        spec.current_cea_carbon_price_yuan_per_ton - spec.baseline_cea_carbon_price_yuan_per_ton;
    let annual_incremental_carbon_abatement_value_million_yuan =
        spec.annual_verified_carbon_abatement_million_tons * cea_price_spread * 0.85;
    let equity_cap_million_yuan = spec.issuer_total_equity_market_cap_billion_yuan * 1_000.0;
    let capitalized_carbon_equity_uplift_ratio =
        ((annual_incremental_carbon_abatement_value_million_yuan * 8.0) / equity_cap_million_yuan)
            .clamp(-0.15, 0.35);
    let carbon_price_driven_parity_uplift_yuan =
        spec.conversion_value_yuan * capitalized_carbon_equity_uplift_ratio;
    let greenwashing_shortfall = (spec.minimum_statutory_green_allocation_ratio
        - spec.green_project_proceeds_allocation_ratio)
        .max(0.0);
    let greenwashing_reclassification_clawback_risk_bps =
        (greenwashing_shortfall * 650.0).clamp(0.0, 400.0);
    let floor_gain =
        (green_adjusted_pure_bond_floor_yuan - spec.conventional_pure_bond_floor_yuan).max(0.0);
    let green_and_carbon_adjusted_cb_fair_value_yuan = (spec.current_cb_price_yuan
        + 0.65 * floor_gain
        + esg_passive_allocation_valuation_premium_yuan
        + 0.55 * carbon_price_driven_parity_uplift_yuan)
        * (1.0 - greenwashing_reclassification_clawback_risk_bps * 1e-4);
    let green_certification_and_carbon_convexity_active = qualifies_for_certified_green_cb_label
        && (effective_green_yield_compression_bps >= 15.0
            || carbon_price_driven_parity_uplift_yuan >= 1.0);

    let report = CbGreenAndLowCarbonTransitionSubsidizedCouponAndEsgIndexInclusionReport {
        qualifies_for_certified_green_cb_label,
        effective_green_yield_compression_bps,
        green_adjusted_pure_bond_floor_yuan,
        esg_passive_allocation_valuation_premium_yuan,
        annual_incremental_carbon_abatement_value_million_yuan,
        carbon_price_driven_parity_uplift_yuan,
        green_and_carbon_adjusted_cb_fair_value_yuan,
        greenwashing_reclassification_clawback_risk_bps,
        green_certification_and_carbon_convexity_active,
    };
    if [
        report.effective_green_yield_compression_bps,
        report.green_adjusted_pure_bond_floor_yuan,
        report.esg_passive_allocation_valuation_premium_yuan,
        report.annual_incremental_carbon_abatement_value_million_yuan,
        report.carbon_price_driven_parity_uplift_yuan,
        report.green_and_carbon_adjusted_cb_fair_value_yuan,
        report.greenwashing_reclassification_clawback_risk_bps,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite output in evaluate_cb_green_and_low_carbon_transition_subsidized_coupon_and_esg_index_inclusion".into(),
        ));
    }
    Ok(report)
}
