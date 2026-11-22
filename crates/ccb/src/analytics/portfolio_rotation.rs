//! Lifecycle quadrant rotation, index attribution, multifactor alpha, core-satellite/barbell/CPPI, and institutional mandate allocation analytics.

use super::common::all_finite;
use super::*;
use ql_curves::YieldTermStructure;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

/// Lifecycle quadrant used by the deterministic convertible-bond rotation
/// allocator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CbLifecycleQuadrant {
    PureDebtHighYtmDefensive,
    DoubleLowBalancedConvexity,
    EquityMomentumBreakout,
    SpeculativeOverheatedOrCallRisk,
    NeutralTransition,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CbRotationCandidateSpec {
    pub bond_code: String,
    pub bond_clean_price: f64,
    pub conversion_parity: f64,
    pub ytm_annualized: f64,
    pub equity_delta: f64,
    pub soft_call_accumulated_days: usize,
    pub remaining_par_cny: f64,
    pub current_portfolio_weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CbDynamicRotationConfig {
    pub double_low_threshold: f64,
    pub double_low_max_price: f64,
    pub defensive_ytm_floor: f64,
    pub balanced_max_premium_rate: f64,
    pub momentum_min_parity: f64,
    pub momentum_max_premium_rate: f64,
    pub call_risk_price_ceiling: f64,
    pub max_selected_bonds: usize,
    pub one_way_transaction_cost_bps: f64,
    pub defensive_regime_weight: f64,
    pub double_low_regime_weight: f64,
    pub momentum_regime_weight: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CbRotationCandidateAllocation {
    pub bond_code: String,
    pub quadrant: CbLifecycleQuadrant,
    pub conversion_premium_rate: f64,
    pub double_low_index: f64,
    pub composite_rotation_score: f64,
    pub target_weight: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CbDynamicRotationReport {
    pub allocations: Vec<CbRotationCandidateAllocation>,
    pub weighted_double_low_index: f64,
    pub weighted_ytm_annualized: f64,
    pub weighted_equity_delta: f64,
    pub one_way_turnover: f64,
    pub rebalancing_cost_drag_bps: f64,
}

#[derive(Debug, Clone, Copy)]
struct CbRotationCandidateComputed {
    index: usize,
    conversion_premium_rate: f64,
    double_low_index: f64,
    quadrant: CbLifecycleQuadrant,
    composite_rotation_score: f64,
}

/// Classify and allocate a Chinese convertible-bond panel across lifecycle
/// quadrants using a deterministic, positive-weight rotation rule.
pub fn evaluate_cb_lifecycle_quadrant_rotation(
    candidates: &[CbRotationCandidateSpec],
    config: &CbDynamicRotationConfig,
) -> Result<CbDynamicRotationReport, crate::errors::CcbError> {
    if candidates.is_empty() {
        return Err(crate::errors::CcbError::InvalidRequest(
            "at least one convertible-bond candidate is required".into(),
        ));
    }
    if config.max_selected_bonds == 0 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "max_selected_bonds must be at least one".into(),
        ));
    }
    let config_numbers = [
        config.double_low_threshold,
        config.double_low_max_price,
        config.defensive_ytm_floor,
        config.balanced_max_premium_rate,
        config.momentum_min_parity,
        config.momentum_max_premium_rate,
        config.call_risk_price_ceiling,
        config.one_way_transaction_cost_bps,
        config.defensive_regime_weight,
        config.double_low_regime_weight,
        config.momentum_regime_weight,
    ];
    if !all_finite(&config_numbers) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "rotation configuration values must be finite".into(),
        ));
    }
    if config.double_low_threshold <= 100.0
        || config.double_low_max_price <= 90.0
        || config.call_risk_price_ceiling <= config.double_low_max_price
        || config.balanced_max_premium_rate <= 0.0
        || config.momentum_min_parity <= 100.0
        || config.momentum_max_premium_rate < 0.0
        || config.one_way_transaction_cost_bps < 0.0
        || config.one_way_transaction_cost_bps >= 500.0
        || config.defensive_regime_weight < 0.0
        || config.double_low_regime_weight < 0.0
        || config.momentum_regime_weight < 0.0
        || config.defensive_regime_weight
            + config.double_low_regime_weight
            + config.momentum_regime_weight
            <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "rotation configuration violates domain constraints".into(),
        ));
    }
    let mut seen_codes = BTreeSet::new();
    let mut current_weight_sum = 0.0;
    for candidate in candidates {
        if candidate.bond_code.is_empty() || !seen_codes.insert(candidate.bond_code.clone()) {
            return Err(crate::errors::CcbError::InvalidRequest(
                "bond codes must be non-empty and unique".into(),
            ));
        }
        if ![
            candidate.bond_clean_price,
            candidate.conversion_parity,
            candidate.ytm_annualized,
            candidate.equity_delta,
            candidate.remaining_par_cny,
            candidate.current_portfolio_weight,
        ]
        .iter()
        .all(|value| value.is_finite())
        {
            return Err(crate::errors::CcbError::InvalidRequest(
                "candidate values must be finite".into(),
            ));
        }
        if candidate.bond_clean_price <= 0.0
            || candidate.conversion_parity <= 0.0
            || !(candidate.ytm_annualized > -0.50 && candidate.ytm_annualized < 1.0)
            || !(0.0..=1.0).contains(&candidate.equity_delta)
            || candidate.remaining_par_cny <= 0.0
            || !(0.0..=1.0).contains(&candidate.current_portfolio_weight)
        {
            return Err(crate::errors::CcbError::InvalidRequest(
                "candidate values violate rotation domain constraints".into(),
            ));
        }
        current_weight_sum += candidate.current_portfolio_weight;
    }
    if !current_weight_sum.is_finite() || current_weight_sum > 1.0 + 1e-6 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "current portfolio weights must sum to at most one".into(),
        ));
    }

    let mut computed = Vec::with_capacity(candidates.len());
    for (index, candidate) in candidates.iter().enumerate() {
        let conversion_premium_rate = (candidate.bond_clean_price - candidate.conversion_parity)
            / candidate.conversion_parity;
        let double_low_index = candidate.bond_clean_price + 100.0 * conversion_premium_rate;
        if !conversion_premium_rate.is_finite() || !double_low_index.is_finite() {
            return Err(crate::errors::CcbError::InvalidRequest(
                "candidate premium and double-low transforms must be finite".into(),
            ));
        }
        let quadrant = if candidate.bond_clean_price > config.call_risk_price_ceiling
            || (candidate.soft_call_accumulated_days >= 10 && conversion_premium_rate > 0.08)
        {
            CbLifecycleQuadrant::SpeculativeOverheatedOrCallRisk
        } else if double_low_index <= config.double_low_threshold
            && candidate.bond_clean_price <= config.double_low_max_price
        {
            CbLifecycleQuadrant::DoubleLowBalancedConvexity
        } else if candidate.ytm_annualized >= config.defensive_ytm_floor
            && conversion_premium_rate > config.balanced_max_premium_rate
        {
            CbLifecycleQuadrant::PureDebtHighYtmDefensive
        } else if candidate.conversion_parity >= config.momentum_min_parity
            && conversion_premium_rate <= config.momentum_max_premium_rate
        {
            CbLifecycleQuadrant::EquityMomentumBreakout
        } else {
            CbLifecycleQuadrant::NeutralTransition
        };
        let composite_rotation_score =
            if quadrant == CbLifecycleQuadrant::SpeculativeOverheatedOrCallRisk {
                f64::NEG_INFINITY
            } else {
                let double_low_advantage = (config.double_low_threshold - double_low_index) / 20.0;
                let defensive_ytm_advantage =
                    (candidate.ytm_annualized - config.defensive_ytm_floor) * 100.0;
                let momentum_advantage = ((candidate.conversion_parity - 100.0) / 20.0)
                    * candidate.equity_delta
                    - conversion_premium_rate * 2.0;
                let quadrant_multiplier = match quadrant {
                    CbLifecycleQuadrant::DoubleLowBalancedConvexity => 1.25,
                    CbLifecycleQuadrant::PureDebtHighYtmDefensive => 1.15,
                    CbLifecycleQuadrant::EquityMomentumBreakout => 1.20,
                    CbLifecycleQuadrant::NeutralTransition => 0.80,
                    CbLifecycleQuadrant::SpeculativeOverheatedOrCallRisk => 0.0,
                };
                let raw_score = config.double_low_regime_weight * double_low_advantage
                    + config.defensive_regime_weight * defensive_ytm_advantage
                    + config.momentum_regime_weight * momentum_advantage;
                let score = quadrant_multiplier * raw_score;
                if !score.is_finite() {
                    return Err(crate::errors::CcbError::InvalidRequest(
                        "rotation score is non-finite".into(),
                    ));
                }
                score
            };
        computed.push(CbRotationCandidateComputed {
            index,
            conversion_premium_rate,
            double_low_index,
            quadrant,
            composite_rotation_score,
        });
    }

    let mut eligible = computed
        .iter()
        .filter(|candidate| {
            candidate.quadrant != CbLifecycleQuadrant::SpeculativeOverheatedOrCallRisk
        })
        .collect::<Vec<_>>();
    if eligible.is_empty() {
        return Err(crate::errors::CcbError::InvalidRequest(
            "at least one eligible candidate is required".into(),
        ));
    }
    eligible.sort_by(|left, right| {
        right
            .composite_rotation_score
            .partial_cmp(&left.composite_rotation_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                candidates[left.index]
                    .bond_code
                    .cmp(&candidates[right.index].bond_code)
            })
    });
    let selected_count = config.max_selected_bonds.min(eligible.len());
    let min_selected_score = eligible[..selected_count]
        .iter()
        .map(|candidate| candidate.composite_rotation_score)
        .fold(f64::INFINITY, f64::min);
    if !min_selected_score.is_finite() {
        return Err(crate::errors::CcbError::InvalidRequest(
            "selected rotation scores must be finite".into(),
        ));
    }
    let mut target_weights = vec![0.0; candidates.len()];
    let mut unnormalized_sum = 0.0;
    for candidate in eligible.iter().take(selected_count) {
        let unnormalized = (candidate.composite_rotation_score - min_selected_score) + 1.0;
        if !unnormalized.is_finite() || unnormalized <= 0.0 {
            return Err(crate::errors::CcbError::InvalidRequest(
                "selected rotation weights must be positive and finite".into(),
            ));
        }
        unnormalized_sum += unnormalized;
        target_weights[candidate.index] = unnormalized;
    }
    if !unnormalized_sum.is_finite() || unnormalized_sum <= 0.0 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "rotation weight normalization failed".into(),
        ));
    }
    for weight in &mut target_weights {
        *weight /= unnormalized_sum;
    }

    let mut weighted_double_low_index = 0.0;
    let mut weighted_ytm_annualized = 0.0;
    let mut weighted_equity_delta = 0.0;
    let mut absolute_weight_change = 0.0;
    for (index, candidate) in candidates.iter().enumerate() {
        weighted_double_low_index += target_weights[index] * computed[index].double_low_index;
        weighted_ytm_annualized += target_weights[index] * candidate.ytm_annualized;
        weighted_equity_delta += target_weights[index] * candidate.equity_delta;
        absolute_weight_change +=
            (target_weights[index] - candidate.current_portfolio_weight).abs();
    }
    let reinvested_or_unallocated_turnover_gap = (1.0 - current_weight_sum).max(0.0);
    let one_way_turnover = 0.5 * (absolute_weight_change + reinvested_or_unallocated_turnover_gap);
    let rebalancing_cost_drag_bps = one_way_turnover * 2.0 * config.one_way_transaction_cost_bps;
    if [
        weighted_double_low_index,
        weighted_ytm_annualized,
        weighted_equity_delta,
        one_way_turnover,
        rebalancing_cost_drag_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "rotation report is non-finite".into(),
        ));
    }

    let mut allocations = computed
        .iter()
        .map(|candidate| CbRotationCandidateAllocation {
            bond_code: candidates[candidate.index].bond_code.clone(),
            quadrant: candidate.quadrant,
            conversion_premium_rate: candidate.conversion_premium_rate,
            double_low_index: candidate.double_low_index,
            composite_rotation_score: candidate.composite_rotation_score,
            target_weight: target_weights[candidate.index],
        })
        .collect::<Vec<_>>();
    allocations.sort_by(|left, right| {
        right
            .target_weight
            .partial_cmp(&left.target_weight)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                right
                    .composite_rotation_score
                    .partial_cmp(&left.composite_rotation_score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .then_with(|| left.bond_code.cmp(&right.bond_code))
    });
    // Excluded call-risk candidates retain their intentional negative-infinity
    // ranking sentinel; every economic output and eligible score must be finite.
    if allocations.iter().any(|allocation| {
        [
            allocation.conversion_premium_rate,
            allocation.double_low_index,
            allocation.target_weight,
        ]
        .iter()
        .any(|value| !value.is_finite())
            || (!allocation.composite_rotation_score.is_finite()
                && !(allocation.quadrant == CbLifecycleQuadrant::SpeculativeOverheatedOrCallRisk
                    && allocation.composite_rotation_score == f64::NEG_INFINITY))
    }) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "rotation allocation report is non-finite".into(),
        ));
    }
    Ok(CbDynamicRotationReport {
        allocations,
        weighted_double_low_index,
        weighted_ytm_annualized,
        weighted_equity_delta,
        one_way_turnover,
        rebalancing_cost_drag_bps,
    })
}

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

/// Specification for Chinese convertible bond holder structure, crowding, and fire-sale liquidity impact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInvestorCrowdingSpec {
    /// Outstanding convertible bond par amount (RMB, > 0).
    pub outstanding_par_rmb: f64,
    /// Controlling shareholder / locked-up par fraction in `[0, 1)`.
    pub locked_strategic_holder_share: f64,
    /// Mutual fund (`公募固收+` / bond funds) holding share of total par in `[0, 1]`.
    pub mutual_fund_share: f64,
    /// Pension / annuity / insurance (`年金/社保/险资`) holding share of total par in `[0, 1]`.
    pub pension_and_insurance_share: f64,
    /// Broker prop / hedge fund (`券商自营/私募`) holding share of total par in `[0, 1]`.
    pub broker_and_hedge_fund_share: f64,
    /// Top-10 holder concentration ratio (`前十大持有人占比`) in `(0, 1]`.
    pub top_ten_holder_ratio: f64,
    /// Current clean price per 100 par (`> 0`).
    pub clean_price_100: f64,
    /// Average daily trading value (`日均成交额`, RMB, `> 0`).
    pub average_daily_turnover_rmb: f64,
    /// Daily return volatility of the CB (`> 0`, e.g., `0.015` for 1.5%/day).
    pub daily_return_volatility: f64,
    /// Bid-ask spread in basis points (`>= 0`).
    pub bid_ask_spread_bps: f64,
    /// Own institutional position to liquidate (RMB par amount, `> 0`).
    pub own_position_par_rmb: f64,
    /// Maximum allowed volume participation rate per day in `(0, 1]`.
    pub max_daily_participation_rate: f64,
    /// Stress scenario mutual-fund industry redemption shock fraction in `[0, 1]`.
    pub stress_fund_redemption_shock: f64,
    /// Square-root market impact coefficient `Y` in `(0, 5]`.
    pub square_root_impact_coeff: f64,
}

impl CbInvestorCrowdingSpec {
    /// Derive the clean quote per 100 from the unified bridge. Aggregate issue
    /// size, holder composition and trading assumptions remain explicit.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        outstanding_par_rmb: f64,
        locked_strategic_holder_share: f64,
        mutual_fund_share: f64,
        pension_and_insurance_share: f64,
        broker_and_hedge_fund_share: f64,
        top_ten_holder_ratio: f64,
        average_daily_turnover_rmb: f64,
        daily_return_volatility: f64,
        bid_ask_spread_bps: f64,
        own_position_par_rmb: f64,
        max_daily_participation_rate: f64,
        stress_fund_redemption_shock: f64,
        square_root_impact_coeff: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            outstanding_par_rmb,
            locked_strategic_holder_share,
            mutual_fund_share,
            pension_and_insurance_share,
            broker_and_hedge_fund_share,
            top_ten_holder_ratio,
            clean_price_100: bridge.effective_clean_price_per_100,
            average_daily_turnover_rmb,
            daily_return_volatility,
            bid_ask_spread_bps,
            own_position_par_rmb,
            max_daily_participation_rate,
            stress_fund_redemption_shock,
            square_root_impact_coeff,
        };
        evaluate_cb_investor_crowding_and_liquidation_impact(&candidate)?;
        Ok(candidate)
    }
}

/// Report for Chinese convertible bond holder crowding and fire-sale liquidity impact.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInvestorCrowdingReport {
    /// Free-float tradable market value (RMB).
    pub free_float_market_value_rmb: f64,
    /// Implied retail / natural-person holding share of total par in `[0, 1]`.
    pub implied_retail_share: f64,
    /// Institutional share of free-float tradable par in `[0, 1]`.
    pub institutional_free_float_share: f64,
    /// Holder category Herfindahl-Hirschman crowding index in `(0, 1]`.
    pub holder_crowding_hhi: f64,
    /// Free-float daily turnover ratio (`ADV / free_float_market_value_rmb`).
    pub free_float_daily_turnover_rate: f64,
    /// Own position market value (RMB).
    pub own_position_market_value_rmb: f64,
    /// Minimum trading days required to liquidate own position under the participation cap.
    pub days_to_liquidate_own_position: f64,
    /// Normal-market square-root execution cost + half-spread for own position (bps).
    pub normal_liquidation_slippage_bps: f64,
    /// Co-holder forced-selling volume (RMB market value) triggered by fund redemption.
    pub stress_coholder_fire_sale_rmb: f64,
    /// Total stress liquidation slippage (bps).
    pub stress_fire_sale_slippage_bps: f64,
    /// 99% liquidity-adjusted VaR as a fraction of position value.
    pub liquidity_adjusted_var_99_pct: f64,
}

/// Evaluate holder concentration, participation-constrained liquidation, and a
/// correlated fund-redemption fire-sale scenario.
pub fn evaluate_cb_investor_crowding_and_liquidation_impact(
    spec: &CbInvestorCrowdingSpec,
) -> Result<CbInvestorCrowdingReport, crate::errors::CbPricingError> {
    let values = [
        spec.outstanding_par_rmb,
        spec.locked_strategic_holder_share,
        spec.mutual_fund_share,
        spec.pension_and_insurance_share,
        spec.broker_and_hedge_fund_share,
        spec.top_ten_holder_ratio,
        spec.clean_price_100,
        spec.average_daily_turnover_rmb,
        spec.daily_return_volatility,
        spec.bid_ask_spread_bps,
        spec.own_position_par_rmb,
        spec.max_daily_participation_rate,
        spec.stress_fund_redemption_shock,
        spec.square_root_impact_coeff,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "investor crowding inputs must be finite".into(),
        ));
    }
    let category_sum = spec.locked_strategic_holder_share
        + spec.mutual_fund_share
        + spec.pension_and_insurance_share
        + spec.broker_and_hedge_fund_share;
    if spec.outstanding_par_rmb <= 0.0
        || !(0.0..1.0).contains(&spec.locked_strategic_holder_share)
        || !(0.0..=1.0).contains(&spec.mutual_fund_share)
        || !(0.0..=1.0).contains(&spec.pension_and_insurance_share)
        || !(0.0..=1.0).contains(&spec.broker_and_hedge_fund_share)
        || category_sum > 1.0 + 1e-12
        || !(0.0..=1.0).contains(&spec.top_ten_holder_ratio)
        || spec.top_ten_holder_ratio <= 0.0
        || spec.top_ten_holder_ratio + 1e-12 < spec.locked_strategic_holder_share
        || spec.clean_price_100 <= 0.0
        || spec.average_daily_turnover_rmb <= 0.0
        || spec.daily_return_volatility <= 0.0
        || spec.bid_ask_spread_bps < 0.0
        || spec.own_position_par_rmb <= 0.0
        || spec.own_position_par_rmb
            > spec.outstanding_par_rmb * (1.0 - spec.locked_strategic_holder_share) + 1e-9
        || !(0.0..=1.0).contains(&spec.max_daily_participation_rate)
        || spec.max_daily_participation_rate <= 0.0
        || !(0.0..=1.0).contains(&spec.stress_fund_redemption_shock)
        || !(0.0..=5.0).contains(&spec.square_root_impact_coeff)
        || spec.square_root_impact_coeff <= 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "investor crowding inputs are outside their domain".into(),
        ));
    }

    let implied_retail_share = (1.0 - category_sum).max(0.0);
    let free_float_share = 1.0 - spec.locked_strategic_holder_share;
    let total_market_value_rmb = spec.outstanding_par_rmb * (spec.clean_price_100 / 100.0);
    let free_float_market_value_rmb = total_market_value_rmb * free_float_share;
    let institutional_free_float_share = (spec.mutual_fund_share
        + spec.pension_and_insurance_share
        + spec.broker_and_hedge_fund_share)
        / free_float_share;
    let holder_crowding_hhi = 0.5
        * (spec.locked_strategic_holder_share.powi(2)
            + spec.mutual_fund_share.powi(2)
            + spec.pension_and_insurance_share.powi(2)
            + spec.broker_and_hedge_fund_share.powi(2)
            + implied_retail_share.powi(2))
        + 0.5 * spec.top_ten_holder_ratio.powi(2);
    let free_float_daily_turnover_rate =
        spec.average_daily_turnover_rmb / free_float_market_value_rmb;
    let own_position_market_value_rmb = spec.own_position_par_rmb * (spec.clean_price_100 / 100.0);
    let days_to_liquidate_own_position = own_position_market_value_rmb
        / (spec.average_daily_turnover_rmb * spec.max_daily_participation_rate);
    let normal_liquidation_slippage_bps = 0.5 * spec.bid_ask_spread_bps
        + 10_000.0
            * spec.square_root_impact_coeff
            * spec.daily_return_volatility
            * (own_position_market_value_rmb / spec.average_daily_turnover_rmb).sqrt();
    let stress_coholder_fire_sale_rmb = total_market_value_rmb
        * (spec.mutual_fund_share * spec.stress_fund_redemption_shock
            + 0.5 * spec.broker_and_hedge_fund_share * spec.stress_fund_redemption_shock);
    let total_stress_order_rmb = own_position_market_value_rmb + stress_coholder_fire_sale_rmb;
    let crowding_multiplier = 1.0 + holder_crowding_hhi;
    let stress_fire_sale_slippage_bps = 0.5 * spec.bid_ask_spread_bps * crowding_multiplier
        + 10_000.0
            * spec.square_root_impact_coeff
            * spec.daily_return_volatility
            * crowding_multiplier
            * (total_stress_order_rmb / spec.average_daily_turnover_rmb).sqrt();
    let effective_horizon_days = days_to_liquidate_own_position.max(1.0) / 3.0;
    let liquidity_adjusted_var_99_pct =
        2.3263478740408408 * spec.daily_return_volatility * effective_horizon_days.sqrt()
            + 1e-4 * stress_fire_sale_slippage_bps;
    let report = CbInvestorCrowdingReport {
        free_float_market_value_rmb,
        implied_retail_share,
        institutional_free_float_share,
        holder_crowding_hhi,
        free_float_daily_turnover_rate,
        own_position_market_value_rmb,
        days_to_liquidate_own_position,
        normal_liquidation_slippage_bps,
        stress_coholder_fire_sale_rmb,
        stress_fire_sale_slippage_bps,
        liquidity_adjusted_var_99_pct,
    };
    if [
        report.free_float_market_value_rmb,
        report.implied_retail_share,
        report.institutional_free_float_share,
        report.holder_crowding_hhi,
        report.free_float_daily_turnover_rate,
        report.own_position_market_value_rmb,
        report.days_to_liquidate_own_position,
        report.normal_liquidation_slippage_bps,
        report.stress_coholder_fire_sale_rmb,
        report.stress_fire_sale_slippage_bps,
        report.liquidity_adjusted_var_99_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    Ok(report)
}

/// Candidate convertible bond observation for multi-factor cross-sectional scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbMultiFactorCandidateSpec {
    /// Bond identifier.
    pub bond_id: String,
    /// Industry bucket index (e.g., SW Level-1 industry code).
    pub industry_bucket: usize,
    /// Clean market price per 100 par (`> 0`).
    pub clean_price_100: f64,
    /// Theoretical model fair price per 100 par (`> 0`).
    pub model_fair_price_100: f64,
    /// Conversion premium rate (`> -1.0`).
    pub conversion_premium_rate: f64,
    /// Underlying equity momentum & quality score (`finite`).
    pub equity_momentum_score: f64,
    /// Downward-reset and put-protection clause score (`finite`).
    pub clause_asymmetry_score: f64,
    /// Liquidity & institutional money-flow score (`finite`).
    pub liquidity_flow_score: f64,
    /// Benchmark index weight of this bond (`>= 0`).
    pub benchmark_weight: f64,
    /// Whether an active forced-redemption notice has been announced (`强赎公告已出`).
    pub call_redemption_announced: bool,
}

/// Configuration for multi-factor cross-sectional CB alpha scoring and portfolio construction.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMultiFactorPortfolioConfig {
    /// Factor weight on Valuation Cheapness (`>= 0`).
    pub valuation_weight: f64,
    /// Factor weight on Underlying Equity Momentum (`>= 0`).
    pub equity_momentum_weight: f64,
    /// Factor weight on Clause Game Asymmetry (`>= 0`).
    pub clause_asymmetry_weight: f64,
    /// Factor weight on Liquidity & Flow (`>= 0`).
    pub liquidity_flow_weight: f64,
    /// Maximum portfolio weight per single bond in `(0, 1]`.
    pub max_single_bond_weight: f64,
    /// Maximum absolute active weight deviation per industry bucket (`>= 0`).
    pub max_industry_active_deviation: f64,
    /// Risk-aversion parameter `lambda` (`> 0`) for active weight tilting.
    pub risk_aversion_lambda: f64,
}

/// Per-bond standardized z-scores, composite alpha, and optimized weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbScoredCandidateReport {
    pub bond_id: String,
    pub industry_bucket: usize,
    pub valuation_z_score: f64,
    pub equity_momentum_z_score: f64,
    pub clause_asymmetry_z_score: f64,
    pub liquidity_flow_z_score: f64,
    pub composite_alpha_score: f64,
    pub optimal_portfolio_weight: f64,
    pub active_weight_vs_benchmark: f64,
}

/// Multi-factor CB portfolio report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbMultiFactorPortfolioReport {
    /// Candidates sorted in descending order of `composite_alpha_score` (tie-broken by `bond_id`).
    pub ranked_candidates: Vec<CbScoredCandidateReport>,
    /// Portfolio expected composite alpha (`sum_i w_i * alpha_i`).
    pub portfolio_expected_alpha: f64,
    /// Active share (`0.5 * sum_i |w_i - w_bench_i|`).
    pub active_share: f64,
    /// Maximum observed absolute industry active deviation across all industry buckets.
    pub max_observed_industry_active_deviation: f64,
}

fn cb_standardize_factor(values: &[f64]) -> Vec<f64> {
    let n = values.len() as f64;
    let mean = values.iter().sum::<f64>() / n;
    let variance = values
        .iter()
        .map(|value| {
            let centered = *value - mean;
            centered * centered
        })
        .sum::<f64>()
        / n;
    let std = variance.sqrt();
    if std <= 1e-12 {
        vec![0.0; values.len()]
    } else {
        values.iter().map(|value| (*value - mean) / std).collect()
    }
}

fn cb_project_capped_simplex(values: &[f64], target: f64, cap: f64) -> Vec<f64> {
    if values.is_empty() || target <= 0.0 {
        return vec![0.0; values.len()];
    }
    let maximum = values.len() as f64 * cap;
    if target >= maximum {
        return vec![cap; values.len()];
    }
    let mut lower = values
        .iter()
        .map(|value| *value - cap)
        .fold(f64::INFINITY, f64::min);
    let mut upper = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for _ in 0..80 {
        let midpoint = 0.5 * (lower + upper);
        let sum = values
            .iter()
            .map(|value| (*value - midpoint).clamp(0.0, cap))
            .sum::<f64>();
        if sum > target {
            lower = midpoint;
        } else {
            upper = midpoint;
        }
    }
    let shift = 0.5 * (lower + upper);
    let mut projected = values
        .iter()
        .map(|value| (*value - shift).clamp(0.0, cap))
        .collect::<Vec<_>>();
    let residual = target - projected.iter().sum::<f64>();
    if residual.abs() > 1e-14 {
        if residual > 0.0 {
            let mut remaining = residual;
            for value in &mut projected {
                let add = remaining.min(cap - *value);
                *value += add;
                remaining -= add;
                if remaining <= 1e-14 {
                    break;
                }
            }
        } else {
            let mut remaining = -residual;
            for value in &mut projected {
                let subtract = remaining.min(*value);
                *value -= subtract;
                remaining -= subtract;
                if remaining <= 1e-14 {
                    break;
                }
            }
        }
    }
    projected
}

fn cb_allocate_bucket_targets(
    raw_targets: &[f64],
    lower: &[f64],
    upper: &[f64],
) -> Result<Vec<f64>, crate::errors::CbPricingError> {
    let mut targets = raw_targets
        .iter()
        .zip(lower.iter().zip(upper.iter()))
        .map(|(target, (lo, hi))| target.clamp(*lo, *hi))
        .collect::<Vec<_>>();
    let mut total = targets.iter().sum::<f64>();
    if total < 1.0 {
        let mut remaining = 1.0 - total;
        for (target, hi) in targets.iter_mut().zip(upper.iter()) {
            let add = remaining.min((*hi - *target).max(0.0));
            *target += add;
            remaining -= add;
            if remaining <= 1e-14 {
                break;
            }
        }
        total = targets.iter().sum::<f64>();
        if remaining > 1e-10 || total < 1.0 - 1e-10 {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "industry and single-bond caps cannot fund a unit portfolio".into(),
            ));
        }
    } else if total > 1.0 {
        let mut remaining = total - 1.0;
        for (target, lo) in targets.iter_mut().zip(lower.iter()) {
            let subtract = remaining.min((*target - *lo).max(0.0));
            *target -= subtract;
            remaining -= subtract;
            if remaining <= 1e-14 {
                break;
            }
        }
        total = targets.iter().sum::<f64>();
        if remaining > 1e-10 || total > 1.0 + 1e-10 {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "industry active bounds cannot be reconciled with unit portfolio".into(),
            ));
        }
    }
    // Put any sub-ulp residual on the first bucket with available room.
    let residual = 1.0 - total;
    if residual.abs() > 1e-15 {
        for index in 0..targets.len() {
            if residual > 0.0 && upper[index] - targets[index] >= residual {
                targets[index] += residual;
                break;
            }
            if residual < 0.0 && targets[index] - lower[index] >= -residual {
                targets[index] += residual;
                break;
            }
        }
    }
    if (targets.iter().sum::<f64>() - 1.0).abs() > 1e-10 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "industry active bounds cannot be reconciled with unit portfolio".into(),
        ));
    }
    Ok(targets)
}

/// Build a standardized multi-factor CB alpha ranking and industry-constrained portfolio.
pub fn build_cb_multifactor_alpha_portfolio(
    candidates: &[CbMultiFactorCandidateSpec],
    config: &CbMultiFactorPortfolioConfig,
) -> Result<CbMultiFactorPortfolioReport, crate::errors::CbPricingError> {
    if candidates.len() < 2 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "at least two CB candidates are required".into(),
        ));
    }
    let mut ids = std::collections::BTreeSet::<&str>::new();
    let mut benchmark_sum = 0.0;
    for candidate in candidates {
        if candidate.bond_id.is_empty() || !ids.insert(candidate.bond_id.as_str()) {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "bond identifiers must be non-empty and unique".into(),
            ));
        }
        let values = [
            candidate.clean_price_100,
            candidate.model_fair_price_100,
            candidate.conversion_premium_rate,
            candidate.equity_momentum_score,
            candidate.clause_asymmetry_score,
            candidate.liquidity_flow_score,
            candidate.benchmark_weight,
        ];
        if !all_finite(&values)
            || candidate.clean_price_100 <= 0.0
            || candidate.model_fair_price_100 <= 0.0
            || candidate.conversion_premium_rate <= -1.0
            || candidate.benchmark_weight < 0.0
        {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "candidate prices, factors and benchmark weights are outside their domain".into(),
            ));
        }
        benchmark_sum += candidate.benchmark_weight;
    }
    if !benchmark_sum.is_finite() || (benchmark_sum - 1.0).abs() > 1e-6 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "benchmark weights must sum to one".into(),
        ));
    }
    let config_values = [
        config.valuation_weight,
        config.equity_momentum_weight,
        config.clause_asymmetry_weight,
        config.liquidity_flow_weight,
        config.max_single_bond_weight,
        config.max_industry_active_deviation,
        config.risk_aversion_lambda,
    ];
    if !all_finite(&config_values)
        || config.valuation_weight < 0.0
        || config.equity_momentum_weight < 0.0
        || config.clause_asymmetry_weight < 0.0
        || config.liquidity_flow_weight < 0.0
        || config.max_single_bond_weight <= 0.0
        || config.max_single_bond_weight > 1.0
        || !(0.0..=1.0).contains(&config.max_industry_active_deviation)
        || config.risk_aversion_lambda <= 0.0
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "portfolio configuration is outside its domain".into(),
        ));
    }
    let weight_sum = config.valuation_weight
        + config.equity_momentum_weight
        + config.clause_asymmetry_weight
        + config.liquidity_flow_weight;
    if !weight_sum.is_finite() || weight_sum <= 0.0 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "at least one factor weight must be positive".into(),
        ));
    }
    let eligible_indices = candidates
        .iter()
        .enumerate()
        .filter_map(|(index, candidate)| (!candidate.call_redemption_announced).then_some(index))
        .collect::<Vec<_>>();
    if eligible_indices.is_empty()
        || eligible_indices.len() as f64 * config.max_single_bond_weight < 1.0 - 1e-12
    {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "insufficient eligible bonds or single-bond capacity".into(),
        ));
    }

    let raw_valuation = candidates
        .iter()
        .map(|candidate| {
            (candidate.model_fair_price_100 - candidate.clean_price_100) / candidate.clean_price_100
                - 0.5 * candidate.conversion_premium_rate
        })
        .collect::<Vec<_>>();
    if !all_finite(&raw_valuation) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    let valuation_z = cb_standardize_factor(&raw_valuation);
    let momentum_z = cb_standardize_factor(
        &candidates
            .iter()
            .map(|candidate| candidate.equity_momentum_score)
            .collect::<Vec<_>>(),
    );
    let clause_z = cb_standardize_factor(
        &candidates
            .iter()
            .map(|candidate| candidate.clause_asymmetry_score)
            .collect::<Vec<_>>(),
    );
    let liquidity_z = cb_standardize_factor(
        &candidates
            .iter()
            .map(|candidate| candidate.liquidity_flow_score)
            .collect::<Vec<_>>(),
    );
    let normalized_weights = [
        config.valuation_weight / weight_sum,
        config.equity_momentum_weight / weight_sum,
        config.clause_asymmetry_weight / weight_sum,
        config.liquidity_flow_weight / weight_sum,
    ];
    let alpha = candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| {
            normalized_weights[0] * valuation_z[index]
                + normalized_weights[1] * momentum_z[index]
                + normalized_weights[2] * clause_z[index]
                + normalized_weights[3] * liquidity_z[index]
                - if candidate.call_redemption_announced {
                    10.0
                } else {
                    0.0
                }
        })
        .collect::<Vec<_>>();
    if !all_finite(&alpha) {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }

    let mut industry_buckets = BTreeMap::<usize, Vec<usize>>::new();
    for (index, candidate) in candidates.iter().enumerate() {
        industry_buckets
            .entry(candidate.industry_bucket)
            .or_default()
            .push(index);
    }
    let mut bucket_keys = Vec::with_capacity(industry_buckets.len());
    let mut bucket_lower = Vec::with_capacity(industry_buckets.len());
    let mut bucket_upper = Vec::with_capacity(industry_buckets.len());
    let mut bucket_benchmark = Vec::with_capacity(industry_buckets.len());
    let mut eligible_by_bucket = Vec::with_capacity(industry_buckets.len());
    for (bucket, indices) in &industry_buckets {
        let benchmark = indices
            .iter()
            .map(|index| candidates[*index].benchmark_weight)
            .sum::<f64>();
        let eligible = indices
            .iter()
            .copied()
            .filter(|index| !candidates[*index].call_redemption_announced)
            .collect::<Vec<_>>();
        let lower = (benchmark - config.max_industry_active_deviation).max(0.0);
        let upper = (benchmark + config.max_industry_active_deviation)
            .min(eligible.len() as f64 * config.max_single_bond_weight);
        if lower > upper + 1e-12 || (eligible.is_empty() && lower > 1e-12) {
            return Err(crate::errors::CbPricingError::InvalidRequest(
                "industry active bounds are infeasible for eligible bonds".into(),
            ));
        }
        bucket_keys.push(*bucket);
        bucket_lower.push(lower);
        bucket_upper.push(upper);
        bucket_benchmark.push(benchmark);
        eligible_by_bucket.push(eligible);
    }
    let lower_sum = bucket_lower.iter().sum::<f64>();
    let upper_sum = bucket_upper.iter().sum::<f64>();
    if lower_sum > 1.0 + 1e-12 || upper_sum < 1.0 - 1e-12 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "industry active bounds are mutually infeasible".into(),
        ));
    }

    let mut weights = vec![0.0; candidates.len()];
    for index in &eligible_indices {
        weights[*index] = (candidates[*index].benchmark_weight
            + alpha[*index] / config.risk_aversion_lambda)
            .clamp(0.0, config.max_single_bond_weight);
    }
    for _ in 0..32 {
        let raw_targets = eligible_by_bucket
            .iter()
            .map(|indices| indices.iter().map(|index| weights[*index]).sum::<f64>())
            .collect::<Vec<_>>();
        let targets = cb_allocate_bucket_targets(&raw_targets, &bucket_lower, &bucket_upper)?;
        for (bucket_index, indices) in eligible_by_bucket.iter().enumerate() {
            let values = indices
                .iter()
                .map(|index| weights[*index])
                .collect::<Vec<_>>();
            let projected = cb_project_capped_simplex(
                &values,
                targets[bucket_index],
                config.max_single_bond_weight,
            );
            for (index, value) in indices.iter().zip(projected) {
                weights[*index] = value;
            }
        }
    }
    let final_raw_targets = eligible_by_bucket
        .iter()
        .map(|indices| indices.iter().map(|index| weights[*index]).sum::<f64>())
        .collect::<Vec<_>>();
    let final_targets =
        cb_allocate_bucket_targets(&final_raw_targets, &bucket_lower, &bucket_upper)?;
    for (bucket_index, indices) in eligible_by_bucket.iter().enumerate() {
        let values = indices
            .iter()
            .map(|index| weights[*index])
            .collect::<Vec<_>>();
        let projected = cb_project_capped_simplex(
            &values,
            final_targets[bucket_index],
            config.max_single_bond_weight,
        );
        for (index, value) in indices.iter().zip(projected) {
            weights[*index] = value;
        }
    }
    let weight_total = weights.iter().sum::<f64>();
    if !weight_total.is_finite() {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    if (weight_total - 1.0).abs() > 1e-9 {
        return Err(crate::errors::CbPricingError::InvalidRequest(
            "projected portfolio weights do not sum to one".into(),
        ));
    }

    let mut ranked_candidates = candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| CbScoredCandidateReport {
            bond_id: candidate.bond_id.clone(),
            industry_bucket: candidate.industry_bucket,
            valuation_z_score: valuation_z[index],
            equity_momentum_z_score: momentum_z[index],
            clause_asymmetry_z_score: clause_z[index],
            liquidity_flow_z_score: liquidity_z[index],
            composite_alpha_score: alpha[index],
            optimal_portfolio_weight: weights[index],
            active_weight_vs_benchmark: weights[index] - candidate.benchmark_weight,
        })
        .collect::<Vec<_>>();
    let portfolio_expected_alpha = ranked_candidates
        .iter()
        .map(|report| report.optimal_portfolio_weight * report.composite_alpha_score)
        .sum::<f64>();
    let active_share = 0.5
        * ranked_candidates
            .iter()
            .map(|report| report.active_weight_vs_benchmark.abs())
            .sum::<f64>();
    let max_observed_industry_active_deviation = bucket_keys
        .iter()
        .enumerate()
        .map(|(bucket_index, bucket)| {
            let actual = industry_buckets
                .get(bucket)
                .into_iter()
                .flat_map(|indices| indices.iter())
                .map(|index| weights[*index])
                .sum::<f64>();
            (actual - bucket_benchmark[bucket_index]).abs()
        })
        .fold(0.0, f64::max);
    if [
        portfolio_expected_alpha,
        active_share,
        max_observed_industry_active_deviation,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CbPricingError::NonFiniteResult);
    }
    ranked_candidates.sort_by(|left, right| {
        right
            .composite_alpha_score
            .total_cmp(&left.composite_alpha_score)
            .then_with(|| left.bond_id.cmp(&right.bond_id))
    });
    Ok(CbMultiFactorPortfolioReport {
        ranked_candidates,
        portfolio_expected_alpha,
        active_share,
        max_observed_industry_active_deviation,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FixedIncomePlusFundSpec {
    pub total_levered_exposure_ratio: f64,
    pub core_pure_bond_yield_annual: f64,
    pub repo_borrowing_cost_annual: f64,
    pub core_pure_bond_duration: f64,
    pub remaining_horizon_years: f64,
    pub realized_ytd_return_pct: f64,
    pub max_allowable_drawdown_pct: f64,
    pub cppi_cushion_multiplier: f64,
    pub regulatory_max_cb_weight: f64,
    pub stressed_cb_tail_loss_fraction: f64,
    pub cb_market_median_clean_price: f64,
    pub cb_market_median_premium_rate: f64,
    pub defensive_cb_expected_return: f64,
    pub balanced_cb_expected_return: f64,
    pub offensive_cb_expected_return: f64,
    pub defensive_cb_equity_delta: f64,
    pub balanced_cb_equity_delta: f64,
    pub offensive_cb_equity_delta: f64,
    pub daily_cb_satellite_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FixedIncomePlusFundReport {
    pub net_repo_leverage_carry_annual: f64,
    pub available_safety_cushion_pct: f64,
    pub cppi_target_cb_satellite_weight: f64,
    pub core_pure_bond_weight: f64,
    pub market_valuation_heat_score: f64,
    pub defensive_cb_tier_weight: f64,
    pub balanced_double_low_cb_tier_weight: f64,
    pub offensive_equity_cb_tier_weight: f64,
    pub portfolio_expected_annual_return: f64,
    pub portfolio_effective_equity_delta: f64,
    pub portfolio_effective_rate_duration: f64,
    pub twenty_day_va_r_99_pct: f64,
    pub cushion_exhaustion_ratio: f64,
}

pub fn evaluate_fixed_income_plus_cb_core_satellite_allocation(
    spec: &FixedIncomePlusFundSpec,
) -> Result<FixedIncomePlusFundReport, crate::errors::CcbError> {
    let inputs = [
        spec.total_levered_exposure_ratio,
        spec.core_pure_bond_yield_annual,
        spec.repo_borrowing_cost_annual,
        spec.core_pure_bond_duration,
        spec.remaining_horizon_years,
        spec.realized_ytd_return_pct,
        spec.max_allowable_drawdown_pct,
        spec.cppi_cushion_multiplier,
        spec.regulatory_max_cb_weight,
        spec.stressed_cb_tail_loss_fraction,
        spec.cb_market_median_clean_price,
        spec.cb_market_median_premium_rate,
        spec.defensive_cb_expected_return,
        spec.balanced_cb_expected_return,
        spec.offensive_cb_expected_return,
        spec.defensive_cb_equity_delta,
        spec.balanced_cb_equity_delta,
        spec.offensive_cb_equity_delta,
        spec.daily_cb_satellite_volatility,
    ];
    if !all_finite(&inputs) {
        return Err(crate::errors::CcbError::InvalidRequest(
            "fixed-income-plus inputs must be finite".into(),
        ));
    }
    if spec.total_levered_exposure_ratio < 1.0
        || spec.total_levered_exposure_ratio > 1.40
        || spec.core_pure_bond_yield_annual <= 0.0
        || spec.core_pure_bond_yield_annual >= 0.20
        || spec.repo_borrowing_cost_annual < 0.0
        || spec.repo_borrowing_cost_annual >= 0.20
        || spec.core_pure_bond_duration <= 0.0
        || spec.core_pure_bond_duration > 15.0
        || spec.remaining_horizon_years <= 0.0
        || spec.remaining_horizon_years > 2.0
        || spec.realized_ytd_return_pct <= -0.50
        || spec.realized_ytd_return_pct >= 1.0
        || spec.max_allowable_drawdown_pct <= 0.0
        || spec.max_allowable_drawdown_pct > 0.30
        || spec.cppi_cushion_multiplier < 0.5
        || spec.cppi_cushion_multiplier > 10.0
        || spec.regulatory_max_cb_weight <= 0.0
        || spec.regulatory_max_cb_weight > 0.80
        || spec.stressed_cb_tail_loss_fraction <= 0.02
        || spec.stressed_cb_tail_loss_fraction > 0.60
        || spec.cb_market_median_clean_price <= 80.0
        || spec.cb_market_median_clean_price >= 200.0
        || spec.cb_market_median_premium_rate < -0.20
        || spec.cb_market_median_premium_rate >= 2.0
        || !(0.0..=1.0).contains(&spec.defensive_cb_equity_delta)
        || !(0.0..=1.0).contains(&spec.balanced_cb_equity_delta)
        || !(0.0..=1.0).contains(&spec.offensive_cb_equity_delta)
        || spec.defensive_cb_equity_delta > spec.balanced_cb_equity_delta
        || spec.balanced_cb_equity_delta > spec.offensive_cb_equity_delta
        || spec.daily_cb_satellite_volatility <= 0.0
        || spec.daily_cb_satellite_volatility >= 0.20
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "fixed-income-plus inputs are outside their domains".into(),
        ));
    }

    let leverage_excess = spec.total_levered_exposure_ratio - 1.0;
    let net_repo_leverage_carry_annual = spec.core_pure_bond_yield_annual
        + leverage_excess * (spec.core_pure_bond_yield_annual - spec.repo_borrowing_cost_annual);
    let expected_remaining_core_carry =
        (0.70 * net_repo_leverage_carry_annual * spec.remaining_horizon_years).max(0.0);
    let available_safety_cushion_pct = (spec.realized_ytd_return_pct
        + spec.max_allowable_drawdown_pct
        + expected_remaining_core_carry)
        .max(0.0);
    let raw_cppi_cb_weight = (spec.cppi_cushion_multiplier * available_safety_cushion_pct)
        / spec.stressed_cb_tail_loss_fraction;
    let cppi_target_cb_satellite_weight =
        raw_cppi_cb_weight.clamp(0.0, spec.regulatory_max_cb_weight);
    let core_pure_bond_weight = spec.total_levered_exposure_ratio - cppi_target_cb_satellite_weight;

    let price_heat = ((spec.cb_market_median_clean_price - 105.0) / 30.0).clamp(0.0, 1.0);
    let premium_heat = ((spec.cb_market_median_premium_rate - 0.15) / 0.35).clamp(0.0, 1.0);
    let market_valuation_heat_score = 0.60 * price_heat + 0.40 * premium_heat;

    let defensive_share = 0.20 + 0.55 * market_valuation_heat_score;
    let offensive_share = 0.45 * (1.0 - market_valuation_heat_score);
    let balanced_share = (1.0 - defensive_share - offensive_share).max(0.0);
    let defensive_cb_tier_weight = cppi_target_cb_satellite_weight * defensive_share;
    let balanced_double_low_cb_tier_weight = cppi_target_cb_satellite_weight * balanced_share;
    let offensive_equity_cb_tier_weight = cppi_target_cb_satellite_weight * offensive_share;

    let cb_satellite_return = defensive_cb_tier_weight * spec.defensive_cb_expected_return
        + balanced_double_low_cb_tier_weight * spec.balanced_cb_expected_return
        + offensive_equity_cb_tier_weight * spec.offensive_cb_expected_return;
    let portfolio_expected_annual_return = core_pure_bond_weight * spec.core_pure_bond_yield_annual
        - leverage_excess * spec.repo_borrowing_cost_annual
        + cb_satellite_return;
    let portfolio_effective_equity_delta = defensive_cb_tier_weight
        * spec.defensive_cb_equity_delta
        + balanced_double_low_cb_tier_weight * spec.balanced_cb_equity_delta
        + offensive_equity_cb_tier_weight * spec.offensive_cb_equity_delta;
    let portfolio_effective_rate_duration = core_pure_bond_weight * spec.core_pure_bond_duration
        + 2.5 * defensive_cb_tier_weight
        + 1.5 * balanced_double_low_cb_tier_weight
        + 0.6 * offensive_equity_cb_tier_weight;
    let twenty_day_va_r_99_pct = 2.326_347_874_040_840_8
        * (20.0_f64).sqrt()
        * cppi_target_cb_satellite_weight
        * spec.daily_cb_satellite_volatility;
    let cushion_exhaustion_ratio = if available_safety_cushion_pct <= 1e-12 {
        1.0
    } else {
        (twenty_day_va_r_99_pct / available_safety_cushion_pct).min(5.0)
    };

    let report = FixedIncomePlusFundReport {
        net_repo_leverage_carry_annual,
        available_safety_cushion_pct,
        cppi_target_cb_satellite_weight,
        core_pure_bond_weight,
        market_valuation_heat_score,
        defensive_cb_tier_weight,
        balanced_double_low_cb_tier_weight,
        offensive_equity_cb_tier_weight,
        portfolio_expected_annual_return,
        portfolio_effective_equity_delta,
        portfolio_effective_rate_duration,
        twenty_day_va_r_99_pct,
        cushion_exhaustion_ratio,
    };
    if [
        report.net_repo_leverage_carry_annual,
        report.available_safety_cushion_pct,
        report.cppi_target_cb_satellite_weight,
        report.core_pure_bond_weight,
        report.market_valuation_heat_score,
        report.defensive_cb_tier_weight,
        report.balanced_double_low_cb_tier_weight,
        report.offensive_equity_cb_tier_weight,
        report.portfolio_expected_annual_return,
        report.portfolio_effective_equity_delta,
        report.portfolio_effective_rate_duration,
        report.twenty_day_va_r_99_pct,
        report.cushion_exhaustion_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "fixed-income-plus result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossSectionParityPremiumPoint {
    pub parity_100: f64,
    pub clean_price_100: f64,
    pub pure_bond_floor_100: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbMarketValuationBarometerSpec {
    pub cross_section: Vec<CbCrossSectionParityPremiumPoint>,
    pub historical_par_100_premium_min: f64,
    pub historical_par_100_premium_max: f64,
    pub cgb_10y_yield: f64,
    pub median_cb_ytm: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarketValuationBarometerReport {
    pub par_100_standardized_premium_rate: f64,
    pub cross_sectional_parity_slope_beta: f64,
    pub mean_clean_price_100: f64,
    pub mean_double_low_metric: f64,
    pub defensive_near_bond_floor_fraction: f64,
    pub cb_vs_cgb10y_yield_spread_bps: f64,
    pub par_100_premium_historical_percentile: f64,
    pub composite_valuation_temperature_score: f64,
    pub recommended_allocation_overweight_signal: f64,
}

pub fn evaluate_cb_market_valuation_thermometer_and_timing(
    spec: &CbMarketValuationBarometerSpec,
) -> Result<CbMarketValuationBarometerReport, crate::errors::CcbError> {
    if spec.cross_section.len() < 3
        || !spec.historical_par_100_premium_min.is_finite()
        || !spec.historical_par_100_premium_max.is_finite()
        || !(0.0..=0.50).contains(&spec.historical_par_100_premium_min)
        || !(spec.historical_par_100_premium_max > spec.historical_par_100_premium_min
            && spec.historical_par_100_premium_max <= 1.0)
        || !spec.cgb_10y_yield.is_finite()
        || !(spec.cgb_10y_yield > 0.0 && spec.cgb_10y_yield <= 0.10)
        || !spec.median_cb_ytm.is_finite()
        || !(-0.15..=0.25).contains(&spec.median_cb_ytm)
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "CB market valuation barometer inputs are outside their domains".into(),
        ));
    }
    for point in &spec.cross_section {
        if !point.parity_100.is_finite()
            || !point.clean_price_100.is_finite()
            || !point.pure_bond_floor_100.is_finite()
            || point.parity_100 <= 0.0
            || point.clean_price_100 <= 0.0
            || !(point.pure_bond_floor_100 > 0.0
                && point.pure_bond_floor_100 <= point.clean_price_100 * 1.05)
        {
            return Err(crate::errors::CcbError::InvalidRequest(
                "CB cross-section parity, prices and floors are outside their domains".into(),
            ));
        }
    }

    let n = spec.cross_section.len() as f64;
    let mut x_values = Vec::with_capacity(spec.cross_section.len());
    let mut y_values = Vec::with_capacity(spec.cross_section.len());
    let mut mean_clean_price_100_sum = 0.0;
    let mut mean_double_low_metric_sum = 0.0;
    let mut defensive_count = 0usize;
    for point in &spec.cross_section {
        let premium_rate = (point.clean_price_100 - point.parity_100) / point.parity_100;
        let x = (100.0 / point.parity_100) - 1.0;
        let double_low = point.clean_price_100 + 100.0 * premium_rate;
        let is_defensive = point.clean_price_100 <= 100.0
            || (point.clean_price_100 - point.pure_bond_floor_100) / point.pure_bond_floor_100
                <= 0.05;
        if !premium_rate.is_finite() || !x.is_finite() || !double_low.is_finite() {
            return Err(crate::errors::CcbError::InvalidRequest(
                "CB cross-section transforms must remain finite".into(),
            ));
        }
        x_values.push(x);
        y_values.push(premium_rate);
        mean_clean_price_100_sum += point.clean_price_100;
        mean_double_low_metric_sum += double_low;
        if is_defensive {
            defensive_count += 1;
        }
    }
    let mean_x = x_values.iter().sum::<f64>() / n;
    let mean_y = y_values.iter().sum::<f64>() / n;
    let mut s_xx = 0.0;
    let mut s_xy = 0.0;
    for (x, y) in x_values.iter().zip(y_values.iter()) {
        s_xx += (*x - mean_x) * (*x - mean_x);
        s_xy += (*x - mean_x) * (*y - mean_y);
    }
    if !s_xx.is_finite() || s_xx <= 1e-12 {
        return Err(crate::errors::CcbError::InvalidRequest(
            "cross-sectional parity dispersion must be positive".into(),
        ));
    }
    let cross_sectional_parity_slope_beta = s_xy / s_xx;
    let par_100_standardized_premium_rate = mean_y - cross_sectional_parity_slope_beta * mean_x;
    let mean_clean_price_100 = mean_clean_price_100_sum / n;
    let mean_double_low_metric = mean_double_low_metric_sum / n;
    let defensive_near_bond_floor_fraction = defensive_count as f64 / n;
    let cb_vs_cgb10y_yield_spread_bps = 10_000.0 * (spec.median_cb_ytm - spec.cgb_10y_yield);
    let par_100_premium_historical_percentile = ((par_100_standardized_premium_rate
        - spec.historical_par_100_premium_min)
        / (spec.historical_par_100_premium_max - spec.historical_par_100_premium_min))
        .clamp(0.0, 1.0);
    let price_temperature = ((mean_clean_price_100 - 95.0) / 45.0).clamp(0.0, 1.0);
    let composite_valuation_temperature_score = 100.0
        * (0.55 * par_100_premium_historical_percentile
            + 0.30 * price_temperature
            + 0.15 * (1.0 - defensive_near_bond_floor_fraction));
    let recommended_allocation_overweight_signal =
        (1.0 - 2.0 * (composite_valuation_temperature_score / 100.0)).clamp(-1.0, 1.0);
    let report = CbMarketValuationBarometerReport {
        par_100_standardized_premium_rate,
        cross_sectional_parity_slope_beta,
        mean_clean_price_100,
        mean_double_low_metric,
        defensive_near_bond_floor_fraction,
        cb_vs_cgb10y_yield_spread_bps,
        par_100_premium_historical_percentile,
        composite_valuation_temperature_score,
        recommended_allocation_overweight_signal,
    };
    if [
        report.par_100_standardized_premium_rate,
        report.cross_sectional_parity_slope_beta,
        report.mean_clean_price_100,
        report.mean_double_low_metric,
        report.defensive_near_bond_floor_fraction,
        report.cb_vs_cgb10y_yield_spread_bps,
        report.par_100_premium_historical_percentile,
        report.composite_valuation_temperature_score,
        report.recommended_allocation_overweight_signal,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidRequest(
            "CB market valuation barometer result is non-finite".into(),
        ));
    }
    Ok(report)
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

/// Candidate inputs for the double-low, momentum, and positive-carry rotation
/// screen.  Prices are quoted per 100 par and returns/rates are decimal
/// ratios.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbDoubleLowMomentumBandCandidateSpec {
    pub bond_id: String,
    pub clean_price_100: f64,
    pub conversion_premium_ratio: f64,
    pub ytm_to_maturity_annualized: f64,
    pub underlying_20d_momentum_return: f64,
    pub is_credit_distress_flagged: bool,
    pub is_currently_held: bool,
}

/// Configuration for a deterministic double-low/momentum rotation and
/// stop-profit/stop-loss band analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbDoubleLowMomentumRotationSpec {
    pub candidates: Vec<CbDoubleLowMomentumBandCandidateSpec>,
    pub target_basket_size: usize,
    pub min_entry_ytm_floor: f64,
    pub max_entry_clean_price_100: f64,
    pub max_entry_double_low_score: f64,
    pub take_profit_price_threshold_100: f64,
    pub take_profit_double_low_threshold: f64,
    pub momentum_penalty_weight_100: f64,
    pub ytm_reward_weight_100: f64,
}

/// Per-candidate diagnostics emitted by the double-low/momentum rotation
/// engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbDoubleLowMomentumCandidateDiagnostic {
    pub bond_id: String,
    pub double_low_score: f64,
    pub composite_ranking_score: f64,
    pub passes_entry_filter: bool,
    pub triggers_take_profit_or_distress_exit: bool,
    pub selected_in_new_basket: bool,
}

/// Portfolio-level result for the double-low/momentum positive-carry screen.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbDoubleLowMomentumRotationReport {
    pub candidate_diagnostics: Vec<CbDoubleLowMomentumCandidateDiagnostic>,
    pub selected_bond_ids: Vec<String>,
    pub selected_basket_equal_weight: f64,
    pub selected_basket_avg_double_low_score: f64,
    pub selected_basket_avg_ytm: f64,
    pub selected_basket_avg_momentum_return: f64,
    pub rotation_exit_count: usize,
    pub rotation_new_entry_count: usize,
    pub one_way_turnover_ratio: f64,
}

/// Evaluate a deterministic double-low plus momentum and positive-carry
/// rotation basket, including stop-profit and distress exits for current
/// holdings.
pub fn evaluate_cb_double_low_momentum_positive_carry_rotation(
    spec: &CbDoubleLowMomentumRotationSpec,
) -> Result<CbDoubleLowMomentumRotationReport, crate::errors::CcbError> {
    if !(1..=128).contains(&spec.candidates.len()) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "candidates must contain between one and 128 rows".into(),
        ));
    }
    if !(1..=spec.candidates.len()).contains(&spec.target_basket_size) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "target_basket_size must be in 1..=candidates.len()".into(),
        ));
    }
    if !spec.min_entry_ytm_floor.is_finite()
        || !(-0.10..=0.20).contains(&spec.min_entry_ytm_floor)
        || !spec.max_entry_clean_price_100.is_finite()
        || !(80.0..=200.0).contains(&spec.max_entry_clean_price_100)
        || !spec.max_entry_double_low_score.is_finite()
        || !(100.0..=220.0).contains(&spec.max_entry_double_low_score)
        || !spec.take_profit_price_threshold_100.is_finite()
        || !(spec.max_entry_clean_price_100..=300.0).contains(&spec.take_profit_price_threshold_100)
        || !spec.take_profit_double_low_threshold.is_finite()
        || !(spec.max_entry_double_low_score..=350.0)
            .contains(&spec.take_profit_double_low_threshold)
        || !spec.momentum_penalty_weight_100.is_finite()
        || !(0.0..=100.0).contains(&spec.momentum_penalty_weight_100)
        || !spec.ytm_reward_weight_100.is_finite()
        || !(0.0..=200.0).contains(&spec.ytm_reward_weight_100)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "rotation thresholds and weights are outside their finite domains".into(),
        ));
    }

    for (index, candidate) in spec.candidates.iter().enumerate() {
        if candidate.bond_id.trim().is_empty() {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "bond_id values must be non-empty after trimming".into(),
            ));
        }
        if spec.candidates[..index]
            .iter()
            .any(|previous| previous.bond_id == candidate.bond_id)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "bond_id values must be unique".into(),
            ));
        }
        if !candidate.clean_price_100.is_finite()
            || !(40.0..=300.0).contains(&candidate.clean_price_100)
            || !candidate.conversion_premium_ratio.is_finite()
            || !(-0.30..=3.0).contains(&candidate.conversion_premium_ratio)
            || !candidate.ytm_to_maturity_annualized.is_finite()
            || !(-0.20..=0.50).contains(&candidate.ytm_to_maturity_annualized)
            || !candidate.underlying_20d_momentum_return.is_finite()
            || !(-0.80..=2.0).contains(&candidate.underlying_20d_momentum_return)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "candidate prices, premiums, carry, and momentum are outside their domains".into(),
            ));
        }
    }

    let mut double_low_scores = Vec::with_capacity(spec.candidates.len());
    let mut composite_scores = Vec::with_capacity(spec.candidates.len());
    let mut passes_entry_filter = Vec::with_capacity(spec.candidates.len());
    let mut triggers_exit = Vec::with_capacity(spec.candidates.len());
    for candidate in &spec.candidates {
        let double_low_score =
            candidate.clean_price_100 + 100.0 * candidate.conversion_premium_ratio;
        let composite_ranking_score = double_low_score
            - spec.momentum_penalty_weight_100 * candidate.underlying_20d_momentum_return
            - spec.ytm_reward_weight_100 * candidate.ytm_to_maturity_annualized;
        let passes_entry = !candidate.is_credit_distress_flagged
            && candidate.ytm_to_maturity_annualized >= spec.min_entry_ytm_floor
            && candidate.clean_price_100 <= spec.max_entry_clean_price_100
            && double_low_score <= spec.max_entry_double_low_score;
        let exits = candidate.is_currently_held
            && (candidate.is_credit_distress_flagged
                || candidate.clean_price_100 >= spec.take_profit_price_threshold_100
                || double_low_score >= spec.take_profit_double_low_threshold);
        if !double_low_score.is_finite() || !composite_ranking_score.is_finite() {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "candidate ranking scores must remain finite".into(),
            ));
        }
        double_low_scores.push(double_low_score);
        composite_scores.push(composite_ranking_score);
        passes_entry_filter.push(passes_entry);
        triggers_exit.push(exits);
    }

    let mut eligible_indices = (0..spec.candidates.len())
        .filter(|index| passes_entry_filter[*index] && !triggers_exit[*index])
        .collect::<Vec<_>>();
    eligible_indices.sort_by(|left, right| {
        composite_scores[*left]
            .partial_cmp(&composite_scores[*right])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                spec.candidates[*left]
                    .bond_id
                    .cmp(&spec.candidates[*right].bond_id)
            })
    });
    let selected_indices = eligible_indices
        .into_iter()
        .take(spec.target_basket_size)
        .collect::<Vec<_>>();
    if selected_indices.is_empty() {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "no eligible candidates pass the double-low + positive-carry filter".into(),
        ));
    }
    let mut selected_flags = vec![false; spec.candidates.len()];
    for index in &selected_indices {
        selected_flags[*index] = true;
    }

    let selected_bond_ids = selected_indices
        .iter()
        .map(|index| spec.candidates[*index].bond_id.clone())
        .collect::<Vec<_>>();
    let selected_count = selected_indices.len() as f64;
    let selected_basket_equal_weight = 1.0 / selected_count;
    let selected_basket_avg_double_low_score = selected_indices
        .iter()
        .map(|index| double_low_scores[*index])
        .sum::<f64>()
        / selected_count;
    let selected_basket_avg_ytm = selected_indices
        .iter()
        .map(|index| spec.candidates[*index].ytm_to_maturity_annualized)
        .sum::<f64>()
        / selected_count;
    let selected_basket_avg_momentum_return = selected_indices
        .iter()
        .map(|index| spec.candidates[*index].underlying_20d_momentum_return)
        .sum::<f64>()
        / selected_count;
    let rotation_exit_count = spec
        .candidates
        .iter()
        .enumerate()
        .filter(|(index, candidate)| candidate.is_currently_held && !selected_flags[*index])
        .count();
    let rotation_new_entry_count = spec
        .candidates
        .iter()
        .enumerate()
        .filter(|(index, candidate)| !candidate.is_currently_held && selected_flags[*index])
        .count();
    let prev_held_count = spec
        .candidates
        .iter()
        .filter(|candidate| candidate.is_currently_held)
        .count();
    let one_way_turnover_ratio = if prev_held_count == 0 {
        1.0
    } else {
        let prev_weight = 1.0 / prev_held_count as f64;
        0.5 * spec
            .candidates
            .iter()
            .enumerate()
            .map(|(index, candidate)| {
                let old_weight = if candidate.is_currently_held {
                    prev_weight
                } else {
                    0.0
                };
                let new_weight = if selected_flags[index] {
                    selected_basket_equal_weight
                } else {
                    0.0
                };
                (new_weight - old_weight).abs()
            })
            .sum::<f64>()
    };

    let candidate_diagnostics = spec
        .candidates
        .iter()
        .enumerate()
        .map(
            |(index, candidate)| CbDoubleLowMomentumCandidateDiagnostic {
                bond_id: candidate.bond_id.clone(),
                double_low_score: double_low_scores[index],
                composite_ranking_score: composite_scores[index],
                passes_entry_filter: passes_entry_filter[index],
                triggers_take_profit_or_distress_exit: triggers_exit[index],
                selected_in_new_basket: selected_flags[index],
            },
        )
        .collect::<Vec<_>>();
    if ![
        selected_basket_equal_weight,
        selected_basket_avg_double_low_score,
        selected_basket_avg_ytm,
        selected_basket_avg_momentum_return,
        one_way_turnover_ratio,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "double-low momentum rotation result is non-finite".into(),
        ));
    }
    Ok(CbDoubleLowMomentumRotationReport {
        candidate_diagnostics,
        selected_bond_ids,
        selected_basket_equal_weight,
        selected_basket_avg_double_low_score,
        selected_basket_avg_ytm,
        selected_basket_avg_momentum_return,
        rotation_exit_count,
        rotation_new_entry_count,
        one_way_turnover_ratio,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBarbellSleeveSpec {
    pub clean_price_100: f64,
    pub pure_bond_floor_100: f64,
    pub ytm_to_maturity_annualized: f64,
    pub equity_delta_ratio: f64,
    pub equity_gamma_100_per_10pct_move: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBarbellPortfolioAllocationSpec {
    pub defensive_debt_sleeve: CbBarbellSleeveSpec,
    pub offensive_equity_sleeve: CbBarbellSleeveSpec,
    pub equity_bear_shock_return: f64,
    pub equity_bull_rally_return: f64,
    pub holding_horizon_years: f64,
    pub max_acceptable_portfolio_drawdown_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBarbellPortfolioAllocationReport {
    pub defensive_sleeve_bear_drawdown_ratio: f64,
    pub offensive_sleeve_bear_drawdown_ratio: f64,
    pub defensive_sleeve_bull_return: f64,
    pub offensive_sleeve_bull_return: f64,
    pub defensive_sleeve_weight: f64,
    pub offensive_sleeve_weight: f64,
    pub portfolio_weighted_delta: f64,
    pub portfolio_weighted_ytm: f64,
    pub portfolio_expected_bull_return: f64,
    pub portfolio_expected_bear_drawdown_ratio: f64,
    pub upside_capture_ratio: f64,
    pub downside_capture_ratio: f64,
    pub asymmetry_convexity_spread: f64,
}

pub fn evaluate_cb_barbell_defensive_offensive_allocation(
    spec: &CbBarbellPortfolioAllocationSpec,
) -> Result<CbBarbellPortfolioAllocationReport, crate::errors::CcbError> {
    let valid_sleeve = |sleeve: &CbBarbellSleeveSpec| {
        sleeve.clean_price_100.is_finite()
            && (70.0..=250.0).contains(&sleeve.clean_price_100)
            && sleeve.pure_bond_floor_100.is_finite()
            && (60.0..=sleeve.clean_price_100).contains(&sleeve.pure_bond_floor_100)
            && sleeve.ytm_to_maturity_annualized.is_finite()
            && (-0.15..=0.25).contains(&sleeve.ytm_to_maturity_annualized)
            && sleeve.equity_delta_ratio.is_finite()
            && (0.0..=1.0).contains(&sleeve.equity_delta_ratio)
            && sleeve.equity_gamma_100_per_10pct_move.is_finite()
            && (0.0..=20.0).contains(&sleeve.equity_gamma_100_per_10pct_move)
    };
    if !valid_sleeve(&spec.defensive_debt_sleeve)
        || !valid_sleeve(&spec.offensive_equity_sleeve)
        || spec.offensive_equity_sleeve.equity_delta_ratio
            <= spec.defensive_debt_sleeve.equity_delta_ratio
        || !spec.equity_bear_shock_return.is_finite()
        || !(-0.60..=-0.05).contains(&spec.equity_bear_shock_return)
        || !spec.equity_bull_rally_return.is_finite()
        || !(0.05..=1.00).contains(&spec.equity_bull_rally_return)
        || !spec.holding_horizon_years.is_finite()
        || !(0.0..=5.0).contains(&spec.holding_horizon_years)
        || spec.holding_horizon_years <= 0.0
        || !spec.max_acceptable_portfolio_drawdown_ratio.is_finite()
        || !(0.0..=0.40).contains(&spec.max_acceptable_portfolio_drawdown_ratio)
        || spec.max_acceptable_portfolio_drawdown_ratio <= 0.0
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB barbell allocation inputs violate their finite domains".into(),
        ));
    }

    let sleeve_outcomes = |sleeve: &CbBarbellSleeveSpec| {
        let positive_carry =
            sleeve.ytm_to_maturity_annualized.max(0.0) * spec.holding_horizon_years;
        let floor_loss_cap_ratio =
            (sleeve.clean_price_100 - sleeve.pure_bond_floor_100) / sleeve.clean_price_100;
        let bear_scale = spec.equity_bear_shock_return / 0.10;
        let raw_bear_return = positive_carry
            + sleeve.equity_delta_ratio * spec.equity_bear_shock_return
            + 0.5
                * (sleeve.equity_gamma_100_per_10pct_move / sleeve.clean_price_100)
                * bear_scale
                * bear_scale;
        let floored_bear_return = raw_bear_return.max(-floor_loss_cap_ratio + positive_carry);
        let bear_drawdown_ratio = (-floored_bear_return).max(0.0);
        let bull_scale = spec.equity_bull_rally_return / 0.10;
        let bull_return = positive_carry
            + sleeve.equity_delta_ratio * spec.equity_bull_rally_return
            + 0.5
                * (sleeve.equity_gamma_100_per_10pct_move / sleeve.clean_price_100)
                * bull_scale
                * bull_scale;
        (bear_drawdown_ratio, bull_return)
    };
    let (defensive_sleeve_bear_drawdown_ratio, defensive_sleeve_bull_return) =
        sleeve_outcomes(&spec.defensive_debt_sleeve);
    let (offensive_sleeve_bear_drawdown_ratio, offensive_sleeve_bull_return) =
        sleeve_outcomes(&spec.offensive_equity_sleeve);

    let offensive_sleeve_weight = if offensive_sleeve_bear_drawdown_ratio
        <= spec.max_acceptable_portfolio_drawdown_ratio
    {
        1.0
    } else if defensive_sleeve_bear_drawdown_ratio >= spec.max_acceptable_portfolio_drawdown_ratio
        || offensive_sleeve_bear_drawdown_ratio <= defensive_sleeve_bear_drawdown_ratio
    {
        0.0
    } else {
        ((spec.max_acceptable_portfolio_drawdown_ratio - defensive_sleeve_bear_drawdown_ratio)
            / (offensive_sleeve_bear_drawdown_ratio - defensive_sleeve_bear_drawdown_ratio))
            .clamp(0.0, 1.0)
    };
    let defensive_sleeve_weight = 1.0 - offensive_sleeve_weight;
    let portfolio_weighted_delta = defensive_sleeve_weight
        * spec.defensive_debt_sleeve.equity_delta_ratio
        + offensive_sleeve_weight * spec.offensive_equity_sleeve.equity_delta_ratio;
    let portfolio_weighted_ytm = defensive_sleeve_weight
        * spec.defensive_debt_sleeve.ytm_to_maturity_annualized
        + offensive_sleeve_weight * spec.offensive_equity_sleeve.ytm_to_maturity_annualized;
    let portfolio_expected_bull_return = defensive_sleeve_weight * defensive_sleeve_bull_return
        + offensive_sleeve_weight * offensive_sleeve_bull_return;
    let portfolio_expected_bear_drawdown_ratio = defensive_sleeve_weight
        * defensive_sleeve_bear_drawdown_ratio
        + offensive_sleeve_weight * offensive_sleeve_bear_drawdown_ratio;
    let upside_capture_ratio = portfolio_expected_bull_return / spec.equity_bull_rally_return;
    let downside_capture_ratio =
        portfolio_expected_bear_drawdown_ratio / (-spec.equity_bear_shock_return);
    let asymmetry_convexity_spread = upside_capture_ratio - downside_capture_ratio;

    let report = CbBarbellPortfolioAllocationReport {
        defensive_sleeve_bear_drawdown_ratio,
        offensive_sleeve_bear_drawdown_ratio,
        defensive_sleeve_bull_return,
        offensive_sleeve_bull_return,
        defensive_sleeve_weight,
        offensive_sleeve_weight,
        portfolio_weighted_delta,
        portfolio_weighted_ytm,
        portfolio_expected_bull_return,
        portfolio_expected_bear_drawdown_ratio,
        upside_capture_ratio,
        downside_capture_ratio,
        asymmetry_convexity_spread,
    };
    if [
        report.defensive_sleeve_bear_drawdown_ratio,
        report.offensive_sleeve_bear_drawdown_ratio,
        report.defensive_sleeve_bull_return,
        report.offensive_sleeve_bull_return,
        report.defensive_sleeve_weight,
        report.offensive_sleeve_weight,
        report.portfolio_weighted_delta,
        report.portfolio_weighted_ytm,
        report.portfolio_expected_bull_return,
        report.portfolio_expected_bear_drawdown_ratio,
        report.upside_capture_ratio,
        report.downside_capture_ratio,
        report.asymmetry_convexity_spread,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB barbell allocation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbSectorCreditCappedCandidateSpec {
    pub bond_id: String,
    pub sector_code: String,
    pub is_sub_aa_low_rating_tier: bool,
    pub alpha_ranking_score: f64,
    pub expected_annualized_return: f64,
    pub clean_price_100: f64,
    pub conversion_premium_ratio: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbSectorCreditCappedPortfolioSpec {
    pub candidates: Vec<CbSectorCreditCappedCandidateSpec>,
    pub max_single_bond_weight: f64,
    pub max_single_sector_weight: f64,
    pub max_sub_aa_total_weight: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbSectorCreditAllocatedRow {
    pub bond_id: String,
    pub sector_code: String,
    pub unconstrained_weight: f64,
    pub capped_weight: f64,
    pub double_low_score: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CbSectorCreditCappedPortfolioReport {
    pub allocations: Vec<CbSectorCreditAllocatedRow>,
    pub active_holdings_count: usize,
    pub unconstrained_sector_hhi: f64,
    pub capped_portfolio_sector_hhi: f64,
    pub max_realized_sector_weight: f64,
    pub capped_sub_aa_total_weight: f64,
    pub portfolio_weighted_expected_return: f64,
    pub portfolio_weighted_double_low_score: f64,
}

pub fn evaluate_cb_sector_and_credit_capped_portfolio_allocation(
    spec: &CbSectorCreditCappedPortfolioSpec,
) -> Result<CbSectorCreditCappedPortfolioReport, crate::errors::CcbError> {
    if !(2..=64).contains(&spec.candidates.len()) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "candidates must contain between two and 64 rows".into(),
        ));
    }
    if !spec.max_single_bond_weight.is_finite()
        || !(0.0..=0.50).contains(&spec.max_single_bond_weight)
        || spec.max_single_bond_weight <= 0.0
        || !spec.max_single_sector_weight.is_finite()
        || !(spec.max_single_bond_weight..=1.0).contains(&spec.max_single_sector_weight)
        || !spec.max_sub_aa_total_weight.is_finite()
        || !(0.0..=1.0).contains(&spec.max_sub_aa_total_weight)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "sector, single-bond, and rating caps are outside their finite domains".into(),
        ));
    }
    for (index, candidate) in spec.candidates.iter().enumerate() {
        if candidate.bond_id.trim().is_empty() || candidate.sector_code.trim().is_empty() {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "bond_id and sector_code must be non-empty after trimming".into(),
            ));
        }
        if spec.candidates[..index]
            .iter()
            .any(|previous| previous.bond_id.trim() == candidate.bond_id.trim())
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "bond_id values must be unique".into(),
            ));
        }
        if !candidate.alpha_ranking_score.is_finite()
            || !(-100.0..=500.0).contains(&candidate.alpha_ranking_score)
            || !candidate.expected_annualized_return.is_finite()
            || !(-0.30..=0.80).contains(&candidate.expected_annualized_return)
            || !candidate.clean_price_100.is_finite()
            || !(60.0..=250.0).contains(&candidate.clean_price_100)
            || !candidate.conversion_premium_ratio.is_finite()
            || !(-0.20..=2.0).contains(&candidate.conversion_premium_ratio)
        {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "candidate alpha, return, price, and premium fields are outside their domains"
                    .into(),
            ));
        }
    }
    if spec.candidates.len() as f64 * spec.max_single_bond_weight < 1.0 - 1e-9 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "single-bond cap is too tight to allocate 100% portfolio weight".into(),
        ));
    }

    let mut sorted_indices = (0..spec.candidates.len()).collect::<Vec<_>>();
    sorted_indices.sort_by(|left, right| {
        spec.candidates[*right]
            .alpha_ranking_score
            .partial_cmp(&spec.candidates[*left].alpha_ranking_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| {
                spec.candidates[*left]
                    .bond_id
                    .cmp(&spec.candidates[*right].bond_id)
            })
    });

    let mut unconstrained_weights = vec![0.0; spec.candidates.len()];
    let mut unconstrained_remaining: f64 = 1.0;
    for index in &sorted_indices {
        if unconstrained_remaining <= 1e-12 {
            break;
        }
        let weight = unconstrained_remaining.min(spec.max_single_bond_weight);
        unconstrained_weights[*index] = weight;
        unconstrained_remaining -= weight;
    }

    let mut capped_weights = vec![0.0; spec.candidates.len()];
    let mut sector_weights: Vec<(String, f64)> = Vec::new();
    let mut capped_sub_aa_total_weight = 0.0;
    let mut rem_total: f64 = 1.0;
    for index in &sorted_indices {
        if rem_total <= 1e-12 {
            rem_total = 0.0;
            break;
        }
        let candidate = &spec.candidates[*index];
        let mut current_sector_weight = 0.0;
        for (sector_code, sector_weight) in &sector_weights {
            if sector_code == &candidate.sector_code {
                current_sector_weight = *sector_weight;
                break;
            }
        }
        let sector_room = (spec.max_single_sector_weight - current_sector_weight).max(0.0);
        let rating_room = if candidate.is_sub_aa_low_rating_tier {
            (spec.max_sub_aa_total_weight - capped_sub_aa_total_weight).max(0.0)
        } else {
            1.0
        };
        let weight = rem_total
            .min(spec.max_single_bond_weight)
            .min(sector_room)
            .min(rating_room);
        if weight <= 0.0 {
            continue;
        }
        capped_weights[*index] = weight;
        rem_total -= weight;
        if let Some((_, sector_weight)) = sector_weights
            .iter_mut()
            .find(|(sector_code, _)| sector_code == &candidate.sector_code)
        {
            *sector_weight += weight;
        } else {
            sector_weights.push((candidate.sector_code.clone(), weight));
        }
        if candidate.is_sub_aa_low_rating_tier {
            capped_sub_aa_total_weight += weight;
        }
    }
    if rem_total > 1e-9 {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "sector, rating, and single-bond caps are too tight to allocate 100% portfolio weight"
                .into(),
        ));
    }

    let mut unconstrained_sector_weights: Vec<(String, f64)> = Vec::new();
    for (index, candidate) in spec.candidates.iter().enumerate() {
        if let Some((_, sector_weight)) = unconstrained_sector_weights
            .iter_mut()
            .find(|(sector_code, _)| sector_code == &candidate.sector_code)
        {
            *sector_weight += unconstrained_weights[index];
        } else {
            unconstrained_sector_weights
                .push((candidate.sector_code.clone(), unconstrained_weights[index]));
        }
    }
    let unconstrained_sector_hhi = unconstrained_sector_weights
        .iter()
        .map(|(_, weight)| weight * weight)
        .sum::<f64>();
    let capped_portfolio_sector_hhi = sector_weights
        .iter()
        .map(|(_, weight)| weight * weight)
        .sum::<f64>();
    let max_realized_sector_weight = sector_weights
        .iter()
        .map(|(_, weight)| *weight)
        .fold(0.0, f64::max);
    let active_holdings_count = capped_weights
        .iter()
        .filter(|weight| **weight > 0.0)
        .count();
    let portfolio_weighted_expected_return = spec
        .candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| capped_weights[index] * candidate.expected_annualized_return)
        .sum::<f64>();
    let portfolio_weighted_double_low_score = spec
        .candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| {
            let double_low_score =
                candidate.clean_price_100 + 100.0 * candidate.conversion_premium_ratio;
            capped_weights[index] * double_low_score
        })
        .sum::<f64>();
    let allocations = spec
        .candidates
        .iter()
        .enumerate()
        .map(|(index, candidate)| CbSectorCreditAllocatedRow {
            bond_id: candidate.bond_id.clone(),
            sector_code: candidate.sector_code.clone(),
            unconstrained_weight: unconstrained_weights[index],
            capped_weight: capped_weights[index],
            double_low_score: candidate.clean_price_100
                + 100.0 * candidate.conversion_premium_ratio,
        })
        .collect::<Vec<_>>();
    let report = CbSectorCreditCappedPortfolioReport {
        allocations,
        active_holdings_count,
        unconstrained_sector_hhi,
        capped_portfolio_sector_hhi,
        max_realized_sector_weight,
        capped_sub_aa_total_weight,
        portfolio_weighted_expected_return,
        portfolio_weighted_double_low_score,
    };
    if [
        report.unconstrained_sector_hhi,
        report.capped_portfolio_sector_hhi,
        report.max_realized_sector_weight,
        report.capped_sub_aa_total_weight,
        report.portfolio_weighted_expected_return,
        report.portfolio_weighted_double_low_score,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "sector and credit capped allocation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFixedIncomePlusFundAttributionSpec {
    pub straight_bond_portfolio_weight: f64,
    pub cb_portfolio_weight: f64,
    pub direct_equity_portfolio_weight: f64,
    pub leverage_repo_multiplier: f64,
    pub straight_bond_modified_duration_years: f64,
    pub cb_effective_rate_duration_years: f64,
    pub cb_effective_credit_spread_duration_years: f64,
    pub cb_average_equity_delta: f64,
    pub cb_average_equity_gamma_100: f64,
    pub direct_equity_beta: f64,
    pub scenario_equity_index_return: f64,
    pub scenario_interest_rate_shift_bps: f64,
    pub scenario_credit_spread_shift_bps: f64,
    pub mandate_max_look_through_equity_beta_weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFixedIncomePlusFundAttributionReport {
    pub fund_effective_rate_duration_years: f64,
    pub fund_effective_credit_spread_duration_years: f64,
    pub look_through_cb_equity_weight: f64,
    pub look_through_total_equity_beta_weight: f64,
    pub rate_shock_return_contribution: f64,
    pub credit_spread_shock_return_contribution: f64,
    pub equity_delta_return_contribution: f64,
    pub cb_gamma_convexity_return_contribution: f64,
    pub total_scenario_nav_return: f64,
    pub is_within_mandate_equity_beta_cap: bool,
}

pub fn evaluate_cb_fixed_income_plus_fund_look_through_attribution(
    spec: &CbFixedIncomePlusFundAttributionSpec,
) -> Result<CbFixedIncomePlusFundAttributionReport, crate::errors::CcbError> {
    let total_gross_weight = spec.straight_bond_portfolio_weight
        + spec.cb_portfolio_weight
        + spec.direct_equity_portfolio_weight;
    let valid = spec.straight_bond_portfolio_weight.is_finite()
        && (0.0..=1.40).contains(&spec.straight_bond_portfolio_weight)
        && spec.cb_portfolio_weight.is_finite()
        && (0.0..=1.0).contains(&spec.cb_portfolio_weight)
        && spec.direct_equity_portfolio_weight.is_finite()
        && (0.0..=0.40).contains(&spec.direct_equity_portfolio_weight)
        && spec.leverage_repo_multiplier.is_finite()
        && (1.0..=1.40).contains(&spec.leverage_repo_multiplier)
        && total_gross_weight.is_finite()
        && total_gross_weight > 0.50
        && total_gross_weight <= spec.leverage_repo_multiplier + 1e-9
        && spec.straight_bond_modified_duration_years.is_finite()
        && (0.1..=10.0).contains(&spec.straight_bond_modified_duration_years)
        && spec.cb_effective_rate_duration_years.is_finite()
        && (-2.0..=6.0).contains(&spec.cb_effective_rate_duration_years)
        && spec.cb_effective_credit_spread_duration_years.is_finite()
        && (0.1..=6.0).contains(&spec.cb_effective_credit_spread_duration_years)
        && spec.cb_average_equity_delta.is_finite()
        && (0.0..=1.0).contains(&spec.cb_average_equity_delta)
        && spec.cb_average_equity_gamma_100.is_finite()
        && (0.0..=5.0).contains(&spec.cb_average_equity_gamma_100)
        && spec.direct_equity_beta.is_finite()
        && (0.2..=2.0).contains(&spec.direct_equity_beta)
        && spec.scenario_equity_index_return.is_finite()
        && (-0.30..=0.30).contains(&spec.scenario_equity_index_return)
        && spec.scenario_interest_rate_shift_bps.is_finite()
        && (-200.0..=200.0).contains(&spec.scenario_interest_rate_shift_bps)
        && spec.scenario_credit_spread_shift_bps.is_finite()
        && (-200.0..=300.0).contains(&spec.scenario_credit_spread_shift_bps)
        && spec.mandate_max_look_through_equity_beta_weight.is_finite()
        && (0.05..=1.0).contains(&spec.mandate_max_look_through_equity_beta_weight);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "fixed-income-plus fund attribution fields are outside their finite domains".into(),
        ));
    }

    let fund_effective_rate_duration_years = spec.straight_bond_portfolio_weight
        * spec.straight_bond_modified_duration_years
        + spec.cb_portfolio_weight * spec.cb_effective_rate_duration_years;
    let fund_effective_credit_spread_duration_years = spec.straight_bond_portfolio_weight
        * spec.straight_bond_modified_duration_years
        + spec.cb_portfolio_weight * spec.cb_effective_credit_spread_duration_years;
    let look_through_cb_equity_weight = spec.cb_portfolio_weight * spec.cb_average_equity_delta;
    let look_through_total_equity_beta_weight = spec.direct_equity_portfolio_weight
        * spec.direct_equity_beta
        + look_through_cb_equity_weight;
    let rate_shock_return_contribution =
        -fund_effective_rate_duration_years * (spec.scenario_interest_rate_shift_bps * 1e-4);
    let credit_spread_shock_return_contribution = -fund_effective_credit_spread_duration_years
        * (spec.scenario_credit_spread_shift_bps * 1e-4);
    let equity_delta_return_contribution =
        look_through_total_equity_beta_weight * spec.scenario_equity_index_return;
    let cb_gamma_convexity_return_contribution = 0.5
        * spec.cb_portfolio_weight
        * spec.cb_average_equity_gamma_100
        * spec.scenario_equity_index_return.powi(2);
    let total_scenario_nav_return = rate_shock_return_contribution
        + credit_spread_shock_return_contribution
        + equity_delta_return_contribution
        + cb_gamma_convexity_return_contribution;
    let is_within_mandate_equity_beta_cap =
        look_through_total_equity_beta_weight <= spec.mandate_max_look_through_equity_beta_weight;
    let report = CbFixedIncomePlusFundAttributionReport {
        fund_effective_rate_duration_years,
        fund_effective_credit_spread_duration_years,
        look_through_cb_equity_weight,
        look_through_total_equity_beta_weight,
        rate_shock_return_contribution,
        credit_spread_shock_return_contribution,
        equity_delta_return_contribution,
        cb_gamma_convexity_return_contribution,
        total_scenario_nav_return,
        is_within_mandate_equity_beta_cap,
    };
    if [
        report.fund_effective_rate_duration_years,
        report.fund_effective_credit_spread_duration_years,
        report.look_through_cb_equity_weight,
        report.look_through_total_equity_beta_weight,
        report.rate_shock_return_contribution,
        report.credit_spread_shock_return_contribution,
        report.equity_delta_return_contribution,
        report.cb_gamma_convexity_return_contribution,
        report.total_scenario_nav_return,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "fixed-income-plus fund attribution result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarketValuationThermometerSpec {
    pub market_median_cb_price_per_100: f64,
    pub standardized_100_parity_premium_ratio: f64,
    pub market_average_double_low_score: f64,
    pub below_par_or_bond_floor_breadth_ratio: f64,
    pub ten_year_treasury_yield_rate: f64,
    pub min_target_cb_allocation_weight: f64,
    pub max_target_cb_allocation_weight: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMarketValuationThermometerReport {
    pub price_percentile_heat_score: f64,
    pub standardized_premium_heat_score: f64,
    pub double_low_heat_score: f64,
    pub sub_par_breadth_heat_score: f64,
    pub composite_valuation_heat_index_0_to_100: f64,
    pub bond_yield_opportunity_cost_adjusted_attractiveness: f64,
    pub recommended_cb_portfolio_weight: f64,
    pub valuation_regime_code: u8,
}

pub fn evaluate_cb_market_valuation_regime_thermometer_and_target_weight(
    spec: &CbMarketValuationThermometerSpec,
) -> Result<CbMarketValuationThermometerReport, crate::errors::CcbError> {
    let finite_inputs = [
        spec.market_median_cb_price_per_100,
        spec.standardized_100_parity_premium_ratio,
        spec.market_average_double_low_score,
        spec.below_par_or_bond_floor_breadth_ratio,
        spec.ten_year_treasury_yield_rate,
        spec.min_target_cb_allocation_weight,
        spec.max_target_cb_allocation_weight,
    ];
    if !all_finite(&finite_inputs)
        || !(85.0..=165.0).contains(&spec.market_median_cb_price_per_100)
        || !(0.0..=0.60).contains(&spec.standardized_100_parity_premium_ratio)
        || !(100.0..=180.0).contains(&spec.market_average_double_low_score)
        || !(0.0..=0.80).contains(&spec.below_par_or_bond_floor_breadth_ratio)
        || !(0.01..=0.06).contains(&spec.ten_year_treasury_yield_rate)
        || !(0.0..=1.0).contains(&spec.min_target_cb_allocation_weight)
        || !(0.0..=1.0).contains(&spec.max_target_cb_allocation_weight)
        || spec.min_target_cb_allocation_weight >= spec.max_target_cb_allocation_weight
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB valuation thermometer inputs are outside the finite domain".into(),
        ));
    }

    let price_percentile_heat_score =
        (((spec.market_median_cb_price_per_100 - 100.0) / 35.0) * 100.0).clamp(0.0, 100.0);
    let standardized_premium_heat_score =
        (((spec.standardized_100_parity_premium_ratio - 0.10) / 0.25) * 100.0).clamp(0.0, 100.0);
    let double_low_heat_score =
        (((spec.market_average_double_low_score - 115.0) / 25.0) * 100.0).clamp(0.0, 100.0);
    let sub_par_breadth_heat_score =
        ((1.0 - (spec.below_par_or_bond_floor_breadth_ratio / 0.30)) * 100.0).clamp(0.0, 100.0);
    let composite_valuation_heat_index_0_to_100 = 0.25 * price_percentile_heat_score
        + 0.30 * standardized_premium_heat_score
        + 0.25 * double_low_heat_score
        + 0.20 * sub_par_breadth_heat_score;
    let low_rate_tailwind = ((0.03 - spec.ten_year_treasury_yield_rate) * 500.0).clamp(-10.0, 10.0);
    let bond_yield_opportunity_cost_adjusted_attractiveness =
        (100.0 - composite_valuation_heat_index_0_to_100 + low_rate_tailwind).clamp(0.0, 100.0);
    let recommended_cb_portfolio_weight = spec.min_target_cb_allocation_weight
        + (spec.max_target_cb_allocation_weight - spec.min_target_cb_allocation_weight)
            * (bond_yield_opportunity_cost_adjusted_attractiveness / 100.0);
    let valuation_regime_code = if composite_valuation_heat_index_0_to_100 <= 30.0 {
        1
    } else if composite_valuation_heat_index_0_to_100 <= 70.0 {
        2
    } else {
        3
    };

    let report = CbMarketValuationThermometerReport {
        price_percentile_heat_score,
        standardized_premium_heat_score,
        double_low_heat_score,
        sub_par_breadth_heat_score,
        composite_valuation_heat_index_0_to_100,
        bond_yield_opportunity_cost_adjusted_attractiveness,
        recommended_cb_portfolio_weight,
        valuation_regime_code,
    };
    let report_values = [
        report.price_percentile_heat_score,
        report.standardized_premium_heat_score,
        report.double_low_heat_score,
        report.sub_par_breadth_heat_score,
        report.composite_valuation_heat_index_0_to_100,
        report.bond_yield_opportunity_cost_adjusted_attractiveness,
        report.recommended_cb_portfolio_weight,
    ];
    if !all_finite(&report_values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB valuation thermometer result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMultiFactorAlphaModelSpec {
    pub valuation_cheapness_zscore: f64,
    pub stock_momentum_elasticity_zscore: f64,
    pub institutional_holding_increment_zscore: f64,
    pub fundamental_earnings_growth_zscore: f64,
    pub clause_and_credit_safety_zscore: f64,
    pub factor_weights: [f64; 5],
    pub cross_sectional_rank_ic: f64,
    pub effective_independent_bets_breadth: f64,
    pub portfolio_transfer_coefficient: f64,
    pub benchmark_tracking_error_annual_vol: f64,
    pub annual_turnover_multiple: f64,
    pub one_way_transaction_cost_bps: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMultiFactorAlphaModelReport {
    pub composite_multi_factor_zscore: f64,
    pub grinold_kahn_ex_ante_information_ratio: f64,
    pub expected_gross_active_annual_return_rate: f64,
    pub annual_turnover_transaction_cost_drag_rate: f64,
    pub expected_net_active_annual_return_rate: f64,
    pub net_information_ratio: f64,
    pub is_top_decile_overweight_candidate: bool,
}

pub fn evaluate_cb_quantitative_multi_factor_alpha_and_fundamental_law(
    spec: &CbMultiFactorAlphaModelSpec,
) -> Result<CbMultiFactorAlphaModelReport, crate::errors::CcbError> {
    let z = [
        spec.valuation_cheapness_zscore,
        spec.stock_momentum_elasticity_zscore,
        spec.institutional_holding_increment_zscore,
        spec.fundamental_earnings_growth_zscore,
        spec.clause_and_credit_safety_zscore,
    ];
    let zscores_valid = z
        .iter()
        .all(|value| value.is_finite() && (-4.0..=4.0).contains(value));
    let weights_valid = spec
        .factor_weights
        .iter()
        .all(|value| value.is_finite() && (0.0..=1.0).contains(value))
        && (spec.factor_weights.iter().sum::<f64>() - 1.0).abs() <= 1e-6;
    let valid = zscores_valid
        && weights_valid
        && spec.cross_sectional_rank_ic.is_finite()
        && (0.01..=0.35).contains(&spec.cross_sectional_rank_ic)
        && spec.effective_independent_bets_breadth.is_finite()
        && (10.0..=2_000.0).contains(&spec.effective_independent_bets_breadth)
        && spec.portfolio_transfer_coefficient.is_finite()
        && (0.10..=1.0).contains(&spec.portfolio_transfer_coefficient)
        && spec.benchmark_tracking_error_annual_vol.is_finite()
        && (0.01..=0.25).contains(&spec.benchmark_tracking_error_annual_vol)
        && spec.annual_turnover_multiple.is_finite()
        && (0.5..=30.0).contains(&spec.annual_turnover_multiple)
        && spec.one_way_transaction_cost_bps.is_finite()
        && (1.0..=50.0).contains(&spec.one_way_transaction_cost_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB multi-factor alpha model input is invalid".into(),
        ));
    }

    let composite_multi_factor_zscore = z
        .iter()
        .zip(spec.factor_weights.iter())
        .map(|(zi, wi)| zi * wi)
        .sum::<f64>();
    let grinold_kahn_ex_ante_information_ratio = spec.cross_sectional_rank_ic
        * spec.effective_independent_bets_breadth.sqrt()
        * spec.portfolio_transfer_coefficient;
    let expected_gross_active_annual_return_rate =
        grinold_kahn_ex_ante_information_ratio * spec.benchmark_tracking_error_annual_vol;
    let annual_turnover_transaction_cost_drag_rate =
        2.0 * spec.annual_turnover_multiple * (spec.one_way_transaction_cost_bps * 1e-4);
    let expected_net_active_annual_return_rate =
        expected_gross_active_annual_return_rate - annual_turnover_transaction_cost_drag_rate;
    let net_information_ratio =
        expected_net_active_annual_return_rate / spec.benchmark_tracking_error_annual_vol;
    let is_top_decile_overweight_candidate =
        composite_multi_factor_zscore >= 1.28155 && expected_net_active_annual_return_rate > 0.0;

    let report = CbMultiFactorAlphaModelReport {
        composite_multi_factor_zscore,
        grinold_kahn_ex_ante_information_ratio,
        expected_gross_active_annual_return_rate,
        annual_turnover_transaction_cost_drag_rate,
        expected_net_active_annual_return_rate,
        net_information_ratio,
        is_top_decile_overweight_candidate,
    };
    let numeric_fields = [
        report.composite_multi_factor_zscore,
        report.grinold_kahn_ex_ante_information_ratio,
        report.expected_gross_active_annual_return_rate,
        report.annual_turnover_transaction_cost_drag_rate,
        report.expected_net_active_annual_return_rate,
        report.net_information_ratio,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB multi-factor alpha model result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSectorMomentumRotationSpec {
    pub sector_equity_momentum_20d_return: f64,
    pub sector_cb_average_price_yuan: f64,
    pub sector_cb_average_conversion_premium_rate: f64,
    pub sector_cb_average_effective_delta: f64,
    pub sector_cb_average_bond_floor_yuan: f64,
    pub historical_premium_compression_per_ten_pct_stock_gain: f64,
    pub sector_equity_20d_volatility: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSectorMomentumRotationReport {
    pub expected_parity_driven_return: f64,
    pub expected_premium_compression_drag: f64,
    pub net_expected_sector_cb_return: f64,
    pub effective_equity_pass_through_efficiency: f64,
    pub upside_to_downside_capture_asymmetry_ratio: f64,
    pub sector_rotation_composite_score: f64,
    pub recommended_sector_allocation_stance_code: u8,
}

pub fn evaluate_cb_sector_momentum_rotation_and_pass_through_efficiency(
    spec: &CbSectorMomentumRotationSpec,
) -> Result<CbSectorMomentumRotationReport, crate::errors::CcbError> {
    let valid = spec.sector_equity_momentum_20d_return.is_finite()
        && spec.sector_cb_average_price_yuan.is_finite()
        && spec.sector_cb_average_conversion_premium_rate.is_finite()
        && spec.sector_cb_average_effective_delta.is_finite()
        && spec.sector_cb_average_bond_floor_yuan.is_finite()
        && spec
            .historical_premium_compression_per_ten_pct_stock_gain
            .is_finite()
        && spec.sector_equity_20d_volatility.is_finite()
        && (-0.50..=1.00).contains(&spec.sector_equity_momentum_20d_return)
        && (80.0..=250.0).contains(&spec.sector_cb_average_price_yuan)
        && (-0.05..=1.20).contains(&spec.sector_cb_average_conversion_premium_rate)
        && (0.05..=0.98).contains(&spec.sector_cb_average_effective_delta)
        && (70.0..=120.0).contains(&spec.sector_cb_average_bond_floor_yuan)
        && spec.sector_cb_average_bond_floor_yuan <= spec.sector_cb_average_price_yuan
        && (0.0..=0.15).contains(&spec.historical_premium_compression_per_ten_pct_stock_gain)
        && (0.05..=1.20).contains(&spec.sector_equity_20d_volatility);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sector momentum rotation input is invalid".into(),
        ));
    }

    let expected_parity_driven_return =
        spec.sector_cb_average_effective_delta * spec.sector_equity_momentum_20d_return;
    let expected_premium_compression_drag = if spec.sector_equity_momentum_20d_return > 0.0 {
        (spec.sector_equity_momentum_20d_return / 0.10)
            * spec.historical_premium_compression_per_ten_pct_stock_gain
            * (spec.sector_cb_average_price_yuan / 130.0)
    } else {
        0.0
    };
    let net_expected_sector_cb_return =
        expected_parity_driven_return - expected_premium_compression_drag;
    let effective_equity_pass_through_efficiency =
        if spec.sector_equity_momentum_20d_return.abs() > 1e-6 {
            (net_expected_sector_cb_return / spec.sector_equity_momentum_20d_return).clamp(0.0, 1.5)
        } else {
            spec.sector_cb_average_effective_delta
        };
    let max_downside_to_floor_fraction = ((spec.sector_cb_average_price_yuan
        - spec.sector_cb_average_bond_floor_yuan)
        / spec.sector_cb_average_price_yuan)
        .max(0.01);
    let upside_to_downside_capture_asymmetry_ratio = (spec.sector_cb_average_effective_delta
        * spec.sector_equity_20d_volatility)
        / max_downside_to_floor_fraction;
    let sector_rotation_composite_score = 100.0
        * (0.60 * net_expected_sector_cb_return
            + 0.40 * (upside_to_downside_capture_asymmetry_ratio - 1.0) * 0.10);
    let recommended_sector_allocation_stance_code = if sector_rotation_composite_score >= 3.0
        && upside_to_downside_capture_asymmetry_ratio >= 1.2
    {
        3
    } else if sector_rotation_composite_score >= 0.0 {
        2
    } else {
        1
    };

    let report = CbSectorMomentumRotationReport {
        expected_parity_driven_return,
        expected_premium_compression_drag,
        net_expected_sector_cb_return,
        effective_equity_pass_through_efficiency,
        upside_to_downside_capture_asymmetry_ratio,
        sector_rotation_composite_score,
        recommended_sector_allocation_stance_code,
    };
    let numeric_fields = [
        report.expected_parity_driven_return,
        report.expected_premium_compression_drag,
        report.net_expected_sector_cb_return,
        report.effective_equity_pass_through_efficiency,
        report.upside_to_downside_capture_asymmetry_ratio,
        report.sector_rotation_composite_score,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB sector momentum rotation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInstitutionalCrowdingAndHerdingSpec {
    pub mutual_fund_holding_fraction_of_float: f64,
    pub top_three_fund_families_share_of_fund_holdings: f64,
    pub quarterly_institutional_net_inflow_fraction_of_float: f64,
    pub observed_conversion_premium_rate: f64,
    pub peer_baseline_conversion_premium_rate: f64,
    pub float_market_value_to_adv_days_to_liquidate: f64,
    pub price_impact_bps_per_day_of_adv_liquidated: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInstitutionalCrowdingAndHerdingReport {
    pub effective_fund_family_herfindahl_proxy: f64,
    pub crowding_concentration_index: f64,
    pub crowding_induced_premium_excess_bps: f64,
    pub institutional_holding_days_of_adv: f64,
    pub stressed_decrowding_stampede_drawdown_bps: f64,
    pub under_crowded_accumulation_alpha_score: f64,
    pub crowding_risk_regime_code: u8,
}

pub fn evaluate_cb_institutional_crowding_herding_and_decrowding_risk(
    spec: &CbInstitutionalCrowdingAndHerdingSpec,
) -> Result<CbInstitutionalCrowdingAndHerdingReport, crate::errors::CcbError> {
    let valid = [
        spec.mutual_fund_holding_fraction_of_float,
        spec.top_three_fund_families_share_of_fund_holdings,
        spec.quarterly_institutional_net_inflow_fraction_of_float,
        spec.observed_conversion_premium_rate,
        spec.peer_baseline_conversion_premium_rate,
        spec.float_market_value_to_adv_days_to_liquidate,
        spec.price_impact_bps_per_day_of_adv_liquidated,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (0.0..=0.90).contains(&spec.mutual_fund_holding_fraction_of_float)
        && (0.0..=1.0).contains(&spec.top_three_fund_families_share_of_fund_holdings)
        && (-0.50..=0.50).contains(&spec.quarterly_institutional_net_inflow_fraction_of_float)
        && (-0.05..=1.50).contains(&spec.observed_conversion_premium_rate)
        && (0.0..=1.20).contains(&spec.peer_baseline_conversion_premium_rate)
        && (0.2..=50.0).contains(&spec.float_market_value_to_adv_days_to_liquidate)
        && (5.0..=300.0).contains(&spec.price_impact_bps_per_day_of_adv_liquidated);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB institutional crowding and herding input is invalid".into(),
        ));
    }

    let effective_fund_family_herfindahl_proxy =
        (spec.top_three_fund_families_share_of_fund_holdings.powi(2) / 3.0).clamp(0.0, 1.0);
    let crowding_concentration_index = (0.65 * spec.mutual_fund_holding_fraction_of_float
        + 0.35
            * spec.top_three_fund_families_share_of_fund_holdings
            * spec.mutual_fund_holding_fraction_of_float)
        .clamp(0.0, 1.0);
    let crowding_induced_premium_excess_bps = 10_000.0
        * (spec.observed_conversion_premium_rate - spec.peer_baseline_conversion_premium_rate)
            .max(0.0);
    let institutional_holding_days_of_adv = spec.mutual_fund_holding_fraction_of_float
        * spec.float_market_value_to_adv_days_to_liquidate;
    let stressed_decrowding_stampede_drawdown_bps =
        0.30 * institutional_holding_days_of_adv * spec.price_impact_bps_per_day_of_adv_liquidated
            + 0.50 * crowding_induced_premium_excess_bps;
    let under_crowded_accumulation_alpha_score = 100.0
        * (1.0 - crowding_concentration_index)
        * spec.quarterly_institutional_net_inflow_fraction_of_float;
    let crowding_risk_regime_code = if spec.mutual_fund_holding_fraction_of_float >= 0.45
        && institutional_holding_days_of_adv >= 3.0
    {
        3
    } else if spec.mutual_fund_holding_fraction_of_float >= 0.25 {
        2
    } else {
        1
    };
    let report = CbInstitutionalCrowdingAndHerdingReport {
        effective_fund_family_herfindahl_proxy,
        crowding_concentration_index,
        crowding_induced_premium_excess_bps,
        institutional_holding_days_of_adv,
        stressed_decrowding_stampede_drawdown_bps,
        under_crowded_accumulation_alpha_score,
        crowding_risk_regime_code,
    };
    let numeric_fields = [
        report.effective_fund_family_herfindahl_proxy,
        report.crowding_concentration_index,
        report.crowding_induced_premium_excess_bps,
        report.institutional_holding_days_of_adv,
        report.stressed_decrowding_stampede_drawdown_bps,
        report.under_crowded_accumulation_alpha_score,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB institutional crowding and herding result is non-finite".into(),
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbThreeQuadrantStyleAllocationSpec {
    pub market_cb_price_yuan: f64,
    pub conversion_value_yuan: f64,
    pub pure_bond_floor_yuan: f64,
    pub expected_cb_return_on_10pct_stock_rally: f64,
    pub expected_cb_drawdown_on_10pct_stock_drop: f64,
}

impl CbThreeQuadrantStyleAllocationSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let market_cb_price_yuan = bridge.effective_dirty_price_per_100.clamp(70.0, 300.0);
        let spec = Self {
            market_cb_price_yuan,
            conversion_value_yuan: bridge.parity_per_100.clamp(30.0, 300.0),
            pure_bond_floor_yuan: bridge
                .engine_bond_floor_per_100
                .clamp(60.0, market_cb_price_yuan),
            expected_cb_return_on_10pct_stock_rally: 0.052,
            expected_cb_drawdown_on_10pct_stock_drop: 0.031,
        };
        let _ = evaluate_cb_three_quadrant_style_classification_and_convexity_efficiency(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbThreeQuadrantStyleAllocationReport {
    pub conversion_premium_rate: f64,
    pub pure_bond_premium_rate: f64,
    pub parity_to_bond_floor_ratio: f64,
    pub balanced_symmetry_distance: f64,
    pub convexity_asymmetry_spread: f64,
    pub convexity_efficiency_score: f64,
    pub style_quadrant_code: u8,
}

pub fn evaluate_cb_three_quadrant_style_classification_and_convexity_efficiency(
    spec: &CbThreeQuadrantStyleAllocationSpec,
) -> Result<CbThreeQuadrantStyleAllocationReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.market_cb_price_yuan,
        spec.conversion_value_yuan,
        spec.pure_bond_floor_yuan,
        spec.expected_cb_return_on_10pct_stock_rally,
        spec.expected_cb_drawdown_on_10pct_stock_drop,
    ];
    let valid = all_finite(&finite_fields)
        && (70.0..=300.0).contains(&spec.market_cb_price_yuan)
        && (30.0..=300.0).contains(&spec.conversion_value_yuan)
        && (60.0..=spec.market_cb_price_yuan).contains(&spec.pure_bond_floor_yuan)
        && (0.005..=0.15).contains(&spec.expected_cb_return_on_10pct_stock_rally)
        && (0.001..=0.15).contains(&spec.expected_cb_drawdown_on_10pct_stock_drop);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB three-quadrant style allocation input is invalid".into(),
        ));
    }

    let conversion_premium_rate =
        (spec.market_cb_price_yuan - spec.conversion_value_yuan) / spec.conversion_value_yuan;
    let pure_bond_premium_rate =
        (spec.market_cb_price_yuan - spec.pure_bond_floor_yuan) / spec.pure_bond_floor_yuan;
    let parity_to_bond_floor_ratio = spec.conversion_value_yuan / spec.pure_bond_floor_yuan;
    let balanced_symmetry_distance = (conversion_premium_rate - pure_bond_premium_rate).abs();
    let convexity_asymmetry_spread = spec.expected_cb_return_on_10pct_stock_rally
        - spec.expected_cb_drawdown_on_10pct_stock_drop;
    let convexity_efficiency_score = convexity_asymmetry_spread / conversion_premium_rate.max(0.01);
    let style_quadrant_code =
        if spec.market_cb_price_yuan >= 130.0 && conversion_premium_rate > 0.25 {
            4
        } else if spec.conversion_value_yuan >= 115.0 && conversion_premium_rate <= 0.15 {
            3
        } else if pure_bond_premium_rate <= 0.15 && conversion_premium_rate > 0.35 {
            1
        } else {
            2
        };
    let report = CbThreeQuadrantStyleAllocationReport {
        conversion_premium_rate,
        pure_bond_premium_rate,
        parity_to_bond_floor_ratio,
        balanced_symmetry_distance,
        convexity_asymmetry_spread,
        convexity_efficiency_score,
        style_quadrant_code,
    };
    let numeric_fields = [
        report.conversion_premium_rate,
        report.pure_bond_premium_rate,
        report.parity_to_bond_floor_ratio,
        report.balanced_symmetry_distance,
        report.convexity_asymmetry_spread,
        report.convexity_efficiency_score,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB three-quadrant style allocation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossAssetBottomFishingAllocationSpec {
    pub market_cb_price_yuan: f64,
    pub pure_bond_floor_yuan: f64,
    pub cb_yield_to_maturity_annual: f64,
    pub cb_current_running_yield_annual: f64,
    pub matched_maturity_corporate_bond_yield_annual: f64,
    pub high_dividend_equity_yield_annual: f64,
    pub cb_embedded_option_theoretical_value_yuan: f64,
}

impl CbCrossAssetBottomFishingAllocationSpec {
    /// Use the one-year curve zero rate and next-year scheduled cash yield.
    /// The market's combined borrow carry is not a separate dividend yield.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let risk_free_rate = ctx
            .market
            .discount_view(crate::market::CurveExtrapolation::FlatForward)
            .zero_rate(1.0)?;
        let mut annual_cash_dividends = 0.0;
        for dividend in &ctx.market.dividends {
            if !dividend.amount.is_finite() || dividend.amount < 0.0 {
                return Err(crate::errors::CcbError::InvalidMarketData(
                    "scheduled cash dividends must be finite and non-negative".into(),
                ));
            }
            let days = dividend.date - ctx.market.valuation_date;
            if (1..=365).contains(&days) {
                annual_cash_dividends += dividend.amount;
            }
        }
        let dividend_yield = annual_cash_dividends / ctx.market.spot;
        if !dividend_yield.is_finite() {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "scheduled annual cash dividend yield must be finite".into(),
            ));
        }
        let market_cb_price_yuan = bridge.effective_dirty_price_per_100.clamp(75.0, 125.0);
        let spec = Self {
            market_cb_price_yuan,
            pure_bond_floor_yuan: bridge
                .engine_bond_floor_per_100
                .clamp(68.0, market_cb_price_yuan.min(115.0)),
            cb_yield_to_maturity_annual: (risk_free_rate + 0.008).clamp(0.005, 0.08),
            cb_current_running_yield_annual: (risk_free_rate * 0.55).clamp(0.003, 0.04),
            matched_maturity_corporate_bond_yield_annual: (risk_free_rate + 0.006)
                .clamp(0.015, 0.08),
            high_dividend_equity_yield_annual: dividend_yield.max(0.035).clamp(0.025, 0.09),
            cb_embedded_option_theoretical_value_yuan: bridge
                .engine_equity_option_value_per_100
                .clamp(1.0, 35.0),
        };
        let _ = evaluate_cb_cross_asset_bottom_fishing_and_opportunity_cost(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossAssetBottomFishingAllocationReport {
    pub cb_ytm_spread_over_corporate_bond_bps: f64,
    pub cb_implied_option_market_cost_yuan: f64,
    pub embedded_option_valuation_discount_yuan: f64,
    pub dividend_equity_carry_advantage_bps: f64,
    pub is_negative_or_free_option_regime: bool,
    pub optimal_defensive_sleeve_cb_weight: f64,
}

pub fn evaluate_cb_cross_asset_bottom_fishing_and_opportunity_cost(
    spec: &CbCrossAssetBottomFishingAllocationSpec,
) -> Result<CbCrossAssetBottomFishingAllocationReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.market_cb_price_yuan,
        spec.pure_bond_floor_yuan,
        spec.cb_yield_to_maturity_annual,
        spec.cb_current_running_yield_annual,
        spec.matched_maturity_corporate_bond_yield_annual,
        spec.high_dividend_equity_yield_annual,
        spec.cb_embedded_option_theoretical_value_yuan,
    ];
    let valid = all_finite(&finite_fields)
        && (70.0..=130.0).contains(&spec.market_cb_price_yuan)
        && (65.0..=120.0).contains(&spec.pure_bond_floor_yuan)
        && (-0.02..=0.15).contains(&spec.cb_yield_to_maturity_annual)
        && (0.001..=0.06).contains(&spec.cb_current_running_yield_annual)
        && (0.01..=0.10).contains(&spec.matched_maturity_corporate_bond_yield_annual)
        && (0.02..=0.12).contains(&spec.high_dividend_equity_yield_annual)
        && (0.50..=40.0).contains(&spec.cb_embedded_option_theoretical_value_yuan);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB cross-asset bottom-fishing allocation input is invalid".into(),
        ));
    }

    let cb_ytm_spread_over_corporate_bond_bps = 10_000.0
        * (spec.cb_yield_to_maturity_annual - spec.matched_maturity_corporate_bond_yield_annual);
    let cb_implied_option_market_cost_yuan =
        (spec.market_cb_price_yuan - spec.pure_bond_floor_yuan).max(0.0);
    let embedded_option_valuation_discount_yuan =
        spec.cb_embedded_option_theoretical_value_yuan - cb_implied_option_market_cost_yuan;
    let dividend_equity_carry_advantage_bps =
        10_000.0 * (spec.high_dividend_equity_yield_annual - spec.cb_current_running_yield_annual);
    let is_negative_or_free_option_regime = spec.market_cb_price_yuan <= spec.pure_bond_floor_yuan
        || cb_ytm_spread_over_corporate_bond_bps >= 0.0;
    let optimal_defensive_sleeve_cb_weight = (0.35
        + 0.002 * cb_ytm_spread_over_corporate_bond_bps
        + 0.02 * embedded_option_valuation_discount_yuan)
        .clamp(0.05, 0.85);
    let report = CbCrossAssetBottomFishingAllocationReport {
        cb_ytm_spread_over_corporate_bond_bps,
        cb_implied_option_market_cost_yuan,
        embedded_option_valuation_discount_yuan,
        dividend_equity_carry_advantage_bps,
        is_negative_or_free_option_regime,
        optimal_defensive_sleeve_cb_weight,
    };
    let numeric_fields = [
        report.cb_ytm_spread_over_corporate_bond_bps,
        report.cb_implied_option_market_cost_yuan,
        report.embedded_option_valuation_discount_yuan,
        report.dividend_equity_carry_advantage_bps,
        report.optimal_defensive_sleeve_cb_weight,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB cross-asset bottom-fishing allocation result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBarbellDriftRebalancingEngineSpec {
    pub target_offensive_weight: f64,
    pub rebalance_tolerance_band_width: f64,
    pub offensive_sleeve_period_return: f64,
    pub defensive_sleeve_period_return: f64,
    pub offensive_sleeve_annual_volatility: f64,
    pub defensive_sleeve_annual_volatility: f64,
    pub sleeve_return_correlation: f64,
    pub one_way_transaction_cost_bps: f64,
}

impl CbBarbellDriftRebalancingEngineSpec {
    /// Seed a scenario with a parity-to-price offensive weight and live equity
    /// volatility. Returns, defensive volatility, costs and correlation are
    /// illustrative assumptions, not observed portfolio history.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            target_offensive_weight: (0.5 * bridge.parity_per_100
                / bridge.effective_dirty_price_per_100)
                .clamp(0.10, 0.90),
            rebalance_tolerance_band_width: 0.05,
            offensive_sleeve_period_return: 0.08,
            defensive_sleeve_period_return: 0.015,
            offensive_sleeve_annual_volatility: ctx
                .market
                .equity_surface
                .as_ref()
                .map_or(0.30, |surface| surface.flat_volatility.clamp(0.08, 0.80)),
            defensive_sleeve_annual_volatility: 0.06,
            sleeve_return_correlation: 0.20,
            one_way_transaction_cost_bps: 5.0,
        };
        let _ = evaluate_cb_barbell_drift_rebalancing_and_volatility_harvesting(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBarbellDriftRebalancingEngineReport {
    pub buy_and_hold_period_return: f64,
    pub drifted_offensive_weight: f64,
    pub absolute_weight_drift: f64,
    pub is_rebalance_triggered: bool,
    pub rebalance_one_way_turnover_fraction: f64,
    pub rebalance_transaction_cost_bps: f64,
    pub theoretical_volatility_harvest_bonus_bps: f64,
    pub net_rebalancing_advantage_bps: f64,
}

pub fn evaluate_cb_barbell_drift_rebalancing_and_volatility_harvesting(
    spec: &CbBarbellDriftRebalancingEngineSpec,
) -> Result<CbBarbellDriftRebalancingEngineReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.target_offensive_weight,
        spec.rebalance_tolerance_band_width,
        spec.offensive_sleeve_period_return,
        spec.defensive_sleeve_period_return,
        spec.offensive_sleeve_annual_volatility,
        spec.defensive_sleeve_annual_volatility,
        spec.sleeve_return_correlation,
        spec.one_way_transaction_cost_bps,
    ];
    let valid = all_finite(&finite_fields)
        && (0.10..=0.90).contains(&spec.target_offensive_weight)
        && (0.01..=0.25).contains(&spec.rebalance_tolerance_band_width)
        && (-0.50..=1.00).contains(&spec.offensive_sleeve_period_return)
        && (-0.25..=0.50).contains(&spec.defensive_sleeve_period_return)
        && (0.08..=0.80).contains(&spec.offensive_sleeve_annual_volatility)
        && (0.02..=0.30).contains(&spec.defensive_sleeve_annual_volatility)
        && (-0.50..=0.95).contains(&spec.sleeve_return_correlation)
        && (1.0..=100.0).contains(&spec.one_way_transaction_cost_bps);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB barbell drift rebalancing engine input is invalid".into(),
        ));
    }

    let w_off = spec.target_offensive_weight;
    let w_def = 1.0 - w_off;
    let buy_and_hold_period_return =
        w_off * spec.offensive_sleeve_period_return + w_def * spec.defensive_sleeve_period_return;
    let drifted_offensive_weight =
        (w_off * (1.0 + spec.offensive_sleeve_period_return)) / (1.0 + buy_and_hold_period_return);
    let absolute_weight_drift = (drifted_offensive_weight - w_off).abs();
    let is_rebalance_triggered = absolute_weight_drift > spec.rebalance_tolerance_band_width;
    let rebalance_one_way_turnover_fraction = if is_rebalance_triggered {
        absolute_weight_drift
    } else {
        0.0
    };
    let rebalance_transaction_cost_bps =
        2.0 * rebalance_one_way_turnover_fraction * spec.one_way_transaction_cost_bps;
    let weighted_avg_var = w_off * spec.offensive_sleeve_annual_volatility.powi(2)
        + w_def * spec.defensive_sleeve_annual_volatility.powi(2);
    let portfolio_var = (w_off * spec.offensive_sleeve_annual_volatility).powi(2)
        + 2.0
            * w_off
            * w_def
            * spec.sleeve_return_correlation
            * spec.offensive_sleeve_annual_volatility
            * spec.defensive_sleeve_annual_volatility
        + (w_def * spec.defensive_sleeve_annual_volatility).powi(2);
    let theoretical_volatility_harvest_bonus_bps =
        10_000.0 * 0.5 * (weighted_avg_var - portfolio_var).max(0.0);
    let net_rebalancing_advantage_bps =
        theoretical_volatility_harvest_bonus_bps - rebalance_transaction_cost_bps;
    let report = CbBarbellDriftRebalancingEngineReport {
        buy_and_hold_period_return,
        drifted_offensive_weight,
        absolute_weight_drift,
        is_rebalance_triggered,
        rebalance_one_way_turnover_fraction,
        rebalance_transaction_cost_bps,
        theoretical_volatility_harvest_bonus_bps,
        net_rebalancing_advantage_bps,
    };
    let numeric_fields = [
        report.buy_and_hold_period_return,
        report.drifted_offensive_weight,
        report.absolute_weight_drift,
        report.rebalance_one_way_turnover_fraction,
        report.rebalance_transaction_cost_bps,
        report.theoretical_volatility_harvest_bonus_bps,
        report.net_rebalancing_advantage_bps,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB barbell drift rebalancing engine result is non-finite".into(),
        ));
    }
    Ok(report)
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMacroErpAndValuationRegimeSpec {
    pub equity_index_pe_ttm: f64,
    pub ten_year_gov_bond_yield: f64,
    pub historical_erp_mean: f64,
    pub historical_erp_std: f64,
    pub cb_hundred_parity_premium_rate: f64,
    pub cb_valuation_historical_percentile: f64,
    pub credit_spread_historical_percentile: f64,
    pub baseline_cb_allocation_weight: f64,
}

impl CbMacroErpAndValuationRegimeSpec {
    /// Seed a scenario with the bounded ten-year curve yield and live premium.
    /// Index valuation, historical moments/percentiles and allocation are
    /// illustrative defaults, not observations inferred from a single bond.
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let ten_year_yield = ctx
            .market
            .discount_view(crate::market::CurveExtrapolation::FlatForward)
            .zero_rate(10.0)?;
        let spec = Self {
            equity_index_pe_ttm: 15.0,
            ten_year_gov_bond_yield: ten_year_yield.clamp(0.01, 0.06),
            historical_erp_mean: 0.04,
            historical_erp_std: 0.015,
            cb_hundred_parity_premium_rate: bridge.conversion_premium_rate.clamp(0.05, 0.50),
            cb_valuation_historical_percentile: 0.50,
            credit_spread_historical_percentile: 0.50,
            baseline_cb_allocation_weight: 0.20,
        };
        let _ = evaluate_cb_macro_erp_and_valuation_regime_rotation(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMacroErpAndValuationRegimeReport {
    pub equity_earnings_yield: f64,
    pub current_equity_risk_premium: f64,
    pub erp_z_score: f64,
    pub cb_cheapness_score: f64,
    pub composite_macro_timing_signal: f64,
    pub recommended_cb_total_weight: f64,
    pub recommended_offensive_equity_sleeve_share: f64,
    pub recommended_defensive_bond_sleeve_share: f64,
}

pub fn evaluate_cb_macro_erp_and_valuation_regime_rotation(
    spec: &CbMacroErpAndValuationRegimeSpec,
) -> Result<CbMacroErpAndValuationRegimeReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.equity_index_pe_ttm,
        spec.ten_year_gov_bond_yield,
        spec.historical_erp_mean,
        spec.historical_erp_std,
        spec.cb_hundred_parity_premium_rate,
        spec.cb_valuation_historical_percentile,
        spec.credit_spread_historical_percentile,
        spec.baseline_cb_allocation_weight,
    ];
    let valid = all_finite(&finite_fields)
        && (6.0..=60.0).contains(&spec.equity_index_pe_ttm)
        && (0.01..=0.06).contains(&spec.ten_year_gov_bond_yield)
        && (0.01..=0.12).contains(&spec.historical_erp_mean)
        && (0.003..=0.05).contains(&spec.historical_erp_std)
        && (0.05..=0.50).contains(&spec.cb_hundred_parity_premium_rate)
        && (0.0..=1.0).contains(&spec.cb_valuation_historical_percentile)
        && (0.0..=1.0).contains(&spec.credit_spread_historical_percentile)
        && (0.05..=0.50).contains(&spec.baseline_cb_allocation_weight);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB macro ERP and valuation regime input is invalid".into(),
        ));
    }

    let equity_earnings_yield = 1.0 / spec.equity_index_pe_ttm;
    let current_equity_risk_premium = equity_earnings_yield - spec.ten_year_gov_bond_yield;
    let erp_z_score =
        (current_equity_risk_premium - spec.historical_erp_mean) / spec.historical_erp_std;
    let cb_cheapness_score = 1.0 - spec.cb_valuation_historical_percentile;
    let composite_macro_timing_signal = (0.50 * (erp_z_score / 2.0).clamp(-1.0, 1.0)
        + 0.35 * (2.0 * cb_cheapness_score - 1.0)
        + 0.15 * (2.0 * spec.credit_spread_historical_percentile - 1.0))
        .clamp(-1.0, 1.0);
    let recommended_cb_total_weight = (spec.baseline_cb_allocation_weight
        * (1.0 + 0.50 * composite_macro_timing_signal))
        .clamp(0.0, 1.0);
    let recommended_offensive_equity_sleeve_share =
        (0.50 + 0.25 * (erp_z_score / 2.0).clamp(-1.0, 1.0) + 0.15 * (cb_cheapness_score - 0.5))
            .clamp(0.10, 0.90);
    let recommended_defensive_bond_sleeve_share = 1.0 - recommended_offensive_equity_sleeve_share;
    let report = CbMacroErpAndValuationRegimeReport {
        equity_earnings_yield,
        current_equity_risk_premium,
        erp_z_score,
        cb_cheapness_score,
        composite_macro_timing_signal,
        recommended_cb_total_weight,
        recommended_offensive_equity_sleeve_share,
        recommended_defensive_bond_sleeve_share,
    };
    let numeric_fields = [
        report.equity_earnings_yield,
        report.current_equity_risk_premium,
        report.erp_z_score,
        report.cb_cheapness_score,
        report.composite_macro_timing_signal,
        report.recommended_cb_total_weight,
        report.recommended_offensive_equity_sleeve_share,
        report.recommended_defensive_bond_sleeve_share,
    ];
    if !all_finite(&numeric_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB macro ERP and valuation regime result is non-finite".into(),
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

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbThreeLineDuplexPositionMachineSpec {
    pub current_cb_dirty_price_yuan: f64,
    pub conditional_put_line_price_yuan: f64,
    pub pure_bond_floor_line_price_yuan: f64,
    pub forced_call_trigger_line_price_yuan: f64,
    pub extreme_sentiment_oversold_line_price_yuan: f64,
    pub issuer_cash_to_short_debt_ratio: f64,
    pub remaining_years_to_maturity: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbThreeLineDuplexPositionMachineReport {
    pub distance_to_bond_floor_pct: f64,
    pub distance_to_call_trigger_pct: f64,
    pub upside_to_downside_asymmetry_ratio: f64,
    pub recommended_tranche_fill_fraction: f64,
    pub recommended_harvest_trim_fraction: f64,
    pub passes_solvency_filter: bool,
    pub is_in_golden_accumulation_zone: bool,
}

impl CbThreeLineDuplexPositionMachineSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        conditional_put_line_price_yuan: f64,
        forced_call_trigger_line_price_yuan: f64,
        issuer_cash_to_short_debt_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            current_cb_dirty_price_yuan: bridge.effective_dirty_price_per_100,
            conditional_put_line_price_yuan,
            pure_bond_floor_line_price_yuan: bridge.engine_bond_floor_per_100,
            forced_call_trigger_line_price_yuan,
            extreme_sentiment_oversold_line_price_yuan: (bridge.engine_bond_floor_per_100 * 0.95)
                .clamp(70.0, 105.0)
                .min(bridge.engine_bond_floor_per_100),
            issuer_cash_to_short_debt_ratio,
            remaining_years_to_maturity: bridge.remaining_maturity_years.clamp(0.25, 6.0),
        };
        let _ = evaluate_cb_three_line_duplex_state_machine_and_tranche_allocation(&spec)?;
        Ok(spec)
    }
}

pub fn evaluate_cb_three_line_duplex_state_machine_and_tranche_allocation(
    spec: &CbThreeLineDuplexPositionMachineSpec,
) -> Result<CbThreeLineDuplexPositionMachineReport, crate::errors::CcbError> {
    let valid = spec.current_cb_dirty_price_yuan.is_finite()
        && (65.0..=260.0).contains(&spec.current_cb_dirty_price_yuan)
        && spec.conditional_put_line_price_yuan.is_finite()
        && (95.0..=115.0).contains(&spec.conditional_put_line_price_yuan)
        && spec.pure_bond_floor_line_price_yuan.is_finite()
        && (70.0..=112.0).contains(&spec.pure_bond_floor_line_price_yuan)
        && spec.pure_bond_floor_line_price_yuan <= spec.conditional_put_line_price_yuan + 5.0
        && spec.forced_call_trigger_line_price_yuan.is_finite()
        && (125.0..=220.0).contains(&spec.forced_call_trigger_line_price_yuan)
        && spec.extreme_sentiment_oversold_line_price_yuan.is_finite()
        && (60.0..=105.0).contains(&spec.extreme_sentiment_oversold_line_price_yuan)
        && spec.extreme_sentiment_oversold_line_price_yuan <= spec.pure_bond_floor_line_price_yuan
        && spec.issuer_cash_to_short_debt_ratio.is_finite()
        && (0.05..=20.0).contains(&spec.issuer_cash_to_short_debt_ratio)
        && spec.remaining_years_to_maturity.is_finite()
        && (0.10..=6.0).contains(&spec.remaining_years_to_maturity);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid three-line duplex position machine market data".into(),
        ));
    }
    let passes_solvency_filter = spec.issuer_cash_to_short_debt_ratio >= 0.80;
    let distance_to_bond_floor_pct = (spec.current_cb_dirty_price_yuan
        - spec.pure_bond_floor_line_price_yuan)
        / spec.current_cb_dirty_price_yuan;
    let distance_to_call_trigger_pct = (spec.forced_call_trigger_line_price_yuan
        - spec.current_cb_dirty_price_yuan)
        / spec.current_cb_dirty_price_yuan;
    let downside_risk_yuan =
        (spec.current_cb_dirty_price_yuan - spec.pure_bond_floor_line_price_yuan).max(2.0);
    let upside_target_yuan =
        (spec.forced_call_trigger_line_price_yuan - spec.current_cb_dirty_price_yuan).max(0.0);
    let upside_to_downside_asymmetry_ratio = upside_target_yuan / downside_risk_yuan;
    let raw_fill = if !passes_solvency_filter {
        0.0
    } else if spec.current_cb_dirty_price_yuan <= spec.extreme_sentiment_oversold_line_price_yuan {
        1.0
    } else if spec.current_cb_dirty_price_yuan <= spec.pure_bond_floor_line_price_yuan {
        0.60 + 0.40 * (spec.pure_bond_floor_line_price_yuan - spec.current_cb_dirty_price_yuan)
            / (spec.pure_bond_floor_line_price_yuan
                - spec.extreme_sentiment_oversold_line_price_yuan)
                .max(1.0)
    } else if spec.current_cb_dirty_price_yuan <= spec.conditional_put_line_price_yuan {
        0.30 + 0.30 * (spec.conditional_put_line_price_yuan - spec.current_cb_dirty_price_yuan)
            / (spec.conditional_put_line_price_yuan - spec.pure_bond_floor_line_price_yuan).max(1.0)
    } else {
        0.0
    };
    let recommended_tranche_fill_fraction = raw_fill.clamp(0.0, 1.0);
    let recommended_harvest_trim_fraction =
        if spec.current_cb_dirty_price_yuan >= spec.forced_call_trigger_line_price_yuan {
            ((spec.current_cb_dirty_price_yuan - spec.forced_call_trigger_line_price_yuan) / 30.0
                + 0.50)
                .clamp(0.50, 1.0)
        } else {
            0.0
        };
    let is_in_golden_accumulation_zone = passes_solvency_filter
        && spec.current_cb_dirty_price_yuan <= spec.pure_bond_floor_line_price_yuan;
    let report = CbThreeLineDuplexPositionMachineReport {
        distance_to_bond_floor_pct,
        distance_to_call_trigger_pct,
        upside_to_downside_asymmetry_ratio,
        recommended_tranche_fill_fraction,
        recommended_harvest_trim_fraction,
        passes_solvency_filter,
        is_in_golden_accumulation_zone,
    };
    let values = [
        report.distance_to_bond_floor_pct,
        report.distance_to_call_trigger_pct,
        report.upside_to_downside_asymmetry_ratio,
        report.recommended_tranche_fill_fraction,
        report.recommended_harvest_trim_fraction,
    ];
    if !all_finite(&values) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "three-line duplex position machine result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for the cross-sectional orthogonalized convertible-bond valuation
/// residual signal.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossSectionalValuationAlphaSpec {
    pub cb_dirty_price_per_100: f64,
    pub parity_per_100: f64,
    pub underlying_stock_annual_vol: f64,
    pub cross_sectional_median_stock_vol: f64,
    pub remaining_par_outstanding_yi_yuan: f64,
    pub baseline_atm_premium_intercept: f64,
    pub log_moneyness_convexity_slope: f64,
    pub vol_sensitivity_beta: f64,
    pub credit_rating_haircut_rate: f64,
}

impl CbCrossSectionalValuationAlphaSpec {
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        pure_bond_floor_per_100: f64,
        cross_sectional_intercept_beta0: f64,
        log_parity_slope_beta1: f64,
        stock_vol_slope_beta2: f64,
        log_size_illiquidity_slope_beta3: f64,
        residual_cross_sectional_std: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let underlying_stock_annual_vol = ctx
            .market
            .equity_surface
            .as_ref()
            .map(|surface| surface.flat_volatility)
            .ok_or_else(|| {
                crate::errors::CcbError::InvalidMarketData(
                    "equity volatility surface is required for cross-sectional valuation alpha"
                        .into(),
                )
            })?;
        let finite_fields = [
            pure_bond_floor_per_100,
            cross_sectional_intercept_beta0,
            log_parity_slope_beta1,
            stock_vol_slope_beta2,
            log_size_illiquidity_slope_beta3,
            residual_cross_sectional_std,
            underlying_stock_annual_vol,
        ];
        if !all_finite(&finite_fields)
            || pure_bond_floor_per_100 <= 0.0
            || residual_cross_sectional_std < 0.0
        {
            return Err(crate::errors::CcbError::InvalidSpec(
                "invalid cb cross-sectional valuation-alpha context".to_string(),
            ));
        }
        let spec = Self {
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            parity_per_100: bridge.parity_per_100,
            underlying_stock_annual_vol,
            cross_sectional_median_stock_vol: underlying_stock_annual_vol,
            remaining_par_outstanding_yi_yuan: (ctx.contract.state.outstanding_principal / 100.0)
                .clamp(0.20, 500.0),
            baseline_atm_premium_intercept: cross_sectional_intercept_beta0,
            log_moneyness_convexity_slope: log_parity_slope_beta1,
            vol_sensitivity_beta: stock_vol_slope_beta2,
            credit_rating_haircut_rate: log_size_illiquidity_slope_beta3,
        };
        evaluate_cb_cross_sectional_orthogonal_valuation_alpha(&spec)?;
        Ok(spec)
    }
}

/// Cross-sectional fair premium, residual cheapness, and modified double-low
/// outputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbCrossSectionalValuationAlphaReport {
    pub observed_conversion_premium_rate: f64,
    pub raw_double_low_score: f64,
    pub cross_sectional_fair_premium_rate: f64,
    pub orthogonal_cheapness_residual_alpha: f64,
    pub small_float_elasticity_bonus_rate: f64,
    pub volatility_orthogonalized_double_low_score: f64,
    pub is_cross_sectionally_undervalued: bool,
}

/// Evaluate the parity/volatility/size-orthogonalized cross-sectional CB
/// valuation residual.
pub fn evaluate_cb_cross_sectional_orthogonal_valuation_alpha(
    spec: &CbCrossSectionalValuationAlphaSpec,
) -> Result<CbCrossSectionalValuationAlphaReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.cb_dirty_price_per_100,
        spec.parity_per_100,
        spec.underlying_stock_annual_vol,
        spec.cross_sectional_median_stock_vol,
        spec.remaining_par_outstanding_yi_yuan,
        spec.baseline_atm_premium_intercept,
        spec.log_moneyness_convexity_slope,
        spec.vol_sensitivity_beta,
        spec.credit_rating_haircut_rate,
    ];
    let valid = all_finite(&finite_fields)
        && spec.cb_dirty_price_per_100 > 0.0
        && spec.parity_per_100 > 20.0
        && spec.parity_per_100 <= 300.0
        && spec.underlying_stock_annual_vol > 0.05
        && spec.underlying_stock_annual_vol <= 1.50
        && spec.cross_sectional_median_stock_vol > 0.05
        && spec.cross_sectional_median_stock_vol <= 1.50
        && spec.remaining_par_outstanding_yi_yuan > 0.10
        && spec.remaining_par_outstanding_yi_yuan <= 500.0
        && (0.0..=0.60).contains(&spec.baseline_atm_premium_intercept)
        && spec.log_moneyness_convexity_slope > 0.0
        && spec.log_moneyness_convexity_slope <= 2.0
        && (0.0..=1.50).contains(&spec.vol_sensitivity_beta)
        && (0.0..=0.30).contains(&spec.credit_rating_haircut_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB cross-sectional valuation-alpha input is invalid".into(),
        ));
    }

    let observed_conversion_premium_rate =
        (spec.cb_dirty_price_per_100 - spec.parity_per_100) / spec.parity_per_100;
    let raw_double_low_score =
        spec.cb_dirty_price_per_100 + 100.0 * observed_conversion_premium_rate;
    let log_otm_depth = (100.0 / spec.parity_per_100).ln().max(-0.50);
    let small_float_elasticity_bonus_rate =
        0.04 * (-spec.remaining_par_outstanding_yi_yuan / 5.0).exp();
    let vol_premium_component = spec.vol_sensitivity_beta
        * (spec.underlying_stock_annual_vol - spec.cross_sectional_median_stock_vol);
    let cross_sectional_fair_premium_rate = (spec.baseline_atm_premium_intercept
        + spec.log_moneyness_convexity_slope * log_otm_depth
        + vol_premium_component
        + small_float_elasticity_bonus_rate
        - spec.credit_rating_haircut_rate)
        .max(-0.05);
    let orthogonal_cheapness_residual_alpha =
        cross_sectional_fair_premium_rate - observed_conversion_premium_rate;
    let volatility_orthogonalized_double_low_score =
        spec.cb_dirty_price_per_100 - 100.0 * orthogonal_cheapness_residual_alpha;
    let report = CbCrossSectionalValuationAlphaReport {
        observed_conversion_premium_rate,
        raw_double_low_score,
        cross_sectional_fair_premium_rate,
        orthogonal_cheapness_residual_alpha,
        small_float_elasticity_bonus_rate,
        volatility_orthogonalized_double_low_score,
        is_cross_sectionally_undervalued: orthogonal_cheapness_residual_alpha > 0.02,
    };
    let outputs = [
        report.observed_conversion_premium_rate,
        report.raw_double_low_score,
        report.cross_sectional_fair_premium_rate,
        report.orthogonal_cheapness_residual_alpha,
        report.small_float_elasticity_bonus_rate,
        report.volatility_orthogonalized_double_low_score,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB cross-sectional valuation-alpha result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Inputs for a fixed-income-plus CPPI/TIPP convertible-bond budget.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFixedIncomePlusCppiAllocatorSpec {
    pub current_portfolio_nav: f64,
    pub rolling_high_watermark_nav: f64,
    pub mandate_max_drawdown_tolerance: f64,
    pub remaining_horizon_years: f64,
    pub core_straight_bond_carry_yield: f64,
    pub cb_sleeve_distance_to_bond_floor_pct: f64,
    pub cb_credit_migration_stress_haircut_pct: f64,
    pub mandate_max_cb_weight_cap: f64,
}

impl CbFixedIncomePlusCppiAllocatorSpec {
    /// Derive the investment horizon and CB floor distance from the core bridge.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        current_portfolio_nav: f64,
        rolling_high_watermark_nav: f64,
        mandate_max_drawdown_tolerance: f64,
        core_straight_bond_carry_yield: f64,
        cb_credit_migration_stress_haircut_pct: f64,
        mandate_max_cb_weight_cap: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            current_portfolio_nav,
            rolling_high_watermark_nav,
            mandate_max_drawdown_tolerance,
            remaining_horizon_years: bridge.remaining_maturity_years.clamp(0.10, 3.0),
            core_straight_bond_carry_yield,
            cb_sleeve_distance_to_bond_floor_pct: ((bridge.effective_dirty_price_per_100
                - bridge.engine_bond_floor_per_100)
                .max(0.0)
                / bridge.effective_dirty_price_per_100)
                .clamp(0.015, 0.50),
            cb_credit_migration_stress_haircut_pct,
            mandate_max_cb_weight_cap,
        };
        evaluate_cb_fixed_income_plus_cppi_convexity_budget(&spec)?;
        Ok(spec)
    }
}

/// CPPI/TIPP floor, cushion, stress-loss, and sleeve-allocation outputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFixedIncomePlusCppiAllocatorReport {
    pub dynamic_tipp_floor_nav: f64,
    pub present_value_bond_floor_nav: f64,
    pub available_safety_cushion_nav: f64,
    pub safety_cushion_pct_of_nav: f64,
    pub worst_case_cb_sleeve_loss_pct: f64,
    pub implied_cppi_risk_multiplier: f64,
    pub optimal_cb_sleeve_weight: f64,
    pub optimal_straight_bond_weight: f64,
    pub is_cash_lock_deleveraged: bool,
}

/// Evaluate the dynamic fixed-income-plus CPPI/TIPP convexity budget.
pub fn evaluate_cb_fixed_income_plus_cppi_convexity_budget(
    spec: &CbFixedIncomePlusCppiAllocatorSpec,
) -> Result<CbFixedIncomePlusCppiAllocatorReport, crate::errors::CcbError> {
    let finite_fields = [
        spec.current_portfolio_nav,
        spec.rolling_high_watermark_nav,
        spec.mandate_max_drawdown_tolerance,
        spec.remaining_horizon_years,
        spec.core_straight_bond_carry_yield,
        spec.cb_sleeve_distance_to_bond_floor_pct,
        spec.cb_credit_migration_stress_haircut_pct,
        spec.mandate_max_cb_weight_cap,
    ];
    let valid = all_finite(&finite_fields)
        && spec.current_portfolio_nav > 0.50
        && spec.current_portfolio_nav <= 5.0
        && spec.rolling_high_watermark_nav >= spec.current_portfolio_nav
        && spec.rolling_high_watermark_nav <= 5.0
        && spec.mandate_max_drawdown_tolerance > 0.005
        && spec.mandate_max_drawdown_tolerance <= 0.15
        && spec.remaining_horizon_years > 0.05
        && spec.remaining_horizon_years <= 3.0
        && (0.0..=0.12).contains(&spec.core_straight_bond_carry_yield)
        && spec.cb_sleeve_distance_to_bond_floor_pct > 0.01
        && spec.cb_sleeve_distance_to_bond_floor_pct <= 0.50
        && (0.0..=0.25).contains(&spec.cb_credit_migration_stress_haircut_pct)
        && spec.mandate_max_cb_weight_cap > 0.0
        && spec.mandate_max_cb_weight_cap <= 0.50;
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fixed-income-plus CPPI input is invalid".into(),
        ));
    }

    let dynamic_tipp_floor_nav =
        spec.rolling_high_watermark_nav * (1.0 - spec.mandate_max_drawdown_tolerance);
    let present_value_bond_floor_nav = dynamic_tipp_floor_nav
        * (-spec.core_straight_bond_carry_yield * spec.remaining_horizon_years).exp();
    let available_safety_cushion_nav =
        (spec.current_portfolio_nav - present_value_bond_floor_nav).max(0.0);
    let safety_cushion_pct_of_nav = available_safety_cushion_nav / spec.current_portfolio_nav;
    let worst_case_cb_sleeve_loss_pct = (spec.cb_sleeve_distance_to_bond_floor_pct
        + (1.0 - spec.cb_sleeve_distance_to_bond_floor_pct)
            * spec.cb_credit_migration_stress_haircut_pct)
        .clamp(0.01, 0.80);
    let implied_cppi_risk_multiplier = 1.0 / worst_case_cb_sleeve_loss_pct;
    let raw_cb_weight = safety_cushion_pct_of_nav * implied_cppi_risk_multiplier;
    let optimal_cb_sleeve_weight = raw_cb_weight.clamp(0.0, spec.mandate_max_cb_weight_cap);
    let optimal_straight_bond_weight = 1.0 - optimal_cb_sleeve_weight;
    let is_cash_lock_deleveraged = available_safety_cushion_nav <= 1e-6;
    let report = CbFixedIncomePlusCppiAllocatorReport {
        dynamic_tipp_floor_nav,
        present_value_bond_floor_nav,
        available_safety_cushion_nav,
        safety_cushion_pct_of_nav,
        worst_case_cb_sleeve_loss_pct,
        implied_cppi_risk_multiplier,
        optimal_cb_sleeve_weight,
        optimal_straight_bond_weight,
        is_cash_lock_deleveraged,
    };
    let outputs = [
        report.dynamic_tipp_floor_nav,
        report.present_value_bond_floor_nav,
        report.available_safety_cushion_nav,
        report.safety_cushion_pct_of_nav,
        report.worst_case_cb_sleeve_loss_pct,
        report.implied_cppi_risk_multiplier,
        report.optimal_cb_sleeve_weight,
        report.optimal_straight_bond_weight,
    ];
    if !all_finite(&outputs) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fixed-income-plus CPPI result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Double-low/three-low rotation inputs with caller-supplied return assumptions.
/// Scores use dirty prices per 100 and issue float in hundred-million yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDoubleLowThreeLowRotationalRebalanceSpec {
    pub cb_dirty_price_per_100: f64,
    pub parity_per_100: f64,
    pub pure_bond_floor_per_100: f64,
    pub remaining_maturity_years: f64,
    pub remaining_float_par_yi_yuan: f64,
    pub premium_weight_multiplier: f64,
    pub float_size_weight_per_yi: f64,
    pub entry_three_low_threshold: f64,
    pub exit_three_low_threshold: f64,
    pub call_risk_dirty_price_cap_per_100: f64,
    pub parity_dollar_gamma_per_100: f64,
    pub underlying_stock_annual_volatility: f64,
    pub annual_downward_reset_hazard_rate: f64,
    pub expected_reset_price_jump_per_100: f64,
    pub annual_portfolio_turnover_multiple: f64,
    pub round_trip_rebalance_cost_bps: f64,
}

impl CbDoubleLowThreeLowRotationalRebalanceSpec {
    /// Bridge prices, maturity, and volatility using the existing principal proxy.
    /// The core principal is per unit; replace the float with issue data when known.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        premium_weight_multiplier: f64,
        float_size_weight_per_yi: f64,
        entry_three_low_threshold: f64,
        exit_three_low_threshold: f64,
        call_risk_dirty_price_cap_per_100: f64,
        parity_dollar_gamma_per_100: f64,
        annual_downward_reset_hazard_rate: f64,
        expected_reset_price_jump_per_100: f64,
        annual_portfolio_turnover_multiple: f64,
        round_trip_rebalance_cost_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let underlying_stock_annual_volatility = ctx
            .market
            .equity_surface
            .as_ref()
            .map_or(0.30, |surface| surface.flat_volatility.clamp(0.05, 1.50));
        let spec = Self {
            cb_dirty_price_per_100: bridge.effective_dirty_price_per_100.clamp(50.0, 300.0),
            parity_per_100: bridge.parity_per_100.clamp(20.0, 300.0),
            pure_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(50.0, 150.0),
            remaining_maturity_years: bridge.remaining_maturity_years.clamp(0.10, 6.0),
            remaining_float_par_yi_yuan: (ctx.contract.state.outstanding_principal / 100.0)
                .clamp(0.30, 500.0),
            premium_weight_multiplier,
            float_size_weight_per_yi,
            entry_three_low_threshold,
            exit_three_low_threshold,
            call_risk_dirty_price_cap_per_100,
            parity_dollar_gamma_per_100,
            underlying_stock_annual_volatility,
            annual_downward_reset_hazard_rate,
            expected_reset_price_jump_per_100,
            annual_portfolio_turnover_multiple,
            round_trip_rebalance_cost_bps,
        };
        if !cb_double_low_three_low_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB double-low/three-low rotational rebalance input is invalid".into(),
            ));
        }
        let _ = evaluate_cb_double_low_three_low_rotational_rebalance(&spec)?;
        Ok(spec)
    }
}

/// Four-driver annual return attribution and a stateless hysteresis-band signal.
/// The action is +1 for entry, -1 for exit, or 0 for retaining the caller's state.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbDoubleLowThreeLowRotationalRebalanceReport {
    pub conversion_premium_rate: f64,
    pub classic_double_low_score: f64,
    pub composite_three_low_score: f64,
    pub bond_floor_pull_to_par_annual_yield: f64,
    pub asymmetric_gamma_convexity_annual_yield: f64,
    pub downward_reset_jump_annual_yield: f64,
    pub rebalance_turnover_drag_annual_rate: f64,
    pub net_expected_rotational_annual_return: f64,
    pub rotational_rebalance_action: i8,
}

fn cb_double_low_three_low_inputs_valid(spec: &CbDoubleLowThreeLowRotationalRebalanceSpec) -> bool {
    [
        spec.cb_dirty_price_per_100,
        spec.parity_per_100,
        spec.pure_bond_floor_per_100,
        spec.remaining_maturity_years,
        spec.remaining_float_par_yi_yuan,
        spec.premium_weight_multiplier,
        spec.float_size_weight_per_yi,
        spec.entry_three_low_threshold,
        spec.exit_three_low_threshold,
        spec.call_risk_dirty_price_cap_per_100,
        spec.parity_dollar_gamma_per_100,
        spec.underlying_stock_annual_volatility,
        spec.annual_downward_reset_hazard_rate,
        spec.expected_reset_price_jump_per_100,
        spec.annual_portfolio_turnover_multiple,
        spec.round_trip_rebalance_cost_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=300.0).contains(&spec.cb_dirty_price_per_100)
        && (20.0..=300.0).contains(&spec.parity_per_100)
        && (50.0..=150.0).contains(&spec.pure_bond_floor_per_100)
        && (0.10..=6.0).contains(&spec.remaining_maturity_years)
        && (0.30..=500.0).contains(&spec.remaining_float_par_yi_yuan)
        && (0.50..=2.0).contains(&spec.premium_weight_multiplier)
        && (0.0..=20.0).contains(&spec.float_size_weight_per_yi)
        && (90.0..=180.0).contains(&spec.entry_three_low_threshold)
        && spec.exit_three_low_threshold > spec.entry_three_low_threshold
        && spec.exit_three_low_threshold <= 250.0
        && (115.0..=200.0).contains(&spec.call_risk_dirty_price_cap_per_100)
        && (0.0..=150.0).contains(&spec.parity_dollar_gamma_per_100)
        && (0.05..=1.50).contains(&spec.underlying_stock_annual_volatility)
        && (0.0..=1.0).contains(&spec.annual_downward_reset_hazard_rate)
        && (0.0..=40.0).contains(&spec.expected_reset_price_jump_per_100)
        && (0.0..=24.0).contains(&spec.annual_portfolio_turnover_multiple)
        && (0.0..=200.0).contains(&spec.round_trip_rebalance_cost_bps)
}

/// Evaluate the supplied rotation proxy, not a backtest or guaranteed return.
/// The floor driver is positive floor convergence only; no coupon is added.
pub fn evaluate_cb_double_low_three_low_rotational_rebalance(
    spec: &CbDoubleLowThreeLowRotationalRebalanceSpec,
) -> Result<CbDoubleLowThreeLowRotationalRebalanceReport, crate::errors::CcbError> {
    if !cb_double_low_three_low_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB double-low/three-low rotational rebalance input is invalid".into(),
        ));
    }
    let conversion_premium_rate =
        (spec.cb_dirty_price_per_100 - spec.parity_per_100) / spec.parity_per_100;
    let classic_double_low_score = spec.cb_dirty_price_per_100
        + spec.premium_weight_multiplier * 100.0 * conversion_premium_rate;
    let composite_three_low_score =
        classic_double_low_score + spec.float_size_weight_per_yi * spec.remaining_float_par_yi_yuan;
    let bond_floor_pull_to_par_annual_yield =
        (spec.pure_bond_floor_per_100 - spec.cb_dirty_price_per_100).max(0.0)
            / (spec.cb_dirty_price_per_100 * spec.remaining_maturity_years);
    let asymmetric_gamma_convexity_annual_yield = (0.50
        * spec.parity_dollar_gamma_per_100
        * spec.underlying_stock_annual_volatility
        * spec.underlying_stock_annual_volatility)
        / spec.cb_dirty_price_per_100;
    let downward_reset_jump_annual_yield = (spec.annual_downward_reset_hazard_rate
        * spec.expected_reset_price_jump_per_100)
        / spec.cb_dirty_price_per_100;
    let rebalance_turnover_drag_annual_rate =
        spec.annual_portfolio_turnover_multiple * spec.round_trip_rebalance_cost_bps * 1e-4;
    let net_expected_rotational_annual_return = bond_floor_pull_to_par_annual_yield
        + asymmetric_gamma_convexity_annual_yield
        + downward_reset_jump_annual_yield
        - rebalance_turnover_drag_annual_rate;
    let rotational_rebalance_action = if composite_three_low_score >= spec.exit_three_low_threshold
        || spec.cb_dirty_price_per_100 >= spec.call_risk_dirty_price_cap_per_100
    {
        -1
    } else if composite_three_low_score <= spec.entry_three_low_threshold
        && spec.cb_dirty_price_per_100 < spec.call_risk_dirty_price_cap_per_100
        && net_expected_rotational_annual_return > 0.0
    {
        1
    } else {
        0
    };
    let report = CbDoubleLowThreeLowRotationalRebalanceReport {
        conversion_premium_rate,
        classic_double_low_score,
        composite_three_low_score,
        bond_floor_pull_to_par_annual_yield,
        asymmetric_gamma_convexity_annual_yield,
        downward_reset_jump_annual_yield,
        rebalance_turnover_drag_annual_rate,
        net_expected_rotational_annual_return,
        rotational_rebalance_action,
    };
    if [
        report.conversion_premium_rate,
        report.classic_double_low_score,
        report.composite_three_low_score,
        report.bond_floor_pull_to_par_annual_yield,
        report.asymmetric_gamma_convexity_annual_yield,
        report.downward_reset_jump_annual_yield,
        report.rebalance_turnover_drag_annual_rate,
        report.net_expected_rotational_annual_return,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB double-low/three-low rotational rebalance result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Institutional ownership, redemption flow, liquidity, and rebound assumptions.
/// Prices are per 100 par; notionals and turnover are in million yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInstitutionalCrowdingAndRedemptionStampedeSpec {
    pub outstanding_cb_par_million_yuan: f64,
    pub pre_shock_cb_dirty_price_per_100: f64,
    pub fundamental_fair_cb_price_per_100: f64,
    pub institutional_holding_share_of_par: f64,
    pub top10_holder_hhi_concentration: f64,
    pub fund_redemption_outflow_fraction: f64,
    pub forced_liquidation_window_trading_days: usize,
    pub normal_average_daily_turnover_million_yuan: f64,
    pub stress_liquidity_dryup_haircut: f64,
    pub fire_sale_price_impact_coeff: f64,
    pub post_stampede_mean_reversion_capture_ratio: f64,
}

impl CbInstitutionalCrowdingAndRedemptionStampedeSpec {
    /// Bridge bounded outstanding par, dirty quote, and engine fair value.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        institutional_holding_share_of_par: f64,
        top10_holder_hhi_concentration: f64,
        fund_redemption_outflow_fraction: f64,
        forced_liquidation_window_trading_days: usize,
        normal_average_daily_turnover_million_yuan: f64,
        stress_liquidity_dryup_haircut: f64,
        fire_sale_price_impact_coeff: f64,
        post_stampede_mean_reversion_capture_ratio: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            outstanding_cb_par_million_yuan: ctx
                .contract
                .state
                .outstanding_principal
                .clamp(30.0, 50_000.0),
            pre_shock_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(60.0, 300.0),
            fundamental_fair_cb_price_per_100: (bridge.engine_bond_floor_per_100
                + bridge.engine_equity_option_value_per_100)
                .clamp(60.0, 300.0),
            institutional_holding_share_of_par,
            top10_holder_hhi_concentration,
            fund_redemption_outflow_fraction,
            forced_liquidation_window_trading_days,
            normal_average_daily_turnover_million_yuan,
            stress_liquidity_dryup_haircut,
            fire_sale_price_impact_coeff,
            post_stampede_mean_reversion_capture_ratio,
        };
        let _ = evaluate_cb_institutional_crowding_and_redemption_stampede(&spec)?;
        Ok(spec)
    }
}

/// Square-root fire-sale dislocation and conditional mean-reversion diagnostics.
/// Fields ending in `pct` are decimal fractions, not percentage points.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInstitutionalCrowdingAndRedemptionStampedeReport {
    pub institutional_held_market_value_million_yuan: f64,
    pub normal_institutional_days_to_clear: f64,
    pub forced_daily_liquidation_flow_million_yuan: f64,
    pub stressed_daily_participation_multiple: f64,
    pub crowding_amplification_factor: f64,
    pub stampede_fire_sale_discount_pct: f64,
    pub trough_dislocated_cb_price_per_100: f64,
    pub expected_post_stampede_rebound_return_pct: f64,
    pub is_severe_redemption_stampede_overshoot: bool,
}

fn cb_institutional_crowding_stampede_inputs_valid(
    spec: &CbInstitutionalCrowdingAndRedemptionStampedeSpec,
) -> bool {
    [
        spec.outstanding_cb_par_million_yuan,
        spec.pre_shock_cb_dirty_price_per_100,
        spec.fundamental_fair_cb_price_per_100,
        spec.institutional_holding_share_of_par,
        spec.top10_holder_hhi_concentration,
        spec.fund_redemption_outflow_fraction,
        spec.normal_average_daily_turnover_million_yuan,
        spec.stress_liquidity_dryup_haircut,
        spec.fire_sale_price_impact_coeff,
        spec.post_stampede_mean_reversion_capture_ratio,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (30.0..=50_000.0).contains(&spec.outstanding_cb_par_million_yuan)
        && (60.0..=300.0).contains(&spec.pre_shock_cb_dirty_price_per_100)
        && (60.0..=300.0).contains(&spec.fundamental_fair_cb_price_per_100)
        && (0.05..=0.95).contains(&spec.institutional_holding_share_of_par)
        && (0.01..=1.0).contains(&spec.top10_holder_hhi_concentration)
        && (0.0..=0.80).contains(&spec.fund_redemption_outflow_fraction)
        && (1..=30).contains(&spec.forced_liquidation_window_trading_days)
        && (1.0..=10_000.0).contains(&spec.normal_average_daily_turnover_million_yuan)
        && (0.0..=0.85).contains(&spec.stress_liquidity_dryup_haircut)
        && (0.01..=0.50).contains(&spec.fire_sale_price_impact_coeff)
        && (0.0..=1.0).contains(&spec.post_stampede_mean_reversion_capture_ratio)
}

/// Compare forced liquidation with stressed turnover using the specified impact
/// cap and price floor. Fair value and the rebound capture ratio are scenarios,
/// not calibrated forecasts or a guarantee that a conversion exit is executable.
pub fn evaluate_cb_institutional_crowding_and_redemption_stampede(
    spec: &CbInstitutionalCrowdingAndRedemptionStampedeSpec,
) -> Result<CbInstitutionalCrowdingAndRedemptionStampedeReport, crate::errors::CcbError> {
    if !cb_institutional_crowding_stampede_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB institutional crowding and redemption stampede input is invalid".into(),
        ));
    }
    let institutional_held_market_value_million_yuan = spec.outstanding_cb_par_million_yuan
        * (spec.pre_shock_cb_dirty_price_per_100 / 100.0)
        * spec.institutional_holding_share_of_par;
    let normal_institutional_days_to_clear = institutional_held_market_value_million_yuan
        / spec.normal_average_daily_turnover_million_yuan;
    let forced_daily_liquidation_flow_million_yuan = (institutional_held_market_value_million_yuan
        * spec.fund_redemption_outflow_fraction)
        / (spec.forced_liquidation_window_trading_days as f64);
    let stressed_adv = spec.normal_average_daily_turnover_million_yuan
        * (1.0 - spec.stress_liquidity_dryup_haircut);
    let stressed_daily_participation_multiple =
        forced_daily_liquidation_flow_million_yuan / stressed_adv;
    let crowding_amplification_factor =
        1.0 + spec.top10_holder_hhi_concentration * spec.institutional_holding_share_of_par;
    let stampede_fire_sale_discount_pct = (spec.fire_sale_price_impact_coeff
        * crowding_amplification_factor
        * stressed_daily_participation_multiple.sqrt())
    .min(0.45);
    let trough_dislocated_cb_price_per_100 =
        (spec.pre_shock_cb_dirty_price_per_100 * (1.0 - stampede_fire_sale_discount_pct)).max(40.0);
    let expected_post_stampede_rebound_return_pct = (spec
        .post_stampede_mean_reversion_capture_ratio
        * (spec.fundamental_fair_cb_price_per_100 - trough_dislocated_cb_price_per_100).max(0.0))
        / trough_dislocated_cb_price_per_100;
    let is_severe_redemption_stampede_overshoot = stampede_fire_sale_discount_pct >= 0.08
        && trough_dislocated_cb_price_per_100 < 0.92 * spec.fundamental_fair_cb_price_per_100;
    let report = CbInstitutionalCrowdingAndRedemptionStampedeReport {
        institutional_held_market_value_million_yuan,
        normal_institutional_days_to_clear,
        forced_daily_liquidation_flow_million_yuan,
        stressed_daily_participation_multiple,
        crowding_amplification_factor,
        stampede_fire_sale_discount_pct,
        trough_dislocated_cb_price_per_100,
        expected_post_stampede_rebound_return_pct,
        is_severe_redemption_stampede_overshoot,
    };
    if [
        report.institutional_held_market_value_million_yuan,
        report.normal_institutional_days_to_clear,
        report.forced_daily_liquidation_flow_million_yuan,
        report.stressed_daily_participation_multiple,
        report.crowding_amplification_factor,
        report.stampede_fire_sale_discount_pct,
        report.trough_dislocated_cb_price_per_100,
        report.expected_post_stampede_rebound_return_pct,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB institutional crowding and redemption stampede result is non-finite".into(),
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

/// Supplied C-ROSS and bank risk-weight capital assumptions, not a regulatory
/// classification engine. Returns and funding costs are annual fractions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRegulatoryCapitalAndRarocSpec {
    pub allocation_market_value_million_yuan: f64,
    pub expected_cb_annual_return: f64,
    pub liability_funding_cost_annual: f64,
    pub c_ross_rating_base_factor: f64,
    pub c_ross_equity_characteristic_k: f64,
    pub is_non_look_through_product: bool,
    pub non_look_through_penalty_surcharge: f64,
    pub bank_cb_rwa_weight: f64,
    pub bank_target_capital_adequacy_ratio: f64,
    pub institutional_roe_hurdle_rate: f64,
}

impl CbRegulatoryCapitalAndRarocSpec {
    /// Use the context principal proxy and normalized prices for capital inputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        expected_cb_annual_return: f64,
        liability_funding_cost_annual: f64,
        c_ross_rating_base_factor: f64,
        is_non_look_through_product: bool,
        non_look_through_penalty_surcharge: f64,
        bank_cb_rwa_weight: f64,
        bank_target_capital_adequacy_ratio: f64,
        institutional_roe_hurdle_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            allocation_market_value_million_yuan: (ctx.contract.state.outstanding_principal
                * (bridge.effective_dirty_price_per_100 / 100.0))
                .clamp(1.0, 50_000.0),
            expected_cb_annual_return,
            liability_funding_cost_annual,
            c_ross_rating_base_factor,
            c_ross_equity_characteristic_k: ((bridge.parity_per_100
                - bridge.engine_bond_floor_per_100)
                / bridge.effective_dirty_price_per_100)
                .clamp(-0.20, 0.60),
            is_non_look_through_product,
            non_look_through_penalty_surcharge,
            bank_cb_rwa_weight,
            bank_target_capital_adequacy_ratio,
            institutional_roe_hurdle_rate,
        };
        let _ = evaluate_cb_regulatory_capital_and_raroc(&candidate)?;
        Ok(candidate)
    }
}

/// Standalone capital consumption and net-spread returns on that capital.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbRegulatoryCapitalAndRarocReport {
    pub net_annual_investment_spread: f64,
    pub net_annual_spread_income_million_yuan: f64,
    pub insurer_c_ross_effective_capital_factor: f64,
    pub insurer_minimum_capital_charge_million_yuan: f64,
    pub insurer_raroc_annual: f64,
    pub bank_rwa_equivalent_million_yuan: f64,
    pub bank_regulatory_capital_charge_million_yuan: f64,
    pub bank_raroc_annual: f64,
    pub passes_insurer_roe_hurdle: bool,
    pub passes_bank_roe_hurdle: bool,
}

/// Evaluate the specified multiplicative capital charges and inclusive hurdles.
pub fn evaluate_cb_regulatory_capital_and_raroc(
    spec: &CbRegulatoryCapitalAndRarocSpec,
) -> Result<CbRegulatoryCapitalAndRarocReport, crate::errors::CcbError> {
    let valid = [
        spec.allocation_market_value_million_yuan,
        spec.expected_cb_annual_return,
        spec.liability_funding_cost_annual,
        spec.c_ross_rating_base_factor,
        spec.c_ross_equity_characteristic_k,
        spec.non_look_through_penalty_surcharge,
        spec.bank_cb_rwa_weight,
        spec.bank_target_capital_adequacy_ratio,
        spec.institutional_roe_hurdle_rate,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (1.0..=50_000.0).contains(&spec.allocation_market_value_million_yuan)
        && (-0.20..=0.50).contains(&spec.expected_cb_annual_return)
        && (0.005..=0.10).contains(&spec.liability_funding_cost_annual)
        && (0.08..=0.60).contains(&spec.c_ross_rating_base_factor)
        && (-0.20..=0.60).contains(&spec.c_ross_equity_characteristic_k)
        && (0.0..=0.50).contains(&spec.non_look_through_penalty_surcharge)
        && (0.20..=4.00).contains(&spec.bank_cb_rwa_weight)
        && (0.08..=0.20).contains(&spec.bank_target_capital_adequacy_ratio)
        && (0.03..=0.30).contains(&spec.institutional_roe_hurdle_rate);
    if !valid {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb regulatory capital and raroc spec".into(),
        ));
    }
    let net_annual_investment_spread =
        spec.expected_cb_annual_return - spec.liability_funding_cost_annual;
    let net_annual_spread_income_million_yuan =
        spec.allocation_market_value_million_yuan * net_annual_investment_spread;
    let look_through_multiplier = if spec.is_non_look_through_product {
        1.0 + spec.non_look_through_penalty_surcharge
    } else {
        1.0
    };
    let insurer_c_ross_effective_capital_factor = spec.c_ross_rating_base_factor
        * (1.0 + spec.c_ross_equity_characteristic_k)
        * look_through_multiplier;
    let insurer_minimum_capital_charge_million_yuan =
        spec.allocation_market_value_million_yuan * insurer_c_ross_effective_capital_factor;
    let insurer_raroc_annual =
        net_annual_investment_spread / insurer_c_ross_effective_capital_factor;
    let bank_rwa_equivalent_million_yuan =
        spec.allocation_market_value_million_yuan * spec.bank_cb_rwa_weight;
    let bank_effective_capital_factor =
        spec.bank_cb_rwa_weight * spec.bank_target_capital_adequacy_ratio;
    let bank_regulatory_capital_charge_million_yuan =
        spec.allocation_market_value_million_yuan * bank_effective_capital_factor;
    let bank_raroc_annual = net_annual_investment_spread / bank_effective_capital_factor;
    let passes_insurer_roe_hurdle = insurer_raroc_annual >= spec.institutional_roe_hurdle_rate;
    let passes_bank_roe_hurdle = bank_raroc_annual >= spec.institutional_roe_hurdle_rate;
    let report = CbRegulatoryCapitalAndRarocReport {
        net_annual_investment_spread,
        net_annual_spread_income_million_yuan,
        insurer_c_ross_effective_capital_factor,
        insurer_minimum_capital_charge_million_yuan,
        insurer_raroc_annual,
        bank_rwa_equivalent_million_yuan,
        bank_regulatory_capital_charge_million_yuan,
        bank_raroc_annual,
        passes_insurer_roe_hurdle,
        passes_bank_roe_hurdle,
    };
    if [
        report.net_annual_investment_spread,
        report.net_annual_spread_income_million_yuan,
        report.insurer_c_ross_effective_capital_factor,
        report.insurer_minimum_capital_charge_million_yuan,
        report.insurer_raroc_annual,
        report.bank_rwa_equivalent_million_yuan,
        report.bank_regulatory_capital_charge_million_yuan,
        report.bank_raroc_annual,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidSpec(
            "invalid cb regulatory capital and raroc spec".into(),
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

/// Quarter-end mandate-reduction scenario in million yuan and per-100 prices.
/// Mandate eligibility, conversion eligibility, and reporting dates are external.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFundQuarterEndStyleDriftAndConversionSwitchSpec {
    pub fund_total_net_assets_million_yuan: f64,
    pub current_cb_portfolio_weight: f64,
    pub mandate_max_cb_portfolio_weight: f64,
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub remaining_window_dressing_trading_days: usize,
    pub cb_average_daily_turnover_million_yuan: f64,
    pub cb_secondary_market_impact_coeff_bps: f64,
    pub converted_stock_t1_disposal_slippage_bps: f64,
    pub quarter_end_crowding_multiplier: f64,
}

impl CbFundQuarterEndStyleDriftAndConversionSwitchSpec {
    /// Resolve dirty price and parity without clamping the bridge outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        fund_total_net_assets_million_yuan: f64,
        current_cb_portfolio_weight: f64,
        mandate_max_cb_portfolio_weight: f64,
        remaining_window_dressing_trading_days: usize,
        cb_average_daily_turnover_million_yuan: f64,
        cb_secondary_market_impact_coeff_bps: f64,
        converted_stock_t1_disposal_slippage_bps: f64,
        quarter_end_crowding_multiplier: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            fund_total_net_assets_million_yuan,
            current_cb_portfolio_weight,
            mandate_max_cb_portfolio_weight,
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_conversion_parity_per_100: bridge.parity_per_100,
            remaining_window_dressing_trading_days,
            cb_average_daily_turnover_million_yuan,
            cb_secondary_market_impact_coeff_bps,
            converted_stock_t1_disposal_slippage_bps,
            quarter_end_crowding_multiplier,
        };
        if !cb_fund_quarter_end_style_drift_inputs_valid(&spec) {
            return Err(crate::errors::CcbError::InvalidMarketData(
                "CB fund quarter-end style drift and conversion switch input is invalid".into(),
            ));
        }
        Ok(spec)
    }
}

/// Rebalance costs under the prescribed squared cost-ratio allocation rule.
/// The named optimal/minimum fields retain that rule, not a general optimizer.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbFundQuarterEndStyleDriftAndConversionSwitchReport {
    pub excess_cb_weight_over_mandate: f64,
    pub mandatory_cb_reduction_market_value_million_yuan: f64,
    pub mandatory_cb_reduction_par_million_yuan: f64,
    pub current_conversion_premium_rate: f64,
    pub pure_secondary_sale_daily_adv_participation: f64,
    pub pure_secondary_sale_all_in_cost_bps: f64,
    pub conversion_switch_premium_forfeiture_bps: f64,
    pub conversion_switch_all_in_cost_bps: f64,
    pub optimal_conversion_switch_share_of_reduction: f64,
    pub minimum_compliance_rebalance_cost_million_yuan: f64,
    pub fund_nav_window_dressing_drag_bps: f64,
    pub recommends_conversion_switch_over_secondary_sale: bool,
}

fn cb_fund_quarter_end_style_drift_inputs_valid(
    spec: &CbFundQuarterEndStyleDriftAndConversionSwitchSpec,
) -> bool {
    [
        spec.fund_total_net_assets_million_yuan,
        spec.current_cb_portfolio_weight,
        spec.mandate_max_cb_portfolio_weight,
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.cb_average_daily_turnover_million_yuan,
        spec.cb_secondary_market_impact_coeff_bps,
        spec.converted_stock_t1_disposal_slippage_bps,
        spec.quarter_end_crowding_multiplier,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=500_000.0).contains(&spec.fund_total_net_assets_million_yuan)
        && (0.01..=0.95).contains(&spec.current_cb_portfolio_weight)
        && (0.0..=0.80).contains(&spec.mandate_max_cb_portfolio_weight)
        && spec.mandate_max_cb_portfolio_weight <= spec.current_cb_portfolio_weight
        && (60.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (30.0..=400.0).contains(&spec.current_conversion_parity_per_100)
        && (1..=20).contains(&spec.remaining_window_dressing_trading_days)
        && (1.0..=20_000.0).contains(&spec.cb_average_daily_turnover_million_yuan)
        && (1.0..=500.0).contains(&spec.cb_secondary_market_impact_coeff_bps)
        && (0.0..=300.0).contains(&spec.converted_stock_t1_disposal_slippage_bps)
        && (1.0..=4.0).contains(&spec.quarter_end_crowding_multiplier)
}

/// Compare secondary-market impact with conversion premium forfeiture and T+1
/// disposal slippage. No stock-mandate capacity or execution guarantee is implied.
pub fn evaluate_cb_fund_quarter_end_style_drift_and_conversion_switch(
    spec: &CbFundQuarterEndStyleDriftAndConversionSwitchSpec,
) -> Result<CbFundQuarterEndStyleDriftAndConversionSwitchReport, crate::errors::CcbError> {
    if !cb_fund_quarter_end_style_drift_inputs_valid(spec) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fund quarter-end style drift and conversion switch input is invalid".into(),
        ));
    }
    let excess_cb_weight_over_mandate =
        (spec.current_cb_portfolio_weight - spec.mandate_max_cb_portfolio_weight).max(0.0);
    let mandatory_cb_reduction_market_value_million_yuan =
        spec.fund_total_net_assets_million_yuan * excess_cb_weight_over_mandate;
    let mandatory_cb_reduction_par_million_yuan = mandatory_cb_reduction_market_value_million_yuan
        / (spec.current_cb_dirty_price_per_100 / 100.0);
    let current_conversion_premium_rate = (spec.current_cb_dirty_price_per_100
        - spec.current_conversion_parity_per_100)
        / spec.current_conversion_parity_per_100;
    let daily_sale_notional = mandatory_cb_reduction_market_value_million_yuan
        / (spec.remaining_window_dressing_trading_days as f64);
    let pure_secondary_sale_daily_adv_participation =
        daily_sale_notional / spec.cb_average_daily_turnover_million_yuan;
    let pure_secondary_sale_all_in_cost_bps = spec.cb_secondary_market_impact_coeff_bps
        * spec.quarter_end_crowding_multiplier
        * pure_secondary_sale_daily_adv_participation.sqrt();
    let conversion_switch_premium_forfeiture_bps = ((spec.current_cb_dirty_price_per_100
        - spec.current_conversion_parity_per_100)
        / spec.current_cb_dirty_price_per_100)
        * 10_000.0;
    let conversion_switch_all_in_cost_bps = (conversion_switch_premium_forfeiture_bps
        + spec.converted_stock_t1_disposal_slippage_bps)
        .max(0.0);
    let optimal_conversion_switch_share_of_reduction =
        if mandatory_cb_reduction_market_value_million_yuan <= 1e-12 {
            0.0
        } else if conversion_switch_all_in_cost_bps <= 0.0 {
            1.0
        } else {
            let secondary_retain_share = (conversion_switch_all_in_cost_bps
                / pure_secondary_sale_all_in_cost_bps.max(1e-6))
            .powi(2)
            .clamp(0.0, 1.0);
            1.0 - secondary_retain_share
        };
    let w = optimal_conversion_switch_share_of_reduction;
    let effective_blended_cost_bps = w * conversion_switch_all_in_cost_bps
        + (1.0 - w) * pure_secondary_sale_all_in_cost_bps * (1.0 - w).sqrt();
    let minimum_compliance_rebalance_cost_million_yuan =
        mandatory_cb_reduction_market_value_million_yuan * (effective_blended_cost_bps * 1e-4);
    let fund_nav_window_dressing_drag_bps = (minimum_compliance_rebalance_cost_million_yuan
        / spec.fund_total_net_assets_million_yuan)
        * 10_000.0;
    let recommends_conversion_switch_over_secondary_sale =
        conversion_switch_all_in_cost_bps < pure_secondary_sale_all_in_cost_bps;
    let report = CbFundQuarterEndStyleDriftAndConversionSwitchReport {
        excess_cb_weight_over_mandate,
        mandatory_cb_reduction_market_value_million_yuan,
        mandatory_cb_reduction_par_million_yuan,
        current_conversion_premium_rate,
        pure_secondary_sale_daily_adv_participation,
        pure_secondary_sale_all_in_cost_bps,
        conversion_switch_premium_forfeiture_bps,
        conversion_switch_all_in_cost_bps,
        optimal_conversion_switch_share_of_reduction,
        minimum_compliance_rebalance_cost_million_yuan,
        fund_nav_window_dressing_drag_bps,
        recommends_conversion_switch_over_secondary_sale,
    };
    if [
        report.excess_cb_weight_over_mandate,
        report.mandatory_cb_reduction_market_value_million_yuan,
        report.mandatory_cb_reduction_par_million_yuan,
        report.current_conversion_premium_rate,
        report.pure_secondary_sale_daily_adv_participation,
        report.pure_secondary_sale_all_in_cost_bps,
        report.conversion_switch_premium_forfeiture_bps,
        report.conversion_switch_all_in_cost_bps,
        report.optimal_conversion_switch_share_of_reduction,
        report.minimum_compliance_rebalance_cost_million_yuan,
        report.fund_nav_window_dressing_drag_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB fund quarter-end style drift and conversion switch result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Fund/manager concentration, contract equity-exposure, and gross-leverage
/// scenario limits. Ratios and the remediation window are caller assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMutualFundMandateConcentrationAndLeverageCapSpec {
    pub fund_nav_yuan: f64,
    pub fund_total_gross_assets_yuan: f64,
    pub statutory_max_leverage_ratio: f64,
    pub target_cb_holding_market_value_yuan: f64,
    pub same_issuer_equity_holding_market_value_yuan: f64,
    pub single_issuer_nav_cap_ratio: f64,
    pub target_cb_total_issue_market_value_yuan: f64,
    pub manager_complex_aggregate_cb_holding_yuan: f64,
    pub single_manager_issue_cap_ratio: f64,
    pub portfolio_total_equity_and_cb_delta_exposure_yuan: f64,
    pub mandate_equity_exposure_cap_ratio: f64,
    pub statutory_remediation_trading_days: usize,
}

impl CbMutualFundMandateConcentrationAndLeverageCapSpec {
    /// Mark par holdings at the effective dirty quote. The issue-size proxy
    /// treats resolved principal as million yuan, with a one-million floor;
    /// the exposure proxy counts the whole CB market value, not a model delta.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        fund_nav_yuan: f64,
        fund_total_gross_assets_yuan: f64,
        statutory_max_leverage_ratio: f64,
        target_cb_holding_par_yuan: f64,
        same_issuer_equity_holding_shares: f64,
        single_issuer_nav_cap_ratio: f64,
        manager_complex_aggregate_cb_par_yuan: f64,
        single_manager_issue_cap_ratio: f64,
        portfolio_other_equity_exposure_yuan: f64,
        mandate_equity_exposure_cap_ratio: f64,
        statutory_remediation_trading_days: usize,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let target_cb_holding_market_value_yuan =
            target_cb_holding_par_yuan * bridge.effective_dirty_price_per_100 / 100.0;
        let same_issuer_equity_holding_market_value_yuan =
            same_issuer_equity_holding_shares * ctx.market.spot;
        let target_cb_total_issue_market_value_yuan =
            (ctx.contract.state.outstanding_principal * 1_000_000.0).max(1_000_000.0)
                * bridge.effective_dirty_price_per_100
                / 100.0;
        let manager_complex_aggregate_cb_holding_yuan =
            manager_complex_aggregate_cb_par_yuan * bridge.effective_dirty_price_per_100 / 100.0;
        let portfolio_total_equity_and_cb_delta_exposure_yuan = portfolio_other_equity_exposure_yuan
            + same_issuer_equity_holding_market_value_yuan
            + target_cb_holding_market_value_yuan;
        let candidate = Self {
            fund_nav_yuan,
            fund_total_gross_assets_yuan,
            statutory_max_leverage_ratio,
            target_cb_holding_market_value_yuan,
            same_issuer_equity_holding_market_value_yuan,
            single_issuer_nav_cap_ratio,
            target_cb_total_issue_market_value_yuan,
            manager_complex_aggregate_cb_holding_yuan,
            single_manager_issue_cap_ratio,
            portfolio_total_equity_and_cb_delta_exposure_yuan,
            mandate_equity_exposure_cap_ratio,
            statutory_remediation_trading_days,
        };
        evaluate_cb_mutual_fund_mandate_concentration_and_leverage_cap(&candidate)?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbMutualFundMandateConcentrationAndLeverageCapReport {
    pub current_leverage_ratio: f64,
    pub excess_leverage_deleverage_required_yuan: f64,
    pub single_issuer_combined_nav_weight: f64,
    pub single_issuer_excess_holding_yuan: f64,
    pub manager_complex_issue_concentration_ratio: f64,
    pub manager_complex_excess_holding_yuan: f64,
    pub portfolio_equity_delta_nav_weight: f64,
    pub mandate_equity_delta_excess_yuan: f64,
    pub binding_forced_cb_sell_down_yuan: f64,
    pub daily_remediation_liquidation_pace_yuan: f64,
    pub breaches_double_ten_or_mandate_cap: bool,
}

/// Apply the supplied double-ten/mandate limits and pro-rata manager allocation.
/// Leverage excess is reported separately: it flags a breach but is deliberately
/// excluded from the CB sell-down maximum. Selling all held CBs need not cure
/// a portfolio-wide breach, and the pace is not an executable trading schedule.
pub fn evaluate_cb_mutual_fund_mandate_concentration_and_leverage_cap(
    spec: &CbMutualFundMandateConcentrationAndLeverageCapSpec,
) -> Result<CbMutualFundMandateConcentrationAndLeverageCapReport, crate::errors::CcbError> {
    let invalid = || {
        crate::errors::CcbError::InvalidSpec(
            "invalid cb mutual fund mandate concentration and leverage cap spec".to_string(),
        )
    };
    if [
        spec.fund_nav_yuan,
        spec.fund_total_gross_assets_yuan,
        spec.statutory_max_leverage_ratio,
        spec.target_cb_holding_market_value_yuan,
        spec.same_issuer_equity_holding_market_value_yuan,
        spec.single_issuer_nav_cap_ratio,
        spec.target_cb_total_issue_market_value_yuan,
        spec.manager_complex_aggregate_cb_holding_yuan,
        spec.single_manager_issue_cap_ratio,
        spec.portfolio_total_equity_and_cb_delta_exposure_yuan,
        spec.mandate_equity_exposure_cap_ratio,
    ]
    .iter()
    .any(|value| !value.is_finite())
        || spec.fund_nav_yuan <= 0.0
        || spec.fund_total_gross_assets_yuan < spec.fund_nav_yuan
        || !(1.0..=2.5).contains(&spec.statutory_max_leverage_ratio)
        || spec.target_cb_holding_market_value_yuan < 0.0
        || spec.same_issuer_equity_holding_market_value_yuan < 0.0
        || spec.single_issuer_nav_cap_ratio <= 0.0
        || spec.single_issuer_nav_cap_ratio > 0.50
        || spec.target_cb_total_issue_market_value_yuan <= 0.0
        || spec.manager_complex_aggregate_cb_holding_yuan < spec.target_cb_holding_market_value_yuan
        || spec.single_manager_issue_cap_ratio <= 0.0
        || spec.single_manager_issue_cap_ratio > 0.50
        || spec.portfolio_total_equity_and_cb_delta_exposure_yuan < 0.0
        || spec.mandate_equity_exposure_cap_ratio <= 0.0
        || spec.mandate_equity_exposure_cap_ratio > 1.0
        || !(1..=30).contains(&spec.statutory_remediation_trading_days)
    {
        return Err(invalid());
    }
    let current_leverage_ratio = spec.fund_total_gross_assets_yuan / spec.fund_nav_yuan;
    let excess_leverage_deleverage_required_yuan = (spec.fund_total_gross_assets_yuan
        - spec.fund_nav_yuan * spec.statutory_max_leverage_ratio)
        .max(0.0);
    let single_issuer_combined_nav_weight = (spec.target_cb_holding_market_value_yuan
        + spec.same_issuer_equity_holding_market_value_yuan)
        / spec.fund_nav_yuan;
    let single_issuer_excess_holding_yuan = (spec.target_cb_holding_market_value_yuan
        + spec.same_issuer_equity_holding_market_value_yuan
        - spec.fund_nav_yuan * spec.single_issuer_nav_cap_ratio)
        .max(0.0);
    let manager_complex_issue_concentration_ratio = spec.manager_complex_aggregate_cb_holding_yuan
        / spec.target_cb_total_issue_market_value_yuan;
    let manager_complex_excess_holding_yuan = (spec.manager_complex_aggregate_cb_holding_yuan
        - spec.target_cb_total_issue_market_value_yuan * spec.single_manager_issue_cap_ratio)
        .max(0.0);
    let portfolio_equity_delta_nav_weight =
        spec.portfolio_total_equity_and_cb_delta_exposure_yuan / spec.fund_nav_yuan;
    let mandate_equity_delta_excess_yuan = (spec.portfolio_total_equity_and_cb_delta_exposure_yuan
        - spec.fund_nav_yuan * spec.mandate_equity_exposure_cap_ratio)
        .max(0.0);
    let fund_share_of_manager_excess = if spec.manager_complex_aggregate_cb_holding_yuan > 0.0 {
        manager_complex_excess_holding_yuan
            * (spec.target_cb_holding_market_value_yuan
                / spec.manager_complex_aggregate_cb_holding_yuan)
    } else {
        0.0
    };
    let binding_forced_cb_sell_down_yuan = single_issuer_excess_holding_yuan
        .max(fund_share_of_manager_excess)
        .max(mandate_equity_delta_excess_yuan)
        .min(spec.target_cb_holding_market_value_yuan);
    let daily_remediation_liquidation_pace_yuan =
        binding_forced_cb_sell_down_yuan / spec.statutory_remediation_trading_days as f64;
    let breaches_double_ten_or_mandate_cap = single_issuer_excess_holding_yuan > 0.0
        || manager_complex_excess_holding_yuan > 0.0
        || mandate_equity_delta_excess_yuan > 0.0
        || excess_leverage_deleverage_required_yuan > 0.0;
    let report = CbMutualFundMandateConcentrationAndLeverageCapReport {
        current_leverage_ratio,
        excess_leverage_deleverage_required_yuan,
        single_issuer_combined_nav_weight,
        single_issuer_excess_holding_yuan,
        manager_complex_issue_concentration_ratio,
        manager_complex_excess_holding_yuan,
        portfolio_equity_delta_nav_weight,
        mandate_equity_delta_excess_yuan,
        binding_forced_cb_sell_down_yuan,
        daily_remediation_liquidation_pace_yuan,
        breaches_double_ten_or_mandate_cap,
    };
    if [
        report.current_leverage_ratio,
        report.excess_leverage_deleverage_required_yuan,
        report.single_issuer_combined_nav_weight,
        report.single_issuer_excess_holding_yuan,
        report.manager_complex_issue_concentration_ratio,
        report.manager_complex_excess_holding_yuan,
        report.portfolio_equity_delta_nav_weight,
        report.mandate_equity_delta_excess_yuan,
        report.binding_forced_cb_sell_down_yuan,
        report.daily_remediation_liquidation_pace_yuan,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Bank WMP amortized-cost smoothing and one-step redemption/fire-sale scenario.
/// Bucket eligibility, NAV reporting and liquidation priority are caller inputs.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackSpec {
    pub wmp_total_aum_million_yuan: f64,
    pub cb_sleeve_portfolio_weight: f64,
    pub amortized_cost_smoothing_bucket_weight: f64,
    pub pre_shock_unit_nav: f64,
    pub straight_bond_mtm_shock_return: f64,
    pub cb_sleeve_mtm_shock_return: f64,
    pub pre_shock_cb_dirty_price_per_100: f64,
    pub baseline_non_break_par_redemption_rate: f64,
    pub break_par_panic_redemption_slope: f64,
    pub cb_priority_liquidation_multiplier: f64,
    pub cb_basket_average_daily_turnover_million_yuan: f64,
    pub cb_fire_sale_impact_coeff: f64,
}

impl CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackSpec {
    /// Use the bridge's per-100 dirty quote, clamped to the scenario price range.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        wmp_total_aum_million_yuan: f64,
        cb_sleeve_portfolio_weight: f64,
        amortized_cost_smoothing_bucket_weight: f64,
        pre_shock_unit_nav: f64,
        straight_bond_mtm_shock_return: f64,
        cb_sleeve_mtm_shock_return: f64,
        baseline_non_break_par_redemption_rate: f64,
        break_par_panic_redemption_slope: f64,
        cb_priority_liquidation_multiplier: f64,
        cb_basket_average_daily_turnover_million_yuan: f64,
        cb_fire_sale_impact_coeff: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            wmp_total_aum_million_yuan,
            cb_sleeve_portfolio_weight,
            amortized_cost_smoothing_bucket_weight,
            pre_shock_unit_nav,
            straight_bond_mtm_shock_return,
            cb_sleeve_mtm_shock_return,
            pre_shock_cb_dirty_price_per_100: bridge
                .effective_dirty_price_per_100
                .clamp(70.0, 250.0),
            baseline_non_break_par_redemption_rate,
            break_par_panic_redemption_slope,
            cb_priority_liquidation_multiplier,
            cb_basket_average_daily_turnover_million_yuan,
            cb_fire_sale_impact_coeff,
        };
        evaluate_cb_bank_wealth_management_amc_nav_smoothing_and_redemption_feedback(&candidate)?;
        Ok(candidate)
    }
}

/// Reported NAV and bounded liquidation feedback, not an iterated equilibrium.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackReport {
    pub mtm_straight_bond_sleeve_weight: f64,
    pub unsmoothed_full_mtm_portfolio_return: f64,
    pub reported_smoothed_portfolio_return: f64,
    pub post_shock_reported_unit_nav: f64,
    pub breaches_retail_break_par_nav_line: bool,
    pub total_wmp_redemption_outflow_fraction: f64,
    pub total_redemption_cash_demand_million_yuan: f64,
    pub forced_cb_liquidation_notional_million_yuan: f64,
    pub wmp_redemption_cb_fire_sale_discount_per_100: f64,
    pub post_feedback_cb_dirty_price_per_100: f64,
    pub second_round_feedback_nav_drag_bps: f64,
    pub triggers_self_reinforcing_wmp_redemption_spiral: bool,
}

/// Apply a strict NAV-below-par trigger, inventory cap and square-root impact.
/// The feedback drag uses the original CB weight and uncushioned impact rate;
/// the separate price floor does not reduce that diagnostic or the discount.
pub fn evaluate_cb_bank_wealth_management_amc_nav_smoothing_and_redemption_feedback(
    spec: &CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackSpec,
) -> Result<CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB bank WMP NAV smoothing and redemption feedback input is invalid".into(),
        )
    };
    let valid = [
        spec.wmp_total_aum_million_yuan,
        spec.cb_sleeve_portfolio_weight,
        spec.amortized_cost_smoothing_bucket_weight,
        spec.pre_shock_unit_nav,
        spec.straight_bond_mtm_shock_return,
        spec.cb_sleeve_mtm_shock_return,
        spec.pre_shock_cb_dirty_price_per_100,
        spec.baseline_non_break_par_redemption_rate,
        spec.break_par_panic_redemption_slope,
        spec.cb_priority_liquidation_multiplier,
        spec.cb_basket_average_daily_turnover_million_yuan,
        spec.cb_fire_sale_impact_coeff,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=500_000.0).contains(&spec.wmp_total_aum_million_yuan)
        && (0.01..=0.30).contains(&spec.cb_sleeve_portfolio_weight)
        && (0.0..=0.50).contains(&spec.amortized_cost_smoothing_bucket_weight)
        && spec.cb_sleeve_portfolio_weight + spec.amortized_cost_smoothing_bucket_weight <= 0.90
        && (0.95..=1.30).contains(&spec.pre_shock_unit_nav)
        && (-0.15..=0.05).contains(&spec.straight_bond_mtm_shock_return)
        && (-0.35..=0.15).contains(&spec.cb_sleeve_mtm_shock_return)
        && (70.0..=250.0).contains(&spec.pre_shock_cb_dirty_price_per_100)
        && (0.0..=0.10).contains(&spec.baseline_non_break_par_redemption_rate)
        && (1.0..=30.0).contains(&spec.break_par_panic_redemption_slope)
        && (1.0..=5.0).contains(&spec.cb_priority_liquidation_multiplier)
        && (5.0..=50_000.0).contains(&spec.cb_basket_average_daily_turnover_million_yuan)
        && (0.01..=0.40).contains(&spec.cb_fire_sale_impact_coeff);
    if !valid {
        return Err(invalid());
    }
    let mtm_straight_bond_sleeve_weight =
        1.0 - spec.cb_sleeve_portfolio_weight - spec.amortized_cost_smoothing_bucket_weight;
    let unsmoothed_full_mtm_portfolio_return = spec.cb_sleeve_portfolio_weight
        * spec.cb_sleeve_mtm_shock_return
        + (1.0 - spec.cb_sleeve_portfolio_weight) * spec.straight_bond_mtm_shock_return;
    let reported_smoothed_portfolio_return = spec.cb_sleeve_portfolio_weight
        * spec.cb_sleeve_mtm_shock_return
        + mtm_straight_bond_sleeve_weight * spec.straight_bond_mtm_shock_return;
    let post_shock_reported_unit_nav =
        spec.pre_shock_unit_nav * (1.0 + reported_smoothed_portfolio_return);
    let breaches_retail_break_par_nav_line = post_shock_reported_unit_nav < 1.0;
    let break_par_gap = (1.0 - post_shock_reported_unit_nav).max(0.0);
    let total_wmp_redemption_outflow_fraction = (spec.baseline_non_break_par_redemption_rate
        + spec.break_par_panic_redemption_slope * break_par_gap)
        .min(0.80);
    let total_redemption_cash_demand_million_yuan = spec.wmp_total_aum_million_yuan
        * (1.0 + reported_smoothed_portfolio_return)
        * total_wmp_redemption_outflow_fraction;
    let post_shock_cb_sleeve_mv_million_yuan = spec.wmp_total_aum_million_yuan
        * spec.cb_sleeve_portfolio_weight
        * (1.0 + spec.cb_sleeve_mtm_shock_return);
    let cb_share_of_redemption =
        (spec.cb_sleeve_portfolio_weight * spec.cb_priority_liquidation_multiplier).min(1.0);
    let forced_cb_liquidation_notional_million_yuan = (total_redemption_cash_demand_million_yuan
        * cb_share_of_redemption)
        .min(post_shock_cb_sleeve_mv_million_yuan);
    let impact_rate = (spec.cb_fire_sale_impact_coeff
        * (forced_cb_liquidation_notional_million_yuan
            / spec.cb_basket_average_daily_turnover_million_yuan)
            .sqrt())
    .min(0.30);
    let post_shock_cb_price =
        spec.pre_shock_cb_dirty_price_per_100 * (1.0 + spec.cb_sleeve_mtm_shock_return);
    let wmp_redemption_cb_fire_sale_discount_per_100 = post_shock_cb_price * impact_rate;
    let post_feedback_cb_dirty_price_per_100 =
        (post_shock_cb_price - wmp_redemption_cb_fire_sale_discount_per_100).max(40.0);
    let second_round_feedback_nav_drag_bps =
        10_000.0 * spec.cb_sleeve_portfolio_weight * impact_rate;
    let triggers_self_reinforcing_wmp_redemption_spiral =
        breaches_retail_break_par_nav_line && second_round_feedback_nav_drag_bps >= 10.0;
    let report = CbBankWealthManagementAmcNavSmoothingAndRedemptionFeedbackReport {
        mtm_straight_bond_sleeve_weight,
        unsmoothed_full_mtm_portfolio_return,
        reported_smoothed_portfolio_return,
        post_shock_reported_unit_nav,
        breaches_retail_break_par_nav_line,
        total_wmp_redemption_outflow_fraction,
        total_redemption_cash_demand_million_yuan,
        forced_cb_liquidation_notional_million_yuan,
        wmp_redemption_cb_fire_sale_discount_per_100,
        post_feedback_cb_dirty_price_per_100,
        second_round_feedback_nav_drag_bps,
        triggers_self_reinforcing_wmp_redemption_spiral,
    };
    if [
        report.mtm_straight_bond_sleeve_weight,
        report.unsmoothed_full_mtm_portfolio_return,
        report.reported_smoothed_portfolio_return,
        report.post_shock_reported_unit_nav,
        report.total_wmp_redemption_outflow_fraction,
        report.total_redemption_cash_demand_million_yuan,
        report.forced_cb_liquidation_notional_million_yuan,
        report.wmp_redemption_cb_fire_sale_discount_per_100,
        report.post_feedback_cb_dirty_price_per_100,
        report.second_round_feedback_nav_drag_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(invalid());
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

/// Stylized absolute-return mandate with asymmetric accumulation and profit
/// taking. Prices are per 100 face; mandate AUM and market turnover are yuan.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceSpec {
    pub cb_dirty_price: f64,
    pub pure_bond_value: f64,
    pub parity_value: f64,
    pub cb_effective_delta: f64,
    pub mandate_aum_cny: f64,
    pub current_cb_allocation_weight: f64,
    pub mandate_annual_max_drawdown_budget: f64,
    pub ytd_realized_portfolio_drawdown: f64,
    pub left_tail_value_entry_price_threshold: f64,
    pub right_tail_profit_taking_price_threshold: f64,
    pub max_equity_equivalent_delta_weight_cap: f64,
    pub secondary_market_daily_turnover_cny: f64,
}

impl CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceSpec {
    /// Bridge per-100 dirty price, bond floor and parity; mandate limits and
    /// effective delta remain explicit rather than inferred investment rules.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        cb_effective_delta: f64,
        mandate_aum_cny: f64,
        current_cb_allocation_weight: f64,
        mandate_annual_max_drawdown_budget: f64,
        ytd_realized_portfolio_drawdown: f64,
        left_tail_value_entry_price_threshold: f64,
        right_tail_profit_taking_price_threshold: f64,
        max_equity_equivalent_delta_weight_cap: f64,
        secondary_market_daily_turnover_cny: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            cb_dirty_price: bridge.effective_dirty_price_per_100,
            pure_bond_value: bridge.engine_bond_floor_per_100,
            parity_value: bridge.parity_per_100,
            cb_effective_delta,
            mandate_aum_cny,
            current_cb_allocation_weight,
            mandate_annual_max_drawdown_budget,
            ytd_realized_portfolio_drawdown,
            left_tail_value_entry_price_threshold,
            right_tail_profit_taking_price_threshold,
            max_equity_equivalent_delta_weight_cap,
            secondary_market_daily_turnover_cny,
        };
        let _ = evaluate_cb_nssf_and_annuity_mandate_asymmetric_drawdown_floor_and_rebalance(
            &candidate,
        )?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceReport {
    pub remaining_drawdown_cushion_pct: f64,
    pub downside_to_bond_floor_pct: f64,
    pub max_drawdown_permitted_cb_weight: f64,
    pub equity_cap_permitted_cb_weight: f64,
    pub counter_cyclical_target_cb_weight: f64,
    pub net_rebalance_order_flow_cny: f64,
    pub stabilizing_price_impact_bps: f64,
    pub regime_classification_score: f64,
    pub acting_as_left_tail_stabilizer: bool,
}

/// Apply the supplied drawdown and equity ceilings to contrarian target weights.
/// This is a scenario proxy, not a guarantee that realized losses meet a mandate.
pub fn evaluate_cb_nssf_and_annuity_mandate_asymmetric_drawdown_floor_and_rebalance(
    spec: &CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceSpec,
) -> Result<CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceReport, crate::errors::CcbError>
{
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB NSSF and annuity mandate asymmetric drawdown floor input is invalid".into(),
        )
    };
    let valid = [
        spec.cb_dirty_price,
        spec.pure_bond_value,
        spec.parity_value,
        spec.cb_effective_delta,
        spec.mandate_aum_cny,
        spec.current_cb_allocation_weight,
        spec.mandate_annual_max_drawdown_budget,
        spec.ytd_realized_portfolio_drawdown,
        spec.left_tail_value_entry_price_threshold,
        spec.right_tail_profit_taking_price_threshold,
        spec.max_equity_equivalent_delta_weight_cap,
        spec.secondary_market_daily_turnover_cny,
    ]
    .iter()
    .all(|value| value.is_finite())
        && spec.cb_dirty_price > 0.0
        && spec.pure_bond_value > 0.0
        && spec.parity_value > 0.0
        && (0.0..=1.0).contains(&spec.cb_effective_delta)
        && spec.mandate_aum_cny > 0.0
        && (0.0..=0.50).contains(&spec.current_cb_allocation_weight)
        && spec.mandate_annual_max_drawdown_budget > 0.0
        && spec.mandate_annual_max_drawdown_budget <= 0.15
        && (0.0..=0.15).contains(&spec.ytd_realized_portfolio_drawdown)
        && spec.ytd_realized_portfolio_drawdown <= spec.mandate_annual_max_drawdown_budget * 1.5
        && spec.left_tail_value_entry_price_threshold > 0.0
        && spec.right_tail_profit_taking_price_threshold
            > spec.left_tail_value_entry_price_threshold
        && spec.max_equity_equivalent_delta_weight_cap > 0.0
        && spec.max_equity_equivalent_delta_weight_cap <= 0.40
        && spec.secondary_market_daily_turnover_cny > 0.0;
    if !valid {
        return Err(invalid());
    }
    let remaining_drawdown_cushion_pct =
        (spec.mandate_annual_max_drawdown_budget - spec.ytd_realized_portfolio_drawdown).max(0.001);
    let downside_to_bond_floor_pct =
        ((spec.cb_dirty_price - spec.pure_bond_value) / spec.cb_dirty_price).max(0.01);
    let max_drawdown_permitted_cb_weight =
        (remaining_drawdown_cushion_pct / downside_to_bond_floor_pct).min(0.40);
    let equity_cap_permitted_cb_weight =
        (spec.max_equity_equivalent_delta_weight_cap / spec.cb_effective_delta.max(0.05)).min(0.40);
    let feasible_weight_ceiling =
        max_drawdown_permitted_cb_weight.min(equity_cap_permitted_cb_weight);
    let left_tail_signal = ((spec.left_tail_value_entry_price_threshold - spec.cb_dirty_price)
        / spec.left_tail_value_entry_price_threshold)
        .max(0.0);
    let right_tail_signal = ((spec.cb_dirty_price - spec.right_tail_profit_taking_price_threshold)
        / spec.right_tail_profit_taking_price_threshold)
        .max(0.0);
    let regime_classification_score = left_tail_signal - right_tail_signal;
    let raw_target_weight = spec.current_cb_allocation_weight
        * (1.0 + 1.8 * left_tail_signal - 2.2 * right_tail_signal).max(0.0);
    let counter_cyclical_target_cb_weight = raw_target_weight.min(feasible_weight_ceiling);
    let net_rebalance_order_flow_cny = (counter_cyclical_target_cb_weight
        - spec.current_cb_allocation_weight)
        * spec.mandate_aum_cny;
    let stabilizing_price_impact_bps =
        (net_rebalance_order_flow_cny / spec.secondary_market_daily_turnover_cny) * 35.0;
    let acting_as_left_tail_stabilizer = spec.cb_dirty_price
        <= spec.left_tail_value_entry_price_threshold
        && net_rebalance_order_flow_cny > 0.0;
    let report = CbNssfAndAnnuityMandateAsymmetricDrawdownFloorAndRebalanceReport {
        remaining_drawdown_cushion_pct,
        downside_to_bond_floor_pct,
        max_drawdown_permitted_cb_weight,
        equity_cap_permitted_cb_weight,
        counter_cyclical_target_cb_weight,
        net_rebalance_order_flow_cny,
        stabilizing_price_impact_bps,
        regime_classification_score,
        acting_as_left_tail_stabilizer,
    };
    if ![
        report.remaining_drawdown_cushion_pct,
        report.downside_to_bond_floor_pct,
        report.max_drawdown_permitted_cb_weight,
        report.equity_cap_permitted_cb_weight,
        report.counter_cyclical_target_cb_weight,
        report.net_rebalance_order_flow_cny,
        report.stabilizing_price_impact_bps,
        report.regime_classification_score,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied desk KPI, hard-stop and market-absorption scenario assumptions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingSpec {
    pub current_cb_dirty_price_per_100: f64,
    pub current_conversion_parity_per_100: f64,
    pub prop_desk_cb_book_notional_million_yuan: f64,
    pub ytd_realized_and_mtm_return_rate: f64,
    pub annual_absolute_return_kpi_hurdle_rate: f64,
    pub current_drawdown_from_ytd_peak_rate: f64,
    pub risk_control_hard_stop_loss_limit_rate: f64,
    pub remaining_trading_days_in_calendar_year: usize,
    pub profit_lock_trim_sensitivity: f64,
    pub cb_market_daily_absorption_turnover_million_yuan: f64,
    pub seasonal_premium_compression_elasticity_bps: f64,
}

impl CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        prop_desk_cb_book_notional_million_yuan: f64,
        ytd_realized_and_mtm_return_rate: f64,
        annual_absolute_return_kpi_hurdle_rate: f64,
        current_drawdown_from_ytd_peak_rate: f64,
        risk_control_hard_stop_loss_limit_rate: f64,
        remaining_trading_days_in_calendar_year: usize,
        profit_lock_trim_sensitivity: f64,
        cb_market_daily_absorption_turnover_million_yuan: f64,
        seasonal_premium_compression_elasticity_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate = Self {
            current_cb_dirty_price_per_100: bridge.effective_dirty_price_per_100,
            current_conversion_parity_per_100: bridge.parity_per_100,
            prop_desk_cb_book_notional_million_yuan,
            ytd_realized_and_mtm_return_rate,
            annual_absolute_return_kpi_hurdle_rate,
            current_drawdown_from_ytd_peak_rate,
            risk_control_hard_stop_loss_limit_rate,
            remaining_trading_days_in_calendar_year,
            profit_lock_trim_sensitivity,
            cb_market_daily_absorption_turnover_million_yuan,
            seasonal_premium_compression_elasticity_bps,
        };
        let _ = evaluate_cb_broker_proprietary_ficc_year_end_profit_lock_and_stop_loss_derisking(
            &candidate,
        )?;
        Ok(candidate)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingReport {
    pub year_end_seasonality_urgency_weight: f64,
    pub profit_locking_reduction_fraction: f64,
    pub stop_loss_mandatory_cut_fraction: f64,
    pub total_prop_desk_de_risking_fraction: f64,
    pub prop_desk_net_selling_flow_million_yuan: f64,
    pub daily_selling_to_market_turnover_ratio: f64,
    pub induced_conversion_premium_compression_bps: f64,
    pub post_derisking_equilibrium_cb_price_per_100: f64,
    pub is_stop_loss_risk_officer_override_active: bool,
}

/// Apply the supplied seasonal trim, hard-stop override and square-root impact.
pub fn evaluate_cb_broker_proprietary_ficc_year_end_profit_lock_and_stop_loss_derisking(
    spec: &CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingSpec,
) -> Result<
    CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB broker proprietary FICC year-end profit lock and stop-loss de-risking input is invalid".into(),
        )
    };
    let valid = [
        spec.current_cb_dirty_price_per_100,
        spec.current_conversion_parity_per_100,
        spec.prop_desk_cb_book_notional_million_yuan,
        spec.ytd_realized_and_mtm_return_rate,
        spec.annual_absolute_return_kpi_hurdle_rate,
        spec.current_drawdown_from_ytd_peak_rate,
        spec.risk_control_hard_stop_loss_limit_rate,
        spec.profit_lock_trim_sensitivity,
        spec.cb_market_daily_absorption_turnover_million_yuan,
        spec.seasonal_premium_compression_elasticity_bps,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (60.0..=400.0).contains(&spec.current_cb_dirty_price_per_100)
        && (30.0..=400.0).contains(&spec.current_conversion_parity_per_100)
        && (10.0..=50_000.0).contains(&spec.prop_desk_cb_book_notional_million_yuan)
        && (-0.25..=0.60).contains(&spec.ytd_realized_and_mtm_return_rate)
        && (0.02..=0.25).contains(&spec.annual_absolute_return_kpi_hurdle_rate)
        && (0.0..=0.25).contains(&spec.current_drawdown_from_ytd_peak_rate)
        && (0.01..=0.15).contains(&spec.risk_control_hard_stop_loss_limit_rate)
        && (1..=242).contains(&spec.remaining_trading_days_in_calendar_year)
        && (0.10..=1.00).contains(&spec.profit_lock_trim_sensitivity)
        && (5.0..=50_000.0).contains(&spec.cb_market_daily_absorption_turnover_million_yuan)
        && (5.0..=300.0).contains(&spec.seasonal_premium_compression_elasticity_bps);
    if !valid {
        return Err(invalid());
    }
    let year_end_seasonality_urgency_weight =
        (-((spec.remaining_trading_days_in_calendar_year as f64) / 45.0))
            .exp()
            .clamp(0.0, 1.0);
    let kpi_surplus_ratio = ((spec.ytd_realized_and_mtm_return_rate
        - spec.annual_absolute_return_kpi_hurdle_rate)
        / spec.annual_absolute_return_kpi_hurdle_rate)
        .max(0.0);
    let profit_locking_reduction_fraction = (year_end_seasonality_urgency_weight
        * spec.profit_lock_trim_sensitivity
        * (1.0 - (-1.5 * kpi_surplus_ratio).exp()))
    .clamp(0.0, 0.85);
    let is_stop_loss_risk_officer_override_active =
        spec.current_drawdown_from_ytd_peak_rate >= spec.risk_control_hard_stop_loss_limit_rate;
    let drawdown_utilization = (spec.current_drawdown_from_ytd_peak_rate
        / spec.risk_control_hard_stop_loss_limit_rate)
        .clamp(0.0, 1.5);
    let stop_loss_mandatory_cut_fraction = if is_stop_loss_risk_officer_override_active {
        1.0
    } else if drawdown_utilization >= 0.75 {
        ((drawdown_utilization - 0.75) / 0.25)
            .powi(2)
            .clamp(0.0, 0.90)
    } else {
        0.0
    };
    let total_prop_desk_de_risking_fraction =
        profit_locking_reduction_fraction.max(stop_loss_mandatory_cut_fraction);
    let prop_desk_net_selling_flow_million_yuan =
        spec.prop_desk_cb_book_notional_million_yuan * total_prop_desk_de_risking_fraction;
    let exec_window_days = spec.remaining_trading_days_in_calendar_year.clamp(1, 15) as f64;
    let daily_selling_to_market_turnover_ratio = (prop_desk_net_selling_flow_million_yuan
        / exec_window_days)
        / spec.cb_market_daily_absorption_turnover_million_yuan;
    let induced_conversion_premium_compression_bps = spec
        .seasonal_premium_compression_elasticity_bps
        * daily_selling_to_market_turnover_ratio.sqrt();
    let post_derisking_equilibrium_cb_price_per_100 = (spec.current_cb_dirty_price_per_100
        - spec.current_conversion_parity_per_100
            * (induced_conversion_premium_compression_bps * 1e-4))
        .max(spec.current_cb_dirty_price_per_100 * 0.75);
    let report = CbBrokerProprietaryFiccYearEndProfitLockAndStopLossDeRiskingReport {
        year_end_seasonality_urgency_weight,
        profit_locking_reduction_fraction,
        stop_loss_mandatory_cut_fraction,
        total_prop_desk_de_risking_fraction,
        prop_desk_net_selling_flow_million_yuan,
        daily_selling_to_market_turnover_ratio,
        induced_conversion_premium_compression_bps,
        post_derisking_equilibrium_cb_price_per_100,
        is_stop_loss_risk_officer_override_active,
    };
    if ![
        report.year_end_seasonality_urgency_weight,
        report.profit_locking_reduction_fraction,
        report.stop_loss_mandatory_cut_fraction,
        report.total_prop_desk_de_risking_fraction,
        report.prop_desk_net_selling_flow_million_yuan,
        report.daily_selling_to_market_turnover_ratio,
        report.induced_conversion_premium_compression_bps,
        report.post_derisking_equilibrium_cb_price_per_100,
    ]
    .iter()
    .all(|value| value.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Supplied leverage-tier and shadow-pricing stress scenario, not an eligibility determination.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeSpec {
    pub initial_fund_net_assets_million_yuan: f64,
    pub initial_total_assets_million_yuan: f64,
    pub is_closed_end_or_interval_fund: bool,
    pub cb_sleeve_allocation_of_total_assets_fraction: f64,
    pub liquid_cash_buffer_million_yuan: f64,
    pub quarter_end_redemption_fraction_of_nav: f64,
    pub pre_squeeze_shadow_nav_deviation_bps: f64,
    pub cb_market_depth_million_yuan_per_100bps_impact: f64,
    pub pre_squeeze_cb_price_yuan: f64,
    pub expected_post_quarter_rebound_capture_fraction: f64,
}

impl CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        initial_fund_net_assets_million_yuan: f64,
        initial_total_assets_million_yuan: f64,
        is_closed_end_or_interval_fund: bool,
        cb_sleeve_allocation_of_total_assets_fraction: f64,
        liquid_cash_buffer_million_yuan: f64,
        quarter_end_redemption_fraction_of_nav: f64,
        pre_squeeze_shadow_nav_deviation_bps: f64,
        cb_market_depth_million_yuan_per_100bps_impact: f64,
        expected_post_quarter_rebound_capture_fraction: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let spec = Self {
            initial_fund_net_assets_million_yuan,
            initial_total_assets_million_yuan,
            is_closed_end_or_interval_fund,
            cb_sleeve_allocation_of_total_assets_fraction,
            liquid_cash_buffer_million_yuan,
            quarter_end_redemption_fraction_of_nav,
            pre_squeeze_shadow_nav_deviation_bps,
            cb_market_depth_million_yuan_per_100bps_impact,
            pre_squeeze_cb_price_yuan: bridge.effective_dirty_price_per_100.clamp(60.0, 350.0),
            expected_post_quarter_rebound_capture_fraction,
        };
        let _ = evaluate_cb_bond_fund_leverage_tier_cap_and_shadow_nav_deviation_squeeze(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeReport {
    pub statutory_max_leverage_ratio: f64,
    pub initial_leverage_ratio: f64,
    pub post_redemption_net_assets_million_yuan: f64,
    pub cash_shortfall_for_redemption_million_yuan: f64,
    pub passive_post_redemption_leverage_ratio: f64,
    pub mandatory_deleveraging_asset_sale_million_yuan: f64,
    pub total_forced_cb_liquidation_million_yuan: f64,
    pub forced_cb_fire_sale_impact_bps: f64,
    pub post_squeeze_shadow_nav_deviation_bps: f64,
    pub triggers_25bps_shadow_nav_rebalance_corridor: bool,
    pub triggers_50bps_shadow_nav_revaluation_event: bool,
    pub fire_sale_trough_cb_price_yuan: f64,
    pub expected_liquidity_provider_rebound_return_bps: f64,
}

pub fn evaluate_cb_bond_fund_leverage_tier_cap_and_shadow_nav_deviation_squeeze(
    spec: &CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeSpec,
) -> Result<CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeReport, crate::errors::CcbError> {
    let valid = [
        spec.initial_fund_net_assets_million_yuan,
        spec.initial_total_assets_million_yuan,
        spec.cb_sleeve_allocation_of_total_assets_fraction,
        spec.liquid_cash_buffer_million_yuan,
        spec.quarter_end_redemption_fraction_of_nav,
        spec.pre_squeeze_shadow_nav_deviation_bps,
        spec.cb_market_depth_million_yuan_per_100bps_impact,
        spec.pre_squeeze_cb_price_yuan,
        spec.expected_post_quarter_rebound_capture_fraction,
    ]
    .iter()
    .all(|value| value.is_finite())
        && (50.0..=200_000.0).contains(&spec.initial_fund_net_assets_million_yuan)
        && (spec.initial_fund_net_assets_million_yuan
            ..=2.2 * spec.initial_fund_net_assets_million_yuan)
            .contains(&spec.initial_total_assets_million_yuan)
        && (0.02..=0.50).contains(&spec.cb_sleeve_allocation_of_total_assets_fraction)
        && (0.0..=0.40 * spec.initial_fund_net_assets_million_yuan)
            .contains(&spec.liquid_cash_buffer_million_yuan)
        && (0.01..=0.60).contains(&spec.quarter_end_redemption_fraction_of_nav)
        && (0.0..=100.0).contains(&spec.pre_squeeze_shadow_nav_deviation_bps)
        && (5.0..=10_000.0).contains(&spec.cb_market_depth_million_yuan_per_100bps_impact)
        && (60.0..=350.0).contains(&spec.pre_squeeze_cb_price_yuan)
        && (0.10..=1.0).contains(&spec.expected_post_quarter_rebound_capture_fraction);
    if !valid {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid cb bond fund leverage tier cap and shadow nav deviation squeeze inputs".into(),
        ));
    }
    let statutory_max_leverage_ratio = if spec.is_closed_end_or_interval_fund {
        2.00
    } else {
        1.40
    };
    let initial_leverage_ratio =
        spec.initial_total_assets_million_yuan / spec.initial_fund_net_assets_million_yuan;
    let r_demand =
        spec.initial_fund_net_assets_million_yuan * spec.quarter_end_redemption_fraction_of_nav;
    let post_redemption_net_assets_million_yuan =
        spec.initial_fund_net_assets_million_yuan - r_demand;
    let c_used = r_demand.min(spec.liquid_cash_buffer_million_yuan);
    let cash_shortfall_for_redemption_million_yuan = (r_demand - c_used).max(0.0);
    let a_after_redeem = (spec.initial_total_assets_million_yuan - r_demand)
        .max(post_redemption_net_assets_million_yuan);
    let passive_post_redemption_leverage_ratio =
        a_after_redeem / post_redemption_net_assets_million_yuan;
    let a_cap = post_redemption_net_assets_million_yuan * statutory_max_leverage_ratio;
    let mandatory_deleveraging_asset_sale_million_yuan = (a_after_redeem - a_cap).max(0.0);
    let s_cb =
        spec.initial_total_assets_million_yuan * spec.cb_sleeve_allocation_of_total_assets_fraction;
    let l_need =
        cash_shortfall_for_redemption_million_yuan + mandatory_deleveraging_asset_sale_million_yuan;
    let total_forced_cb_liquidation_million_yuan = l_need.min(s_cb);
    let forced_cb_fire_sale_impact_bps = ((total_forced_cb_liquidation_million_yuan
        / spec.cb_market_depth_million_yuan_per_100bps_impact)
        * 100.0)
        .min(1500.0);
    let post_squeeze_shadow_nav_deviation_bps = spec.pre_squeeze_shadow_nav_deviation_bps
        + forced_cb_fire_sale_impact_bps * spec.cb_sleeve_allocation_of_total_assets_fraction;
    let triggers_25bps_shadow_nav_rebalance_corridor =
        post_squeeze_shadow_nav_deviation_bps >= 25.0;
    let triggers_50bps_shadow_nav_revaluation_event = post_squeeze_shadow_nav_deviation_bps >= 50.0;
    let fire_sale_trough_cb_price_yuan =
        spec.pre_squeeze_cb_price_yuan * (1.0 - forced_cb_fire_sale_impact_bps / 10_000.0);
    let expected_liquidity_provider_rebound_return_bps = ((spec.pre_squeeze_cb_price_yuan
        - fire_sale_trough_cb_price_yuan)
        / fire_sale_trough_cb_price_yuan)
        * 10_000.0
        * spec.expected_post_quarter_rebound_capture_fraction;
    let report = CbBondFundLeverageTierCapAndShadowNavDeviationSqueezeReport {
        statutory_max_leverage_ratio,
        initial_leverage_ratio,
        post_redemption_net_assets_million_yuan,
        cash_shortfall_for_redemption_million_yuan,
        passive_post_redemption_leverage_ratio,
        mandatory_deleveraging_asset_sale_million_yuan,
        total_forced_cb_liquidation_million_yuan,
        forced_cb_fire_sale_impact_bps,
        post_squeeze_shadow_nav_deviation_bps,
        triggers_25bps_shadow_nav_rebalance_corridor,
        triggers_50bps_shadow_nav_revaluation_event,
        fire_sale_trough_cb_price_yuan,
        expected_liquidity_provider_rebound_return_bps,
    };
    if [
        report.statutory_max_leverage_ratio,
        report.initial_leverage_ratio,
        report.post_redemption_net_assets_million_yuan,
        report.cash_shortfall_for_redemption_million_yuan,
        report.passive_post_redemption_leverage_ratio,
        report.mandatory_deleveraging_asset_sale_million_yuan,
        report.total_forced_cb_liquidation_million_yuan,
        report.forced_cb_fire_sale_impact_bps,
        report.post_squeeze_shadow_nav_deviation_bps,
        report.fire_sale_trough_cb_price_yuan,
        report.expected_liquidity_provider_rebound_return_bps,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite cb bond fund leverage tier cap and shadow nav deviation squeeze report"
                .into(),
        ));
    }
    Ok(report)
}

/// C-ROSS II-style interest-rate, equity and credit minimum-capital scenario.
/// Factors and correlations are caller assumptions, not a regulatory filing.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookSpec {
    pub cb_dirty_price_per_100: f64,
    pub pure_bond_floor_per_100: f64,
    pub modified_bond_duration_years: f64,
    pub cb_equity_delta: f64,
    pub cross_ii_interest_rate_shock_factor: f64,
    pub cross_ii_base_equity_risk_factor: f64,
    pub cross_ii_characteristic_k_factor: f64,
    pub cross_ii_credit_spread_factor: f64,
    pub cross_ii_credit_default_factor: f64,
    pub correlation_ir_to_equity: f64,
    pub correlation_market_to_credit: f64,
    pub portfolio_diversification_benefit_ratio: f64,
    pub target_comprehensive_solvency_adequacy_ratio: f64,
    pub expected_annual_return_per_100_par: f64,
    pub insurer_cost_of_solvency_capital_rate: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookReport {
    pub interest_rate_risk_mcr_per_100: f64,
    pub equity_price_risk_mcr_per_100: f64,
    pub aggregated_market_risk_mcr_per_100: f64,
    pub credit_risk_mcr_per_100: f64,
    pub undiversified_sum_mcr_per_100: f64,
    pub diversified_total_mcr_per_100: f64,
    pub correlation_and_diversification_capital_saving_per_100: f64,
    pub required_actual_solvency_capital_per_100: f64,
    pub solvency_capital_charge_to_price_ratio: f64,
    pub solvency_adjusted_raroc: f64,
    pub solvency_economic_surplus_per_100: f64,
    pub is_solvency_accretive_allocation: bool,
}

impl CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookSpec {
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        modified_bond_duration_years: f64,
        cb_equity_delta: f64,
        cross_ii_interest_rate_shock_factor: f64,
        cross_ii_base_equity_risk_factor: f64,
        cross_ii_characteristic_k_factor: f64,
        cross_ii_credit_spread_factor: f64,
        cross_ii_credit_default_factor: f64,
        correlation_ir_to_equity: f64,
        correlation_market_to_credit: f64,
        portfolio_diversification_benefit_ratio: f64,
        target_comprehensive_solvency_adequacy_ratio: f64,
        expected_annual_return_per_100_par: f64,
        insurer_cost_of_solvency_capital_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_dirty_price_per_100 = bridge.effective_dirty_price_per_100.clamp(70.0, 250.0);
        let pure_bond_floor_per_100 = bridge
            .engine_bond_floor_per_100
            .clamp(50.0, cb_dirty_price_per_100);
        Ok(Self {
            cb_dirty_price_per_100,
            pure_bond_floor_per_100,
            modified_bond_duration_years,
            cb_equity_delta,
            cross_ii_interest_rate_shock_factor,
            cross_ii_base_equity_risk_factor,
            cross_ii_characteristic_k_factor,
            cross_ii_credit_spread_factor,
            cross_ii_credit_default_factor,
            correlation_ir_to_equity,
            correlation_market_to_credit,
            portfolio_diversification_benefit_ratio,
            target_comprehensive_solvency_adequacy_ratio,
            expected_annual_return_per_100_par,
            insurer_cost_of_solvency_capital_rate,
        })
    }
}

pub fn evaluate_cb_insurance_solvency_look_through_capital_charge_and_voice_book(
    spec: &CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookSpec,
) -> Result<CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookReport, crate::errors::CcbError>
{
    let domains = [
        (spec.cb_dirty_price_per_100, 70.0, 250.0),
        (
            spec.pure_bond_floor_per_100,
            50.0,
            spec.cb_dirty_price_per_100,
        ),
        (spec.modified_bond_duration_years, 0.10, 6.0),
        (spec.cb_equity_delta, 0.0, 1.0),
        (spec.cross_ii_interest_rate_shock_factor, 0.005, 0.05),
        (spec.cross_ii_base_equity_risk_factor, 0.10, 0.50),
        (spec.cross_ii_characteristic_k_factor, -0.20, 0.30),
        (spec.cross_ii_credit_spread_factor, 0.002, 0.05),
        (spec.cross_ii_credit_default_factor, 0.001, 0.15),
        (spec.correlation_ir_to_equity, -0.50, 0.50),
        (spec.correlation_market_to_credit, 0.0, 0.80),
        (spec.portfolio_diversification_benefit_ratio, 0.0, 0.35),
        (
            spec.target_comprehensive_solvency_adequacy_ratio,
            1.00,
            3.00,
        ),
        (spec.expected_annual_return_per_100_par, -10.0, 50.0),
        (spec.insurer_cost_of_solvency_capital_rate, 0.03, 0.25),
    ];
    if domains
        .iter()
        .any(|&(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "insurance solvency capital inputs are outside their finite domains".into(),
        ));
    }
    let interest_rate_risk_mcr_per_100 = spec.pure_bond_floor_per_100
        * spec.modified_bond_duration_years
        * spec.cross_ii_interest_rate_shock_factor;
    let equity_price_risk_mcr_per_100 = spec.cb_dirty_price_per_100
        * spec.cb_equity_delta
        * spec.cross_ii_base_equity_risk_factor
        * (1.0 + spec.cross_ii_characteristic_k_factor);
    let aggregated_market_risk_mcr_per_100 = (interest_rate_risk_mcr_per_100
        * interest_rate_risk_mcr_per_100
        + equity_price_risk_mcr_per_100 * equity_price_risk_mcr_per_100
        + 2.0
            * spec.correlation_ir_to_equity
            * interest_rate_risk_mcr_per_100
            * equity_price_risk_mcr_per_100)
        .max(0.0)
        .sqrt();
    let credit_risk_mcr_per_100 = spec.pure_bond_floor_per_100
        * (spec.modified_bond_duration_years * spec.cross_ii_credit_spread_factor
            + spec.cross_ii_credit_default_factor);
    let undiversified_sum_mcr_per_100 =
        interest_rate_risk_mcr_per_100 + equity_price_risk_mcr_per_100 + credit_risk_mcr_per_100;
    let raw_combined_mcr = (aggregated_market_risk_mcr_per_100
        * aggregated_market_risk_mcr_per_100
        + credit_risk_mcr_per_100 * credit_risk_mcr_per_100
        + 2.0
            * spec.correlation_market_to_credit
            * aggregated_market_risk_mcr_per_100
            * credit_risk_mcr_per_100)
        .max(0.0)
        .sqrt();
    let diversified_total_mcr_per_100 =
        raw_combined_mcr * (1.0 - spec.portfolio_diversification_benefit_ratio);
    let correlation_and_diversification_capital_saving_per_100 =
        (undiversified_sum_mcr_per_100 - diversified_total_mcr_per_100).max(0.0);
    let required_actual_solvency_capital_per_100 =
        diversified_total_mcr_per_100 * spec.target_comprehensive_solvency_adequacy_ratio;
    let solvency_capital_charge_to_price_ratio =
        required_actual_solvency_capital_per_100 / spec.cb_dirty_price_per_100;
    let solvency_adjusted_raroc =
        spec.expected_annual_return_per_100_par / required_actual_solvency_capital_per_100;
    let solvency_economic_surplus_per_100 = spec.expected_annual_return_per_100_par
        - required_actual_solvency_capital_per_100 * spec.insurer_cost_of_solvency_capital_rate;
    let is_solvency_accretive_allocation =
        solvency_adjusted_raroc >= spec.insurer_cost_of_solvency_capital_rate;
    let report = CbInsuranceSolvencyLookThroughCapitalChargeAndVoiceBookReport {
        interest_rate_risk_mcr_per_100,
        equity_price_risk_mcr_per_100,
        aggregated_market_risk_mcr_per_100,
        credit_risk_mcr_per_100,
        undiversified_sum_mcr_per_100,
        diversified_total_mcr_per_100,
        correlation_and_diversification_capital_saving_per_100,
        required_actual_solvency_capital_per_100,
        solvency_capital_charge_to_price_ratio,
        solvency_adjusted_raroc,
        solvency_economic_surplus_per_100,
        is_solvency_accretive_allocation,
    };
    if [
        report.interest_rate_risk_mcr_per_100,
        report.equity_price_risk_mcr_per_100,
        report.aggregated_market_risk_mcr_per_100,
        report.credit_risk_mcr_per_100,
        report.undiversified_sum_mcr_per_100,
        report.diversified_total_mcr_per_100,
        report.correlation_and_diversification_capital_saving_per_100,
        report.required_actual_solvency_capital_per_100,
        report.solvency_capital_charge_to_price_ratio,
        report.solvency_adjusted_raroc,
        report.solvency_economic_surplus_per_100,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "insurance solvency capital result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Supplied contractual NAV warning/stop lines and one-pass forced-sale scenario.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingSpec {
    pub fund_initial_capital_million_yuan: f64,
    pub pre_shock_unit_nav: f64,
    pub nav_warning_line: f64,
    pub nav_stop_loss_liquidation_line: f64,
    pub pre_shock_cb_gross_exposure_to_nav_ratio: f64,
    pub warning_line_max_cb_exposure_to_nav_ratio: f64,
    pub market_cb_index_drawdown_shock_ratio: f64,
    pub portfolio_cb_beta_to_index: f64,
    pub underlying_cb_portfolio_daily_turnover_million_yuan: f64,
    pub fire_sale_linear_impact_bps_per_pct_adv: f64,
    pub custodian_forced_execution_fee_bps: f64,
}

impl CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingSpec {
    /// Derive portfolio turnover from resolved outstanding principal; retain supplied scenarios.
    #[allow(clippy::too_many_arguments)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        fund_initial_capital_million_yuan: f64,
        pre_shock_unit_nav: f64,
        nav_warning_line: f64,
        nav_stop_loss_liquidation_line: f64,
        pre_shock_cb_gross_exposure_to_nav_ratio: f64,
        warning_line_max_cb_exposure_to_nav_ratio: f64,
        market_cb_index_drawdown_shock_ratio: f64,
        portfolio_cb_beta_to_index: f64,
        fire_sale_linear_impact_bps_per_pct_adv: f64,
        custodian_forced_execution_fee_bps: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let _bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let underlying_cb_portfolio_daily_turnover_million_yuan =
            (ctx.contract.state.outstanding_principal * 0.25).clamp(5.0, 50_000.0);
        Ok(Self {
            fund_initial_capital_million_yuan,
            pre_shock_unit_nav,
            nav_warning_line,
            nav_stop_loss_liquidation_line,
            pre_shock_cb_gross_exposure_to_nav_ratio,
            warning_line_max_cb_exposure_to_nav_ratio,
            market_cb_index_drawdown_shock_ratio,
            portfolio_cb_beta_to_index,
            underlying_cb_portfolio_daily_turnover_million_yuan,
            fire_sale_linear_impact_bps_per_pct_adv,
            custodian_forced_execution_fee_bps,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingReport {
    pub pre_shock_fund_nav_million_yuan: f64,
    pub pre_shock_cb_position_million_yuan: f64,
    pub direct_mark_to_market_loss_million_yuan: f64,
    pub post_shock_pre_deleveraging_unit_nav: f64,
    pub post_shock_pre_deleveraging_cb_exposure_ratio: f64,
    pub mandatory_cb_liquidation_notional_million_yuan: f64,
    pub liquidation_share_of_portfolio_adv_ratio: f64,
    pub fire_sale_slippage_and_fee_cost_bps: f64,
    pub fire_sale_execution_loss_million_yuan: f64,
    pub post_deleveraging_unit_nav: f64,
    pub breaches_warning_line: bool,
    pub triggers_mandatory_full_fund_liquidation: bool,
}

/// Mark the portfolio, sell to the warning cap (or fully below stop), then debit impact.
/// A post-sale stop breach is reported without recursively simulating a second sale.
pub fn evaluate_cb_private_fund_nav_drawdown_stop_loss_and_mandatory_deleveraging(
    spec: &CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingSpec,
) -> Result<CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingReport, crate::errors::CcbError>
{
    let domains = [
        (spec.fund_initial_capital_million_yuan, 10.0, 50_000.0),
        (spec.pre_shock_unit_nav, 0.50, 3.00),
        (spec.nav_warning_line, 0.65, 0.98),
        (
            spec.nav_stop_loss_liquidation_line,
            0.50,
            spec.nav_warning_line - 0.02,
        ),
        (spec.pre_shock_cb_gross_exposure_to_nav_ratio, 0.10, 2.50),
        (spec.warning_line_max_cb_exposure_to_nav_ratio, 0.0, 1.00),
        (spec.market_cb_index_drawdown_shock_ratio, 0.0, 0.35),
        (spec.portfolio_cb_beta_to_index, 0.20, 2.50),
        (
            spec.underlying_cb_portfolio_daily_turnover_million_yuan,
            5.0,
            100_000.0,
        ),
        (spec.fire_sale_linear_impact_bps_per_pct_adv, 0.0, 50.0),
        (spec.custodian_forced_execution_fee_bps, 0.0, 100.0),
    ];
    if domains
        .iter()
        .any(|&(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "private-fund NAV stop-loss inputs are outside their finite domains".into(),
        ));
    }
    let pre_shock_fund_nav_million_yuan =
        spec.fund_initial_capital_million_yuan * spec.pre_shock_unit_nav;
    let pre_shock_cb_position_million_yuan =
        pre_shock_fund_nav_million_yuan * spec.pre_shock_cb_gross_exposure_to_nav_ratio;
    let portfolio_drawdown_ratio =
        (spec.market_cb_index_drawdown_shock_ratio * spec.portfolio_cb_beta_to_index).min(0.95);
    let direct_mark_to_market_loss_million_yuan =
        pre_shock_cb_position_million_yuan * portfolio_drawdown_ratio;
    let post_shock_nav_million =
        (pre_shock_fund_nav_million_yuan - direct_mark_to_market_loss_million_yuan).max(0.01);
    let post_shock_pre_deleveraging_unit_nav =
        post_shock_nav_million / spec.fund_initial_capital_million_yuan;
    let post_shock_cb_position_million =
        pre_shock_cb_position_million_yuan * (1.0 - portfolio_drawdown_ratio);
    let post_shock_pre_deleveraging_cb_exposure_ratio =
        post_shock_cb_position_million / post_shock_nav_million;
    let breaches_warning_line = post_shock_pre_deleveraging_unit_nav < spec.nav_warning_line;
    let mandatory_cb_liquidation_notional_million_yuan =
        if post_shock_pre_deleveraging_unit_nav < spec.nav_stop_loss_liquidation_line {
            post_shock_cb_position_million
        } else if breaches_warning_line {
            (post_shock_cb_position_million
                - spec.warning_line_max_cb_exposure_to_nav_ratio * post_shock_nav_million)
                .max(0.0)
        } else {
            0.0
        };
    let liquidation_share_of_portfolio_adv_ratio = mandatory_cb_liquidation_notional_million_yuan
        / spec.underlying_cb_portfolio_daily_turnover_million_yuan;
    let fire_sale_slippage_and_fee_cost_bps =
        if mandatory_cb_liquidation_notional_million_yuan > 0.0 {
            spec.custodian_forced_execution_fee_bps
                + spec.fire_sale_linear_impact_bps_per_pct_adv
                    * (100.0 * liquidation_share_of_portfolio_adv_ratio)
        } else {
            0.0
        };
    let fire_sale_execution_loss_million_yuan = mandatory_cb_liquidation_notional_million_yuan
        * (fire_sale_slippage_and_fee_cost_bps * 1e-4);
    let post_deleveraging_nav_million =
        (post_shock_nav_million - fire_sale_execution_loss_million_yuan).max(0.0);
    let post_deleveraging_unit_nav =
        post_deleveraging_nav_million / spec.fund_initial_capital_million_yuan;
    let triggers_mandatory_full_fund_liquidation =
        post_deleveraging_unit_nav < spec.nav_stop_loss_liquidation_line;
    let report = CbPrivateFundNavDrawdownStopLossAndMandatoryDeleveragingReport {
        pre_shock_fund_nav_million_yuan,
        pre_shock_cb_position_million_yuan,
        direct_mark_to_market_loss_million_yuan,
        post_shock_pre_deleveraging_unit_nav,
        post_shock_pre_deleveraging_cb_exposure_ratio,
        mandatory_cb_liquidation_notional_million_yuan,
        liquidation_share_of_portfolio_adv_ratio,
        fire_sale_slippage_and_fee_cost_bps,
        fire_sale_execution_loss_million_yuan,
        post_deleveraging_unit_nav,
        breaches_warning_line,
        triggers_mandatory_full_fund_liquidation,
    };
    if [
        report.pre_shock_fund_nav_million_yuan,
        report.pre_shock_cb_position_million_yuan,
        report.direct_mark_to_market_loss_million_yuan,
        report.post_shock_pre_deleveraging_unit_nav,
        report.post_shock_pre_deleveraging_cb_exposure_ratio,
        report.mandatory_cb_liquidation_notional_million_yuan,
        report.liquidation_share_of_portfolio_adv_ratio,
        report.fire_sale_slippage_and_fee_cost_bps,
        report.fire_sale_execution_loss_million_yuan,
        report.post_deleveraging_unit_nav,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "private-fund NAV stop-loss result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// Supplied proprietary-desk accounting and risk-capital scenario. Coefficients
/// and hedge relief are caller assumptions, not regulatory eligibility decisions.
#[allow(non_snake_case)]
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalSpec {
    pub proprietary_cb_holding_market_value_million_yuan: f64,
    pub securities_firm_net_capital_million_yuan: f64,
    pub existing_non_equity_proprietary_exposure_million_yuan: f64,
    pub cb_quarterly_clean_price_return_fraction: f64,
    pub cb_quarterly_coupon_accrual_yield_fraction: f64,
    pub comparable_fvoci_straight_bond_price_return_fraction: f64,
    pub comparable_fvoci_straight_bond_coupon_yield_fraction: f64,
    pub regulatory_market_and_credit_risk_capital_coeff: f64,
    pub delta_hedge_short_stock_Or_futures_relief_ratio: f64,
    pub internal_funding_transfer_price_quarterly_rate: f64,
}

impl CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalSpec {
    /// Bridge issue principal and dirty quote; accounting scenarios stay explicit.
    #[allow(clippy::too_many_arguments, non_snake_case)]
    pub fn try_from_context(
        ctx: &CbAnalyticsContext<'_>,
        holding_fraction_of_issue: f64,
        securities_firm_net_capital_million_yuan: f64,
        existing_non_equity_proprietary_exposure_million_yuan: f64,
        cb_quarterly_clean_price_return_fraction: f64,
        cb_quarterly_coupon_accrual_yield_fraction: f64,
        comparable_fvoci_straight_bond_price_return_fraction: f64,
        comparable_fvoci_straight_bond_coupon_yield_fraction: f64,
        regulatory_market_and_credit_risk_capital_coeff: f64,
        delta_hedge_short_stock_Or_futures_relief_ratio: f64,
        internal_funding_transfer_price_quarterly_rate: f64,
    ) -> Result<Self, crate::errors::CcbError> {
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let issue_par_million = ctx
            .contract
            .state
            .outstanding_principal
            .clamp(50.0, 50_000.0);
        let dirty_per_100 = bridge.effective_dirty_price_per_100.clamp(70.0, 300.0);
        let proprietary_cb_holding_market_value_million_yuan = (issue_par_million
            * holding_fraction_of_issue.clamp(0.01, 0.50)
            * (dirty_per_100 / 100.0))
            .clamp(10.0, 50_000.0);
        Ok(Self {
            proprietary_cb_holding_market_value_million_yuan,
            securities_firm_net_capital_million_yuan,
            existing_non_equity_proprietary_exposure_million_yuan,
            cb_quarterly_clean_price_return_fraction,
            cb_quarterly_coupon_accrual_yield_fraction,
            comparable_fvoci_straight_bond_price_return_fraction,
            comparable_fvoci_straight_bond_coupon_yield_fraction,
            regulatory_market_and_credit_risk_capital_coeff,
            delta_hedge_short_stock_Or_futures_relief_ratio,
            internal_funding_transfer_price_quarterly_rate,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalReport {
    pub fvtpl_cb_quarterly_income_statement_pnl_million_yuan: f64,
    pub fvoci_straight_bond_quarterly_income_statement_pnl_million_yuan: f64,
    pub fvoci_straight_bond_oci_equity_reserve_change_million_yuan: f64,
    pub fvtpl_vs_fvoci_income_statement_volatility_amplification_million_yuan: f64,
    pub gross_risk_capital_reserve_consumed_million_yuan: f64,
    pub net_hedged_risk_capital_reserve_consumed_million_yuan: f64,
    pub post_trade_non_equity_to_net_capital_ratio: f64,
    pub annualized_proprietary_cb_raroc: f64,
    pub breaches_400pct_csrc_early_warning_line: bool,
    pub breaches_500pct_csrc_regulatory_ceiling: bool,
}

/// Full FVTPL mark-to-market versus a straight-bond FVOCI comparator, with
/// strict 400%/500% exposure flags. Hedge relief reduces reserves, not exposure.
pub fn evaluate_cb_securities_firm_proprietary_oci_vs_fvtpl_accounting_and_risk_capital(
    spec: &CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalSpec,
) -> Result<
    CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalReport,
    crate::errors::CcbError,
> {
    let domains = [
        (
            spec.proprietary_cb_holding_market_value_million_yuan,
            10.0,
            50_000.0,
        ),
        (
            spec.securities_firm_net_capital_million_yuan,
            1_000.0,
            500_000.0,
        ),
        (
            spec.existing_non_equity_proprietary_exposure_million_yuan,
            0.0,
            2_500_000.0,
        ),
        (spec.cb_quarterly_clean_price_return_fraction, -0.40, 0.60),
        (spec.cb_quarterly_coupon_accrual_yield_fraction, 0.0, 0.03),
        (
            spec.comparable_fvoci_straight_bond_price_return_fraction,
            -0.15,
            0.15,
        ),
        (
            spec.comparable_fvoci_straight_bond_coupon_yield_fraction,
            0.001,
            0.03,
        ),
        (
            spec.regulatory_market_and_credit_risk_capital_coeff,
            0.05,
            0.50,
        ),
        (
            spec.delta_hedge_short_stock_Or_futures_relief_ratio,
            0.0,
            0.60,
        ),
        (
            spec.internal_funding_transfer_price_quarterly_rate,
            0.002,
            0.025,
        ),
    ];
    if domains
        .iter()
        .any(|(value, lo, hi)| !value.is_finite() || !(lo..=hi).contains(&value))
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "invalid CB proprietary FVTPL accounting and risk capital specification".into(),
        ));
    }
    let mv = spec.proprietary_cb_holding_market_value_million_yuan;
    let fvtpl_cb_quarterly_income_statement_pnl_million_yuan = mv
        * (spec.cb_quarterly_clean_price_return_fraction
            + spec.cb_quarterly_coupon_accrual_yield_fraction
            - spec.internal_funding_transfer_price_quarterly_rate);
    let fvoci_straight_bond_quarterly_income_statement_pnl_million_yuan = mv
        * (spec.comparable_fvoci_straight_bond_coupon_yield_fraction
            - spec.internal_funding_transfer_price_quarterly_rate);
    let fvoci_straight_bond_oci_equity_reserve_change_million_yuan =
        mv * spec.comparable_fvoci_straight_bond_price_return_fraction;
    let fvtpl_vs_fvoci_income_statement_volatility_amplification_million_yuan =
        (mv * spec.cb_quarterly_clean_price_return_fraction).abs();
    let gross_risk_capital_reserve_consumed_million_yuan =
        mv * spec.regulatory_market_and_credit_risk_capital_coeff;
    let net_hedged_risk_capital_reserve_consumed_million_yuan =
        gross_risk_capital_reserve_consumed_million_yuan
            * (1.0 - spec.delta_hedge_short_stock_Or_futures_relief_ratio);
    let post_trade_non_equity_to_net_capital_ratio =
        (spec.existing_non_equity_proprietary_exposure_million_yuan + mv)
            / spec.securities_firm_net_capital_million_yuan;
    let annualized_proprietary_cb_raroc = (4.0
        * fvtpl_cb_quarterly_income_statement_pnl_million_yuan)
        / net_hedged_risk_capital_reserve_consumed_million_yuan;
    let breaches_400pct_csrc_early_warning_line = post_trade_non_equity_to_net_capital_ratio > 4.0;
    let breaches_500pct_csrc_regulatory_ceiling = post_trade_non_equity_to_net_capital_ratio > 5.0;
    let report = CbSecuritiesFirmProprietaryOciVsFvtplAccountingAndRiskCapitalReport {
        fvtpl_cb_quarterly_income_statement_pnl_million_yuan,
        fvoci_straight_bond_quarterly_income_statement_pnl_million_yuan,
        fvoci_straight_bond_oci_equity_reserve_change_million_yuan,
        fvtpl_vs_fvoci_income_statement_volatility_amplification_million_yuan,
        gross_risk_capital_reserve_consumed_million_yuan,
        net_hedged_risk_capital_reserve_consumed_million_yuan,
        post_trade_non_equity_to_net_capital_ratio,
        annualized_proprietary_cb_raroc,
        breaches_400pct_csrc_early_warning_line,
        breaches_500pct_csrc_regulatory_ceiling,
    };
    if [
        report.fvtpl_cb_quarterly_income_statement_pnl_million_yuan,
        report.fvoci_straight_bond_quarterly_income_statement_pnl_million_yuan,
        report.fvoci_straight_bond_oci_equity_reserve_change_million_yuan,
        report.fvtpl_vs_fvoci_income_statement_volatility_amplification_million_yuan,
        report.gross_risk_capital_reserve_consumed_million_yuan,
        report.net_hedged_risk_capital_reserve_consumed_million_yuan,
        report.post_trade_non_equity_to_net_capital_ratio,
        report.annualized_proprietary_cb_raroc,
    ]
    .iter()
    .any(|value| !value.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "CB proprietary FVTPL accounting and risk capital result is non-finite".into(),
        ));
    }
    Ok(report)
}

/// WMP valuation-switch and redemption stress assumptions, not accounting rules.
/// The pure-bond floor is validated but does not cap the prescribed mark gap.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilitySpec
{
    pub wmp_total_aum_million_yuan: f64,
    pub cb_allocation_weight_ratio: f64,
    pub cb_exchange_closing_clean_price_per_100: f64,
    pub cb_third_party_model_valuation_per_100: f64,
    pub cb_pure_bond_floor_per_100: f64,
    pub valuation_deviation_switch_threshold_bps: f64,
    pub wmp_nav_drawdown_warning_threshold_bps: f64,
    pub non_cb_portfolio_drawdown_contribution_bps: f64,
    pub retail_redemption_sensitivity_per_10bps_excess_drawdown: f64,
    pub market_daily_turnover_capacity_million_yuan: f64,
}

impl CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilitySpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let cb_exchange_closing_clean_price_per_100 =
            bridge.effective_clean_price_per_100.clamp(55.0, 280.0);
        let spec = Self {
            wmp_total_aum_million_yuan: 5_000.0,
            cb_allocation_weight_ratio: 0.12,
            cb_exchange_closing_clean_price_per_100,
            cb_third_party_model_valuation_per_100: (cb_exchange_closing_clean_price_per_100
                * 1.018)
                .clamp(55.0, 290.0),
            cb_pure_bond_floor_per_100: bridge.engine_bond_floor_per_100.clamp(45.0, 140.0),
            valuation_deviation_switch_threshold_bps: 100.0,
            wmp_nav_drawdown_warning_threshold_bps: 50.0,
            non_cb_portfolio_drawdown_contribution_bps: 42.0,
            retail_redemption_sensitivity_per_10bps_excess_drawdown: 0.08,
            market_daily_turnover_capacity_million_yuan: 180.0,
        };
        let _ = evaluate_cb_bank_wealth_management_subsidiary_amortized_cost_valuation_transition_and_net_worth_volatility(&spec)?;
        Ok(spec)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilityReport
{
    pub cb_holdings_market_value_million_yuan: f64,
    pub closing_vs_third_party_valuation_gap_per_100: f64,
    pub closing_vs_third_party_valuation_deviation_bps: f64,
    pub is_mandatory_closing_price_mark_triggered: bool,
    pub nav_impact_from_valuation_switch_bps: f64,
    pub total_portfolio_estimated_drawdown_bps: f64,
    pub excess_drawdown_above_warning_line_bps: f64,
    pub induced_retail_redemption_rate_ratio: f64,
    pub preventive_cb_liquidation_notional_million_yuan: f64,
    pub liquidation_to_daily_turnover_pressure_ratio: f64,
}

/// Compute indicative downside NAV even below the switch threshold; either sign
/// of valuation deviation can trigger the additional 15% de-risking assumption.
pub fn evaluate_cb_bank_wealth_management_subsidiary_amortized_cost_valuation_transition_and_net_worth_volatility(
    spec: &CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilitySpec,
) -> Result<
    CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilityReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.wmp_total_aum_million_yuan,
        spec.cb_allocation_weight_ratio,
        spec.cb_exchange_closing_clean_price_per_100,
        spec.cb_third_party_model_valuation_per_100,
        spec.cb_pure_bond_floor_per_100,
        spec.valuation_deviation_switch_threshold_bps,
        spec.wmp_nav_drawdown_warning_threshold_bps,
        spec.non_cb_portfolio_drawdown_contribution_bps,
        spec.retail_redemption_sensitivity_per_10bps_excess_drawdown,
        spec.market_daily_turnover_capacity_million_yuan,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bank WMP valuation transition spec contains non-finite values".into(),
        ));
    }
    if !(50.0..=500_000.0).contains(&spec.wmp_total_aum_million_yuan)
        || !(0.005..=0.50).contains(&spec.cb_allocation_weight_ratio)
        || !(50.0..=300.0).contains(&spec.cb_exchange_closing_clean_price_per_100)
        || !(50.0..=300.0).contains(&spec.cb_third_party_model_valuation_per_100)
        || !(40.0..=150.0).contains(&spec.cb_pure_bond_floor_per_100)
        || !(10.0..=1_000.0).contains(&spec.valuation_deviation_switch_threshold_bps)
        || !(10.0..=1_000.0).contains(&spec.wmp_nav_drawdown_warning_threshold_bps)
        || !(0.0..=1_000.0).contains(&spec.non_cb_portfolio_drawdown_contribution_bps)
        || !(0.001..=0.50).contains(&spec.retail_redemption_sensitivity_per_10bps_excess_drawdown)
        || !(5.0..=100_000.0).contains(&spec.market_daily_turnover_capacity_million_yuan)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bank WMP valuation transition spec failed domain validation".into(),
        ));
    }

    let cb_holdings_market_value_million_yuan =
        spec.wmp_total_aum_million_yuan * spec.cb_allocation_weight_ratio;
    let closing_vs_third_party_valuation_gap_per_100 =
        spec.cb_exchange_closing_clean_price_per_100 - spec.cb_third_party_model_valuation_per_100;
    let closing_vs_third_party_valuation_deviation_bps =
        (closing_vs_third_party_valuation_gap_per_100.abs()
            / spec.cb_third_party_model_valuation_per_100)
            * 10_000.0;
    let is_mandatory_closing_price_mark_triggered = closing_vs_third_party_valuation_deviation_bps
        >= spec.valuation_deviation_switch_threshold_bps;
    let downward_mark_gap_ratio = ((spec.cb_third_party_model_valuation_per_100
        - spec.cb_exchange_closing_clean_price_per_100)
        .max(0.0))
        / spec.cb_third_party_model_valuation_per_100;
    let nav_impact_from_valuation_switch_bps =
        spec.cb_allocation_weight_ratio * downward_mark_gap_ratio * 10_000.0;
    let total_portfolio_estimated_drawdown_bps =
        spec.non_cb_portfolio_drawdown_contribution_bps + nav_impact_from_valuation_switch_bps;
    let excess_drawdown_above_warning_line_bps = (total_portfolio_estimated_drawdown_bps
        - spec.wmp_nav_drawdown_warning_threshold_bps)
        .max(0.0);
    let induced_retail_redemption_rate_ratio = ((excess_drawdown_above_warning_line_bps / 10.0)
        * spec.retail_redemption_sensitivity_per_10bps_excess_drawdown)
        .clamp(0.0, 0.85);
    let mandatory_switch_de_risk_fraction = if is_mandatory_closing_price_mark_triggered {
        0.15
    } else {
        0.0
    };
    let effective_cb_cut_fraction =
        (induced_retail_redemption_rate_ratio + mandatory_switch_de_risk_fraction).clamp(0.0, 1.0);
    let preventive_cb_liquidation_notional_million_yuan =
        cb_holdings_market_value_million_yuan * effective_cb_cut_fraction;
    let liquidation_to_daily_turnover_pressure_ratio =
        preventive_cb_liquidation_notional_million_yuan
            / spec.market_daily_turnover_capacity_million_yuan;

    let report =
        CbBankWealthManagementSubsidiaryAmortizedCostValuationTransitionAndNetWorthVolatilityReport {
            cb_holdings_market_value_million_yuan,
            closing_vs_third_party_valuation_gap_per_100,
            closing_vs_third_party_valuation_deviation_bps,
            is_mandatory_closing_price_mark_triggered,
            nav_impact_from_valuation_switch_bps,
            total_portfolio_estimated_drawdown_bps,
            excess_drawdown_above_warning_line_bps,
            induced_retail_redemption_rate_ratio,
            preventive_cb_liquidation_notional_million_yuan,
            liquidation_to_daily_turnover_pressure_ratio,
        };
    let report_fields = [
        report.cb_holdings_market_value_million_yuan,
        report.closing_vs_third_party_valuation_gap_per_100,
        report.closing_vs_third_party_valuation_deviation_bps,
        report.nav_impact_from_valuation_switch_bps,
        report.total_portfolio_estimated_drawdown_bps,
        report.excess_drawdown_above_warning_line_bps,
        report.induced_retail_redemption_rate_ratio,
        report.preventive_cb_liquidation_notional_million_yuan,
        report.liquidation_to_daily_turnover_pressure_ratio,
    ];
    if !all_finite(&report_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "bank WMP valuation transition report contains non-finite outputs".into(),
        ));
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

/// Social-security and annuity absolute-return allocation scenario. The cap and
/// return assumptions are supplied mandate conventions, not eligibility rulings.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationSpec {
    pub mandate_total_aum_billion_yuan: f64,
    pub fixed_income_base_portfolio_yield_annual: f64,
    pub fixed_income_base_weight: f64,
    pub high_dividend_equity_weight: f64,
    pub current_cb_allocation_weight: f64,
    pub regulatory_max_equity_plus_cb_cap_weight: f64,
    pub candidate_cb_price_yuan: f64,
    pub candidate_cb_pure_bond_floor_yuan: f64,
    pub candidate_cb_conversion_premium_rate: f64,
    pub candidate_cb_effective_delta: f64,
    pub candidate_cb_ytm_annual: f64,
    pub mandate_annual_minimum_target_return: f64,
    pub three_year_expected_equity_annualized_return: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationReport {
    pub portfolio_fixed_income_safety_cushion_return: f64,
    pub candidate_cb_double_low_score: f64,
    pub candidate_cb_max_floor_drawdown_rate: f64,
    pub safety_cushion_constrained_max_cb_weight: f64,
    pub regulatory_cap_constrained_max_cb_weight: f64,
    pub optimal_annuity_cb_allocation_weight: f64,
    pub expected_three_year_annualized_mandate_return: f64,
    pub worst_case_one_year_mandate_return: f64,
    pub absolute_return_floor_and_double_low_mandate_satisfied: bool,
}

impl CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationSpec {
    pub fn try_from_context(ctx: &CbAnalyticsContext<'_>) -> Result<Self, crate::errors::CcbError> {
        ctx.validate()?;
        let bridge = evaluate_cb_unified_contract_analytics_bridge(ctx)?;
        let candidate_cb_price_yuan = bridge.effective_dirty_price_per_100.clamp(92.0, 155.0);
        let candidate_cb_pure_bond_floor_yuan = bridge
            .engine_bond_floor_per_100
            .clamp(78.0, (candidate_cb_price_yuan - 2.0).min(122.0));
        let parity = bridge.parity_per_100.max(40.0);
        let candidate_cb_conversion_premium_rate =
            ((candidate_cb_price_yuan / parity) - 1.0).clamp(0.02, 0.85);
        let risk_free_rate = ctx.market.discount_curve.zero_rate(1.0);
        let spec = Self {
            mandate_total_aum_billion_yuan: 30.0,
            fixed_income_base_portfolio_yield_annual: (risk_free_rate + 0.012).clamp(0.025, 0.06),
            fixed_income_base_weight: 0.82,
            high_dividend_equity_weight: 0.08,
            current_cb_allocation_weight: 0.06,
            regulatory_max_equity_plus_cb_cap_weight: 0.30,
            candidate_cb_price_yuan,
            candidate_cb_pure_bond_floor_yuan,
            candidate_cb_conversion_premium_rate,
            candidate_cb_effective_delta: (parity / candidate_cb_price_yuan * 0.48)
                .clamp(0.15, 0.75),
            candidate_cb_ytm_annual: (risk_free_rate * 0.65).clamp(-0.01, 0.045),
            mandate_annual_minimum_target_return: 0.005,
            three_year_expected_equity_annualized_return: 0.085,
        };
        let _ =
            evaluate_cb_social_security_and_annuity_long_horizon_absolute_return_mandate_allocation(
                &spec,
            )?;
        Ok(spec)
    }
}

/// Evaluate the prescribed cushion, double-low scaling and constant annualized
/// three-year return proxy; AUM and the current weight do not change target weights.
pub fn evaluate_cb_social_security_and_annuity_long_horizon_absolute_return_mandate_allocation(
    spec: &CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationSpec,
) -> Result<
    CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationReport,
    crate::errors::CcbError,
> {
    let finite_fields = [
        spec.mandate_total_aum_billion_yuan,
        spec.fixed_income_base_portfolio_yield_annual,
        spec.fixed_income_base_weight,
        spec.high_dividend_equity_weight,
        spec.current_cb_allocation_weight,
        spec.regulatory_max_equity_plus_cb_cap_weight,
        spec.candidate_cb_price_yuan,
        spec.candidate_cb_pure_bond_floor_yuan,
        spec.candidate_cb_conversion_premium_rate,
        spec.candidate_cb_effective_delta,
        spec.candidate_cb_ytm_annual,
        spec.mandate_annual_minimum_target_return,
        spec.three_year_expected_equity_annualized_return,
    ];
    if !all_finite(&finite_fields) {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "all social security and annuity absolute return mandate inputs must be finite".into(),
        ));
    }
    if !(0.5..=2_000.0).contains(&spec.mandate_total_aum_billion_yuan)
        || !(0.015..=0.08).contains(&spec.fixed_income_base_portfolio_yield_annual)
        || !(0.50..=0.98).contains(&spec.fixed_income_base_weight)
        || !(0.0..=0.30).contains(&spec.high_dividend_equity_weight)
        || !(0.0..=0.30).contains(&spec.current_cb_allocation_weight)
        || !(0.10..=0.40).contains(&spec.regulatory_max_equity_plus_cb_cap_weight)
        || !(80.0..=165.0).contains(&spec.candidate_cb_price_yuan)
        || !(70.0..=125.0).contains(&spec.candidate_cb_pure_bond_floor_yuan)
        || spec.candidate_cb_pure_bond_floor_yuan > spec.candidate_cb_price_yuan + 5.0
        || !(-0.05..=1.20).contains(&spec.candidate_cb_conversion_premium_rate)
        || !(0.05..=0.85).contains(&spec.candidate_cb_effective_delta)
        || !(-0.03..=0.08).contains(&spec.candidate_cb_ytm_annual)
        || !(-0.02..=0.05).contains(&spec.mandate_annual_minimum_target_return)
        || !(-0.10..=0.30).contains(&spec.three_year_expected_equity_annualized_return)
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "social security and annuity absolute return mandate inputs failed domain validation"
                .into(),
        ));
    }

    let equity_stress_loss = spec.high_dividend_equity_weight * 0.15;
    let portfolio_fixed_income_safety_cushion_return = (spec.fixed_income_base_weight
        * spec.fixed_income_base_portfolio_yield_annual
        - equity_stress_loss
        - spec.mandate_annual_minimum_target_return)
        .max(0.0);
    let candidate_cb_double_low_score =
        spec.candidate_cb_price_yuan + spec.candidate_cb_conversion_premium_rate * 100.0;
    let candidate_cb_max_floor_drawdown_rate = ((spec.candidate_cb_price_yuan
        - spec.candidate_cb_pure_bond_floor_yuan)
        / spec.candidate_cb_price_yuan)
        .clamp(0.005, 0.60);
    let safety_cushion_constrained_max_cb_weight = (portfolio_fixed_income_safety_cushion_return
        / candidate_cb_max_floor_drawdown_rate)
        .clamp(0.0, 0.35);
    let regulatory_cap_constrained_max_cb_weight = (spec.regulatory_max_equity_plus_cb_cap_weight
        - spec.high_dividend_equity_weight)
        .clamp(0.0, 0.35);
    let double_low_scaling = ((165.0 - candidate_cb_double_low_score) / 50.0).clamp(0.25, 1.0);
    let optimal_annuity_cb_allocation_weight = safety_cushion_constrained_max_cb_weight
        .min(regulatory_cap_constrained_max_cb_weight)
        * double_low_scaling;

    let cb_expected_annual_return = spec.candidate_cb_ytm_annual.max(0.005)
        + spec.candidate_cb_effective_delta * spec.three_year_expected_equity_annualized_return;
    let residual_fi_weight =
        (1.0 - spec.high_dividend_equity_weight - optimal_annuity_cb_allocation_weight).max(0.0);
    let expected_three_year_annualized_mandate_return = residual_fi_weight
        * spec.fixed_income_base_portfolio_yield_annual
        + spec.high_dividend_equity_weight
            * (spec.three_year_expected_equity_annualized_return + 0.02)
        + optimal_annuity_cb_allocation_weight * cb_expected_annual_return;
    let worst_case_one_year_mandate_return = residual_fi_weight
        * spec.fixed_income_base_portfolio_yield_annual
        - equity_stress_loss
        - optimal_annuity_cb_allocation_weight * candidate_cb_max_floor_drawdown_rate;
    let absolute_return_floor_and_double_low_mandate_satisfied = worst_case_one_year_mandate_return
        >= spec.mandate_annual_minimum_target_return - 1e-6
        && candidate_cb_double_low_score <= 135.0
        && optimal_annuity_cb_allocation_weight >= 0.03;

    let report = CbSocialSecurityAndAnnuityLongHorizonAbsoluteReturnMandateAllocationReport {
        portfolio_fixed_income_safety_cushion_return,
        candidate_cb_double_low_score,
        candidate_cb_max_floor_drawdown_rate,
        safety_cushion_constrained_max_cb_weight,
        regulatory_cap_constrained_max_cb_weight,
        optimal_annuity_cb_allocation_weight,
        expected_three_year_annualized_mandate_return,
        worst_case_one_year_mandate_return,
        absolute_return_floor_and_double_low_mandate_satisfied,
    };
    if [
        report.portfolio_fixed_income_safety_cushion_return,
        report.candidate_cb_double_low_score,
        report.candidate_cb_max_floor_drawdown_rate,
        report.safety_cushion_constrained_max_cb_weight,
        report.regulatory_cap_constrained_max_cb_weight,
        report.optimal_annuity_cb_allocation_weight,
        report.expected_three_year_annualized_mandate_return,
        report.worst_case_one_year_mandate_return,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(crate::errors::CcbError::InvalidMarketData(
            "non-finite output in evaluate_cb_social_security_and_annuity_long_horizon_absolute_return_mandate_allocation".into(),
        ));
    }
    Ok(report)
}

/// C-ROSS market-risk scenario inputs. Risk factors, coefficient and cross-module
/// correlation are supplied assumptions, not a regulatory eligibility decision.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec {
    pub cb_position_market_value_million_yuan: f64,
    pub bond_floor_to_market_value_ratio: f64,
    pub effective_equity_delta: f64,
    pub fixed_income_modified_duration_years: f64,
    pub cross_interest_rate_shock_bps_rate: f64,
    pub cross_credit_spread_risk_factor: f64,
    pub cross_equity_base_risk_factor: f64,
    pub cross_characteristic_coefficient_k: f64,
    pub fixed_income_equity_correlation_rho: f64,
    pub expected_annual_cb_return_rate: f64,
    pub target_solvency_adequacy_ratio: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalReport {
    pub fixed_income_module_minimum_capital_million_yuan: f64,
    pub equity_module_minimum_capital_million_yuan: f64,
    pub cross_module_diversification_benefit_million_yuan: f64,
    pub diversified_minimum_capital_million_yuan: f64,
    pub effective_minimum_capital_charge_ratio: f64,
    pub target_adequacy_solvency_capital_consumed_million_yuan: f64,
    pub solvency_adjusted_return_on_minimum_capital: f64,
    pub solvency_adjusted_return_on_target_capital: f64,
}

/// Aggregate interest-rate and spread capital with prescribed 0.50 correlation,
/// then diversify against equity capital. The rate shock is a decimal rate
/// (0.01 means 100 bp); target capital scales minimum capital by adequacy.
pub fn evaluate_cb_insurance_cross_phase_two_solvency_capital_charge_and_return_on_capital(
    spec: &CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalSpec,
) -> Result<
    CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB insurance C-ROSS solvency capital charge and SAROC input is invalid".into(),
        )
    };
    let valid = [
        spec.cb_position_market_value_million_yuan,
        spec.bond_floor_to_market_value_ratio,
        spec.effective_equity_delta,
        spec.fixed_income_modified_duration_years,
        spec.cross_interest_rate_shock_bps_rate,
        spec.cross_credit_spread_risk_factor,
        spec.cross_equity_base_risk_factor,
        spec.cross_characteristic_coefficient_k,
        spec.fixed_income_equity_correlation_rho,
        spec.expected_annual_cb_return_rate,
        spec.target_solvency_adequacy_ratio,
    ]
    .iter()
    .all(|v| v.is_finite())
        && (1.0..=50_000.0).contains(&spec.cb_position_market_value_million_yuan)
        && (0.30..=1.00).contains(&spec.bond_floor_to_market_value_ratio)
        && (0.0..=1.0).contains(&spec.effective_equity_delta)
        && spec.fixed_income_modified_duration_years > 0.0
        && spec.fixed_income_modified_duration_years <= 10.0
        && (0.005..=0.05).contains(&spec.cross_interest_rate_shock_bps_rate)
        && (0.002..=0.15).contains(&spec.cross_credit_spread_risk_factor)
        && (0.20..=0.55).contains(&spec.cross_equity_base_risk_factor)
        && (-0.20..=0.50).contains(&spec.cross_characteristic_coefficient_k)
        && (0.0..=1.0).contains(&spec.fixed_income_equity_correlation_rho)
        && (-0.20..=0.50).contains(&spec.expected_annual_cb_return_rate)
        && (1.00..=3.00).contains(&spec.target_solvency_adequacy_ratio);
    if !valid {
        return Err(invalid());
    }

    let fi_exposure =
        spec.cb_position_market_value_million_yuan * spec.bond_floor_to_market_value_ratio;
    let ir_capital = fi_exposure
        * spec.fixed_income_modified_duration_years
        * spec.cross_interest_rate_shock_bps_rate;
    let cs_capital = fi_exposure
        * spec.fixed_income_modified_duration_years
        * spec.cross_credit_spread_risk_factor;
    let fixed_income_module_minimum_capital_million_yuan =
        (ir_capital.powi(2) + cs_capital.powi(2) + 2.0 * 0.50 * ir_capital * cs_capital).sqrt();
    let equity_module_minimum_capital_million_yuan = spec.cb_position_market_value_million_yuan
        * spec.effective_equity_delta
        * spec.cross_equity_base_risk_factor
        * (1.0 + spec.cross_characteristic_coefficient_k);
    let undiversified_mc = fixed_income_module_minimum_capital_million_yuan
        + equity_module_minimum_capital_million_yuan;
    let diversified_minimum_capital_million_yuan =
        (fixed_income_module_minimum_capital_million_yuan.powi(2)
            + equity_module_minimum_capital_million_yuan.powi(2)
            + 2.0
                * spec.fixed_income_equity_correlation_rho
                * fixed_income_module_minimum_capital_million_yuan
                * equity_module_minimum_capital_million_yuan)
            .sqrt();
    let cross_module_diversification_benefit_million_yuan =
        (undiversified_mc - diversified_minimum_capital_million_yuan).max(0.0);
    let effective_minimum_capital_charge_ratio =
        diversified_minimum_capital_million_yuan / spec.cb_position_market_value_million_yuan;
    let target_adequacy_solvency_capital_consumed_million_yuan =
        diversified_minimum_capital_million_yuan * spec.target_solvency_adequacy_ratio;
    let expected_profit =
        spec.cb_position_market_value_million_yuan * spec.expected_annual_cb_return_rate;
    let solvency_adjusted_return_on_minimum_capital =
        expected_profit / diversified_minimum_capital_million_yuan;
    let solvency_adjusted_return_on_target_capital =
        expected_profit / target_adequacy_solvency_capital_consumed_million_yuan;
    let report = CbInsuranceCrossPhaseTwoSolvencyCapitalChargeAndReturnOnCapitalReport {
        fixed_income_module_minimum_capital_million_yuan,
        equity_module_minimum_capital_million_yuan,
        cross_module_diversification_benefit_million_yuan,
        diversified_minimum_capital_million_yuan,
        effective_minimum_capital_charge_ratio,
        target_adequacy_solvency_capital_consumed_million_yuan,
        solvency_adjusted_return_on_minimum_capital,
        solvency_adjusted_return_on_target_capital,
    };
    if ![
        report.fixed_income_module_minimum_capital_million_yuan,
        report.equity_module_minimum_capital_million_yuan,
        report.cross_module_diversification_benefit_million_yuan,
        report.diversified_minimum_capital_million_yuan,
        report.effective_minimum_capital_charge_ratio,
        report.target_adequacy_solvency_capital_consumed_million_yuan,
        report.solvency_adjusted_return_on_minimum_capital,
        report.solvency_adjusted_return_on_target_capital,
    ]
    .iter()
    .all(|v| v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}

/// Long-horizon sleeve sizing under supplied look-through and drawdown limits.
/// Caps and return assumptions are mandate inputs, not legal eligibility checks.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationSpec {
    pub core_bond_portfolio_yield_annual: f64,
    pub cb_basket_dirty_price_per_100: f64,
    pub cb_basket_pure_bond_floor_per_100: f64,
    pub cb_basket_yield_to_floor_annual: f64,
    pub cb_basket_effective_equity_delta: f64,
    pub cb_basket_upside_convexity_bonus: f64,
    pub existing_direct_equity_weight: f64,
    pub max_look_through_equity_exposure_cap: f64,
    pub mandate_max_annual_drawdown_budget: f64,
    pub expected_annual_equity_return: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationReport {
    pub cb_basket_max_floor_drawdown_pct: f64,
    pub equity_cap_implied_max_cb_weight: f64,
    pub drawdown_budget_implied_max_cb_weight: f64,
    pub optimal_pension_cb_allocation_weight: f64,
    pub total_look_through_equity_exposure_ratio: f64,
    pub expected_cb_basket_annual_return: f64,
    pub expected_total_mandate_annual_return: f64,
    pub stressed_floor_mandate_annual_return: f64,
    pub convexity_to_floor_risk_efficiency_ratio: f64,
}

/// Apply the prescribed cap-and-budget sizing rule, not a return optimizer.
/// The sizing denominator credits nonnegative floor yield; the reported stress
/// does not, so it need not satisfy the budget when that credit is positive or
/// the direct-equity sleeve alone already exhausts the mandate's budget.
pub fn evaluate_cb_social_security_and_pension_long_horizon_convexity_drawdown_allocation(
    spec: &CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationSpec,
) -> Result<
    CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationReport,
    crate::errors::CcbError,
> {
    let invalid = || {
        crate::errors::CcbError::InvalidMarketData(
            "CB social security and pension long-horizon convexity drawdown allocation input is invalid"
                .into(),
        )
    };
    if [
        spec.core_bond_portfolio_yield_annual,
        spec.cb_basket_dirty_price_per_100,
        spec.cb_basket_pure_bond_floor_per_100,
        spec.cb_basket_yield_to_floor_annual,
        spec.cb_basket_effective_equity_delta,
        spec.cb_basket_upside_convexity_bonus,
        spec.existing_direct_equity_weight,
        spec.max_look_through_equity_exposure_cap,
        spec.mandate_max_annual_drawdown_budget,
        spec.expected_annual_equity_return,
    ]
    .iter()
    .any(|v| !v.is_finite())
        || spec.core_bond_portfolio_yield_annual <= 0.01
        || spec.core_bond_portfolio_yield_annual > 0.10
        || !(85.0..=160.0).contains(&spec.cb_basket_dirty_price_per_100)
        || !(75.0..=spec.cb_basket_dirty_price_per_100)
            .contains(&spec.cb_basket_pure_bond_floor_per_100)
        || !(-0.05..=0.10).contains(&spec.cb_basket_yield_to_floor_annual)
        || spec.cb_basket_effective_equity_delta <= 0.05
        || spec.cb_basket_effective_equity_delta > 0.90
        || !(0.0..=0.15).contains(&spec.cb_basket_upside_convexity_bonus)
        || !(0.0..=0.35).contains(&spec.existing_direct_equity_weight)
        || !(0.10..=0.40).contains(&spec.max_look_through_equity_exposure_cap)
        || spec.existing_direct_equity_weight > spec.max_look_through_equity_exposure_cap
        || spec.mandate_max_annual_drawdown_budget <= 0.005
        || spec.mandate_max_annual_drawdown_budget > 0.15
        || !(-0.20..=0.50).contains(&spec.expected_annual_equity_return)
    {
        return Err(invalid());
    }
    let cb_basket_max_floor_drawdown_pct = ((spec.cb_basket_dirty_price_per_100
        - spec.cb_basket_pure_bond_floor_per_100)
        / spec.cb_basket_dirty_price_per_100)
        .max(0.005);
    let available_equity_headroom =
        (spec.max_look_through_equity_exposure_cap - spec.existing_direct_equity_weight).max(0.0);
    let equity_cap_implied_max_cb_weight =
        available_equity_headroom / spec.cb_basket_effective_equity_delta;
    let direct_equity_stressed_loss = 0.20 * spec.existing_direct_equity_weight;
    let remaining_drawdown_budget = (spec.mandate_max_annual_drawdown_budget
        + (1.0 - spec.existing_direct_equity_weight) * spec.core_bond_portfolio_yield_annual
        - direct_equity_stressed_loss)
        .max(0.0);
    let drawdown_budget_implied_max_cb_weight = remaining_drawdown_budget
        / (cb_basket_max_floor_drawdown_pct + spec.core_bond_portfolio_yield_annual
            - spec.cb_basket_yield_to_floor_annual.max(0.0))
        .max(0.005);
    let optimal_pension_cb_allocation_weight = equity_cap_implied_max_cb_weight
        .min(drawdown_budget_implied_max_cb_weight)
        .clamp(0.0, 1.0 - spec.existing_direct_equity_weight);
    let core_bond_weight =
        1.0 - spec.existing_direct_equity_weight - optimal_pension_cb_allocation_weight;
    let total_look_through_equity_exposure_ratio = spec.existing_direct_equity_weight
        + optimal_pension_cb_allocation_weight * spec.cb_basket_effective_equity_delta;
    let expected_cb_basket_annual_return = spec.cb_basket_yield_to_floor_annual
        + spec.cb_basket_effective_equity_delta * spec.expected_annual_equity_return
        + spec.cb_basket_upside_convexity_bonus;
    let expected_total_mandate_annual_return = core_bond_weight
        * spec.core_bond_portfolio_yield_annual
        + spec.existing_direct_equity_weight * spec.expected_annual_equity_return
        + optimal_pension_cb_allocation_weight * expected_cb_basket_annual_return;
    let stressed_floor_mandate_annual_return = core_bond_weight
        * spec.core_bond_portfolio_yield_annual
        - direct_equity_stressed_loss
        - optimal_pension_cb_allocation_weight * cb_basket_max_floor_drawdown_pct;
    let convexity_to_floor_risk_efficiency_ratio =
        expected_cb_basket_annual_return / cb_basket_max_floor_drawdown_pct;
    let report = CbSocialSecurityAndPensionLongHorizonConvexityDrawdownAllocationReport {
        cb_basket_max_floor_drawdown_pct,
        equity_cap_implied_max_cb_weight,
        drawdown_budget_implied_max_cb_weight,
        optimal_pension_cb_allocation_weight,
        total_look_through_equity_exposure_ratio,
        expected_cb_basket_annual_return,
        expected_total_mandate_annual_return,
        stressed_floor_mandate_annual_return,
        convexity_to_floor_risk_efficiency_ratio,
    };
    if [
        report.cb_basket_max_floor_drawdown_pct,
        report.equity_cap_implied_max_cb_weight,
        report.drawdown_budget_implied_max_cb_weight,
        report.optimal_pension_cb_allocation_weight,
        report.total_look_through_equity_exposure_ratio,
        report.expected_cb_basket_annual_return,
        report.expected_total_mandate_annual_return,
        report.stressed_floor_mandate_annual_return,
        report.convexity_to_floor_risk_efficiency_ratio,
    ]
    .iter()
    .any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    Ok(report)
}
