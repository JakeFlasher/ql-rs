//! Lifecycle quadrant rotation, double-low and three-low rebalancing, valuation thermometers, macro ERP regime timing, three-line duplex tranches, and sector momentum rotation analytics.

use crate::analytics::common::all_finite;
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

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
