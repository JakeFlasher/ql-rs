//! Multifactor alpha construction, orthogonal cross-sectional valuation, fixed-income-plus core-satellite and CPPI budgets, barbell rebalancing, and sector/credit-capped allocation analytics.

use crate::analytics::common::all_finite;
use crate::analytics::{CbAnalyticsContext, evaluate_cb_unified_contract_analytics_bridge};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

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
