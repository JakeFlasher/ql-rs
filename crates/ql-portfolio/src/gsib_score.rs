//! Basel SCO40 G-SIB indicator-based systemic-importance scoring.
//!
//! This module implements the deterministic score construction from the
//! published indicator data: each indicator is normalized by the sample total
//! and expressed in basis points, the five categories receive 20% weights,
//! and substitutability is capped at 500 basis points.

use ql_ad::Real;
use thiserror::Error;

const CATEGORY_WEIGHT: f64 = 0.20;
const BASIS_POINTS: f64 = 10_000.0;
const SUBSTITUTABILITY_CAP: f64 = 500.0;
const GSIB_CUTOFF: f64 = 130.0;
const BUCKET_WIDTH: f64 = 100.0;

/// A single bank indicator and the aggregate sample amount for that indicator.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GsibIndicator<T: Real = f64> {
    pub bank_amount: T,
    pub sample_total: T,
    /// Relative weight within the category; weights are normalized to sum to one.
    pub category_weight: T,
}

/// Indicator amounts grouped by SCO40 category.
#[derive(Clone, Debug, PartialEq)]
pub struct GsibScoreSpec<T: Real = f64> {
    pub size: Vec<GsibIndicator<T>>,
    pub cross_jurisdictional_activity: Vec<GsibIndicator<T>>,
    pub interconnectedness: Vec<GsibIndicator<T>>,
    pub substitutability: Vec<GsibIndicator<T>>,
    pub complexity: Vec<GsibIndicator<T>>,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum GsibScoreError {
    #[error("each SCO40 category must contain at least one indicator")]
    EmptyCategory,
    #[error("indicator amount must be finite and non-negative: {0}")]
    InvalidAmount(&'static str),
    #[error("indicator sample total must be positive: {0}")]
    ZeroSampleTotal(&'static str),
    #[error("indicator category weight must be finite and non-negative: {0}")]
    InvalidWeight(&'static str),
    #[error("G-SIB score is non-finite")]
    NonFiniteResult,
}

/// Category-level and final SCO40 systemic-importance score.
#[derive(Clone, Debug, PartialEq)]
pub struct GsibScoreReport<T: Real = f64> {
    /// Scores for size, cross-jurisdictional activity, interconnectedness,
    /// substitutability and complexity, in basis points.
    pub category_scores_bps: [T; 5],
    pub overall_score_bps: T,
    pub substitutability_capped: bool,
    pub is_gsib: bool,
    /// One-based 100-basis-point bucket above the 130-bps cutoff.
    pub bucket: Option<u32>,
}

fn validate_indicator<T: Real>(
    indicator: GsibIndicator<T>,
    name: &'static str,
) -> Result<(), GsibScoreError> {
    if !indicator.bank_amount.all_lanes_finite() || indicator.bank_amount.val() < 0.0 {
        return Err(GsibScoreError::InvalidAmount(name));
    }
    if !indicator.sample_total.all_lanes_finite() {
        return Err(GsibScoreError::InvalidAmount(name));
    }
    if indicator.sample_total.val() <= 0.0 {
        return Err(GsibScoreError::ZeroSampleTotal(name));
    }
    Ok(())
}

fn category_score<T: Real>(
    indicators: &[GsibIndicator<T>],
    name: &'static str,
    cap: Option<f64>,
) -> Result<(T, bool), GsibScoreError> {
    if indicators.is_empty() {
        return Err(GsibScoreError::EmptyCategory);
    }
    let mut score = T::zero();
    let mut weight_sum = T::zero();
    for indicator in indicators {
        validate_indicator(*indicator, name)?;
        if !indicator.category_weight.all_lanes_finite() || indicator.category_weight.val() < 0.0 {
            return Err(GsibScoreError::InvalidWeight(name));
        }
        score += indicator.bank_amount / indicator.sample_total
            * BASIS_POINTS
            * indicator.category_weight;
        weight_sum += indicator.category_weight;
    }
    if !weight_sum.all_lanes_finite() || weight_sum.val() <= 0.0 {
        return Err(GsibScoreError::InvalidWeight(name));
    }
    score /= weight_sum;
    let capped = cap.is_some_and(|limit| score.val() > limit);
    if let Some(limit) = cap {
        score = score.min_val(T::from_f64(limit));
    }
    Ok((score, capped))
}

/// Evaluate the SCO40 indicator-based systemic-importance score.
pub fn try_evaluate_gsib_score<T: Real>(
    spec: &GsibScoreSpec<T>,
) -> Result<GsibScoreReport<T>, GsibScoreError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let (size, _) = category_score(&spec.size, "size", None)?;
        let (cross_jurisdictional, _) = category_score(
            &spec.cross_jurisdictional_activity,
            "cross_jurisdictional_activity",
            None,
        )?;
        let (interconnectedness, _) =
            category_score(&spec.interconnectedness, "interconnectedness", None)?;
        let (substitutability, substitutability_capped) = category_score(
            &spec.substitutability,
            "substitutability",
            Some(SUBSTITUTABILITY_CAP),
        )?;
        let (complexity, _) = category_score(&spec.complexity, "complexity", None)?;
        let category_scores_bps = [
            size,
            cross_jurisdictional,
            interconnectedness,
            substitutability,
            complexity,
        ];
        let overall_score_bps = category_scores_bps
            .iter()
            .copied()
            .fold(T::zero(), |sum, score| sum + score * CATEGORY_WEIGHT);
        if !overall_score_bps.all_lanes_finite() {
            return Err(GsibScoreError::NonFiniteResult);
        }
        let is_gsib = overall_score_bps.val() >= GSIB_CUTOFF;
        let bucket = if is_gsib {
            Some(((overall_score_bps.val() - GSIB_CUTOFF) / BUCKET_WIDTH).floor() as u32 + 1)
        } else {
            None
        };
        Ok(GsibScoreReport {
            category_scores_bps,
            overall_score_bps,
            substitutability_capped,
            is_gsib,
            bucket,
        })
    })
}

/// Infallible convenience wrapper for validated inputs.
pub fn evaluate_gsib_score<T: Real>(spec: &GsibScoreSpec<T>) -> GsibScoreReport<T> {
    try_evaluate_gsib_score(spec).expect("G-SIB score inputs must satisfy the typed contract")
}
