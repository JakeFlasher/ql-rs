//! Basel SCO40 G-SIB indicator-based systemic-importance scoring.
//!
//! This module implements the deterministic score construction from the
//! published indicator data: each indicator is normalized by the sample total
//! and expressed in basis points, the five categories receive 20% weights,
//! and substitutability is capped at 500 basis points.

use num_rational::BigRational;
use ql_ad::{Real, ScaledJetCoeff as Wide};
use thiserror::Error;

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

/// Indicator amounts grouped by SCO40 category. Supply bank amounts and
/// denominators in matching EUR units. SCO40.7–10 gives custody and payments
/// twice the weight of underwriting or trading volume. When supplying both
/// trading-volume sub-indicators separately, the relative weights for these
/// five rows are 4, 4, 2, 1, 1. Supervisory adjustments are outside this model.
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
    #[error("indicator amount must be finite and between zero and the sample total: {0}")]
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
    /// Unrounded average for sensitivities. Designation and bucket use the
    /// nearest whole basis point, with half points rounded up (SCO40.10).
    /// If the displayed score equals a cutoff, the unrounded input ratios
    /// determine which side of the cutoff applies.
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
    if indicator.bank_amount.val() > indicator.sample_total.val() {
        return Err(GsibScoreError::InvalidAmount(name));
    }
    Ok(())
}

// A category may round to the cap, or the portfolio to a half-point,
// from either side. Resolve only these decisions using the input ratios.
fn exact(x: f64) -> Result<BigRational, GsibScoreError> {
    BigRational::from_float(x).ok_or(GsibScoreError::NonFiniteResult)
}

#[cold]
fn exact_category<T: Real>(rows: &[GsibIndicator<T>]) -> Result<BigRational, GsibScoreError> {
    let mut total = BigRational::default();
    let mut weights = BigRational::default();
    for row in rows {
        let w = exact(row.category_weight.val())?;
        total += &w * exact(row.bank_amount.val())? / exact(row.sample_total.val())?;
        weights += w;
    }
    Ok(total * exact(BASIS_POINTS)? / weights)
}

type Products<T> = Vec<(Wide, Vec<T>)>;

// Independent ordinary directions have no offsetting terms. Shared shifts
// need one contraction across categories, even when each looks disjoint.
fn joint_changes<'a, T: Real + 'a>(rows: impl Iterator<Item = &'a GsibIndicator<T>>) -> bool {
    if T::derivative_order() == 0 {
        return false;
    }
    let mut mask = 0;
    for row in rows {
        if T::derivative_order() > 2 || row.category_weight.has_nonzero_derivative_lanes() {
            return true;
        }
        for x in [row.bank_amount, row.sample_total, row.category_weight] {
            let lanes = x.nonzero_derivative_lane_mask();
            // Leave room for weight, basis-point and Hessian products.
            if mask & lanes != 0
                || x.has_extreme_derivative_lanes()
                || x.val() != 0. && !(1e-32..=1e32).contains(&x.val())
            {
                return true;
            }
            mask |= lanes;
        }
    }
    false
}

fn weight_change<T: Real>(rows: &[GsibIndicator<T>]) -> (T, f64) {
    let mut changes = rows
        .iter()
        .map(|r| {
            let w = r.category_weight;
            (Wide::from_f64(1.), [w - w.val()])
        })
        .collect::<Vec<_>>();
    let shift = T::sum_products(&changes);
    if shift.all_lanes_finite() {
        return (shift, 1.);
    }

    // Finite seeds can sum outside f64 range. Scale by a power of
    // two and compensate in each reciprocal coefficient.
    let scale = rows.len().next_power_of_two() as f64;
    for (s, _) in &mut changes {
        *s = *s / scale;
    }
    (T::sum_products(&changes), scale)
}

// Multiply a term of degree at least one by each reciprocal's geometric
// series. Each extra factor consumes one order of the requested derivative.
fn expand<T: Real>(
    terms: &mut Products<T>,
    scale: Wide,
    mut product: Vec<T>,
    denominators: &[(T, Wide)],
    order: usize,
) {
    let Some((&(change, base), rest)) = denominators.split_first() else {
        terms.push((scale, product));
        return;
    };
    if order > 1 && change.has_nonzero_derivative_lanes() {
        expand(terms, scale, product.clone(), rest, order);
        product.push(change);
        expand(terms, -scale / base, product, denominators, order - 1);
    } else {
        expand(terms, scale, product, rest, order);
    }
}

fn weighted_change<T: Real>(rows: &[GsibIndicator<T>], sum: Wide, terms: &mut Products<T>) -> T {
    let c = T::from_f64;
    let order = T::derivative_order();
    let start = terms.len();
    let normalization = Wide::from_f64(BASIS_POINTS) / sum;
    let live_weights = rows.len() > 1
        && rows
            .iter()
            .any(|r| r.category_weight.has_nonzero_derivative_lanes());
    let (shift, scale) = if live_weights && order > 1 {
        weight_change(rows)
    } else {
        (T::zero(), 1.)
    };

    for (i, row) in rows.iter().enumerate() {
        let a = row.bank_amount;
        let d = row.sample_total;
        let w = row.category_weight;
        let dd = d - d.val();
        let denominator = (dd, Wide::from_f64(d.val()));

        // First move the indicator shares with the original weights.
        // For q = a/d, q - q0 = (d0 da - a0 dd)/(d0 d).
        let coefficient = normalization / d.val() / d.val();
        for (s, x, y) in [
            (coefficient, a - a.val(), d.val()),
            (-coefficient, dd, a.val()),
        ] {
            if x.has_nonzero_derivative_lanes() {
                expand(terms, s, vec![c(w.val()), x, c(y)], &[denominator], order);
            }
        }
        if !live_weights {
            continue;
        }

        // Then change the weights at the new shares. Each pair contributes
        // (v0 dw - w0 dv)(a/d - b/t)/(sum0 sum). The determinant cancels
        // common weight movements even when the shares themselves change.
        for other in &rows[..i] {
            let b = other.bank_amount;
            let t = other.sample_total;
            let v = other.category_weight;
            let denominators = [
                (shift, sum / scale),
                denominator,
                (t - t.val(), Wide::from_f64(t.val())),
            ];
            let factor = normalization / sum / d.val() / t.val();
            for (s, x, y) in [(factor, w, v.val()), (-factor, v, w.val())] {
                if x.has_nonzero_derivative_lanes() && y != 0. {
                    for (sign, p, q) in [(s, a, t), (-s, b, d)] {
                        expand(
                            terms,
                            sign,
                            vec![x - x.val(), c(y), p, q],
                            &denominators,
                            order,
                        );
                    }
                }
            }
        }
    }
    T::sum_product_terms(&terms[start..])
}

fn category_score<T: Real>(
    indicators: &[GsibIndicator<T>],
    name: &'static str,
    cap: Option<f64>,
    terms: Option<&mut Products<T>>,
) -> Result<(T, Wide, bool), GsibScoreError> {
    if indicators.is_empty() {
        return Err(GsibScoreError::EmptyCategory);
    }
    let mut numerator = Wide::ZERO;
    let mut denominator = Wide::ZERO;
    for indicator in indicators {
        validate_indicator(*indicator, name)?;
        let w = indicator.category_weight;
        if !w.all_lanes_finite() || w.val() < 0. {
            return Err(GsibScoreError::InvalidWeight(name));
        }
        let weight = Wide::from_f64(w.val());
        numerator = numerator
            + weight * indicator.bank_amount.val() * BASIS_POINTS / indicator.sample_total.val();
        denominator = denominator + weight;
    }
    if denominator.is_zero() {
        return Err(GsibScoreError::InvalidWeight(name));
    }
    let value = numerator / denominator;
    let shown = value.to_f64();
    if let Some(limit) = cap
        && (shown > limit || (shown == limit && exact_category(indicators)? > exact(limit)?))
    {
        return Ok((T::from_f64(limit), Wide::from_f64(limit), true));
    }
    let delta = if T::derivative_order() == 0 {
        T::zero()
    } else if let Some(terms) = terms {
        weighted_change(indicators, denominator, terms)
    } else {
        // Disjoint ordinary directions require no scratch storage.
        let mut score = T::zero();
        for x in indicators {
            score += x.bank_amount * BASIS_POINTS / x.sample_total * x.category_weight;
        }
        (score - score.val()) / denominator.to_f64()
    };
    Ok((T::from_f64(shown) + delta, value, false))
}

/// Evaluate the SCO40 indicator-based systemic-importance score.
pub fn try_evaluate_gsib_score<T: Real>(
    spec: &GsibScoreSpec<T>,
) -> Result<GsibScoreReport<T>, GsibScoreError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        let categories = [
            (&spec.size, "size", None),
            (
                &spec.cross_jurisdictional_activity,
                "cross_jurisdictional_activity",
                None,
            ),
            (&spec.interconnectedness, "interconnectedness", None),
            (
                &spec.substitutability,
                "substitutability",
                Some(SUBSTITUTABILITY_CAP),
            ),
            (&spec.complexity, "complexity", None),
        ];
        let mut category_scores_bps = [T::zero(); 5];
        let mut substitutability_capped = false;
        let mut total = Wide::ZERO;

        let mut terms =
            joint_changes(categories.iter().flat_map(|(rows, _, _)| rows.iter())).then(Vec::new);
        let mut sensitivities = T::zero();
        for (out, (rows, name, cap)) in category_scores_bps.iter_mut().zip(categories) {
            let (score, value, capped) = category_score(rows, name, cap, terms.as_mut())?;
            *out = score;
            substitutability_capped |= capped;
            total = total + value;
            if terms.is_none() {
                sensitivities += (score - score.val()) / 5.;
            }
        }
        if let Some(mut terms) = terms {
            for (s, _) in &mut terms {
                *s = *s / 5.;
            }
            sensitivities = T::sum_product_terms(&terms);
        }
        let overall_score_bps = T::from_f64((total / 5.).to_f64()) + sensitivities;
        if !overall_score_bps.all_lanes_finite()
            || !category_scores_bps.iter().all(Real::all_lanes_finite)
        {
            return Err(GsibScoreError::NonFiniteResult);
        }
        let shown = overall_score_bps.val();
        let mut rounded_bps = shown.round();
        if shown == rounded_bps - 0.5
            && rounded_bps >= GSIB_CUTOFF
            && (rounded_bps - GSIB_CUTOFF) % BUCKET_WIDTH == 0.
        {
            let mut sum = BigRational::default();
            for (rows, _, cap) in categories {
                sum += if cap.is_some() && substitutability_capped {
                    exact(SUBSTITUTABILITY_CAP)?
                } else {
                    exact_category(rows)?
                };
            }
            if sum < exact(shown * 5.)? {
                rounded_bps -= 1.;
            }
        }
        let is_gsib = rounded_bps >= GSIB_CUTOFF;
        let bucket = if is_gsib {
            Some(((rounded_bps - GSIB_CUTOFF) / BUCKET_WIDTH).floor() as u32 + 1)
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
