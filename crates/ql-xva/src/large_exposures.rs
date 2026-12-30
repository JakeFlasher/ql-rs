//! Basel LEX large-exposure concentration limits.
//!
//! Exposure values are supplied after any caller-side credit-risk mitigation
//! and aggregated by a stable connected-counterparty identifier. The engine
//! applies the 25% Tier 1 limit, the 15% G-SIB-to-G-SIB limit, the 10%
//! reporting threshold and the top 20 reporting rule from LEX10/20/40.
//! Supply classifications effective on the reporting date, including the
//! LEX40.1 transition period. Exempt exposures at or above the threshold
//! require separate reporting under LEX20.4(3).

use ql_ad::{Real, ScaledJetCoeff};
use std::collections::HashMap;
use thiserror::Error;

const DEFAULT_LIMIT: f64 = 0.25;
const GSIB_LIMIT: f64 = 0.15;
const LARGE_EXPOSURE_THRESHOLD: f64 = 0.10;
const REPORT_LARGEST: usize = 20;

#[derive(Clone, Debug, PartialEq)]
pub struct LargeExposureLine<T: Real = f64> {
    /// Stable counterparty or connected-counterparty identifier.
    pub counterparty_id: String,
    /// Exposure value after caller-side CRM and LEX30 measurement.
    pub exposure_value: T,
    /// Exposure value before caller-side CRM, used for reporting threshold.
    pub pre_mitigation_exposure: T,
    /// Whether the counterparty/group is a G-SIB for LEX40 treatment.
    pub counterparty_is_gsib: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LargeExposureSpec<T: Real = f64> {
    pub tier1_capital: T,
    /// Whether the reporting bank is itself a G-SIB; LEX40 applies only
    /// between two G-SIBs.
    pub reporting_bank_is_gsib: bool,
    /// Include the full in-scope population for the LEX20.4 ranking.
    pub lines: Vec<LargeExposureLine<T>>,
    /// LEX20 general limit, default 25% of Tier 1 capital.
    pub general_limit_ratio: T,
    /// LEX40 G-SIB-to-G-SIB limit, default 15% of Tier 1 capital.
    pub gsib_limit_ratio: T,
    /// LEX10.8 large-exposure/reporting threshold, default 10%.
    pub large_exposure_threshold: T,
}

impl<T: Real> Default for LargeExposureSpec<T> {
    fn default() -> Self {
        Self {
            tier1_capital: T::zero(),
            reporting_bank_is_gsib: false,
            lines: Vec::new(),
            general_limit_ratio: T::from_f64(DEFAULT_LIMIT),
            gsib_limit_ratio: T::from_f64(GSIB_LIMIT),
            large_exposure_threshold: T::from_f64(LARGE_EXPOSURE_THRESHOLD),
        }
    }
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum LargeExposureError {
    #[error("Tier 1 capital must be finite and positive")]
    InvalidTier1Capital,
    #[error("large-exposure ratio parameter is invalid: {0}")]
    InvalidRatio(&'static str),
    #[error("exposure value must be finite and non-negative: {0}")]
    InvalidExposure(&'static str),
    #[error("counterparty identifier must not be empty")]
    EmptyCounterpartyId,
    #[error("counterparty G-SIB classification is inconsistent across lines")]
    InconsistentClassification,
    #[error("large-exposure report is non-finite")]
    NonFiniteResult,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LargeExposureEntry<T: Real = f64> {
    pub counterparty_id: String,
    pub exposure_value: T,
    pub pre_mitigation_exposure: T,
    pub exposure_ratio: T,
    pub applicable_limit_ratio: T,
    pub limit_amount: T,
    pub headroom: T,
    pub is_large_exposure: bool,
    /// Includes the largest 20 connected groups even below the threshold.
    pub requires_reporting: bool,
    pub limit_breached: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct LargeExposureReport<T: Real = f64> {
    pub entries: Vec<LargeExposureEntry<T>>,
    pub largest_exposure_index: Option<usize>,
}

fn finite<T: Real>(x: T) -> bool {
    x.all_lanes_finite()
}

fn validate_ratio<T: Real>(x: T, name: &'static str) -> Result<(), LargeExposureError> {
    if !finite(x) || x.val() <= 0.0 || x.val() > 1.0 {
        Err(LargeExposureError::InvalidRatio(name))
    } else {
        Ok(())
    }
}

// Standard percentages are decimal quotes. Round once in cash units,
// retaining the derivative of capital times the supplied ratio.
fn cash_limit<T: Real>(capital: T, ratio: T) -> T {
    let amount = capital * ratio;
    let cash = match ratio.val() {
        GSIB_LIMIT => (ScaledJetCoeff::from_f64(capital.val()) * 3. / 20.).to_f64(),
        LARGE_EXPOSURE_THRESHOLD => capital.val() / 10.,
        _ => return amount,
    };
    amount + (cash - amount.val())
}

#[inline(always)]
fn two_sum(a: f64, b: f64) -> (f64, f64) {
    let s = a + b;
    let bv = s - a;
    (s, (a - (s - bv)) + (b - bv))
}

pub(crate) fn cash_sum<T: Real>(mut xs: impl Iterator<Item = T>) -> T {
    let Some(a) = xs.next() else { return T::zero() };
    let Some(b) = xs.next() else { return a };
    let Some(c) = xs.next() else { return a + b };
    // Carry exact high and low cash components and one set of disjoint seeds.
    // A third component or any overlapping seeds require the full expansion.
    let mut inputs = [a, b, c].into_iter().chain(xs);
    let mut seen = 0u64;
    let mut active: Option<T> = None;
    let (mut sum, mut residual) = (0., 0.);
    while let Some(x) = inputs.next() {
        let (hi, e) = two_sum(sum, x.val());
        let (lo, rem) = two_sum(residual, e);
        let mask = x.nonzero_derivative_lane_mask();
        if T::has_nested_derivatives()
            || rem != 0.
            || !hi.is_finite()
            || !lo.is_finite()
            || seen & mask != 0
        {
            let one = ScaledJetCoeff::from_f64(1.);
            let mut terms = Vec::with_capacity(5 + inputs.size_hint().0);
            if sum != 0. {
                terms.push((one, [T::from_f64(sum)]));
            }
            if residual != 0. {
                terms.push((one, [T::from_f64(residual)]));
            }
            if let Some(y) = active {
                terms.extend([(one, [T::from_f64(-y.val())]), (one, [y])]);
            }
            terms.push((one, [x]));
            terms.extend(inputs.map(|v| (one, [v])));
            return T::sum_products(&terms);
        }
        sum = hi;
        residual = lo;
        if mask != 0 {
            active = Some(match active {
                None => x,
                Some(y) => y + (x - x.val()),
            });
            seen |= mask;
        }
    }
    let cash = T::from_f64(sum + residual);
    active.map_or(cash, |y| (y - y.val()) + cash)
}

// Let D = C − C0. The increment of E/C is (C0 dE − E0 D)/(C0 C).
// Its numerator vanishes at the expansion point, so replacing C0²/C
// by C0 − D is exact through second order. Apply the full scale before
// rounding any risk lane, even for subnormal seeds or very large cash.
fn group_ratio<T: Real>(amounts: impl Iterator<Item = T>, total: T, capital: T) -> T {
    let c = T::from_f64(capital.val());
    let dc = capital - c;
    let order = T::derivative_order();
    if order > 2 {
        // Expand 1/C through the requested order. Forming a separate
        // reciprocal can overflow before matching changes cancel.
        let mut terms = Vec::new();
        for x in amounts {
            let mut factor = ScaledJetCoeff::from_f64(1.) / capital.val() / capital.val();
            for k in 0..order {
                for (scale, a, b) in [
                    (factor, c, x - x.val()),
                    (-factor, T::from_f64(x.val()), dc),
                ] {
                    let mut product = vec![a, b];
                    product.resize(2 + k, dc);
                    terms.push((scale, product));
                }
                factor = -factor / capital.val();
            }
        }
        return T::sum_product_terms(&terms) + total.val() / capital.val();
    }
    let complement = c - dc;
    let weight = ScaledJetCoeff::from_f64(1.) / capital.val() / capital.val() / capital.val();
    let terms: Vec<_> = amounts
        .flat_map(|x| {
            [
                (weight, [c, x - x.val(), complement]),
                (-weight, [T::from_f64(x.val()), dc, complement]),
            ]
        })
        .collect();
    T::sum_products(&terms) + total.val() / capital.val()
}

/// Aggregate connected-counterparty lines and apply LEX20/LEX40 limits.
/// Compare each group's unrounded sum with the cash threshold. A split
/// exposure can exceed a limit even if both displayed amounts round alike.
pub fn try_evaluate_large_exposures<T: Real>(
    spec: &LargeExposureSpec<T>,
) -> Result<LargeExposureReport<T>, LargeExposureError> {
    ql_ad::TapeScope::rollback_on_err(|| try_evaluate_large_exposures_inner(spec))
}

fn try_evaluate_large_exposures_inner<T: Real>(
    spec: &LargeExposureSpec<T>,
) -> Result<LargeExposureReport<T>, LargeExposureError> {
    if !finite(spec.tier1_capital) || spec.tier1_capital.val() <= 0.0 {
        return Err(LargeExposureError::InvalidTier1Capital);
    }
    validate_ratio(spec.general_limit_ratio, "general_limit_ratio")?;
    validate_ratio(spec.gsib_limit_ratio, "gsib_limit_ratio")?;
    validate_ratio(spec.large_exposure_threshold, "large_exposure_threshold")?;
    if spec.large_exposure_threshold.val() > spec.general_limit_ratio.val() {
        return Err(LargeExposureError::InvalidRatio("threshold above limit"));
    }

    // Look up by ID but aggregate and report in the caller's order.
    let mut indices = HashMap::<&str, usize>::with_capacity(spec.lines.len());
    let mut groups = Vec::<(&LargeExposureLine<T>, Vec<&LargeExposureLine<T>>)>::new();
    for line in &spec.lines {
        if line.counterparty_id.trim().is_empty() {
            return Err(LargeExposureError::EmptyCounterpartyId);
        }
        if !finite(line.exposure_value) || line.exposure_value.val() < 0.0 {
            return Err(LargeExposureError::InvalidExposure("exposure_value"));
        }
        if !finite(line.pre_mitigation_exposure) || line.pre_mitigation_exposure.val() < 0.0 {
            return Err(LargeExposureError::InvalidExposure(
                "pre_mitigation_exposure",
            ));
        }
        if let Some(&index) = indices.get(line.counterparty_id.as_str()) {
            let (first, rest) = &mut groups[index];
            if first.counterparty_is_gsib != line.counterparty_is_gsib {
                return Err(LargeExposureError::InconsistentClassification);
            }
            rest.push(line);
        } else {
            indices.insert(&line.counterparty_id, groups.len());
            groups.push((line, Vec::new()));
        }
    }

    let mut entries = Vec::with_capacity(groups.len());
    let report_all = groups.len() <= REPORT_LARGEST;
    let lines = |i: usize| std::iter::once(groups[i].0).chain(groups[i].1.iter().copied());
    let capital = spec.tier1_capital;
    let tier1 = capital.val();
    // Disjoint first-order seeds cannot cancel. Mixed derivatives and
    // reverse variables require joint accumulation even across inputs.
    let higher_order = T::needs_second_order() || T::has_nested_derivatives();
    let support = |x: T| {
        if higher_order {
            u64::from(x.has_nonzero_derivative_lanes())
        } else {
            x.nonzero_derivative_lane_mask()
        }
    };
    let capital_mask = support(capital);
    let threshold = spec.large_exposure_threshold.val();
    let reporting_amount = cash_limit(tier1, threshold);
    for (i, &(line, _)) in groups.iter().enumerate() {
        let exposure_value = cash_sum(lines(i).map(|x| x.exposure_value));
        let pre_mitigation_exposure = cash_sum(lines(i).map(|x| x.pre_mitigation_exposure));
        let limit_ratio = if spec.reporting_bank_is_gsib && line.counterparty_is_gsib {
            spec.gsib_limit_ratio
        } else {
            spec.general_limit_ratio
        };
        let cash = lines(i).map(|x| x.exposure_value);
        let limit_mask = support(limit_ratio);
        let cash_mask = if (capital_mask | limit_mask) == 0 {
            0
        } else {
            cash.clone().fold(0, |mask, x| mask | support(x))
        };
        let exposure_ratio = if !groups[i].1.is_empty()
            && capital_mask != 0
            && (higher_order || capital_mask & cash_mask != 0)
        {
            group_ratio(cash.clone(), exposure_value, capital)
        } else {
            exposure_value / capital
        };
        let limit_amount = cash_limit(capital, limit_ratio);
        let headroom =
            if capital_mask & limit_mask != 0 || (capital_mask | limit_mask) & cash_mask != 0 {
                // Net opposing changes before rounding the derivative of the
                // contractual limit. The limit amount itself is rounded in cash.
                let one = ScaledJetCoeff::from_f64(1.);
                let terms: Vec<_> = [
                    (one, [capital, limit_ratio]),
                    (-one, [T::from_f64(tier1), T::from_f64(limit_ratio.val())]),
                    (one, [T::from_f64(limit_amount.val()), T::one()]),
                ]
                .into_iter()
                .chain(cash.map(|x| (-one, [x, T::one()])))
                .collect();
                T::sum_products(&terms)
            } else {
                cash_sum(std::iter::once(limit_amount).chain(cash.map(|x| -x)))
            };
        // A subnormal cash threshold may round to zero. Sums of nonnegative
        // subnormal currency units are exact here, so use the ratio directly.
        let limit_breached = if limit_amount.val() < f64::MIN_POSITIVE {
            exposure_ratio.val() > limit_ratio.val()
        } else {
            headroom.val() < 0.
        };
        let reportable = |total: T, get: fn(&LargeExposureLine<T>) -> T| {
            if reporting_amount < f64::MIN_POSITIVE {
                total.val() / tier1 >= threshold
            } else if total.val() != reporting_amount {
                total.val() > reporting_amount
            } else {
                cash_sum(std::iter::once(-reporting_amount).chain(lines(i).map(|x| get(x).val())))
                    >= 0.
            }
        };
        let is_large_exposure = reportable(exposure_value, |x| x.exposure_value);
        entries.push(LargeExposureEntry {
            counterparty_id: line.counterparty_id.clone(),
            exposure_value,
            pre_mitigation_exposure,
            exposure_ratio,
            applicable_limit_ratio: limit_ratio,
            limit_amount,
            headroom,
            is_large_exposure,
            requires_reporting: report_all
                || limit_breached
                || is_large_exposure
                || reportable(pre_mitigation_exposure, |x| x.pre_mitigation_exposure),
            limit_breached,
        });
    }
    if entries.iter().any(|entry| {
        !finite(entry.exposure_value)
            || !finite(entry.pre_mitigation_exposure)
            || !finite(entry.exposure_ratio)
            || !finite(entry.applicable_limit_ratio)
            || !finite(entry.limit_amount)
            || !finite(entry.headroom)
    }) {
        return Err(LargeExposureError::NonFiniteResult);
    }
    // Break ties by the latest group, as for the reported largest exposure.
    let by_size = |&left: &usize, &right: &usize| {
        let a = entries[left].exposure_value.val();
        let b = entries[right].exposure_value.val();
        a.partial_cmp(&b)
            .unwrap()
            .then_with(|| {
                let delta = cash_sum(
                    lines(left)
                        .map(|x| x.exposure_value.val())
                        .chain(lines(right).map(|x| -x.exposure_value.val())),
                );
                delta.partial_cmp(&0.).unwrap()
            })
            .then(left.cmp(&right))
    };
    let largest_exposure_index = (0..entries.len()).max_by(by_size);
    if !report_all {
        // LEX20.4(4) ranks post-CRM values without changing report order.
        let mut rank: Vec<_> = (0..entries.len()).collect();
        let (top, _, _) = rank.select_nth_unstable_by(REPORT_LARGEST, |a, b| by_size(b, a));
        for &i in top.iter() {
            entries[i].requires_reporting = true;
        }
    }

    Ok(LargeExposureReport {
        entries,
        largest_exposure_index,
    })
}

/// Convenience wrapper for callers with already validated inputs.
pub fn evaluate_large_exposures<T: Real>(spec: &LargeExposureSpec<T>) -> LargeExposureReport<T> {
    try_evaluate_large_exposures(spec)
        .expect("large-exposure inputs must satisfy the typed contract")
}
