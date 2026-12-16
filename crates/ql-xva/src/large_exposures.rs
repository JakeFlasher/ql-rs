//! Basel LEX large-exposure concentration limits.
//!
//! Exposure values are supplied after any caller-side credit-risk mitigation
//! and aggregated by a stable connected-counterparty identifier. The engine
//! applies the 25% Tier 1 limit, the 15% G-SIB-to-G-SIB limit, and the 10%
//! large-exposure/reporting threshold from LEX10/20/40.

use ql_ad::Real;
use thiserror::Error;

const DEFAULT_LIMIT: f64 = 0.25;
const GSIB_LIMIT: f64 = 0.15;
const LARGE_EXPOSURE_THRESHOLD: f64 = 0.10;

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

/// Aggregate connected-counterparty lines and apply LEX20/LEX40 limits.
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

    let mut entries: Vec<LargeExposureEntry<T>> = Vec::new();
    let mut classifications: Vec<bool> = Vec::new();
    for line in &spec.lines {
        if line.counterparty_id.is_empty() {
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
        if let Some(index) = entries
            .iter()
            .position(|entry| entry.counterparty_id == line.counterparty_id)
        {
            if classifications[index] != line.counterparty_is_gsib {
                return Err(LargeExposureError::InconsistentClassification);
            }
            entries[index].exposure_value += line.exposure_value;
            entries[index].pre_mitigation_exposure += line.pre_mitigation_exposure;
        } else {
            entries.push(LargeExposureEntry {
                counterparty_id: line.counterparty_id.clone(),
                exposure_value: line.exposure_value,
                pre_mitigation_exposure: line.pre_mitigation_exposure,
                exposure_ratio: T::zero(),
                applicable_limit_ratio: T::zero(),
                limit_amount: T::zero(),
                headroom: T::zero(),
                is_large_exposure: false,
                requires_reporting: false,
                limit_breached: false,
            });
            classifications.push(line.counterparty_is_gsib);
        }
    }

    for (index, entry) in entries.iter_mut().enumerate() {
        let limit_ratio = if spec.reporting_bank_is_gsib && classifications[index] {
            spec.gsib_limit_ratio
        } else {
            spec.general_limit_ratio
        };
        entry.exposure_ratio = entry.exposure_value / spec.tier1_capital;
        entry.applicable_limit_ratio = limit_ratio;
        entry.limit_amount = spec.tier1_capital * limit_ratio;
        entry.headroom = entry.limit_amount - entry.exposure_value;
        entry.is_large_exposure = entry.exposure_ratio.val() >= spec.large_exposure_threshold.val();
        let pre_ratio = entry.pre_mitigation_exposure / spec.tier1_capital;
        entry.requires_reporting =
            entry.is_large_exposure || pre_ratio.val() >= spec.large_exposure_threshold.val();
        entry.limit_breached = entry.exposure_ratio.val() > limit_ratio.val();
    }
    let largest_exposure_index = (0..entries.len()).max_by(|&left, &right| {
        entries[left]
            .exposure_value
            .val()
            .total_cmp(&entries[right].exposure_value.val())
    });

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
