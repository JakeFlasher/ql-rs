//! Checked wrapper for the Basel IRRBB standardized scenarios.
//!
//! The existing `curves` evaluator contains the generic scenario kernel. This
//! module adds the SRP31/SRP98 input contract and the 15% Tier-1 outlier flag.

use crate::curves::{
    BcbsD368SixScenarioIrrbbReport, BcbsD368SixScenarioIrrbbSpec,
    evaluate_bcbs_d368_six_scenario_irrbb,
};
use ql_ad::{Real, TapeScope};
use thiserror::Error;

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum IrrbbError {
    #[error("IRRBB bucket vectors must be non-empty and have equal lengths")]
    ShapeMismatch,
    #[error("IRRBB input must be finite: {0}")]
    NonFiniteInput(&'static str),
    #[error("IRRBB input must be positive: {0}")]
    NonPositiveInput(&'static str),
    #[error("IRRBB bucket midpoints must be strictly increasing")]
    NonIncreasingBuckets,
    #[error("IRRBB shock must be non-negative: {0}")]
    NegativeShock(&'static str),
    #[error("IRRBB deposit pass-through beta must lie in [0, 1]")]
    InvalidDepositBeta,
    #[error("IRRBB result is non-finite")]
    NonFiniteResult,
}

/// Checked output for the six EVE and two NII supervisory scenarios.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct IrrbbReport<T: Real = f64> {
    pub scenario_report: BcbsD368SixScenarioIrrbbReport<T>,
    pub supervisory_outlier: bool,
    pub supervisory_outlier_threshold: T,
}

fn finite<T: Real>(x: T) -> bool {
    x.all_lanes_finite()
}

fn validate_nonnegative<T: Real>(x: T, name: &'static str) -> Result<(), IrrbbError> {
    if !finite(x) {
        Err(IrrbbError::NonFiniteInput(name))
    } else if x.val() < 0.0 {
        Err(IrrbbError::NegativeShock(name))
    } else {
        Ok(())
    }
}

fn validate_positive<T: Real>(x: T, name: &'static str) -> Result<(), IrrbbError> {
    if !finite(x) {
        Err(IrrbbError::NonFiniteInput(name))
    } else if x.val() <= 0.0 {
        Err(IrrbbError::NonPositiveInput(name))
    } else {
        Ok(())
    }
}

/// SRP31 six-scenario EVE/two-scenario NII evaluation with checked inputs.
///
/// SRP31 identifies 15% of Tier 1 capital as the minimum supervisory
/// outlier/materiality threshold for maximum stressed ΔEVE.
pub fn try_evaluate_bcbs_d368_six_scenario_irrbb<T: Real>(
    spec: &BcbsD368SixScenarioIrrbbSpec<T>,
) -> Result<IrrbbReport<T>, IrrbbError> {
    TapeScope::rollback_on_err(|| {
        let n = spec.bucket_midpoints_years.len();
        if n == 0
            || spec.asset_repricing_cashflows.len() != n
            || spec.liability_repricing_cashflows.len() != n
            || spec.baseline_zero_rates.len() != n
        {
            return Err(IrrbbError::ShapeMismatch);
        }
        for (index, value) in spec.bucket_midpoints_years.iter().enumerate() {
            validate_positive(*value, "bucket_midpoints_years")?;
            if index > 0 && value.val() <= spec.bucket_midpoints_years[index - 1].val() {
                return Err(IrrbbError::NonIncreasingBuckets);
            }
        }
        for value in &spec.asset_repricing_cashflows {
            if !finite(*value) {
                return Err(IrrbbError::NonFiniteInput("asset_repricing_cashflows"));
            }
        }
        for value in &spec.liability_repricing_cashflows {
            if !finite(*value) {
                return Err(IrrbbError::NonFiniteInput("liability_repricing_cashflows"));
            }
        }
        for value in &spec.baseline_zero_rates {
            if !finite(*value) {
                return Err(IrrbbError::NonFiniteInput("baseline_zero_rates"));
            }
        }
        for (value, name) in [
            (spec.parallel_shock_bps, "parallel_shock_bps"),
            (spec.short_shock_bps, "short_shock_bps"),
            (spec.long_shock_bps, "long_shock_bps"),
        ] {
            validate_nonnegative(value, name)?;
        }
        validate_positive(spec.decay_tau_years, "decay_tau_years")?;
        validate_positive(spec.tier1_capital, "tier1_capital")?;
        if !finite(spec.pass_through_deposit_beta) {
            return Err(IrrbbError::NonFiniteInput("pass_through_deposit_beta"));
        }
        if !(0.0..=1.0).contains(&spec.pass_through_deposit_beta.val()) {
            return Err(IrrbbError::InvalidDepositBeta);
        }

        let scenario_report = evaluate_bcbs_d368_six_scenario_irrbb(spec);
        let outputs = scenario_report
            .scenario_delta_eves
            .iter()
            .copied()
            .chain([
                scenario_report.baseline_eve,
                scenario_report.worst_case_delta_eveloss,
                scenario_report.parallel_up_delta_nii_1y,
                scenario_report.parallel_down_delta_nii_1y,
                scenario_report.steepener_delta_eve,
                scenario_report.flattener_delta_eve,
                scenario_report.supervisory_outlier_ratio_tier1,
            ])
            .all(finite);
        if !outputs {
            return Err(IrrbbError::NonFiniteResult);
        }
        let threshold = T::from_f64(0.15);
        Ok(IrrbbReport {
            supervisory_outlier: scenario_report.supervisory_outlier_ratio_tier1.val()
                >= threshold.val(),
            supervisory_outlier_threshold: threshold,
            scenario_report,
        })
    })
}

/// Infallible wrapper for callers that already satisfy the checked contract.
pub fn evaluate_checked_bcbs_d368_six_scenario_irrbb<T: Real>(
    spec: &BcbsD368SixScenarioIrrbbSpec<T>,
) -> IrrbbReport<T> {
    try_evaluate_bcbs_d368_six_scenario_irrbb(spec)
        .expect("IRRBB inputs must satisfy the checked contract")
}
