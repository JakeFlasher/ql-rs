//! Basel RMA60 climate-scenario stress analytics.
//!
//! The engine is a deterministic exposure-to-impact proxy: physical and
//! transition scenario intensities are applied to caller-supplied sensitivities
//! across an explicit horizon, then translated into capital losses and
//! liquidity outflows. It is not a climate-economy model or a supervisory
//! scenario calibration.

use ql_ad::Real;
use thiserror::Error;

#[derive(Clone, Debug, PartialEq)]
pub struct ClimateExposure<T: Real = f64> {
    /// Exposure amount used to scale both capital and liquidity impacts.
    pub notional: T,
    /// Capital-loss sensitivity to the physical-risk intensity per year.
    pub physical_loss_sensitivity: T,
    /// Capital-loss sensitivity to the transition-risk intensity per year.
    pub transition_loss_sensitivity: T,
    /// Liquidity-outflow sensitivity to the physical-risk intensity per year.
    pub physical_liquidity_sensitivity: T,
    /// Liquidity-outflow sensitivity to the transition-risk intensity per year.
    pub transition_liquidity_sensitivity: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClimateScenario<T: Real = f64> {
    /// Caller-defined scenario label; scenario ordering is preserved.
    pub name: String,
    /// Horizon in years. RMA60 calls for short- and long-horizon analysis.
    pub horizon_years: T,
    /// Non-negative physical-risk intensity for the scenario.
    pub physical_shock: T,
    /// Non-negative transition-risk intensity for the scenario.
    pub transition_shock: T,
    /// Additional non-negative liquidity-outflow multiplier.
    pub liquidity_shock: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClimateStressSpec<T: Real = f64> {
    pub exposures: Vec<ClimateExposure<T>>,
    pub scenarios: Vec<ClimateScenario<T>>,
    pub initial_capital: T,
    pub risk_weighted_assets: T,
    pub initial_liquidity_buffer: T,
    pub baseline_liquidity_outflows: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClimateScenarioReport<T: Real = f64> {
    pub name: String,
    pub horizon_years: T,
    pub physical_loss: T,
    pub transition_loss: T,
    pub total_loss: T,
    pub stressed_capital: T,
    pub stressed_capital_ratio: T,
    pub liquidity_impact: T,
    pub stressed_liquidity_outflows: T,
    pub stressed_liquidity_ratio: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClimateStressReport<T: Real = f64> {
    pub scenarios: Vec<ClimateScenarioReport<T>>,
    pub worst_capital_scenario: usize,
    pub worst_liquidity_scenario: usize,
    pub worst_capital_ratio: T,
    pub worst_liquidity_ratio: T,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum ClimateStressError {
    #[error("at least one exposure is required")]
    EmptyExposures,
    #[error("at least one scenario is required")]
    EmptyScenarios,
    #[error("input must be finite and non-negative: {0}")]
    InvalidInput(&'static str),
    #[error("denominator must be positive: {0}")]
    ZeroDenominator(&'static str),
    #[error("climate stress result is non-finite")]
    NonFiniteResult,
}

fn validate_nonnegative<T: Real>(value: T, name: &'static str) -> Result<(), ClimateStressError> {
    if !value.all_lanes_finite() || value.val() < 0.0 {
        Err(ClimateStressError::InvalidInput(name))
    } else {
        Ok(())
    }
}

fn validate_positive<T: Real>(value: T, name: &'static str) -> Result<(), ClimateStressError> {
    validate_nonnegative(value, name)?;
    if value.val() <= 0.0 {
        Err(ClimateStressError::ZeroDenominator(name))
    } else {
        Ok(())
    }
}

fn finite<T: Real>(value: &T) -> bool {
    value.all_lanes_finite()
}

fn report_finite<T: Real>(report: &ClimateScenarioReport<T>) -> bool {
    [
        &report.horizon_years,
        &report.physical_loss,
        &report.transition_loss,
        &report.total_loss,
        &report.stressed_capital,
        &report.stressed_capital_ratio,
        &report.liquidity_impact,
        &report.stressed_liquidity_outflows,
        &report.stressed_liquidity_ratio,
    ]
    .into_iter()
    .all(finite)
}

/// Evaluate physical/transition scenario impacts on capital and liquidity.
///
/// RMA60 describes scenario analysis over plausible pathways and multiple time
/// horizons; this API therefore keeps scenario rows separate and reports the
/// worst capital and liquidity outcomes independently.
pub fn try_evaluate_climate_stress<T: Real>(
    spec: &ClimateStressSpec<T>,
) -> Result<ClimateStressReport<T>, ClimateStressError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if spec.exposures.is_empty() {
            return Err(ClimateStressError::EmptyExposures);
        }
        if spec.scenarios.is_empty() {
            return Err(ClimateStressError::EmptyScenarios);
        }
        validate_nonnegative(spec.initial_capital, "initial_capital")?;
        validate_positive(spec.risk_weighted_assets, "risk_weighted_assets")?;
        validate_nonnegative(spec.initial_liquidity_buffer, "initial_liquidity_buffer")?;
        validate_positive(
            spec.baseline_liquidity_outflows,
            "baseline_liquidity_outflows",
        )?;
        for exposure in &spec.exposures {
            for (value, name) in [
                (exposure.notional, "notional"),
                (
                    exposure.physical_loss_sensitivity,
                    "physical_loss_sensitivity",
                ),
                (
                    exposure.transition_loss_sensitivity,
                    "transition_loss_sensitivity",
                ),
                (
                    exposure.physical_liquidity_sensitivity,
                    "physical_liquidity_sensitivity",
                ),
                (
                    exposure.transition_liquidity_sensitivity,
                    "transition_liquidity_sensitivity",
                ),
            ] {
                validate_nonnegative(value, name)?;
            }
        }
        for scenario in &spec.scenarios {
            validate_positive(scenario.horizon_years, "horizon_years")?;
            validate_nonnegative(scenario.physical_shock, "physical_shock")?;
            validate_nonnegative(scenario.transition_shock, "transition_shock")?;
            validate_nonnegative(scenario.liquidity_shock, "liquidity_shock")?;
        }

        let mut reports = Vec::with_capacity(spec.scenarios.len());
        for scenario in &spec.scenarios {
            let mut physical_loss = T::zero();
            let mut transition_loss = T::zero();
            let mut liquidity_impact = T::zero();
            for exposure in &spec.exposures {
                physical_loss += exposure.notional
                    * exposure.physical_loss_sensitivity
                    * scenario.physical_shock
                    * scenario.horizon_years;
                transition_loss += exposure.notional
                    * exposure.transition_loss_sensitivity
                    * scenario.transition_shock
                    * scenario.horizon_years;
                liquidity_impact += exposure.notional
                    * (exposure.physical_liquidity_sensitivity * scenario.physical_shock
                        + exposure.transition_liquidity_sensitivity * scenario.transition_shock)
                    * scenario.horizon_years;
            }
            let total_loss = physical_loss + transition_loss;
            let stressed_capital = spec.initial_capital - total_loss;
            let stressed_capital_ratio = stressed_capital / spec.risk_weighted_assets;
            let stressed_liquidity_outflows = spec.baseline_liquidity_outflows
                * (T::one() + scenario.liquidity_shock)
                + liquidity_impact;
            let stressed_liquidity_ratio =
                spec.initial_liquidity_buffer / stressed_liquidity_outflows;
            let report = ClimateScenarioReport {
                name: scenario.name.clone(),
                horizon_years: scenario.horizon_years,
                physical_loss,
                transition_loss,
                total_loss,
                stressed_capital,
                stressed_capital_ratio,
                liquidity_impact,
                stressed_liquidity_outflows,
                stressed_liquidity_ratio,
            };
            if !report_finite(&report) {
                return Err(ClimateStressError::NonFiniteResult);
            }
            reports.push(report);
        }

        let mut worst_capital_scenario = 0;
        let mut worst_liquidity_scenario = 0;
        for i in 1..reports.len() {
            if reports[i].stressed_capital_ratio.val()
                < reports[worst_capital_scenario].stressed_capital_ratio.val()
            {
                worst_capital_scenario = i;
            }
            if reports[i].stressed_liquidity_ratio.val()
                < reports[worst_liquidity_scenario]
                    .stressed_liquidity_ratio
                    .val()
            {
                worst_liquidity_scenario = i;
            }
        }
        let report = ClimateStressReport {
            worst_capital_ratio: reports[worst_capital_scenario].stressed_capital_ratio,
            worst_liquidity_ratio: reports[worst_liquidity_scenario].stressed_liquidity_ratio,
            scenarios: reports,
            worst_capital_scenario,
            worst_liquidity_scenario,
        };
        if !finite(&report.worst_capital_ratio) || !finite(&report.worst_liquidity_ratio) {
            return Err(ClimateStressError::NonFiniteResult);
        }
        Ok(report)
    })
}

/// Convenience wrapper for callers that already satisfy the typed contract.
pub fn evaluate_climate_stress<T: Real>(spec: &ClimateStressSpec<T>) -> ClimateStressReport<T> {
    try_evaluate_climate_stress(spec)
        .expect("climate stress inputs must satisfy the typed contract")
}
