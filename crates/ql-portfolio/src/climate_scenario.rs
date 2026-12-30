//! Basel RMA60 climate-scenario stress analytics.
//!
//! The engine is a deterministic exposure-to-impact proxy: physical and
//! transition scenario intensities are applied to caller-supplied sensitivities
//! across an explicit horizon, then translated into capital losses and
//! liquidity outflows. It is not a climate-economy model or a supervisory
//! scenario calibration.

use ql_ad::{Real, ScaledJetCoeff};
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
    /// Combined loss before rounding the two displayed components separately.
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
    .all(Real::all_lanes_finite)
}

#[derive(Clone, Copy, Default)]
pub(crate) struct ClimateScale {
    wide_values: bool,
    wide_seeds: bool,
}

impl ClimateScale {
    pub(crate) fn observe<T: Real>(&mut self, x: T) {
        self.wide_values |= x.val() != 0. && !(1e-60..=1e60).contains(&x.val());
        self.wide_seeds |= x.has_extreme_derivative_lanes();
    }

    pub(crate) fn evaluate<T: Real, const N: usize>(self, f: impl Fn(bool) -> [T; N]) -> [T; N] {
        if self.wide_values || !self.wide_seeds {
            return f(self.wide_values);
        }
        // A seed alone cannot change rounding or break scenario ties.
        let primal = ql_ad::TapeScope::probe(|| f(false).map(|x| x.val()));
        let wide = f(true);
        std::array::from_fn(|i| {
            let value = wide[i];
            if value.val() == primal[i] {
                value
            } else {
                (value - value.val()) + primal[i]
            }
        })
    }
}

fn impacts<T: Real>(exposures: &[ClimateExposure<T>], scenario: &ClimateScenario<T>) -> [T; 4] {
    let h = scenario.horizon_years;
    let p = scenario.physical_shock;
    let t = scenario.transition_shock;
    // A dormant driver must not change the arithmetic of an unrelated
    // impact. Retain active zero factors for derivatives, including mixed ones.
    let mut scales = [ClimateScale::default(); 3];
    for x in exposures {
        for (i, sensitivity, shock) in [
            (0, x.physical_loss_sensitivity, p),
            (1, x.transition_loss_sensitivity, t),
            (2, x.physical_liquidity_sensitivity, p),
            (2, x.transition_liquidity_sensitivity, t),
        ] {
            let factors = [x.notional, sensitivity, shock, h];
            if factors.iter().any(|v| v.val() == 0.) {
                scales[i].wide_seeds |= factors
                    .iter()
                    .all(|v| v.val() != 0. || v.has_nonzero_derivative_lanes());
            } else {
                for v in factors {
                    scales[i].observe(v);
                }
            }
        }
    }

    let one = ScaledJetCoeff::from_f64(1.);
    let loss = |scale: ClimateScale, shock: T, sensitivity: fn(&ClimateExposure<T>) -> T| {
        let [sum] = scale.evaluate(|wide| {
            if wide {
                let terms = exposures
                    .iter()
                    .map(|x| (one, [x.notional, sensitivity(x), shock, h]))
                    .collect::<Vec<_>>();
                [T::sum_products(&terms)]
            } else if shock.val() == 0. {
                [T::zero()]
            } else {
                [exposures.iter().fold(T::zero(), |a, x| {
                    a + x.notional * sensitivity(x) * shock * h
                })]
            }
        });
        sum
    };
    let physical = loss(scales[0], p, |x| x.physical_loss_sensitivity);
    let transition = loss(scales[1], t, |x| x.transition_loss_sensitivity);
    let combined = |sensitivities: fn(&ClimateExposure<T>) -> (T, T)| {
        let mut terms = Vec::with_capacity(2 * exposures.len());
        for x in exposures {
            let (a, b) = sensitivities(x);
            terms.push((one, [x.notional, a, p, h]));
            terms.push((one, [x.notional, b, t, h]));
        }
        T::sum_products(&terms)
    };
    let total = if scales[0].wide_values || scales[1].wide_values {
        combined(|x| (x.physical_loss_sensitivity, x.transition_loss_sensitivity))
    } else {
        physical + transition
    };
    let [liquidity] = scales[2].evaluate(|wide| {
        if wide {
            return [combined(|x| {
                (
                    x.physical_liquidity_sensitivity,
                    x.transition_liquidity_sensitivity,
                )
            })];
        }
        let mut sum = T::zero();
        for x in exposures {
            if x.notional.val() != 0. {
                sum += x.notional
                    * (x.physical_liquidity_sensitivity * p
                        + x.transition_liquidity_sensitivity * t)
                    * h;
            }
        }
        [sum]
    });
    [physical, transition, total, liquidity]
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
            let [physical_loss, transition_loss, total_loss, liquidity_impact] =
                impacts(&spec.exposures, scenario);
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
        Ok(ClimateStressReport {
            worst_capital_ratio: reports[worst_capital_scenario].stressed_capital_ratio,
            worst_liquidity_ratio: reports[worst_liquidity_scenario].stressed_liquidity_ratio,
            scenarios: reports,
            worst_capital_scenario,
            worst_liquidity_scenario,
        })
    })
}

/// Convenience wrapper for callers that already satisfy the typed contract.
pub fn evaluate_climate_stress<T: Real>(spec: &ClimateStressSpec<T>) -> ClimateStressReport<T> {
    try_evaluate_climate_stress(spec)
        .expect("climate stress inputs must satisfy the typed contract")
}
