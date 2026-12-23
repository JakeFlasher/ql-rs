//! Portfolio climate-risk indicators for Basel's voluntary disclosure framework.
//!
//! The framework deliberately allows several metrics because climate data and
//! attribution methods are still evolving.  This module keeps the attribution
//! convention explicit: financed emissions are exposure/enterprise-value
//! times reported emissions, while carbon intensity is exposure-weighted
//! Scope 1+2 emissions divided by revenue.

use ql_ad::Real;
use std::collections::BTreeMap;
use thiserror::Error;

/// One financed exposure and its reported climate data.
#[derive(Clone, Debug, PartialEq)]
pub struct ClimateDisclosureExposure<T: Real = f64> {
    /// Stable sector label used for deterministic concentration output.
    pub sector: String,
    /// Exposure amount in the reporting currency.
    pub exposure: T,
    /// Enterprise value (or another caller-selected attribution denominator).
    pub enterprise_value: Option<T>,
    /// Reported Scope 1, 2 and 3 emissions in tonnes CO2e.
    pub scope1_emissions: Option<T>,
    pub scope2_emissions: Option<T>,
    pub scope3_emissions: Option<T>,
    /// Revenue in the same currency units as enterprise value.
    pub revenue: Option<T>,
    /// Normalised physical and transition risk indicators in [0, 1].
    pub physical_risk_score: T,
    pub transition_risk_score: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClimateDisclosureSpec<T: Real = f64> {
    pub exposures: Vec<ClimateDisclosureExposure<T>>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ClimateSectorReport<T: Real = f64> {
    pub exposure: T,
    pub exposure_share: T,
    pub financed_emissions: T,
    pub physical_risk: T,
    pub transition_risk: T,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ClimateDisclosureReport<T: Real = f64> {
    pub total_exposure: T,
    pub emissions_coverage_ratio: T,
    pub financed_scope1_emissions: T,
    pub financed_scope2_emissions: T,
    pub financed_scope3_emissions: T,
    pub financed_emissions: T,
    /// Exposure-weighted Scope 1+2 tonnes CO2e per revenue unit.
    pub weighted_average_carbon_intensity: T,
    pub weighted_physical_risk: T,
    pub weighted_transition_risk: T,
    pub sectors: Vec<(String, ClimateSectorReport<T>)>,
    pub largest_sector_index: usize,
}

#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum ClimateDisclosureError {
    #[error("at least one climate exposure is required")]
    EmptyExposures,
    #[error("climate input must be finite and non-negative: {0}")]
    InvalidInput(&'static str),
    #[error("risk indicator must lie in [0, 1]: {0}")]
    InvalidRiskScore(&'static str),
    #[error("total exposure must be positive")]
    ZeroDenominator,
    #[error("complete enterprise value and emissions data are required together")]
    IncompleteEmissionsData,
    #[error("enterprise value and revenue must be positive when emissions are reported")]
    InvalidEmissionsDenominator,
    #[error("climate disclosure result is non-finite")]
    NonFiniteResult,
}

fn validate_amount<T: Real>(x: T, name: &'static str) -> Result<(), ClimateDisclosureError> {
    if !x.all_lanes_finite() || x.val() < 0.0 {
        Err(ClimateDisclosureError::InvalidInput(name))
    } else {
        Ok(())
    }
}

fn validate_optional<T: Real>(
    x: Option<T>,
    name: &'static str,
) -> Result<(), ClimateDisclosureError> {
    if let Some(value) = x {
        validate_amount(value, name)?;
    }
    Ok(())
}

type CompleteClimateData<T> = (T, T, T, T, T);

fn complete_data<T: Real>(
    exposure: &ClimateDisclosureExposure<T>,
) -> Result<Option<CompleteClimateData<T>>, ClimateDisclosureError> {
    let fields = [
        exposure.enterprise_value,
        exposure.scope1_emissions,
        exposure.scope2_emissions,
        exposure.scope3_emissions,
        exposure.revenue,
    ];
    let present = fields.iter().filter(|value| value.is_some()).count();
    if present == 0 {
        return Ok(None);
    }
    if present != fields.len() {
        return Err(ClimateDisclosureError::IncompleteEmissionsData);
    }
    let (enterprise_value, scope1, scope2, scope3, revenue) = (
        fields[0].unwrap(),
        fields[1].unwrap(),
        fields[2].unwrap(),
        fields[3].unwrap(),
        fields[4].unwrap(),
    );
    if enterprise_value.val() <= 0.0 || revenue.val() <= 0.0 {
        return Err(ClimateDisclosureError::InvalidEmissionsDenominator);
    }
    Ok(Some((enterprise_value, scope1, scope2, scope3, revenue)))
}

/// Aggregate financed-emissions, intensity, risk and sector-concentration
/// indicators using the exposure-level attribution convention above.
pub fn try_evaluate_climate_disclosure<T: Real>(
    spec: &ClimateDisclosureSpec<T>,
) -> Result<ClimateDisclosureReport<T>, ClimateDisclosureError> {
    ql_ad::TapeScope::rollback_on_err(|| {
        if spec.exposures.is_empty() {
            return Err(ClimateDisclosureError::EmptyExposures);
        }

        let mut total_exposure = T::zero();
        let mut covered_exposure = T::zero();
        let mut financed_scope1 = T::zero();
        let mut financed_scope2 = T::zero();
        let mut financed_scope3 = T::zero();
        let mut weighted_intensity = T::zero();
        let mut weighted_physical = T::zero();
        let mut weighted_transition = T::zero();
        let mut sectors: BTreeMap<String, (T, T, T, T, T)> = BTreeMap::new();

        for exposure in &spec.exposures {
            validate_amount(exposure.exposure, "exposure")?;
            if !exposure.physical_risk_score.all_lanes_finite()
                || !(0.0..=1.0).contains(&exposure.physical_risk_score.val())
            {
                return Err(ClimateDisclosureError::InvalidRiskScore(
                    "physical_risk_score",
                ));
            }
            if !exposure.transition_risk_score.all_lanes_finite()
                || !(0.0..=1.0).contains(&exposure.transition_risk_score.val())
            {
                return Err(ClimateDisclosureError::InvalidRiskScore(
                    "transition_risk_score",
                ));
            }
            validate_optional(exposure.enterprise_value, "enterprise_value")?;
            validate_optional(exposure.scope1_emissions, "scope1_emissions")?;
            validate_optional(exposure.scope2_emissions, "scope2_emissions")?;
            validate_optional(exposure.scope3_emissions, "scope3_emissions")?;
            validate_optional(exposure.revenue, "revenue")?;
            let data = complete_data(exposure)?;

            total_exposure += exposure.exposure;
            weighted_physical += exposure.exposure * exposure.physical_risk_score;
            weighted_transition += exposure.exposure * exposure.transition_risk_score;
            let sector = sectors.entry(exposure.sector.clone()).or_insert((
                T::zero(),
                T::zero(),
                T::zero(),
                T::zero(),
                T::zero(),
            ));
            sector.0 += exposure.exposure;
            sector.3 += exposure.exposure * exposure.physical_risk_score;
            sector.4 += exposure.exposure * exposure.transition_risk_score;

            if let Some((enterprise_value, scope1, scope2, scope3, revenue)) = data {
                let attribution = exposure.exposure / enterprise_value;
                let f1 = attribution * scope1;
                let f2 = attribution * scope2;
                let f3 = attribution * scope3;
                financed_scope1 += f1;
                financed_scope2 += f2;
                financed_scope3 += f3;
                covered_exposure += exposure.exposure;
                weighted_intensity += exposure.exposure * (scope1 + scope2) / revenue;
                sector.1 += f1 + f2 + f3;
            }
        }
        if total_exposure.val() <= 0.0 {
            return Err(ClimateDisclosureError::ZeroDenominator);
        }
        let total_emissions = financed_scope1 + financed_scope2 + financed_scope3;
        let mut sector_reports = Vec::with_capacity(sectors.len());
        let mut largest_sector_index = 0;
        for (index, (name, (exposure, emissions, _, physical, transition))) in
            sectors.into_iter().enumerate()
        {
            if exposure.val()
                > sector_reports
                    .get(largest_sector_index)
                    .map(|(_, report): &(String, ClimateSectorReport<T>)| report.exposure.val())
                    .unwrap_or(-1.0)
            {
                largest_sector_index = index;
            }
            sector_reports.push((
                name,
                ClimateSectorReport {
                    exposure,
                    exposure_share: exposure / total_exposure,
                    financed_emissions: emissions,
                    physical_risk: physical / exposure.max_val(T::from_f64(1e-300)),
                    transition_risk: transition / exposure.max_val(T::from_f64(1e-300)),
                },
            ));
        }
        let report = ClimateDisclosureReport {
            total_exposure,
            emissions_coverage_ratio: covered_exposure / total_exposure,
            financed_scope1_emissions: financed_scope1,
            financed_scope2_emissions: financed_scope2,
            financed_scope3_emissions: financed_scope3,
            financed_emissions: total_emissions,
            weighted_average_carbon_intensity: weighted_intensity / total_exposure,
            weighted_physical_risk: weighted_physical / total_exposure,
            weighted_transition_risk: weighted_transition / total_exposure,
            sectors: sector_reports,
            largest_sector_index,
        };
        let finite = [
            report.total_exposure,
            report.emissions_coverage_ratio,
            report.financed_scope1_emissions,
            report.financed_scope2_emissions,
            report.financed_scope3_emissions,
            report.financed_emissions,
            report.weighted_average_carbon_intensity,
            report.weighted_physical_risk,
            report.weighted_transition_risk,
        ]
        .iter()
        .all(|x| x.all_lanes_finite())
            && report.sectors.iter().all(|(_, sector)| {
                [
                    sector.exposure,
                    sector.exposure_share,
                    sector.financed_emissions,
                    sector.physical_risk,
                    sector.transition_risk,
                ]
                .iter()
                .all(|x| x.all_lanes_finite())
            });
        if finite {
            Ok(report)
        } else {
            Err(ClimateDisclosureError::NonFiniteResult)
        }
    })
}

pub fn evaluate_climate_disclosure<T: Real>(
    spec: &ClimateDisclosureSpec<T>,
) -> ClimateDisclosureReport<T> {
    try_evaluate_climate_disclosure(spec).unwrap_or(ClimateDisclosureReport {
        total_exposure: T::zero(),
        emissions_coverage_ratio: T::zero(),
        financed_scope1_emissions: T::zero(),
        financed_scope2_emissions: T::zero(),
        financed_scope3_emissions: T::zero(),
        financed_emissions: T::zero(),
        weighted_average_carbon_intensity: T::zero(),
        weighted_physical_risk: T::zero(),
        weighted_transition_risk: T::zero(),
        sectors: Vec::new(),
        largest_sector_index: 0,
    })
}
