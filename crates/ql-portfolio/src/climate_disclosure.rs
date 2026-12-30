//! Portfolio climate-risk indicators for Basel's voluntary disclosure framework.
//!
//! The framework deliberately allows several metrics because climate data and
//! attribution methods are still evolving.  This module keeps the attribution
//! convention explicit. Financed emissions are exposure/enterprise-value
//! times reported emissions, while carbon intensity is exposure-weighted
//! Scope 1+2 emissions divided by revenue. Uncovered names affect the
//! exposure weights. Read the intensity together with the coverage ratio.
//!
//! These indicators cover part of Basel's voluntary [CRFR1 template](https://www.bis.org/publications/framework-voluntary-disclosure-climate-related-financial-risks.pdf#page=12).
//! Sector emissions combine all three scopes. The separate Scope 3 figure
//! is available at portfolio level. To obtain it per sector, evaluate each
//! positive-exposure sector separately.

use crate::climate_scenario::ClimateScale;
use ql_ad::{Real, ScaledJetCoeff as Wide};
use std::collections::BTreeMap;
use thiserror::Error;

/// One financed exposure and its reported climate data.
#[derive(Clone, Debug, PartialEq)]
pub struct ClimateDisclosureExposure<T: Real = f64> {
    /// Stable sector label used for deterministic concentration output.
    pub sector: String,
    /// Exposure amount in the reporting currency.
    pub exposure: T,
    /// Caller-selected attribution denominator, such as enterprise value
    /// including cash, in the exposure currency and units.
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
    /// All scopes together. Individually rounded scope totals can lose
    /// contributions smaller than one unit of the reporting precision.
    pub financed_emissions: T,
    /// Exposure-weighted Scope 1+2 tonnes CO2e per revenue unit.
    /// All exposures enter the denominator, including uncovered names.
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

// Keep a weight e/d as e0/d0 + (d0 de - e0 dd)/(d0 d). Shared
// coefficients cancel proportional exposure changes before rounding.
// The reciprocal expansions terminate at the requested derivative order.
fn weight_terms<T: Real>(
    terms: &mut Vec<(Wide, Vec<T>)>,
    exposure: T,
    denominator: T,
    revenue: Option<T>,
    factor: Wide,
    value: T,
) {
    let e = T::from_f64(exposure.val());
    let d = T::from_f64(denominator.val());
    let de = exposure - e;
    let dd = denominator - d;
    let r = revenue.unwrap_or_else(T::one);
    let dr = r - r.val();
    let order = T::derivative_order();
    let revenue_order = if revenue.is_some() { order } else { 0 };
    let mut scale = factor / r.val() / d.val();
    for i in 0..=revenue_order {
        let mut factors = vec![value, e];
        factors.resize(2 + i, dr);
        terms.push((scale, factors));
        let mut weight = scale / d.val();
        for j in 0..order - i {
            for (w, a, b) in [(weight, d, de), (-weight, e, dd)] {
                let mut factors = vec![value, a, b];
                factors.resize(3 + i, dr);
                factors.resize(3 + i + j, dd);
                terms.push((w, factors));
            }
            weight = -weight / d.val();
        }
        scale = -scale / r.val();
    }
}

// x * pivot(0)/pivot. Keep x's exact primal. Direct division cancels
// common changes at small scales. For a large pivot, carry the multiplier
// through division so tiny derivatives survive the change of units.
fn relative_amount<T: Real>(x: T, pivot: T) -> Result<T, ClimateDisclosureError> {
    let scale = pivot.val();
    let change = if scale > 1. || !(x.val() / scale).is_finite() {
        let value =
            ql_math::scaled_math::scaled_mul_ratio(T::one(), x, pivot, Wide::from_f64(scale));
        value - value.val()
    } else {
        let ratio = x / pivot;
        (ratio - ratio.val()) * scale
    };
    let value = change + x.val();
    value
        .all_lanes_finite()
        .then_some(value)
        .ok_or(ClimateDisclosureError::NonFiniteResult)
}

// Remove a shared movement before summing the weights. Choose the largest
// position within each portfolio or sector so a tiny position cannot magnify
// the sensitivities of the rest of the book.
fn relative_amounts<'a, T: Real + 'a>(
    rows: impl ExactSizeIterator<Item = &'a ClimateDisclosureExposure<T>> + Clone,
) -> Option<Vec<T>> {
    if T::derivative_order() == 0 || rows.len() < 2 {
        return None;
    }
    let (mut mask, mut shared) = (0, 0);
    let mut pivot = T::zero();
    for row in rows.clone() {
        let lanes = row.exposure.nonzero_derivative_lane_mask();
        shared |= mask & lanes;
        mask |= lanes;
        if row.exposure.val() > pivot.val() {
            pivot = row.exposure;
        }
    }
    if shared & pivot.nonzero_derivative_lane_mask() == 0 {
        return None;
    }
    // Keep the original expansion if rescaling a derivative overflows.
    ql_ad::TapeScope::rollback_on_err(|| {
        rows.map(|row| relative_amount(row.exposure, pivot))
            .collect::<Result<Vec<_>, _>>()
    })
    .ok()
}

// A score is one number. For carbon intensity, supply the two scopes
// separately so their sum need not be representable before weighting.
fn weighted_mean<'a, T: Real + 'a, const N: usize>(
    rows: impl ExactSizeIterator<Item = (&'a ClimateDisclosureExposure<T>, T)> + Clone,
    total: T,
    wide: bool,
    metric: impl Fn(&ClimateDisclosureExposure<T>) -> ([T; N], Option<T>),
) -> T {
    if total.val() == 0. {
        return T::zero();
    }
    let relative_metric = |row: &ClimateDisclosureExposure<T>| {
        let (values, revenue) = metric(row);
        if let Some(r) = revenue
            && values
                .iter()
                .any(|x| x.nonzero_derivative_lane_mask() & r.nonzero_derivative_lane_mask() != 0)
        {
            let scaled = ql_ad::TapeScope::rollback_on_err(|| {
                let mut relative = values;
                for x in &mut relative {
                    *x = relative_amount(*x, r)?;
                }
                Ok::<_, ClimateDisclosureError>(relative)
            });
            if let Ok(relative) = scaled {
                return (relative, Some(T::from_f64(r.val())));
            }
        }
        (values, revenue)
    };
    let add = |xs: [T; N]| xs.into_iter().reduce(|a, b| a + b).unwrap_or_else(T::zero);
    if rows.len() == 1
        && let Some((row, _)) = rows.clone().next()
    {
        let (values, revenue) = if wide {
            metric(row)
        } else {
            relative_metric(row)
        };
        match revenue {
            None => return add(values),
            Some(r) if !wide => return add(values) / r,
            Some(_) => (),
        }
    }

    // Center at the common score of all positive positions when one
    // exists. Exposure derivatives then cancel even for tiny positions.
    let rate = |row: &ClimateDisclosureExposure<T>| {
        let (xs, revenue) = metric(row);
        if !wide {
            let x = xs.into_iter().map(|x| x.val()).sum::<f64>();
            return Wide::from_f64(revenue.map_or(x, |r| x / r.val()));
        }
        let sum = xs
            .into_iter()
            .map(|x| Wide::from_f64(x.val()))
            .reduce(|a, b| a + b)
            .unwrap_or_default();
        revenue.map_or(sum, |r| sum / r.val())
    };
    let mut active = rows
        .clone()
        .filter(|(_, x)| x.val() > 0.)
        .map(|(row, _)| rate(row));
    let center = active
        .next()
        .filter(|&x| !x.is_zero() && active.all(|y| x == y))
        .unwrap_or_default();

    let equal = |row: &ClimateDisclosureExposure<T>| row.exposure.val() > 0. || rate(row) == center;
    if wide {
        let mut terms = Vec::new();
        for (row, amount) in rows {
            let (xs, r) = relative_metric(row);
            let same = !center.is_zero() && equal(row);
            let shift = |x: T| if same { x - x.val() } else { x };
            let mut add_term = |w, x| weight_terms(&mut terms, amount, total, r, w, shift(x));
            for x in xs {
                add_term(Wide::from_f64(1.), x);
            }
            if !center.is_zero() {
                add_term(-center, r.unwrap_or_else(T::one));
            }
        }
        return T::sum_product_terms(&terms) + center.to_f64();
    }
    let mut sum = T::zero();
    for (row, amount) in rows {
        let (xs, r) = relative_metric(row);
        let divide = |x: T| r.map_or(x, |den| x / den);
        if center.is_zero() {
            sum += divide(amount * add(xs));
        } else {
            let value = divide(add(xs));
            let base = if equal(row) {
                value.val()
            } else {
                center.to_f64()
            };
            sum += (amount / total) * (value - base);
        }
    }
    if center.is_zero() {
        sum / total
    } else {
        sum + center.to_f64()
    }
}

fn scores<'a, T: Real + 'a>(
    rows: impl ExactSizeIterator<Item = (&'a ClimateDisclosureExposure<T>, T)> + Clone,
    exposure: T,
    scale: ClimateScale,
) -> [T; 2] {
    scale.evaluate(|wide| {
        [
            weighted_mean(rows.clone(), exposure, wide, |x| {
                ([x.physical_risk_score], None)
            }),
            weighted_mean(rows.clone(), exposure, wide, |x| {
                ([x.transition_risk_score], None)
            }),
        ]
    })
}

fn emissions<T: Real>(row: &ClimateDisclosureExposure<T>) -> Option<([T; 3], T)> {
    Some((
        [
            row.scope1_emissions?,
            row.scope2_emissions?,
            row.scope3_emissions?,
        ],
        row.enterprise_value?,
    ))
}

fn financed<T: Real>(row: &ClimateDisclosureExposure<T>) -> Option<[T; 3]> {
    let (xs, ev) = emissions(row)?;
    let share = row.exposure / ev;
    Some(xs.map(|x| share * x))
}

fn wide_financed<'a, T: Real + 'a, const N: usize>(
    rows: impl Iterator<Item = &'a ClimateDisclosureExposure<T>>,
    select: impl Fn([T; 3]) -> [T; N],
) -> T {
    let mut terms = Vec::new();
    for row in rows {
        if let Some((xs, ev)) = emissions(row) {
            for x in select(xs) {
                weight_terms(&mut terms, row.exposure, ev, None, Wide::from_f64(1.), x);
            }
        }
    }
    T::sum_product_terms(&terms)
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
        let mut scale = ClimateScale::default();
        for row in &spec.exposures {
            validate_amount(row.exposure, "exposure")?;
            scale.observe(row.exposure);
            for (score, name) in [
                (row.physical_risk_score, "physical_risk_score"),
                (row.transition_risk_score, "transition_risk_score"),
            ] {
                if !score.all_lanes_finite() || !(0.0..=1.0).contains(&score.val()) {
                    return Err(ClimateDisclosureError::InvalidRiskScore(name));
                }
                scale.observe(score);
            }
            let mut fields = 0;
            for (value, name) in [
                (row.enterprise_value, "enterprise_value"),
                (row.scope1_emissions, "scope1_emissions"),
                (row.scope2_emissions, "scope2_emissions"),
                (row.scope3_emissions, "scope3_emissions"),
                (row.revenue, "revenue"),
            ] {
                if let Some(value) = value {
                    validate_amount(value, name)?;
                    scale.observe(value);
                    fields += 1;
                }
            }
            if fields != 0 && fields != 5 {
                return Err(ClimateDisclosureError::IncompleteEmissionsData);
            }
            if row.enterprise_value.is_some_and(|x| x.val() <= 0.)
                || row.revenue.is_some_and(|x| x.val() <= 0.)
            {
                return Err(ClimateDisclosureError::InvalidEmissionsDenominator);
            }
            total_exposure += row.exposure;
        }
        if total_exposure.val() <= 0.0 {
            return Err(ClimateDisclosureError::ZeroDenominator);
        }
        if !total_exposure.all_lanes_finite() {
            return Err(ClimateDisclosureError::NonFiniteResult);
        }

        let weights = relative_amounts(spec.exposures.iter());
        let portfolio = spec
            .exposures
            .iter()
            .enumerate()
            .map(|(i, row)| (row, weights.as_ref().map_or(row.exposure, |x| x[i])));
        let weight_sum = |values: &[T]| values.iter().fold(T::zero(), |a, b| a + *b);
        let total_weight = weights.as_deref().map_or(total_exposure, weight_sum);
        let mut covered_weight = T::zero();
        let mut sectors = BTreeMap::new();
        for (row, amount) in portfolio.clone() {
            if row.enterprise_value.is_some() {
                covered_weight += amount;
            }
            let (exposure, weight, sector) = sectors
                .entry(row.sector.as_str())
                .or_insert_with(|| (T::zero(), T::zero(), Vec::new()));
            *exposure += row.exposure;
            *weight = if weights.is_some() {
                *weight + amount
            } else {
                *exposure
            };
            sector.push(row);
        }
        let [weighted_physical, weighted_transition] =
            scores(portfolio.clone(), total_weight, scale);
        let [weighted_intensity] = scale.evaluate(|wide| {
            [weighted_mean(portfolio.clone(), total_weight, wide, |x| {
                (
                    [
                        x.scope1_emissions.unwrap_or_else(T::zero),
                        x.scope2_emissions.unwrap_or_else(T::zero),
                    ],
                    x.revenue,
                )
            })]
        });
        let [
            financed_scope1,
            financed_scope2,
            financed_scope3,
            total_emissions,
        ] = scale.evaluate(|wide| {
            if wide {
                let [a, b, c] =
                    [0, 1, 2].map(|i| wide_financed(spec.exposures.iter(), |xs| [xs[i]]));
                let total = wide_financed(spec.exposures.iter(), std::convert::identity);
                return [a, b, c, total];
            }
            let mut scopes = [T::zero(); 3];
            for values in spec.exposures.iter().filter_map(financed) {
                for (dst, f) in scopes.iter_mut().zip(values) {
                    *dst += f;
                }
            }
            let [a, b, c] = scopes;
            [a, b, c, a + b + c]
        });
        let mut sector_reports = Vec::with_capacity(sectors.len());
        let mut largest_sector_index = 0;
        let mut largest = -1.;
        for (name, (exposure, weight, sector)) in sectors {
            if exposure.val() > largest {
                largest_sector_index = sector_reports.len();
                largest = exposure.val();
            }
            let rows = sector.iter().copied();
            let local = relative_amounts(rows.clone());
            let local_sum = local.as_deref().map_or(exposure, weight_sum);
            let local_rows = rows
                .clone()
                .enumerate()
                .map(|(i, row)| (row, local.as_ref().map_or(row.exposure, |x| x[i])));
            let [physical_risk, transition_risk] = scores(local_rows, local_sum, scale);
            let [financed_emissions] = scale.evaluate(|wide| {
                if wide {
                    return [wide_financed(rows.clone(), std::convert::identity)];
                }
                let mut sum = T::zero();
                for [a, b, c] in rows.clone().filter_map(financed) {
                    sum += a + b + c;
                }
                [sum]
            });
            sector_reports.push((
                name.to_owned(),
                ClimateSectorReport {
                    exposure,
                    exposure_share: weight / total_weight,
                    financed_emissions,
                    physical_risk,
                    transition_risk,
                },
            ));
        }
        let report = ClimateDisclosureReport {
            total_exposure,
            emissions_coverage_ratio: covered_weight / total_weight,
            financed_scope1_emissions: financed_scope1,
            financed_scope2_emissions: financed_scope2,
            financed_scope3_emissions: financed_scope3,
            financed_emissions: total_emissions,
            weighted_average_carbon_intensity: weighted_intensity,
            weighted_physical_risk: weighted_physical,
            weighted_transition_risk: weighted_transition,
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
