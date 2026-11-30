use ql_portfolio::{
    ClimateDisclosureError, ClimateDisclosureExposure, ClimateDisclosureSpec,
    try_evaluate_climate_disclosure,
};

fn exposure(sector: &str, amount: f64) -> ClimateDisclosureExposure {
    ClimateDisclosureExposure {
        sector: sector.into(),
        exposure: amount,
        enterprise_value: Some(200.0),
        scope1_emissions: Some(20.0),
        scope2_emissions: Some(10.0),
        scope3_emissions: Some(30.0),
        revenue: Some(100.0),
        physical_risk_score: 0.4,
        transition_risk_score: 0.6,
    }
}

#[test]
fn computes_financed_emissions_coverage_and_sorted_sectors() {
    let mut uncovered = exposure("utilities", 50.0);
    uncovered.enterprise_value = None;
    uncovered.scope1_emissions = None;
    uncovered.scope2_emissions = None;
    uncovered.scope3_emissions = None;
    uncovered.revenue = None;
    let report = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
        exposures: vec![exposure("energy", 100.0), uncovered],
    })
    .unwrap();
    assert_eq!(report.total_exposure, 150.0);
    assert_eq!(report.emissions_coverage_ratio, 100.0 / 150.0);
    assert_eq!(report.financed_scope1_emissions, 10.0);
    assert_eq!(report.financed_scope2_emissions, 5.0);
    assert_eq!(report.financed_scope3_emissions, 15.0);
    assert_eq!(report.weighted_average_carbon_intensity, 0.2);
    assert_eq!(report.sectors[0].0, "energy");
    assert_eq!(report.sectors[1].0, "utilities");
    assert_eq!(report.largest_sector_index, 0);
}

#[test]
fn weighted_risk_scores_are_exposure_weighted() {
    let mut low = exposure("a", 25.0);
    low.physical_risk_score = 0.0;
    low.transition_risk_score = 0.2;
    let mut high = exposure("b", 75.0);
    high.physical_risk_score = 1.0;
    high.transition_risk_score = 0.8;
    let report = try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
        exposures: vec![low, high],
    })
    .unwrap();
    assert_eq!(report.weighted_physical_risk, 0.75);
    assert_eq!(report.weighted_transition_risk, 0.65);
}

#[test]
fn rejects_partial_data_and_invalid_scores() {
    let mut partial = exposure("a", 1.0);
    partial.revenue = None;
    assert_eq!(
        try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
            exposures: vec![partial],
        }),
        Err(ClimateDisclosureError::IncompleteEmissionsData)
    );
    let mut invalid = exposure("a", 1.0);
    invalid.transition_risk_score = 1.1;
    assert_eq!(
        try_evaluate_climate_disclosure(&ClimateDisclosureSpec {
            exposures: vec![invalid],
        }),
        Err(ClimateDisclosureError::InvalidRiskScore(
            "transition_risk_score"
        ))
    );
}
