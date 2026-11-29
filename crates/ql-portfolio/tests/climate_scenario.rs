use ql_portfolio::{
    ClimateExposure, ClimateScenario, ClimateStressError, ClimateStressSpec,
    try_evaluate_climate_stress,
};

fn spec() -> ClimateStressSpec {
    ClimateStressSpec {
        exposures: vec![ClimateExposure {
            notional: 100.0,
            physical_loss_sensitivity: 0.10,
            transition_loss_sensitivity: 0.20,
            physical_liquidity_sensitivity: 0.05,
            transition_liquidity_sensitivity: 0.10,
        }],
        scenarios: vec![ClimateScenario {
            name: "baseline".into(),
            horizon_years: 1.0,
            physical_shock: 0.0,
            transition_shock: 0.0,
            liquidity_shock: 0.0,
        }],
        initial_capital: 20.0,
        risk_weighted_assets: 100.0,
        initial_liquidity_buffer: 80.0,
        baseline_liquidity_outflows: 40.0,
    }
}

#[test]
fn zero_scenario_preserves_capital_and_liquidity_ratios() {
    let r = try_evaluate_climate_stress(&spec()).unwrap();
    let s = &r.scenarios[0];
    assert_eq!(s.total_loss, 0.0);
    assert_eq!(s.stressed_capital_ratio, 0.20);
    assert_eq!(s.stressed_liquidity_outflows, 40.0);
    assert_eq!(s.stressed_liquidity_ratio, 2.0);
}

#[test]
fn physical_and_transition_losses_are_separated_and_horizon_scaled() {
    let mut s = spec();
    s.scenarios = vec![ClimateScenario {
        name: "orderly".into(),
        horizon_years: 2.0,
        physical_shock: 0.10,
        transition_shock: 0.20,
        liquidity_shock: 0.25,
    }];
    let r = try_evaluate_climate_stress(&s).unwrap();
    let row = &r.scenarios[0];
    assert!((row.physical_loss - 2.0).abs() < 1e-12);
    assert!((row.transition_loss - 8.0).abs() < 1e-12);
    assert!((row.total_loss - 10.0).abs() < 1e-12);
    assert!((row.stressed_capital - 10.0).abs() < 1e-12);
    assert!((row.stressed_liquidity_outflows - 55.0).abs() < 1e-12);
}

#[test]
fn worst_capital_and_liquidity_scenarios_are_independent() {
    let mut s = spec();
    s.scenarios = vec![
        ClimateScenario {
            name: "physical".into(),
            horizon_years: 1.0,
            physical_shock: 1.0,
            transition_shock: 0.0,
            liquidity_shock: 0.0,
        },
        ClimateScenario {
            name: "liquidity".into(),
            horizon_years: 1.0,
            physical_shock: 0.0,
            transition_shock: 0.0,
            liquidity_shock: 2.0,
        },
    ];
    let r = try_evaluate_climate_stress(&s).unwrap();
    assert_eq!(r.worst_capital_scenario, 0);
    assert_eq!(r.worst_liquidity_scenario, 1);
}

#[test]
fn invalid_domains_are_typed() {
    let mut s = spec();
    s.risk_weighted_assets = 0.0;
    assert_eq!(
        try_evaluate_climate_stress(&s),
        Err(ClimateStressError::ZeroDenominator("risk_weighted_assets"))
    );
    s.risk_weighted_assets = 100.0;
    s.scenarios[0].physical_shock = -0.1;
    assert_eq!(
        try_evaluate_climate_stress(&s),
        Err(ClimateStressError::InvalidInput("physical_shock"))
    );
}
