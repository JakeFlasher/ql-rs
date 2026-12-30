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

#[test]
fn stress_applies_all_factors_before_rounding_extreme_products() {
    for (n, s, shock, horizon) in [
        (1e308, 2., 0.1, 1e-307),
        (1e-250, 2e-150, 1e200, 1e200),
        (1e-250, 2e200, 1e150, 1e-100),
    ] {
        let mut data = spec();
        data.exposures[0].notional = n;
        data.exposures[0].physical_loss_sensitivity = s;
        data.exposures[0].physical_liquidity_sensitivity = s;
        data.scenarios[0].horizon_years = horizon;
        data.scenarios[0].physical_shock = shock;
        data.scenarios.push(data.scenarios[0].clone());
        let report = try_evaluate_climate_stress(&data).unwrap();
        assert_eq!(report.worst_capital_scenario, 0);
        assert_eq!(report.worst_liquidity_scenario, 0);
        let row = &report.scenarios[0];
        assert!((row.physical_loss - 2.).abs() < 1e-15);
        assert!((row.liquidity_impact - 2.).abs() < 1e-15);
    }
}

#[test]
fn tiny_positions_contribute_before_selecting_the_worst_scenario() {
    // Each stressed position costs a quarter of one reporting unit.
    for unit in [1., f64::from_bits(1)] {
        let mut s = spec();
        s.exposures = vec![
            ClimateExposure {
                notional: unit,
                physical_loss_sensitivity: 0.25,
                physical_liquidity_sensitivity: 0.25,
                transition_loss_sensitivity: 0.25,
                transition_liquidity_sensitivity: 0.25,
            };
            4
        ];
        s.initial_capital = 2. * unit;
        s.risk_weighted_assets = unit;
        s.initial_liquidity_buffer = 2. * unit;
        s.baseline_liquidity_outflows = unit;
        for (physical, transition) in [(1., 0.), (0., 1.), (1., 1.)] {
            s.scenarios.truncate(1);
            s.scenarios.push(ClimateScenario {
                name: "stress".into(),
                physical_shock: physical,
                transition_shock: transition,
                ..s.scenarios[0].clone()
            });
            let r = try_evaluate_climate_stress(&s).unwrap();
            let stress = &r.scenarios[1];
            assert_eq!(stress.physical_loss, physical * unit);
            assert_eq!(stress.transition_loss, transition * unit);
            assert_eq!(stress.liquidity_impact, (physical + transition) * unit);
            assert_eq!(r.worst_capital_scenario, 1);
            assert_eq!(r.worst_liquidity_scenario, 1);
            assert_eq!(r.worst_capital_ratio, 2. - physical - transition);
            assert_eq!(r.worst_liquidity_ratio, 2. / (1. + physical + transition));
        }
    }
}

#[test]
fn forward_seeds_preserve_stress_sensitivities_and_scenario_ties() {
    use ql_ad::Dual;
    type D = Dual<1>;
    let c = D::from_value;
    let run = |notional: D, s: f64, shocks: &[(D, f64)]| {
        try_evaluate_climate_stress(&ClimateStressSpec {
            exposures: vec![ClimateExposure {
                notional,
                physical_loss_sensitivity: c(s),
                physical_liquidity_sensitivity: c(s),
                transition_loss_sensitivity: c(0.),
                transition_liquidity_sensitivity: c(0.),
            }],
            scenarios: shocks
                .iter()
                .map(|&(physical_shock, years)| ClimateScenario {
                    name: years.to_string(),
                    physical_shock,
                    transition_shock: c(0.),
                    liquidity_shock: c(0.),
                    horizon_years: c(years),
                })
                .collect(),
            initial_capital: c(0.06),
            risk_weighted_assets: c(0.03),
            initial_liquidity_buffer: c(0.03),
            baseline_liquidity_outflows: c(0.0075),
        })
        .unwrap()
    };
    for (seed, s) in [(0., 1.), (1., 1.), (1e-300, 1e-40), (1e300, 1e40)] {
        let x = D::variable(0., 0) * seed;
        let r = run(x + 1., s, &[(c(1. / s), 1.)]);
        for amount in [
            r.scenarios[0].physical_loss,
            r.scenarios[0].liquidity_impact,
        ] {
            assert_eq!(amount.val, 1.);
            assert_eq!(amount.d[0], seed);
        }
        // Both products round to 0.03 in ordinary units. A change in the
        // seed of the ten-year shock must leave both first-row ties intact.
        let tied = run(c(0.1), 0.3, &[(c(1.), 1.), (x + 0.1, 10.)]);
        assert_eq!(tied.worst_capital_scenario, 0);
        assert_eq!(tied.worst_liquidity_scenario, 0);
        for amount in [
            tied.scenarios[1].physical_loss,
            tied.scenarios[1].liquidity_impact,
        ] {
            assert_eq!(amount.val, 0.03);
            assert_eq!(amount.d[0], 0.3 * seed);
        }
    }
}
#[test]
fn dormant_drivers_cannot_change_active_loss_rounding_or_scenario_ties() {
    let mut s = spec();
    s.exposures = vec![ClimateExposure {
        notional: 0.1,
        physical_loss_sensitivity: 0.3,
        physical_liquidity_sensitivity: 0.3,
        transition_loss_sensitivity: 0.,
        transition_liquidity_sensitivity: 0.,
    }];
    s.scenarios = [(1., 1.), (0.1, 10.)]
        .into_iter()
        .map(|(shock, years)| ClimateScenario {
            name: years.to_string(),
            horizon_years: years,
            physical_shock: shock,
            transition_shock: 0.,
            liquidity_shock: 0.,
        })
        .collect();
    s.initial_capital = 0.03;
    s.risk_weighted_assets = 1e-18;
    s.initial_liquidity_buffer = 0.03;
    s.baseline_liquidity_outflows = 1e-20;
    let unchanged = try_evaluate_climate_stress(&s).unwrap();
    assert_eq!(unchanged.worst_capital_scenario, 0);
    assert_eq!(unchanged.worst_liquidity_scenario, 0);
    for scale in [1e-100, 1e100] {
        s.exposures[0].transition_liquidity_sensitivity = scale;
        assert_eq!(try_evaluate_climate_stress(&s).unwrap(), unchanged);
        s.exposures[0].transition_loss_sensitivity = scale;
        assert_eq!(try_evaluate_climate_stress(&s).unwrap(), unchanged);
    }
    s.exposures[0].transition_loss_sensitivity = 0.;
    s.scenarios[1].transition_shock = 1.;
    let liquidity_only = try_evaluate_climate_stress(&s).unwrap();
    assert_eq!(liquidity_only.worst_liquidity_scenario, 1);
    assert_eq!(liquidity_only.worst_capital_scenario, 0);
    assert_eq!(liquidity_only.scenarios[1].physical_loss, 0.03);
}

#[test]
fn adjacent_impact_components_are_aggregated_before_reporting_unit_rounding() {
    let mut s = spec();
    let unit = f64::from_bits(1);
    s.exposures = vec![ClimateExposure {
        notional: unit,
        physical_loss_sensitivity: 0.5,
        transition_loss_sensitivity: 0.5,
        physical_liquidity_sensitivity: 0.5,
        transition_liquidity_sensitivity: 0.5,
    }];
    s.initial_capital = 2. * unit;
    s.risk_weighted_assets = unit;
    s.scenarios[0].physical_shock = 1.;
    s.scenarios[0].transition_shock = 1.;
    let r = try_evaluate_climate_stress(&s).unwrap();
    let row = &r.scenarios[0];
    assert_eq!(row.total_loss, unit);
    assert_eq!(row.total_loss, row.liquidity_impact);
    assert_eq!(row.stressed_capital_ratio, 1.);
}

#[test]
fn zero_primal_transition_shock_preserves_sensitivity_and_failed_calls_roll_back() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let c = TapeVar::<f64>::from_f64;
    let guard = TapeScope::guard_with_hessian();
    let [amount, shock] = TapeScope::with_active(|t| [0.1, 0.].map(|v| t.input(v)));
    let mut spec = ClimateStressSpec {
        exposures: vec![ClimateExposure {
            notional: amount,
            physical_loss_sensitivity: c(0.3),
            transition_loss_sensitivity: c(1e100),
            physical_liquidity_sensitivity: c(0.3),
            transition_liquidity_sensitivity: c(1e100),
        }],
        scenarios: vec![ClimateScenario {
            name: "unshocked".into(),
            horizon_years: c(10.),
            physical_shock: c(0.1),
            transition_shock: shock,
            liquidity_shock: c(0.),
        }],
        initial_capital: c(0.06),
        risk_weighted_assets: c(0.03),
        initial_liquidity_buffer: c(0.03),
        baseline_liquidity_outflows: c(0.01),
    };
    let r = try_evaluate_climate_stress(&spec).unwrap();
    spec.scenarios[0].transition_shock = c(1e250);
    let before = TapeScope::with_active(|t| t.ops.len());
    assert_eq!(
        try_evaluate_climate_stress(&spec),
        Err(ClimateStressError::NonFiniteResult)
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), before);
    let tape = guard.stop().unwrap();
    for v in [r.scenarios[0].total_loss, r.scenarios[0].liquidity_impact] {
        let (price, gradient, hessian) = tape.value_grad_and_hessian(&v, &[amount, shock]);
        assert_eq!(price, 0.03);
        assert!((gradient[1] / 1e100 - 1.).abs() < 1e-15);
        assert!((hessian[0][1] / 1e101 - 1.).abs() < 1e-15);
    }
}
