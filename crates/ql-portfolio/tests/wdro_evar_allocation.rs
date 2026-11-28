use ql_portfolio::{WdroEvarSpec, solve_wdro_evar};

#[test]
fn wdro_weights_obey_budget_and_evar_is_finite() {
    let s = WdroEvarSpec {
        scenarios: vec![vec![0.02, -0.01], vec![-0.01, 0.03], vec![0.01, 0.01]],
        probabilities: vec![1.0 / 3.0; 3],
        alpha: 0.95,
        radius: 0.01,
        risk_aversion: 1.0,
        budget: 1.0,
        lower_bounds: vec![0.0, 0.0],
        upper_bounds: vec![1.0, 1.0],
        max_iterations: 8,
    };
    let r = solve_wdro_evar(&s).unwrap();
    assert!((r.weights.iter().copied().sum::<f64>() - 1.0).abs() < 1e-10);
    assert!(r.evar.is_finite());
}
