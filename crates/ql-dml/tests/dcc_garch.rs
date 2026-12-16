use ql_dml::{DccGarchError, DccGarchSpec, try_evaluate_dcc_garch};

fn spec(returns: Vec<Vec<f64>>) -> DccGarchSpec<f64> {
    DccGarchSpec {
        returns,
        omega: vec![0.0001, 0.0002],
        alpha: vec![0.08, 0.12],
        beta: vec![0.88, 0.82],
        dcc_alpha: 0.04,
        dcc_beta: 0.92,
        portfolio_weights: vec![0.6, 0.4],
    }
}

#[test]
fn dcc_report_has_symmetric_unit_diagonal_and_forecast() {
    let r = try_evaluate_dcc_garch(&spec(vec![
        vec![0.01, 0.008],
        vec![-0.02, -0.012],
        vec![0.015, 0.02],
        vec![-0.005, 0.001],
        vec![0.011, 0.009],
    ]))
    .unwrap();
    assert_eq!(r.observations, 5);
    assert_eq!(r.assets, 2);
    assert!((r.correlations[0] - 1.0).abs() < 1e-12);
    assert!((r.correlations[3] - 1.0).abs() < 1e-12);
    assert!((r.correlations[1] - r.correlations[2]).abs() < 1e-12);
    assert!(r.portfolio_variance > 0.0);
    assert!((r.portfolio_volatility * r.portfolio_volatility - r.portfolio_variance).abs() < 1e-12);
}

#[test]
fn dcc_correlation_responds_to_common_shock() {
    let calm = spec(vec![
        vec![0.01, 0.01],
        vec![-0.01, -0.01],
        vec![0.01, 0.01],
        vec![-0.01, -0.01],
    ]);
    let opposite = spec(vec![
        vec![0.01, -0.01],
        vec![-0.01, 0.01],
        vec![0.01, -0.01],
        vec![-0.01, 0.01],
    ]);
    let same = try_evaluate_dcc_garch(&calm).unwrap();
    let anti = try_evaluate_dcc_garch(&opposite).unwrap();
    assert!(same.correlations[1] > anti.correlations[1]);
}

#[test]
fn dcc_rejects_bad_contracts() {
    let mut s = spec(vec![vec![0.01, 0.02], vec![0.0, -0.01]]);
    s.dcc_beta = 1.0;
    assert_eq!(
        try_evaluate_dcc_garch(&s),
        Err(DccGarchError::InvalidDccParameters)
    );
    let mut ragged = spec(vec![vec![0.01, 0.02], vec![0.0]]);
    ragged.portfolio_weights = vec![1.0, 0.0];
    assert_eq!(
        try_evaluate_dcc_garch(&ragged),
        Err(DccGarchError::RaggedReturns)
    );
}

#[test]
fn dcc_garch_preserves_unconditional_variance_at_t0() {
    let s = DccGarchSpec {
        returns: vec![vec![0.01, 0.02], vec![0.01, 0.02]],
        omega: vec![1e-4, 1e-4],
        alpha: vec![0.25, 0.25],
        beta: vec![0.70, 0.70],
        dcc_alpha: 0.04,
        dcc_beta: 0.92,
        portfolio_weights: vec![0.5, 0.5],
    };
    let r = try_evaluate_dcc_garch(&s).unwrap();
    // h_bar = 1e-4 / 0.05 = 0.0020; e_0 = e_1 = 0 => h_1 = omega + beta * h_bar = 0.0015,
    // h_2 = omega + beta * h_1 = 0.00115.
    for i in 0..2 {
        assert!((r.last_variances[i] - 0.0015).abs() < 1e-15);
        assert!((r.forecast_variances[i] - 0.00115).abs() < 1e-15);
    }
}
