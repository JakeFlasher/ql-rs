use ql_xva::{OperationalRiskSmaError, OperationalRiskSmaSpec, try_evaluate_operational_risk_sma};

#[test]
fn official_bic_example_and_loss_multiplier_identity() {
    let report = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: 0.0,
        services_component: 0.0,
        financial_component: 35.0e9,
        // LC = 15 × 358m = 5.37bn = BIC, hence ILM = 1.
        annual_operational_losses: vec![358.0e6; 10],
    })
    .unwrap();
    assert_eq!(report.business_indicator_bucket, 3);
    assert!((report.business_indicator_component - 5.37e9).abs() < 1.0);
    assert!((report.internal_loss_multiplier - 1.0).abs() < 1e-12);
    assert!((report.operational_risk_capital - 5.37e9).abs() < 1.0);
}

#[test]
fn bucket_one_is_monotone_and_ignores_loss_history() {
    let base = OperationalRiskSmaSpec {
        interest_lease_dividend_component: 800.0e6,
        services_component: 0.0,
        financial_component: 0.0,
        annual_operational_losses: vec![0.0; 5],
    };
    let mut stressed = base.clone();
    stressed.annual_operational_losses = vec![1.0e9; 5];
    let x = try_evaluate_operational_risk_sma(&base).unwrap();
    let y = try_evaluate_operational_risk_sma(&stressed).unwrap();
    assert_eq!(x.internal_loss_multiplier, 1.0);
    assert_eq!(x.operational_risk_capital, y.operational_risk_capital);
}

#[test]
fn invalid_inputs_return_typed_errors() {
    let short = OperationalRiskSmaSpec {
        interest_lease_dividend_component: 1.0,
        services_component: 0.0,
        financial_component: 0.0,
        annual_operational_losses: vec![0.0; 4],
    };
    assert_eq!(
        try_evaluate_operational_risk_sma(&short),
        Err(OperationalRiskSmaError::InvalidLossHistory)
    );
    let negative = OperationalRiskSmaSpec {
        interest_lease_dividend_component: -1.0,
        services_component: 0.0,
        financial_component: 0.0,
        annual_operational_losses: vec![0.0; 5],
    };
    assert_eq!(
        try_evaluate_operational_risk_sma(&negative),
        Err(OperationalRiskSmaError::InvalidBusinessIndicator)
    );
}

#[test]
fn loss_history_monotonically_increases_non_bucket_one_capital() {
    let base = OperationalRiskSmaSpec {
        interest_lease_dividend_component: 2.0e9,
        services_component: 0.0,
        financial_component: 0.0,
        annual_operational_losses: vec![10.0e6; 5],
    };
    let mut stressed = base.clone();
    stressed.annual_operational_losses = vec![20.0e6; 5];
    let x = try_evaluate_operational_risk_sma(&base).unwrap();
    let y = try_evaluate_operational_risk_sma(&stressed).unwrap();
    assert!(y.internal_loss_multiplier > x.internal_loss_multiplier);
    assert!(y.operational_risk_capital > x.operational_risk_capital);
}
