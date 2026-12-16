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

#[test]
fn bucket_two_zero_losses_ad_bi_smooth_and_active_loss_singular_rollback() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};

    // Constant zero annual losses with active BI must stay finite and match OPE25.8 ln(e - 1).
    let expected_ilm = (std::f64::consts::E - 1.0).ln();
    let bi_active = Dual2::<1>::variable(2.0e9, 0);
    let rep = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: bi_active,
        services_component: Dual2::from_f64(0.0),
        financial_component: Dual2::from_f64(0.0),
        annual_operational_losses: vec![Dual2::from_f64(0.0); 5],
    })
    .unwrap();
    assert_eq!(rep.business_indicator_bucket, 2);
    assert!((rep.internal_loss_multiplier.val - expected_ilm).abs() < 1e-14);
    assert_eq!(rep.internal_loss_multiplier.d1[0], 0.0);
    assert!((rep.operational_risk_capital.d1[0] - 0.15 * expected_ilm).abs() < 1e-14);
    assert_eq!(rep.operational_risk_capital.d2[0][0], 0.0);

    // Active zero-loss tangent hits the genuine infinite-slope boundary of x^0.8 at 0.
    let err = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: Dual2::<1>::from_f64(2.0e9),
        services_component: Dual2::from_f64(0.0),
        financial_component: Dual2::from_f64(0.0),
        annual_operational_losses: vec![
            Dual2::variable(0.0, 0),
            Dual2::from_f64(0.0),
            Dual2::from_f64(0.0),
            Dual2::from_f64(0.0),
            Dual2::from_f64(0.0),
        ],
    });
    assert_eq!(err, Err(OperationalRiskSmaError::NonFiniteResult));

    // TapeScope rollback on Err.
    let _guard = TapeScope::guard();
    let tv_bi = TapeScope::with_active(|t| t.input(2.0e9));
    let tv_zero = TapeScope::with_active(|t| t.input(0.0));
    let before = TapeScope::with_active(|t| t.len());
    let res = try_evaluate_operational_risk_sma(&OperationalRiskSmaSpec {
        interest_lease_dividend_component: tv_bi,
        services_component: TapeVar::from_f64(0.0),
        financial_component: TapeVar::from_f64(0.0),
        annual_operational_losses: vec![tv_zero; 5],
    });
    assert_eq!(res, Err(OperationalRiskSmaError::NonFiniteResult));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}
