use ql_xva::{
    CreditRiskMitigationError, CreditRiskMitigationSpec, CrmMethod,
    try_evaluate_credit_risk_mitigation,
};

#[test]
fn simple_approach_applies_collateral_risk_weight_floor() {
    let report = try_evaluate_credit_risk_mitigation(&CreditRiskMitigationSpec {
        method: CrmMethod::SimpleCollateral,
        exposure_amount: 100.0,
        exposure_risk_weight: 1.0,
        collateral_amount: 60.0,
        collateral_risk_weight: 0.0,
        guarantee_amount: 0.0,
        guarantor_risk_weight: 0.0,
        simple_risk_weight_floor: 0.20,
        capital_ratio: 0.08,
        ..CreditRiskMitigationSpec::default()
    })
    .unwrap();
    assert_eq!(report.protected_amount, 60.0);
    assert_eq!(report.unsecured_amount, 40.0);
    assert_eq!(report.protected_risk_weight, 0.20);
    assert_eq!(report.risk_weighted_assets, 52.0);
    assert_eq!(report.capital_requirement, 4.16);
}

#[test]
fn comprehensive_approach_uses_haircuts_and_maturity_factor() {
    let report = try_evaluate_credit_risk_mitigation(&CreditRiskMitigationSpec {
        method: CrmMethod::ComprehensiveCollateral,
        exposure_amount: 100.0,
        exposure_risk_weight: 0.75,
        collateral_amount: 80.0,
        exposure_haircut: 0.10,
        protection_haircut: 0.20,
        currency_mismatch_haircut: 0.08,
        capital_ratio: 0.08,
        ..CreditRiskMitigationSpec::default()
    })
    .unwrap();
    assert!((report.post_crm_exposure - 52.4).abs() < 1e-12);
    assert!((report.protected_amount - 47.6).abs() < 1e-12);
    assert!((report.risk_weighted_assets - 39.3).abs() < 1e-12);
}

#[test]
fn guarantee_substitution_respects_maturity_mismatch() {
    let report = try_evaluate_credit_risk_mitigation(&CreditRiskMitigationSpec {
        method: CrmMethod::Guarantee,
        exposure_amount: 100.0,
        exposure_risk_weight: 1.0,
        guarantee_amount: 100.0,
        guarantor_risk_weight: 0.20,
        exposure_maturity_years: 5.0,
        protection_maturity_years: 2.0,
        original_protection_maturity_years: 3.0,
        capital_ratio: 0.08,
        ..CreditRiskMitigationSpec::default()
    })
    .unwrap();
    let expected_adjustment = 1.75 / 4.75;
    assert!((report.maturity_adjustment - expected_adjustment).abs() < 1e-12);
    assert!((report.protected_amount - 100.0 * expected_adjustment).abs() < 1e-12);
    assert!(
        (report.risk_weighted_assets
            - (100.0 * expected_adjustment * 0.20 + (100.0 - 100.0 * expected_adjustment)))
            .abs()
            < 1e-12
    );
}

#[test]
fn rejects_simple_mismatch_and_invalid_haircut() {
    let mismatch = CreditRiskMitigationSpec {
        method: CrmMethod::SimpleCollateral,
        exposure_amount: 1.0,
        exposure_risk_weight: 1.0,
        collateral_amount: 1.0,
        exposure_maturity_years: 5.0,
        protection_maturity_years: 2.0,
        original_protection_maturity_years: 5.0,
        ..CreditRiskMitigationSpec::default()
    };
    assert_eq!(
        try_evaluate_credit_risk_mitigation(&mismatch),
        Err(CreditRiskMitigationError::SimpleMaturityMismatch)
    );
    let invalid = CreditRiskMitigationSpec {
        exposure_amount: 1.0,
        exposure_haircut: 1.1,
        ..CreditRiskMitigationSpec::default()
    };
    assert_eq!(
        try_evaluate_credit_risk_mitigation(&invalid),
        Err(CreditRiskMitigationError::InvalidHaircut(
            "exposure_haircut"
        ))
    );
}
