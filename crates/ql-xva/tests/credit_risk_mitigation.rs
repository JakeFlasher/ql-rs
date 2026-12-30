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

#[test]
fn cre22_protection_never_increases_the_unsecured_charge() {
    use ql_ad::Dual;
    let c = Dual::<2>::from_value;
    for method in [
        CrmMethod::SimpleCollateral,
        CrmMethod::ComprehensiveCollateral,
        CrmMethod::Guarantee,
    ] {
        let s = CreditRiskMitigationSpec {
            method,
            exposure_amount: Dual::variable(100., 0),
            exposure_risk_weight: c(0.10),
            exposure_haircut: c(0.20),
            collateral_amount: Dual::variable(
                if method == CrmMethod::ComprehensiveCollateral {
                    1.
                } else {
                    80.
                },
                1,
            ),
            guarantee_amount: Dual::variable(80., 1),
            guarantor_risk_weight: c(1.),
            ..Default::default()
        };
        let r = try_evaluate_credit_risk_mitigation(&s).unwrap();
        assert_eq!(r.risk_weighted_assets.val, 10.);
        assert_eq!(r.risk_weighted_assets.d, [0.10, 0.]);
        assert_eq!(r.capital_requirement.val, 0.8);
        assert_eq!(r.protected_amount.val, 0.);
        assert_eq!(r.unsecured_amount.val, 100.);
        assert_eq!(r.post_crm_exposure.val, 100.);
    }
    // A tied substitution keeps the original guarantee branch and slope.
    let s = CreditRiskMitigationSpec {
        method: CrmMethod::Guarantee,
        exposure_amount: c(100.),
        exposure_risk_weight: c(0.20),
        guarantee_amount: c(80.),
        guarantor_risk_weight: Dual::variable(0.20, 1),
        ..Default::default()
    };
    let r = try_evaluate_credit_risk_mitigation(&s).unwrap();
    assert_eq!(r.protected_amount.val, 80.);
    assert_eq!(r.risk_weighted_assets.d[1], 80.);
    for n in [1., f64::MAX] {
        let r = try_evaluate_credit_risk_mitigation(&CreditRiskMitigationSpec {
            exposure_amount: n,
            exposure_risk_weight: 1.,
            exposure_haircut: 0.5,
            collateral_amount: n,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(r.post_crm_exposure, n * 0.5);
    }
}

#[test]
fn cre22_validates_all_maturity_lanes_and_preserves_partial_coverage_boundaries() {
    use ql_ad::Dual;
    let c = Dual::<1>::from_value;
    let s = CreditRiskMitigationSpec {
        method: CrmMethod::Guarantee,
        exposure_amount: c(100.),
        exposure_risk_weight: c(1.),
        guarantee_amount: c(100.),
        exposure_maturity_years: c(6.),
        protection_maturity_years: Dual::variable(2., 0),
        original_protection_maturity_years: c(3.),
        ..Default::default()
    };
    let r = try_evaluate_credit_risk_mitigation(&s).unwrap();
    assert_eq!(r.maturity_adjustment.val, 1.75 / 4.75);
    assert!((r.protected_amount.d[0] - 100. / 4.75).abs() < 1e-13);
    for value in [
        c(f64::NAN),
        c(f64::INFINITY),
        c(0.),
        Dual {
            val: 2.,
            d: [f64::NAN],
        },
    ] {
        for i in 0..3 {
            let mut x = s.clone();
            match i {
                0 => x.exposure_maturity_years = value,
                1 => x.protection_maturity_years = value,
                _ => x.original_protection_maturity_years = value,
            }
            assert_eq!(
                try_evaluate_credit_risk_mitigation(&x),
                Err(CreditRiskMitigationError::InvalidMaturity)
            );
        }
    }
    let mut x = s.clone();
    x.original_protection_maturity_years = c(1.5);
    assert_eq!(
        try_evaluate_credit_risk_mitigation(&x),
        Err(CreditRiskMitigationError::InvalidMaturity)
    );
    x.original_protection_maturity_years = c(1.);
    x.protection_maturity_years = c(0.25);
    assert_eq!(
        try_evaluate_credit_risk_mitigation(&x)
            .unwrap()
            .maturity_adjustment
            .val,
        0.
    );
    // At three months, a fully wiped-out amount has no maturity sensitivity.
    x.protection_maturity_years = Dual::variable(0.25, 0);
    x.protection_haircut = c(0.8);
    x.currency_mismatch_haircut = c(0.8);
    let r = try_evaluate_credit_risk_mitigation(&x).unwrap();
    assert_eq!(r.protected_amount.d[0], 0.);
    x.protection_maturity_years = c(0.25_f64.next_down());
    assert_eq!(
        try_evaluate_credit_risk_mitigation(&x),
        Err(CreditRiskMitigationError::MaturityMismatchNotEligible)
    );
}

#[test]
fn cre22_matched_protection_retains_the_currency_haircut_residual_and_risk() {
    use ql_ad::Dual2;
    let c = Dual2::<2>::from_value;
    let amount = Dual2::variable(2_f64.powi(60), 0);
    let haircut = Dual2::variable(2_f64.powi(-60), 1);
    for method in [CrmMethod::ComprehensiveCollateral, CrmMethod::Guarantee] {
        let r = try_evaluate_credit_risk_mitigation(&CreditRiskMitigationSpec {
            method,
            exposure_amount: amount,
            exposure_risk_weight: c(1.),
            collateral_amount: amount,
            guarantee_amount: amount,
            currency_mismatch_haircut: haircut,
            ..Default::default()
        })
        .unwrap();
        assert_eq!(r.unsecured_amount.val, 1.);
        assert_eq!(r.risk_weighted_assets.val, 1.);
        assert_eq!(r.risk_weighted_assets.d1, [haircut.val, amount.val]);
        assert_eq!(r.risk_weighted_assets.d2[0][1], 1.);
    }
}
