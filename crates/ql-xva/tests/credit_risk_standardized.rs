use ql_xva::{
    BankGrade, CreditExposure, CreditExposureClass, CreditRating, OtherAssetKind,
    StandardizedCreditRiskError, StandardizedCreditRiskSpec, try_evaluate_standardized_credit_risk,
};

#[test]
fn maps_cre20_rating_tables_and_aggregates_capital() {
    let mut sovereign = CreditExposure::new(CreditExposureClass::Sovereign, 100.0);
    sovereign.rating = CreditRating::AaaToAa;
    let mut bank = CreditExposure::new(CreditExposureClass::Bank, 100.0);
    bank.rating = CreditRating::A;
    let mut corporate = CreditExposure::new(CreditExposureClass::Corporate, 100.0);
    corporate.rating = CreditRating::Bbb;
    let report = try_evaluate_standardized_credit_risk(&StandardizedCreditRiskSpec::basel(vec![
        sovereign, bank, corporate,
    ]))
    .unwrap();
    assert_eq!(report.exposures[0].risk_weight, 0.0);
    assert_eq!(report.exposures[1].risk_weight, 0.30);
    assert_eq!(report.exposures[2].risk_weight, 0.75);
    assert_eq!(report.total_risk_weighted_assets, 105.0);
    assert_eq!(report.capital_requirement, 8.4);
}

#[test]
fn applies_scra_grade_and_short_term_bank_weights() {
    let mut bank = CreditExposure::new(CreditExposureClass::Bank, 100.0);
    bank.bank_grade = Some(BankGrade::A);
    bank.short_term = true;
    let report =
        try_evaluate_standardized_credit_risk(&StandardizedCreditRiskSpec::basel(vec![bank]))
            .unwrap();
    assert_eq!(report.exposures[0].risk_weight, 0.20);
}

#[test]
fn residential_ltv_retail_equity_other_and_crm() {
    let mut mortgage = CreditExposure::new(CreditExposureClass::ResidentialMortgage, 70.0);
    mortgage.property_value = Some(100.0);
    mortgage.collateral = 10.0;
    mortgage.collateral_haircut = 0.10;
    let mut retail = CreditExposure::new(CreditExposureClass::RegulatoryRetail, 100.0);
    retail.retail_transactor = true;
    let mut equity = CreditExposure::new(CreditExposureClass::Equity, 100.0);
    equity.speculative_unlisted_equity = true;
    let mut cash = CreditExposure::new(CreditExposureClass::OtherAsset, 100.0);
    cash.other_asset_kind = OtherAssetKind::Cash;
    let report = try_evaluate_standardized_credit_risk(&StandardizedCreditRiskSpec::basel(vec![
        mortgage, retail, equity, cash,
    ]))
    .unwrap();
    assert_eq!(report.exposures[0].risk_weight, 0.30);
    assert_eq!(report.exposures[0].collateral_adjusted_exposure, 61.0);
    assert_eq!(report.exposures[1].risk_weight, 0.45);
    assert_eq!(report.exposures[2].risk_weight, 4.0);
    assert_eq!(report.exposures[3].risk_weight, 0.0);
}

#[test]
fn validates_bank_assessment_property_and_collateral() {
    let bank = CreditExposure::new(CreditExposureClass::Bank, 1.0);
    assert_eq!(
        try_evaluate_standardized_credit_risk(&StandardizedCreditRiskSpec::basel(vec![bank])),
        Err(StandardizedCreditRiskError::MissingBankAssessment)
    );
    let mortgage = CreditExposure::new(CreditExposureClass::ResidentialMortgage, 1.0);
    assert_eq!(
        try_evaluate_standardized_credit_risk(&StandardizedCreditRiskSpec::basel(vec![mortgage])),
        Err(StandardizedCreditRiskError::InvalidPropertyValue)
    );
    let mut bad = CreditExposure::new(CreditExposureClass::Corporate, 1.0);
    bad.collateral_haircut = 1.1;
    assert_eq!(
        try_evaluate_standardized_credit_risk(&StandardizedCreditRiskSpec::basel(vec![bad])),
        Err(StandardizedCreditRiskError::InvalidInput(
            "collateral_haircut"
        ))
    );
}

#[test]
fn cre20_external_rating_takes_priority_over_a_stale_scra_grade() {
    for short_term in [false, true] {
        for (rating, grade, expected) in [
            (CreditRating::BelowBb, BankGrade::A, 1.50),
            (CreditRating::AaaToAa, BankGrade::C, 0.20),
            (
                CreditRating::Bb,
                BankGrade::A,
                if short_term { 0.50 } else { 1.0 },
            ),
            (
                CreditRating::Unrated,
                BankGrade::B,
                if short_term { 0.50 } else { 0.75 },
            ),
        ] {
            let mut bank = CreditExposure::new(CreditExposureClass::Bank, 100.);
            bank.rating = rating;
            bank.bank_grade = Some(grade);
            bank.short_term = short_term;
            let report =
                try_evaluate_standardized_credit_risk(&StandardizedCreditRiskSpec::basel(vec![
                    bank,
                ]))
                .unwrap();
            assert_eq!(report.exposures[0].risk_weight, expected);
        }
    }
}

#[test]
fn cre20_whole_loan_ltv_uses_gross_amount_and_inclusive_upper_bounds() {
    for (cash_flow_dependent, weights) in [
        (false, [0.20, 0.25, 0.30, 0.40, 0.50, 0.70]),
        (true, [0.30, 0.35, 0.45, 0.60, 0.75, 1.05]),
    ] {
        for (i, ltv) in [0.5_f64, 0.6, 0.8, 0.9, 1.].into_iter().enumerate() {
            for (amount, expected) in [
                (ltv.next_down(), weights[i]),
                (ltv, weights[i]),
                (ltv.next_up(), weights[i + 1]),
            ] {
                let mut loan =
                    CreditExposure::new(CreditExposureClass::ResidentialMortgage, amount);
                loan.property_value = Some(1.);
                loan.cash_flow_dependent = cash_flow_dependent;
                loan.specific_provisions = 0.1;
                loan.collateral = 0.05;
                let report = try_evaluate_standardized_credit_risk(
                    &StandardizedCreditRiskSpec::basel(vec![loan]),
                )
                .unwrap();
                assert_eq!(report.exposures[0].risk_weight, expected);
            }
        }
    }
}
