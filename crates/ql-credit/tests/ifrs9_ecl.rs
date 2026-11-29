use ql_credit::ifrs9_ecl::*;

fn scenario(pd: Vec<f64>, lgd: f64, ead: f64) -> Ifrs9EclScenario<f64> {
    let n = pd.len();
    Ifrs9EclScenario {
        probability: 1.0,
        period_times: (1..=n).map(|x| x as f64 / 2.0).collect(),
        pd,
        lgd: vec![lgd; n],
        ead: vec![ead; n],
        discount_factors: Some(vec![1.0; n]),
        effective_interest_rate: 0.05,
    }
}

#[test]
fn stage_one_uses_twelve_month_horizon_and_stage_two_lifetime() {
    let spec = Ifrs9EclSpec {
        scenarios: vec![scenario(vec![0.1, 0.2, 0.3], 0.5, 100.0)],
        stage: 1,
        gross_carrying_amount: 100.0,
        existing_loss_allowance: 2.0,
    };
    let one = try_evaluate_ifrs9_ecl(&spec).unwrap();
    assert!((one.expected_credit_loss - 15.0).abs() < 1e-12);
    let two = try_evaluate_ifrs9_ecl(&Ifrs9EclSpec { stage: 2, ..spec }).unwrap();
    assert!((two.expected_credit_loss - 30.0).abs() < 1e-12);
    assert!(two.expected_credit_loss >= one.expected_credit_loss);
}

#[test]
fn stage_three_uses_net_carrying_amount_for_interest() {
    let spec = Ifrs9EclSpec {
        scenarios: vec![scenario(vec![0.01, 0.01], 0.4, 100.0)],
        stage: 3,
        gross_carrying_amount: 100.0,
        existing_loss_allowance: 20.0,
    };
    let report = try_evaluate_ifrs9_ecl(&spec).unwrap();
    assert!(report.interest_income_on_net_carrying_amount);
    assert_eq!(report.interest_income_base, 80.0);
    assert!((report.interest_income - 4.0).abs() < 1e-12);
}

#[test]
fn rejects_bad_weights_and_zero_loss_is_exact() {
    let mut s = scenario(vec![0.0, 0.0], 0.0, 0.0);
    s.probability = 0.7;
    let spec = Ifrs9EclSpec {
        scenarios: vec![s],
        stage: 2,
        gross_carrying_amount: 1.0,
        existing_loss_allowance: 0.0,
    };
    assert!(matches!(
        try_evaluate_ifrs9_ecl(&spec),
        Err(Ifrs9EclError::ScenarioProbabilitiesDoNotSumToOne(_))
    ));
    let mut valid = spec;
    valid.scenarios[0].probability = 1.0;
    assert_eq!(
        try_evaluate_ifrs9_ecl(&valid).unwrap().expected_credit_loss,
        0.0
    );
}

#[test]
fn significant_increase_trigger_supports_relative_or_absolute_thresholds() {
    assert!(!significant_increase_in_credit_risk(0.10, 0.11, 0.2, 0.02));
    assert!(significant_increase_in_credit_risk(0.10, 0.13, 0.2, 0.02));
    assert!(significant_increase_in_credit_risk(0.10, 0.115, 0.1, 0.02));
    assert!(try_significant_increase_in_credit_risk(0.1, 0.2, 0.2, 0.01).unwrap());
}

#[test]
fn rejects_overflowing_discounted_loss_result() {
    let s = Ifrs9EclSpec {
        scenarios: vec![Ifrs9EclScenario {
            probability: 1.0,
            period_times: vec![1000.0],
            pd: vec![1.0],
            lgd: vec![1.0],
            ead: vec![1.0],
            discount_factors: None,
            effective_interest_rate: -0.999,
        }],
        stage: 2,
        gross_carrying_amount: 1.0,
        existing_loss_allowance: 0.0,
    };
    assert_eq!(
        try_evaluate_ifrs9_ecl(&s),
        Err(Ifrs9EclError::NonFiniteResult)
    );
}
