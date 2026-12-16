use ql_curves::{
    BcbsD368SixScenarioIrrbbSpec, IrrbbError, try_evaluate_bcbs_d368_six_scenario_irrbb,
};

fn spec() -> BcbsD368SixScenarioIrrbbSpec {
    BcbsD368SixScenarioIrrbbSpec {
        bucket_midpoints_years: vec![0.5, 2.0, 5.0],
        asset_repricing_cashflows: vec![20.0, 35.0, 50.0],
        liability_repricing_cashflows: vec![12.0, 20.0, 25.0],
        baseline_zero_rates: vec![0.02, 0.025, 0.03],
        parallel_shock_bps: 200.0,
        short_shock_bps: 300.0,
        long_shock_bps: 225.0,
        decay_tau_years: 4.0,
        tier1_capital: 100.0,
        pass_through_deposit_beta: 0.6,
    }
}

#[test]
fn checked_report_preserves_six_eve_two_nii_outputs_and_threshold() {
    let report = try_evaluate_bcbs_d368_six_scenario_irrbb(&spec()).unwrap();
    assert_eq!(report.scenario_report.scenario_delta_eves.len(), 6);
    assert!(report.scenario_report.worst_scenario_index < 6);
    assert_eq!(report.supervisory_outlier_threshold, 0.15);
    assert_eq!(
        report.supervisory_outlier,
        report.scenario_report.supervisory_outlier_ratio_tier1 >= 0.15
    );
}

#[test]
fn rejects_shape_and_domain_errors_before_kernel() {
    let mut s = spec();
    s.baseline_zero_rates.pop();
    assert_eq!(
        try_evaluate_bcbs_d368_six_scenario_irrbb(&s),
        Err(IrrbbError::ShapeMismatch)
    );
    let mut s = spec();
    s.decay_tau_years = 0.0;
    assert_eq!(
        try_evaluate_bcbs_d368_six_scenario_irrbb(&s),
        Err(IrrbbError::NonPositiveInput("decay_tau_years"))
    );
    let mut s = spec();
    s.bucket_midpoints_years.swap(1, 2);
    assert_eq!(
        try_evaluate_bcbs_d368_six_scenario_irrbb(&s),
        Err(IrrbbError::NonIncreasingBuckets)
    );
}

#[test]
fn rejects_invalid_shocks_beta_and_capital() {
    let mut s = spec();
    s.parallel_shock_bps = -1.0;
    assert_eq!(
        try_evaluate_bcbs_d368_six_scenario_irrbb(&s),
        Err(IrrbbError::NegativeShock("parallel_shock_bps"))
    );
    let mut s = spec();
    s.pass_through_deposit_beta = 1.1;
    assert_eq!(
        try_evaluate_bcbs_d368_six_scenario_irrbb(&s),
        Err(IrrbbError::InvalidDepositBeta)
    );
    let mut s = spec();
    s.tier1_capital = 0.0;
    assert_eq!(
        try_evaluate_bcbs_d368_six_scenario_irrbb(&s),
        Err(IrrbbError::NonPositiveInput("tier1_capital"))
    );
}

#[test]
fn irrbb_err_rolls_back_tape_scope() {
    use ql_ad::{TapeScope, TapeVar};
    let guard = TapeScope::guard();
    let mk = |v: f64| TapeScope::with_active(|t| t.input(v));
    let s = BcbsD368SixScenarioIrrbbSpec::<TapeVar> {
        bucket_midpoints_years: vec![mk(0.5), mk(2.0), mk(5.0)],
        asset_repricing_cashflows: vec![mk(1e305), mk(1e305), mk(1e305)],
        liability_repricing_cashflows: vec![mk(12.0), mk(20.0), mk(25.0)],
        baseline_zero_rates: vec![mk(-200.0), mk(-200.0), mk(-200.0)],
        parallel_shock_bps: mk(200.0),
        short_shock_bps: mk(300.0),
        long_shock_bps: mk(225.0),
        decay_tau_years: mk(4.0),
        tier1_capital: mk(100.0),
        pass_through_deposit_beta: mk(0.6),
    };
    let len_before = TapeScope::with_active(|t| t.len());
    let err = try_evaluate_bcbs_d368_six_scenario_irrbb(&s);
    assert_eq!(err, Err(IrrbbError::NonFiniteResult));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}
