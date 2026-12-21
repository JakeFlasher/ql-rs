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

fn one_bucket<T: ql_ad::Real>(
    time: T,
    assets: f64,
    liabilities: f64,
) -> BcbsD368SixScenarioIrrbbSpec<T> {
    BcbsD368SixScenarioIrrbbSpec {
        bucket_midpoints_years: vec![time],
        asset_repricing_cashflows: vec![T::from_f64(assets)],
        liability_repricing_cashflows: vec![T::from_f64(liabilities)],
        baseline_zero_rates: vec![T::zero()],
        parallel_shock_bps: T::from_f64(200.0),
        short_shock_bps: T::zero(),
        long_shock_bps: T::zero(),
        decay_tau_years: T::from_f64(4.0),
        tier1_capital: T::one(),
        pass_through_deposit_beta: T::from_f64(0.5),
    }
}

#[test]
fn loss_ratio_and_outlier_flag_are_independent_of_cash_units() {
    let ratio = -10.0 * (-0.02_f64).exp_m1();
    for unit in [1.0, 1e-14, 1e14] {
        let mut s = one_bucket(1.0, 10.0 * unit, 0.0);
        s.tier1_capital = unit;
        let r = try_evaluate_bcbs_d368_six_scenario_irrbb(&s).unwrap();
        assert!(r.supervisory_outlier);
        assert_eq!(r.scenario_report.worst_scenario_index, 0);
        assert!((r.scenario_report.supervisory_outlier_ratio_tier1 - ratio).abs() < 1e-15);
    }
}

#[test]
fn small_rate_changes_survive_discounting_and_decay() {
    let evaluate = |s: &BcbsD368SixScenarioIrrbbSpec| {
        try_evaluate_bcbs_d368_six_scenario_irrbb(s)
            .unwrap()
            .scenario_report
            .scenario_delta_eves
    };
    let mut s = one_bucket(1.0, 1e18, 0.0);
    s.parallel_shock_bps = 1e-14;
    s.long_shock_bps = 1e4;
    s.decay_tau_years = 1e18;
    let [up, down, steep, flat, ..] = evaluate(&s);
    assert!((up + 1.0).abs() < 1e-15 && (down - 1.0).abs() < 1e-15);
    assert!((steep + 0.9).abs() < 1e-15 && (flat - 0.6).abs() < 1e-15);

    let mut s = one_bucket(1e-10, 1e14, 0.0);
    s.short_shock_bps = 1e4;
    s.decay_tau_years = 1e-10;
    let expected = 1e14 * (-1e-10 / std::f64::consts::E).exp_m1();
    assert!((evaluate(&s)[4] - expected).abs() < 1e-11);

    // The down shock brings the rate to zero even though the base discount underflows.
    let mut s = one_bucket(1000.0, 1.0, 0.0);
    s.baseline_zero_rates[0] = 1.0;
    s.parallel_shock_bps = 1e4;
    assert_eq!(evaluate(&s)[1], 1.0);
}

#[test]
fn deposit_buckets_preserve_net_cash_and_long_dated_time_risk() {
    use ql_ad::{Dual, Dual2};
    for (t, beta) in [(0.25_f64, 1e-17), (3.0, 0.5)] {
        let mut s = one_bucket(t, 1e18, 1e18);
        s.pass_through_deposit_beta = beta;
        let r = try_evaluate_bcbs_d368_six_scenario_irrbb(&s).unwrap();
        let expected = beta * 1e18 / (1.0 + (20.0 * (t - 1.0)).exp());
        assert!((r.scenario_report.baseline_eve - expected).abs() < 1e-14);
    }

    let mut limit = one_bucket(Dual::<1>::from_value(40.0), 100.0, 0.0);
    limit.decay_tau_years = Dual::variable(f64::from_bits(1), 0);
    limit.short_shock_bps = Dual::from_value(300.0);
    let r = try_evaluate_bcbs_d368_six_scenario_irrbb(&limit).unwrap();
    let short = r.scenario_report.scenario_delta_eves[4];
    assert_eq!((short.val, short.d), (0.0, [0.0]));

    let mut s = one_bucket(Dual2::<1>::variable(40.0, 0), 100.0, 0.0);
    s.baseline_zero_rates[0] = Dual2::from_value(0.03);
    let r = try_evaluate_bcbs_d368_six_scenario_irrbb(&s).unwrap();
    let up = r.scenario_report.scenario_delta_eves[0];
    let (a, b) = (100.0 * (-2.0_f64).exp(), 100.0 * (-1.2_f64).exp());
    assert!((up.val - (a - b)).abs() < 1e-13);
    assert!((up.d1[0] - (-0.05 * a + 0.03 * b)).abs() < 1e-14);
    assert!((up.d2[0][0] - (0.0025 * a - 0.0009 * b)).abs() < 1e-14);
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
