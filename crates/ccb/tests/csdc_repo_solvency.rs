use ccb::{
    CreditRating, CrossRossHedge, CsdcPledgeEligibility, CsdcRepoError, CsdcRepoPideSpec, Outlook,
    csdc_pledge_eligible, evaluate_cross_ross_phase2, solve_csdc_repo_solvency,
    standard_bond_conversion_ratio,
};
use ql_ad::{Dual, Real, TapeScope, TapeVar};

#[test]
fn csdc_two_rating_gate_and_ratio_ceiling() {
    let s = CsdcPledgeEligibility {
        issue_rating: CreditRating::AAA,
        issuer_rating: CreditRating::AA,
        issuer_outlook: Outlook::Stable,
        issue_date_day: 20_2401,
        private_eb: false,
    };
    assert!(csdc_pledge_eligible(s));
    assert_eq!(
        standard_bond_conversion_ratio(true, 500.0, 1.0, 1.0, 1.0),
        1.0
    );
    assert_eq!(
        standard_bond_conversion_ratio(false, 100.0, 1.0, 1.0, 1.0),
        0.0
    );
}

#[test]
fn csdc_repo_solvency_rejects_nan_and_rolls_back_tape() {
    let eligibility = CsdcPledgeEligibility {
        issue_rating: CreditRating::AAA,
        issuer_rating: CreditRating::AA,
        issuer_outlook: Outlook::Stable,
        issue_date_day: 20_2401,
        private_eb: false,
    };

    // NaN loss_rate must fail rather than false-converging with residual == 0.0.
    let nan_spec = CsdcRepoPideSpec {
        grid: vec![0.0, 0.5, 1.0],
        dt: 0.01,
        rate: 0.03,
        loss_rate: f64::NAN,
        loan_to_value: 0.7,
        eligibility,
        initial: vec![1.0, 0.5, 0.0],
    };
    assert!(matches!(
        solve_csdc_repo_solvency(&nan_spec),
        Err(CsdcRepoError::InvalidInput(_))
    ));

    // Non-finite AD lane rejected in both evaluate_cross_ross_phase2 and solve_csdc_repo_solvency.
    let bad_hedge = CrossRossHedge {
        cb_equity_exposure: Dual {
            val: 100.0,
            d: [f64::NAN],
        },
        eb_equity_exposure: Dual::from_value(20.0),
        ic_exposure: Dual::from_value(50.0),
        im_exposure: Dual::from_value(30.0),
        etf_option_exposure: Dual::from_value(10.0),
        hedge_notional: Dual::from_value(80.0),
        hedge_maturity_months: 6,
        effectiveness: Dual::from_value(1.0),
    };
    assert!(evaluate_cross_ross_phase2(&bad_hedge).is_err());

    let bad_dual_spec = CsdcRepoPideSpec {
        grid: vec![
            Dual::from_value(0.0),
            Dual::from_value(0.5),
            Dual::from_value(1.0),
        ],
        dt: Dual::from_value(0.01),
        rate: Dual::from_value(0.03),
        loss_rate: Dual {
            val: 0.05,
            d: [f64::NAN],
        },
        loan_to_value: Dual::from_value(0.7),
        eligibility,
        initial: vec![
            Dual::from_value(1.0),
            Dual::from_value(0.5),
            Dual::from_value(0.0),
        ],
    };
    assert!(solve_csdc_repo_solvency(&bad_dual_spec).is_err());

    // TapeVar rollback on SolverFailed (non-convergent anti-diffusive step) leaks zero nodes.
    let guard = TapeScope::guard();
    let loss_tv = TapeScope::with_active(|t| t.input(-0.01));
    let before = TapeScope::with_active(|t| t.len());
    let slow_spec = CsdcRepoPideSpec {
        grid: vec![
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(0.5),
            TapeVar::from_f64(1.0),
        ],
        dt: TapeVar::from_f64(1e-4),
        rate: TapeVar::from_f64(0.03),
        loss_rate: loss_tv,
        loan_to_value: TapeVar::from_f64(0.7),
        eligibility,
        initial: vec![
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(0.5),
            TapeVar::from_f64(0.0),
        ],
    };
    assert_eq!(
        solve_csdc_repo_solvency(&slow_spec),
        Err(CsdcRepoError::SolverFailed)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}
