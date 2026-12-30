use ccb::{
    CreditRating, CrossRossHedge, CsdcPledgeEligibility, CsdcRepoError, CsdcRepoPideSpec, Outlook,
    csdc_pledge_eligible, evaluate_cross_ross_phase2, solve_csdc_repo_solvency,
    standard_bond_conversion_ratio,
};
use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};

fn eligibility() -> CsdcPledgeEligibility {
    CsdcPledgeEligibility {
        issue_rating: CreditRating::AAA,
        issuer_rating: CreditRating::AA,
        issuer_outlook: Outlook::Stable,
        issue_date_day: 20240101,
        private_eb: false,
    }
}

#[test]
fn csdc_two_rating_gate_and_ratio_ceiling() {
    use CreditRating::*;
    let ratings = [AAA, AA, A, BBB, BB, Unrated];
    for day in [
        170406, 170407, 170408, 20170406, 20170407, 20170408, 20240101,
    ] {
        for issue in ratings {
            for issuer in ratings {
                for outlook in [Outlook::Stable, Outlook::Positive, Outlook::Negative] {
                    let mut s = CsdcPledgeEligibility {
                        issue_rating: issue,
                        issuer_rating: issuer,
                        issuer_outlook: outlook,
                        issue_date_day: day,
                        private_eb: false,
                    };
                    let issue_ok = issue == AAA || (day % 1_000_000 <= 170407 && issue == AA);
                    let issuer_ok = issuer == AAA || (issuer == AA && outlook != Outlook::Negative);
                    assert_eq!(csdc_pledge_eligible(s), issue_ok && issuer_ok, "{s:?}");
                    s.private_eb = true;
                    assert!(!csdc_pledge_eligible(s));
                }
            }
        }
    }
    assert_eq!(
        standard_bond_conversion_ratio(true, 500.0, 1.0, 1.0, 1.0),
        1.0
    );
    assert_eq!(
        standard_bond_conversion_ratio(false, 100.0, 1.0, 1.0, 1.0),
        0.0
    );
    let ratio = standard_bond_conversion_ratio(true, 1e200, 1e200, 1e-200, 1e-201);
    assert!((ratio - 0.1_f64).abs() < 1e-15);
}

#[test]
fn convertible_exposure_is_never_an_uncovered_short() {
    let mut s = CrossRossHedge {
        cb_equity_exposure: 45.,
        eb_equity_exposure: 25.,
        ic_exposure: 18.,
        im_exposure: 12.,
        etf_option_exposure: 8.,
        hedge_notional: 0.,
        hedge_maturity_months: 6,
        effectiveness: 0.85,
    };
    let long = evaluate_cross_ross_phase2(&s).unwrap();
    assert_eq!(long.excess_naked_short, 0.);
    assert!((long.total_market_capital - 16.1_f64).abs() < 1e-13);
    s.hedge_notional = 50.;
    let short = evaluate_cross_ross_phase2(&s).unwrap();
    assert_eq!(short.recognized_hedge, 38.);
    assert_eq!(short.excess_naked_short, 12.);
    // No eligible listed ordinary stock was supplied for a joint charge.
    assert!((short.total_market_capital - 33.6_f64).abs() < 1e-13);
    s.hedge_notional = -1.;
    assert!(evaluate_cross_ross_phase2(&s).is_err());
}

#[test]
fn repo_stationary_value_uses_both_grid_intervals_and_is_independent_of_relaxation() {
    let c = Dual2::<2>::from_value;
    for (right, expected) in [(2., 3.), (4., 0.75)] {
        for dt in [1e-14, 0.01, 0.5, 50.] {
            let rate = Dual2::variable(0.5, 0);
            let loss = Dual2::variable(0.25, 1);
            let s = CsdcRepoPideSpec {
                grid: vec![c(0.), c(1.), c(right)],
                dt: c(dt),
                rate,
                loss_rate: loss,
                loan_to_value: c(0.7),
                eligibility: eligibility(),
                initial: vec![c(0.), c(100.), c(12.)],
            };
            let report = solve_csdc_repo_solvency(&s).unwrap();
            let x = report.values[1];
            let exact = loss * (24. / right) / (loss * 2. + rate * (right - 1.));
            assert!((x.val - expected).abs() < 1e-14);
            assert!(report.residual.val < 1e-13);
            for i in 0..2 {
                assert!((x.d1[i] - exact.d1[i]).abs() < 1e-12);
                for j in 0..2 {
                    assert!((x.d2[i][j] - exact.d2[i][j]).abs() < 1e-11);
                }
            }
        }
    }
}

#[test]
fn repo_clustered_nodes_keep_the_discount_term_and_its_risk() {
    let c = Dual2::<1>::from_value;
    for curve in [1e-25, 1e-200] {
        let s = CsdcRepoPideSpec {
            grid: vec![c(-1.), c(0.), c(curve), c(1.)],
            dt: c(1.),
            rate: Dual2::variable(1., 0),
            loss_rate: c(1.),
            loan_to_value: c(0.7),
            eligibility: eligibility(),
            initial: vec![c(1.), c(0.), c(0.), c(4.)],
        };
        let report = solve_csdc_repo_solvency(&s).unwrap();
        // Adding the two slope-balance equations and letting the central
        // spacing tend to zero gives (2 + rate) V = 1 + 4.
        for value in &report.values[1..3] {
            assert!((value.val - 5. / 3.).abs() < 1e-14);
            assert!((value.d1[0] + 5. / 9.).abs() < 1e-14);
            assert!((value.d2[0][0] - 10. / 27.).abs() < 1e-14);
        }
    }
}

#[test]
fn repo_affine_equilibrium_and_invalid_grid() {
    let mut s = CsdcRepoPideSpec {
        grid: vec![0., 0.5, 1., 3., 8.],
        dt: 0.1,
        rate: 0.,
        loss_rate: 0.1,
        loan_to_value: 0.7,
        eligibility: eligibility(),
        initial: vec![10., 0., 0., 0., 26.],
    };
    for units in [1., 1e-180, 1e180] {
        s.grid = vec![0., 0.5 * units, units, 3. * units, 8. * units];
        let report = solve_csdc_repo_solvency(&s).unwrap();
        for (price, expected) in report.values.iter().zip([10., 11., 12., 16., 26.]) {
            assert!((price - expected).abs() < 1e-12);
        }
    }
    for x in [s.grid[1], 0.] {
        s.grid[2] = x;
        assert!(matches!(
            solve_csdc_repo_solvency(&s),
            Err(CsdcRepoError::InvalidInput(_))
        ));
    }
}

#[test]
fn csdc_repo_solvency_rejects_nan_and_rolls_back_tape() {
    let eligibility = eligibility();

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
