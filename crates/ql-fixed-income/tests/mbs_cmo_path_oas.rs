use ql_fixed_income::{CmoClass, MbsPathOasSpec, solve_mbs_cmo_oas, try_price_mbs_cmo_path_oas};

fn fixture() -> MbsPathOasSpec<f64> {
    MbsPathOasSpec {
        principal: 1_000_000.0,
        coupon: 0.04,
        periods: 24,
        dt: 1.0 / 12.0,
        base_rate: 0.03,
        volatility: 0.01,
        burnout: 2.0,
        tranche_targets: vec![500_000.0, 500_000.0],
        classes: vec![CmoClass::Pac, CmoClass::Support],
        oas: 0.001,
    }
}

#[test]
fn cmo_cashflows_and_principal_are_conserved() {
    let r = try_price_mbs_cmo_path_oas(&fixture()).unwrap();
    assert!(r.price.is_finite() && r.price > 0.0);
    let error = (r.tranche_principal.iter().sum::<f64>() - 1_000_000.0).abs();
    assert_eq!(r.principal_conservation_error, error);
    assert!(error < 1e-8);

    let mut s = MbsPathOasSpec {
        principal: 100.0,
        coupon: 0.0,
        periods: 1,
        dt: 0.5,
        base_rate: 0.0,
        volatility: 0.0,
        tranche_targets: vec![100.0, 100.0],
        classes: vec![CmoClass::InterestOnly, CmoClass::PrincipalOnly],
        oas: 0.0,
        ..fixture()
    };
    let bullet = try_price_mbs_cmo_path_oas(&s).unwrap();
    assert_eq!(bullet.cashflows, [100.0]);
    assert_eq!(bullet.price, 100.0);
    assert_eq!(bullet.tranche_principal, [0.0, 100.0]);
    s.tranche_targets = vec![100.0, 50.0, 25.0];
    s.classes = vec![CmoClass::InterestOnly, CmoClass::Pac, CmoClass::Support];
    assert_eq!(
        try_price_mbs_cmo_path_oas(&s).unwrap().tranche_principal,
        [0.0, 75.0, 25.0]
    );

    // At zero rates, 9% prepays and the remaining 91 is due at maturity.
    s.periods = 2;
    s.coupon = 0.04;
    s.tranche_targets.clear();
    s.classes.clear();
    let pool = try_price_mbs_cmo_path_oas(&s).unwrap();
    assert!((pool.cashflows[0] - 11.0).abs() < 1e-13);
    assert!((pool.cashflows[1] - 92.82).abs() < 1e-13);
    assert_eq!(pool.tranche_principal, [100.0]);
}

#[test]
fn oas_solver_reprices_target() {
    let s = fixture();
    let target = try_price_mbs_cmo_path_oas(&s).unwrap().price;
    let r = solve_mbs_cmo_oas(&MbsPathOasSpec { oas: -0.03, ..s }, target).unwrap();
    assert!((r.price - target).abs() < 1e-8);
    assert!((r.oas - 0.001).abs() < 1e-13);
}

#[test]
fn nested_path_spread_keeps_mixed_time_and_market_price_risk() {
    use ql_ad::{Dual2, Jet1, Real};
    type J = Jet1<Dual2<2>>;
    let c = J::from_f64;
    let p = J::variable(Dual2::variable(0.97, 0));
    let s = MbsPathOasSpec {
        principal: c(100.),
        coupon: c(0.),
        periods: 1,
        dt: J::constant(Dual2::variable(2., 1)),
        base_rate: c(0.03),
        volatility: c(0.),
        burnout: c(0.),
        tranche_targets: vec![],
        classes: vec![],
        oas: c(0.),
    };
    let report = solve_mbs_cmo_oas(&s, p * 100.).unwrap();
    let expected = -p.ln() / s.dt - s.base_rate;
    for i in 0..2 {
        for j in 0..2 {
            assert!((report.oas.dv.d2[i][j] - expected.dv.d2[i][j]).abs() < 1e-12);
        }
    }
}

#[test]
fn one_payment_oas_and_quote_risk_are_independent_of_cash_units() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    for face in [1e-20, 1.0, 1e12] {
        let s = MbsPathOasSpec {
            principal: c(face),
            coupon: c(0.0),
            periods: 1,
            dt: c(2.0),
            base_rate: c(0.03),
            volatility: c(0.0),
            burnout: c(0.0),
            tranche_targets: vec![],
            classes: vec![],
            oas: c(0.1),
        };
        for quote in [0.8, 1.1] {
            let target = Dual2::variable(quote, 0) * face;
            let r = solve_mbs_cmo_oas(&s, target).unwrap();
            assert!((r.price.val / face - quote).abs() < 1e-13);
            assert!((r.oas.val + quote.ln() / 2.0 + 0.03).abs() < 1e-13);
            assert!((r.oas.d1[0] + 0.5 / quote).abs() < 1e-13);
            assert!((r.oas.d2[0][0] - 0.5 / (quote * quote)).abs() < 1e-13);
        }
    }
}

#[test]
fn invalid_mbs_terms_are_rejected() {
    let mut s = fixture();
    s.principal = -1.0;
    assert!(try_price_mbs_cmo_path_oas(&s).is_err());
    let mut s = fixture();
    s.tranche_targets[0] = -1.0;
    assert!(try_price_mbs_cmo_path_oas(&s).is_err());
    s.tranche_targets.remove(0);
    assert!(try_price_mbs_cmo_path_oas(&s).is_err());
    s.classes = vec![CmoClass::InterestOnly];
    assert!(try_price_mbs_cmo_path_oas(&s).is_err());
    let mut oversized = fixture();
    oversized.periods = usize::MAX;
    assert!(try_price_mbs_cmo_path_oas(&oversized).is_err());

    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    let s_nan = MbsPathOasSpec {
        principal: Dual::<1>::from_value(1_000_000.0),
        coupon: Dual::from_value(0.04),
        periods: 12,
        dt: Dual::from_value(1.0 / 12.0),
        base_rate: Dual::from_value(0.03),
        volatility: Dual::from_value(0.01),
        burnout: Dual::from_value(2.0),
        tranche_targets: vec![Dual::from_value(500_000.0)],
        classes: vec![CmoClass::Pac],
        oas: Dual {
            val: 0.001,
            d: [f64::NAN],
        },
    };
    assert!(try_price_mbs_cmo_path_oas(&s_nan).is_err());

    let guard = TapeScope::guard();
    let oas_tv = TapeScope::with_active(|t| t.input(-1000.0));
    let before = TapeScope::with_active(|t| t.len());
    let s_tv = MbsPathOasSpec {
        principal: TapeVar::from_f64(1_000_000.0),
        coupon: TapeVar::from_f64(0.04),
        periods: 12,
        dt: TapeVar::from_f64(1.0 / 12.0),
        base_rate: TapeVar::from_f64(0.03),
        volatility: TapeVar::from_f64(0.01),
        burnout: TapeVar::from_f64(2.0),
        tranche_targets: vec![TapeVar::from_f64(500_000.0)],
        classes: vec![CmoClass::Pac],
        oas: oas_tv,
    };
    assert!(try_price_mbs_cmo_path_oas(&s_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn solve_mbs_cmo_oas_propagates_ift_derivatives_and_rejects_unsolvable_targets() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_fixed_income::MbsPathOasError;

    let base = MbsPathOasSpec {
        principal: 100.0,
        coupon: 0.055,
        periods: 8,
        dt: 0.25,
        base_rate: 0.03,
        volatility: 0.01,
        burnout: 1.5,
        tranche_targets: vec![50.0, 50.0],
        classes: vec![CmoClass::Pac, CmoClass::Support],
        oas: 0.004,
    };
    let target = try_price_mbs_cmo_path_oas(&base).unwrap().price;

    // 1. Dual<1> sensitivity wrt target_price: d(price)/d(target) == 1 and d(oas)/d(target) matches FD.
    let spec_d1 = MbsPathOasSpec {
        principal: Dual::<1>::from_value(base.principal),
        coupon: Dual::from_value(base.coupon),
        periods: base.periods,
        dt: Dual::from_value(base.dt),
        base_rate: Dual::from_value(base.base_rate),
        volatility: Dual::from_value(base.volatility),
        burnout: Dual::from_value(base.burnout),
        tranche_targets: vec![Dual::from_value(50.0), Dual::from_value(50.0)],
        classes: base.classes.clone(),
        oas: Dual::from_value(0.0), // shifted initial guess
    };
    let rep_d1 = solve_mbs_cmo_oas(&spec_d1, Dual::variable(target, 0)).unwrap();
    assert!((rep_d1.oas.val - 0.004).abs() < 1e-12);
    assert!((rep_d1.price.d[0] - 1.0).abs() < 1e-12);
    let eps = 1e-6;
    let oas_up = solve_mbs_cmo_oas(&base, target + eps).unwrap().oas;
    let oas_dn = solve_mbs_cmo_oas(&base, target - eps).unwrap().oas;
    let fd = (oas_up - oas_dn) / (2.0 * eps);
    assert!(
        (rep_d1.oas.d[0] - fd).abs() < 1e-8,
        "AD {} vs FD {fd}",
        rep_d1.oas.d[0]
    );

    // 2. Dual2<2> wrt (target_price, coupon): exact 1st & 2nd derivatives including mixed partial.
    let spec_d2 = MbsPathOasSpec {
        principal: Dual2::<2>::from_value(base.principal),
        coupon: Dual2::variable(base.coupon, 1),
        periods: base.periods,
        dt: Dual2::from_value(base.dt),
        base_rate: Dual2::from_value(base.base_rate),
        volatility: Dual2::from_value(base.volatility),
        burnout: Dual2::from_value(base.burnout),
        tranche_targets: vec![Dual2::from_value(50.0), Dual2::from_value(50.0)],
        classes: base.classes.clone(),
        oas: Dual2::from_value(0.0),
    };
    let rep_d2 = solve_mbs_cmo_oas(&spec_d2, Dual2::variable(target, 0)).unwrap();
    assert!((rep_d2.price.d1[0] - 1.0).abs() < 1e-12);
    assert!(rep_d2.price.d1[1].abs() < 1e-12);
    assert!(rep_d2.price.d2[0][0].abs() < 1e-10);
    assert!(rep_d2.price.d2[1][1].abs() < 1e-10);
    let hc = 1e-4;
    let mut b_up = base.clone();
    b_up.coupon += hc;
    let mut b_dn = base.clone();
    b_dn.coupon -= hc;
    let o_up = solve_mbs_cmo_oas(&b_up, target).unwrap().oas;
    let o_dn = solve_mbs_cmo_oas(&b_dn, target).unwrap().oas;
    let fd_c1 = (o_up - o_dn) / (2.0 * hc);
    let fd_c2 = (o_up - 2.0 * base.oas + o_dn) / (hc * hc);
    assert!((rep_d2.oas.d1[1] - fd_c1).abs() < 1e-6);
    assert!((rep_d2.oas.d2[1][1] - fd_c2).abs() < 1e-4);

    // 3. Invalid negative target and unsolvable zero-principal target return Err (never Ok).
    assert!(solve_mbs_cmo_oas(&base, -10.0).is_err());
    let mut zero_prin = base.clone();
    zero_prin.principal = 0.0;
    let zero = try_price_mbs_cmo_path_oas(&zero_prin).unwrap();
    assert_eq!(zero.price, 0.0);
    assert_eq!(zero.tranche_principal, [0.0, 0.0]);
    assert_eq!(
        solve_mbs_cmo_oas(&zero_prin, 10.0),
        Err(MbsPathOasError::SolverFailed)
    );

    // 4. TapeVar reverse sensitivity and rollback on error.
    let guard = TapeScope::guard();
    let tgt_tv = TapeScope::with_active(|t| t.input(target));
    let spec_tv = MbsPathOasSpec {
        principal: TapeVar::from_f64(base.principal),
        coupon: TapeVar::from_f64(base.coupon),
        periods: base.periods,
        dt: TapeVar::from_f64(base.dt),
        base_rate: TapeVar::from_f64(base.base_rate),
        volatility: TapeVar::from_f64(base.volatility),
        burnout: TapeVar::from_f64(base.burnout),
        tranche_targets: vec![TapeVar::from_f64(50.0), TapeVar::from_f64(50.0)],
        classes: base.classes.clone(),
        oas: TapeVar::from_f64(0.0),
    };
    let rep_tv = solve_mbs_cmo_oas(&spec_tv, tgt_tv).unwrap();
    let grad = TapeScope::gradient_from(rep_tv.oas).gradient(tgt_tv);
    assert!((grad - fd).abs() < 1e-8);

    let before = TapeScope::with_active(|t| t.len());
    let mut bad_tv = spec_tv;
    bad_tv.principal = TapeVar::from_f64(0.0);
    assert_eq!(
        solve_mbs_cmo_oas(&bad_tv, tgt_tv),
        Err(MbsPathOasError::SolverFailed)
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn discount_bump_convexity_keeps_a_very_short_payment_and_its_time_risk() {
    use ql_ad::Dual2;
    let c = Dual2::<1>::from_value;
    let s = MbsPathOasSpec {
        principal: c(100.),
        coupon: c(0.03),
        periods: 1,
        dt: Dual2::variable(1e-8, 0),
        base_rate: c(0.04),
        volatility: c(0.),
        burnout: c(0.),
        tranche_targets: vec![],
        classes: vec![],
        oas: c(0.003),
    };
    let r = try_price_mbs_cmo_path_oas(&s).unwrap();
    // At the three prescribed bump sizes the first omitted t^4 term
    // is below double precision.
    for (d, g) in r.key_rate_durations.iter().zip(r.key_rate_convexities) {
        assert!((d.val / s.dt.val - 1.).abs() < 1e-14);
        assert!((d.d1[0] - 1.).abs() < 1e-14);
        assert!((g.val / s.dt.val.powi(2) - 1.).abs() < 1e-14);
        assert!((g.d1[0] / (2. * s.dt.val) - 1.).abs() < 1e-14);
        assert!((g.d2[0][0] - 2.).abs() < 1e-14);
    }
}

#[test]
fn checked_projection_rejects_negative_volatility_and_burnout() {
    use ql_fixed_income::MbsPathOasError;
    for terms in [
        MbsPathOasSpec {
            volatility: -0.1,
            ..fixture()
        },
        MbsPathOasSpec {
            burnout: -0.1,
            ..fixture()
        },
    ] {
        assert!(matches!(
            try_price_mbs_cmo_path_oas(&terms),
            Err(MbsPathOasError::InvalidInput(_))
        ));
        assert!(matches!(
            solve_mbs_cmo_oas(&terms, 100.),
            Err(MbsPathOasError::InvalidInput(_))
        ));
    }
}
