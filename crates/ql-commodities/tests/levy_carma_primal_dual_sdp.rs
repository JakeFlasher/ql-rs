use ql_commodities::*;

#[test]
#[allow(clippy::field_reassign_with_default)]
fn carma_cos_and_storage_dual_bounds_are_finite() {
    let mut option = LevyCarmaCosSpec::default();
    option.spot = 50.0;
    option.strike = 50.0;
    option.jump_intensity = 0.2;
    option.jump_volatility = 0.1;
    let priced = try_price_levy_carma_cos(&option).unwrap();
    assert!(priced.price.is_finite() && priced.forward.is_finite());
    assert!(priced.martingale_error.abs() < 1e-14);

    let mut s = PrimalDualBessStorageSpec::default();
    s.decision_times = vec![0.25, 0.5, 0.75, 1.0];
    s.prices = vec![30.0, 60.0, 20.0, 70.0];
    s.max_soc = 10.0;
    s.initial_soc = 5.0;
    s.max_charge = 2.0;
    s.max_discharge = 2.0;
    let report = solve_primal_dual_bess_storage(&s).unwrap();
    assert!(report.lower_bound <= report.value && report.value <= report.upper_bound);
    assert!(report.duality_gap >= 0.0);
    assert_eq!(report.regimes.len(), s.decision_times.len());
}

#[test]
fn levy_carma_cos_uses_discount_factor_and_ou_convexity() {
    use ql_ad::{Dual, Real};

    let kappa = 1.0_f64;
    let t = 1.0_f64;
    let vol = 0.20_f64;
    let ou_var = vol * vol * (1.0 - (-2.0 * kappa * t).exp()) / (2.0 * kappa);

    for &rate in &[0.0, 0.05, -0.02] {
        let df = (-rate * t).exp();
        let expected_fwd = 100.0 * (rate * t + 0.5 * ou_var).exp();
        for is_call in [true, false] {
            let spec = LevyCarmaCosSpec {
                spot: 100.0,
                strike: 100.0,
                maturity: t,
                rate,
                long_run_mean: 100.0_f64.ln(),
                volatility: vol,
                is_call,
                ..Default::default()
            };
            let rep = try_price_levy_carma_cos(&spec).unwrap();
            let b76 = ql_vol::black76_price(expected_fwd, 100.0, ou_var.sqrt(), t, df, is_call);
            assert!(
                (rep.forward - expected_fwd).abs() < 1e-12,
                "rate={rate}: fwd {} vs {expected_fwd}",
                rep.forward
            );
            assert!(
                (rep.price - b76).abs() < 1e-6,
                "rate={rate} call={is_call}: price {} vs b76 {b76}",
                rep.price
            );
            assert!(rep.price > 0.0);
        }
    }

    // Compensated jumps preserve the martingale forward while raising total variance & option value.
    let no_jump = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot: 100.0,
        strike: 100.0,
        maturity: t,
        rate: 0.03,
        long_run_mean: 100.0_f64.ln(),
        volatility: vol,
        ..Default::default()
    })
    .unwrap();
    let with_jump = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot: 100.0,
        strike: 100.0,
        maturity: t,
        rate: 0.03,
        long_run_mean: 100.0_f64.ln(),
        volatility: vol,
        jump_intensity: 0.5,
        jump_mean: 0.05,
        jump_volatility: 0.15,
        ..Default::default()
    })
    .unwrap();
    assert!((with_jump.forward - no_jump.forward).abs() < 1e-12);
    assert!(with_jump.price > no_jump.price);

    // Dual sensitivities w.r.t. spot and rate match central finite differences.
    let eval = |spot: f64, rate: f64| {
        try_price_levy_carma_cos(&LevyCarmaCosSpec {
            spot,
            strike: 100.0,
            maturity: 1.0,
            rate,
            long_run_mean: 100.0_f64.ln(),
            volatility: 0.20,
            ..Default::default()
        })
        .unwrap()
        .price
    };
    let ad = try_price_levy_carma_cos(&LevyCarmaCosSpec {
        spot: Dual::<2>::variable(100.0, 0),
        strike: Dual::from_value(100.0),
        maturity: Dual::from_value(1.0),
        rate: Dual::<2>::variable(0.05, 1),
        long_run_mean: Dual::from_value(100.0_f64.ln()),
        volatility: Dual::from_value(0.20),
        ..Default::default()
    })
    .unwrap();
    let h = 1e-6;
    let fd_s = (eval(100.0 + h, 0.05) - eval(100.0 - h, 0.05)) / (2.0 * h);
    let fd_r = (eval(100.0, 0.05 + h) - eval(100.0, 0.05 - h)) / (2.0 * h);
    assert!((ad.price.d[0] - fd_s).abs() < 1e-6);
    assert!((ad.price.d[1] - fd_r).abs() < 1e-6);
    assert!(ad.price.all_lanes_finite());
}
