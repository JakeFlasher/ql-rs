use ql_mc::{AsianArithmeticRqmcSpec, GbmSoaSimulator, try_price_asian_arithmetic_rqmc};
#[test]
fn daily_fixings_use_the_whole_path_and_the_settlement_discount() {
    // Independent daily GBM simulation: 500,000 MT19937-64 antithetic pairs
    // with an analytic discrete geometric-Asian control (SEs 0.000414/0.000259).
    let times: Vec<_> = (1..=252).map(|i| f64::from(i) / 365.).collect();
    let t = *times.last().unwrap();
    let s = AsianArithmeticRqmcSpec {
        spot: 100.,
        strike: 100.,
        rate: 0.03,
        div: 0.01,
        vol: 0.3,
        fixing_times: &times,
        expiry: t,
        is_call: true,
        points_per_scramble: 1024,
        scrambles: 8,
        seed: 12345,
    };
    let (call, err) = try_price_asian_arithmetic_rqmc(&s).unwrap();
    let (put, put_err) = try_price_asian_arithmetic_rqmc(&AsianArithmeticRqmcSpec {
        is_call: false,
        ..s
    })
    .unwrap();
    let mean = times
        .iter()
        .map(|x| s.spot * ((s.rate - s.div) * x).exp())
        .sum::<f64>()
        / 252.;
    assert!(
        (call - 6.0056353).abs() < 3.0 * err.hypot(0.000414)
            && (put - 5.3228028).abs() < 3.0 * put_err.hypot(0.000259),
        "{call} {put}"
    );
    assert!(
        err > 0. && err < 0.01 && put_err > 0. && put_err < 0.01,
        "{err} {put_err}"
    );
    assert!((call - put - (mean - s.strike) * (-s.rate * t).exp()).abs() < 0.008);
    let delayed = try_price_asian_arithmetic_rqmc(&AsianArithmeticRqmcSpec {
        expiry: t + 0.3,
        ..s
    })
    .unwrap();
    assert!((delayed.0 - call * (-s.rate * 0.3).exp()).abs() < 1e-11);
    let zero = try_price_asian_arithmetic_rqmc(&AsianArithmeticRqmcSpec {
        vol: 0.,
        points_per_scramble: 1,
        scrambles: 2,
        ..s
    })
    .unwrap();
    assert!((zero.0 - (mean - s.strike) * (-s.rate * t).exp()).abs() < 1e-10);
    assert_eq!(zero.1, 0.);
    assert!(
        try_price_asian_arithmetic_rqmc(&AsianArithmeticRqmcSpec { scrambles: 1, ..s }).is_err()
    );
}

#[test]
fn long_bridge_european_terminal_price_matches_black() {
    let m = GbmSoaSimulator::new(100., 0.2, 0.03, 0.01, 1., 2048, 252, 19);
    let value = m.price_european_qmc(95., true);
    let exact = ql_vol::black_scholes_price(m.spot, 95., m.vol, 1., m.rate, m.div, true);
    assert!((exact - value).abs() < 0.025, "{value} vs {exact}");
}
