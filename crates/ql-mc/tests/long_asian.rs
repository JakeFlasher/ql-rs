use ql_mc::{AsianArithmeticRqmcSpec, GbmSoaSimulator, try_price_asian_arithmetic_rqmc};

#[test]
fn finite_step_variance_is_independent_of_the_time_unit() {
    let prices = |vol, t| {
        let m = GbmSoaSimulator::new(1., vol, 0., 0., t, 8, 1, 7);
        let asian = try_price_asian_arithmetic_rqmc(&AsianArithmeticRqmcSpec {
            spot: 1.,
            strike: 1.,
            rate: 0.,
            div: 0.,
            vol,
            fixing_times: &[t],
            expiry: t,
            is_call: true,
            points_per_scramble: 8,
            scrambles: 4,
            seed: 7,
        })
        .unwrap();
        let (price, delta, vega, _, _) = ql_mc::mc_gbm_pathwise_tape(1., vol, 0., 0., 1., t, 8, 7);
        (
            m.price_european(1., true),
            m.price_european_qmc(1., true),
            asian,
            price,
            delta,
            vega * vol,
        )
    };
    // Both choices have sigma * sqrt(T) = 1, but sigma² alone overflows.
    assert_eq!(
        prices(1., 1.),
        prices(2_f64.powi(530), f64::from_bits(1 << 14))
    );
}

#[test]
fn discounting_cancels_the_large_rate_before_forming_the_spot() {
    let zero = ql_models::HestonParams {
        v0: 0.,
        theta: 0.,
        sigma_v: 0.,
        kappa: 0.,
        rho: 0.,
    };
    for (spot, rate) in [(1., 710.), (1., 740.), (1e300, 50.)] {
        let m = GbmSoaSimulator::new(spot, 0., rate, 0., 1., 17, 1, 7);
        let h = ql_mc::HestonQeSimulator::new(zero, spot, rate, 0., 1., 17, 1, 7);
        for (price, error) in [
            m.price_european(1., true),
            (m.price_european_qmc(1., true), 0.),
            h.price_european(1., true),
        ] {
            assert!((price / spot - 1.).abs() < 1e-14);
            assert_eq!(error, 0.);
        }
        let (pv, delta, vega, rho, _) =
            ql_mc::mc_gbm_pathwise_tape(spot, 0., rate, 0., 1., 1., 8, 7);
        assert_eq!((pv, delta, vega), (spot, 1., 0.));
        assert_eq!(rho, (-rate).exp());
        let asian = try_price_asian_arithmetic_rqmc(&AsianArithmeticRqmcSpec {
            spot,
            strike: 1.,
            rate,
            div: 0.,
            vol: 0.,
            fixing_times: &[0.5, 1.],
            expiry: 1.,
            is_call: true,
            points_per_scramble: 8,
            scrambles: 4,
            seed: 7,
        })
        .unwrap();
        let expected = 0.5 * spot * (1. + (-0.5 * rate).exp()) - (-rate).exp();
        assert!((asian.0 / expected - 1.).abs() < 1e-14);
        assert_eq!(asian.1, 0.);
    }
}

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

#[test]
fn subnormal_uniform_gbm_intervals_preserve_unit_time_paths() {
    for n in [2, 3, 7] {
        let prices = |expiry: f64| {
            let m = GbmSoaSimulator::new(100., 0.2 / expiry.sqrt(), 0., 0., expiry, 256, n, 77);
            let (price, error) = m.price_european(100., true);
            [price, error, m.price_european_qmc(100., true)]
        };
        let expected = prices(1.);
        for t in [f64::from_bits(1), f64::from_bits(5), f64::from_bits(23)] {
            for (p, e) in prices(t).into_iter().zip(expected) {
                assert!((p - e).abs() <= 3e-14 * e.abs());
            }
        }
    }
}

#[test]
fn discounted_prices_can_survive_an_underflowing_discount_factor() {
    let z = ql_models::HestonParams {
        v0: 0.,
        theta: 0.,
        sigma_v: 0.,
        kappa: 0.,
        rho: 0.,
    };
    for (spot, rate) in [(1e300, 780.), (1e-300, -780.)] {
        let strike = 0.5 * spot;
        let m = GbmSoaSimulator::new(spot, 0., rate, rate, 1., 17, 1, 7);
        let h = ql_mc::HestonQeSimulator::new(z, spot, rate, rate, 1., 17, 1, 7);
        let half = (-0.5_f64 * rate).exp();
        let expected = (strike * half) * half;
        let s = AsianArithmeticRqmcSpec {
            spot,
            strike,
            rate,
            div: rate,
            vol: 0.,
            fixing_times: &[0.37, 1.],
            expiry: 1.,
            is_call: true,
            points_per_scramble: 4,
            scrambles: 2,
            seed: 7,
        };
        for price in [
            m.price_european(strike, true).0,
            m.price_european_qmc(strike, true),
            h.price_european(strike, true).0,
            ql_mc::mc_gbm_pathwise_tape(spot, 0., rate, rate, strike, 1., 16, 7).0,
            try_price_asian_arithmetic_rqmc(&s).unwrap().0,
        ] {
            assert!(
                (price / expected - 1.).abs() < 2e-13,
                "{price} vs {expected}"
            );
        }
        assert_eq!(
            try_price_asian_arithmetic_rqmc(&AsianArithmeticRqmcSpec { strike: spot, ..s })
                .unwrap(),
            (0., 0.)
        );
    }
}

#[test]
fn asian_carry_is_discounted_from_each_fixing_to_expiry() {
    for r in [746., 1e20] {
        let s = AsianArithmeticRqmcSpec {
            spot: 1.,
            strike: 1.,
            rate: r,
            div: 0.6,
            vol: 0.,
            fixing_times: &[0.25, 0.75, 1.],
            expiry: 1.,
            is_call: true,
            points_per_scramble: 4,
            scrambles: 2,
            seed: 7,
        };
        let (price, se) = try_price_asian_arithmetic_rqmc(&s).unwrap();
        // Only the last fixing has material present value.
        let expected = (-s.div).exp() / 3.;
        assert!((price - expected).abs() < 1e-15);
        assert_eq!(se, 0.);
    }
}
