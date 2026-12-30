use ql_exotics::{ChoiConfig, ChoiError, try_price_choi_basket as price};
use ql_instruments::OptionType::{Call, Put};
fn close(a: f64, b: f64, t: f64) {
    assert!((a - b).abs() <= t, "{a} vs {b}, tolerance {t}");
}

fn market(t: f64) -> (Vec<f64>, Vec<Vec<f64>>, f64) {
    let r = 0.05_f64;
    let s = [100., 50., 75., 25.];
    let q = [0.075, 0.035, 0.08, 0.02];
    let vol = [0.45, 0.4, 0.35, 0.2];
    let rho = [
        [1., 0.2, 0.3, 0.],
        [0.2, 1., -0.3, 0.1],
        [0.3, -0.3, 1., 0.7],
        [0., 0.1, 0.7, 1.],
    ];
    let f: Vec<_> = (0..4).map(|i| s[i] * ((r - q[i]) * t).exp()).collect();
    let cov: Vec<Vec<_>> = (0..4)
        .map(|i| (0..4).map(|j| rho[i][j] * (vol[i] * vol[j]) * t).collect())
        .collect();
    (f, cov, (-r * t).exp())
}

#[test]
fn mixed_basket_matches_current_cpp_and_parity_with_control() {
    // QuantLib deb55dc testGoldenChoiBasketEngineExample, Actual/365 Fixed.
    let t = 546. / 365.;
    let (f, cov, df) = market(t);
    let w = [1., -2., -1., 4.];
    for (lambda, call, put) in [
        (7., 22.361224527819125, 15.920082615407573),
        (15., 22.36122724444878, 15.920085332037559),
    ] {
        let cfg = ChoiConfig {
            lambda,
            max_nodes: 10000,
            control_variate: true,
        };
        let c = price(&f, &w, &cov, 20., df, Call, cfg).unwrap();
        let p = price(&f, &w, &cov, 20., df, Put, cfg).unwrap();
        assert_eq!(
            c.integration_nodes,
            c.integration_orders.iter().product::<usize>()
        );
        assert!(c.integration_nodes <= cfg.max_nodes);
        close(c.price, call, 1e-7);
        close(p.price, put, 1e-7);
        close(
            c.price - p.price,
            df * (f.iter().zip(w).map(|(x, w)| x * w).sum::<f64>() - 20.),
            1e-11,
        );
        for i in 0..4 {
            close(c.forward_deltas[i] - p.forward_deltas[i], df * w[i], 2e-14);
            if lambda == 7. {
                close(
                    c.forward_deltas[i],
                    [
                        0.6279348443305866,
                        -0.819514108071263,
                        -0.5539052255810087,
                        2.0570163800713535,
                    ][i],
                    2e-7,
                );
            }
        }
        let ord = [2, 1, 3, 0];
        let fc: Vec<_> = ord.iter().map(|&i| f[i]).collect();
        let wc: Vec<_> = ord.iter().map(|&i| w[i]).collect();
        let cc: Vec<Vec<_>> = ord
            .iter()
            .map(|&i| ord.iter().map(|&j| cov[i][j]).collect())
            .collect();
        close(
            price(&fc, &wc, &cc, 20., df, Call, cfg).unwrap().price,
            c.price,
            1e-8,
        );
    }
}

#[test]
fn exchange_option_has_margrabe_limit_and_negative_strike_calls_can_be_certain() {
    let cfg = ChoiConfig {
        lambda: 28.,
        max_nodes: 1024,
        control_variate: true,
    };
    let cov = [vec![0.09, 0.02], vec![0.02, 0.04]];
    let f = [105., 98.];
    let df = 0.93;
    for side in [Call, Put] {
        let b = price(&f, &[1., -1.], &cov, 0., df, side, cfg).unwrap();
        let exact = ql_vol::black76_price(
            f[0],
            f[1],
            (0.09_f64 + 0.04 - 0.04).sqrt(),
            1.,
            df,
            side.is_call(),
        );
        close(b.price, exact, 3e-8);
        let a = price(&f, &[0.3, 0.7], &cov, -3., df, side, cfg).unwrap();
        close(
            a.price,
            if side.is_call() {
                df * (0.3 * 105. + 0.7 * 98. + 3.)
            } else {
                0.
            },
            1e-13,
        );
    }
}

#[test]
fn fixed_legs_cancel_before_the_products_are_rounded() {
    // (10^8 - 1)(10^8 + 1) = 10^16 - 1.
    let result = price(
        &[99_999_999., 1.],
        &[100_000_001., -1e16],
        &[vec![0.; 2], vec![0.; 2]],
        0.,
        1.,
        Put,
        ChoiConfig::default(),
    )
    .unwrap();
    assert_eq!(result.price, 1.);
    assert_eq!(result.forward_deltas, [-100_000_001., 1e16]);
}

#[test]
fn deterministic_offsets_preserve_small_legs_and_the_residual_strike() {
    let cfg = ChoiConfig::default();
    let mut cov = vec![vec![0.; 3]; 3];
    let forwards = [1e16, 1., 1e16];
    let weights = [1., 1., -1.];
    let det = price(&forwards, &weights, &cov, 0., 1., Call, cfg).unwrap();
    assert_eq!(det.price, 1.);
    assert_eq!(det.forward_deltas, weights);
    let wide = price(&[1e300, 1e-100, 1e300], &weights, &cov, 0., 1., Call, cfg).unwrap();
    assert_eq!(wide.price, 1e-100);
    // The two fixed legs cancel. The remaining call must retain its unit strike.
    cov[1][1] = 0.04;
    for kind in [Call, Put] {
        let out = price(&forwards, &weights, &cov, 1., 1., kind, cfg).unwrap();
        let vanilla = ql_vol::black76_price(1., 1., 0.2, 1., 1., kind.is_call());
        close(out.price, vanilla, 1e-14);
    }
}

#[test]
fn deterministic_and_one_factor_have_exact_prices_and_discounted_forward_deltas() {
    let cfg = ChoiConfig::default();
    let cov = [vec![0.04, 0.], vec![0., 0.]];
    let (df, f, k) = (0.95, 110., 105.);
    for side in [Call, Put] {
        // Payoff on -S + 10 at a negative strike = opposite option on +S.
        let v = price(&[f, 10.], &[-1., 1.], &cov, 10. - k, df, side, cfg).unwrap();
        let expected = ql_vol::black76_price(f, k, 0.2, 1., df, !side.is_call());
        close(v.price, expected, 1e-13);
        for i in 0..2 {
            let mut up = [f, 10.];
            let mut down = up;
            up[i] += 1e-4;
            down[i] -= 1e-4;
            close(
                v.forward_deltas[i],
                (price(&up, &[-1., 1.], &cov, 10. - k, df, side, cfg)
                    .unwrap()
                    .price
                    - price(&down, &[-1., 1.], &cov, 10. - k, df, side, cfg)
                        .unwrap()
                        .price)
                    / 2e-4,
                2e-9,
            );
        }
    }
    let det = price(&[40.], &[-1.], &[vec![0.]], -40., df, Call, cfg).unwrap();
    assert_eq!(det.price, 0.);
    assert_eq!(det.forward_deltas, vec![-0.5 * df]);
}

#[test]
fn malformed_markets_and_budget_fail_explicitly() {
    let cfg = ChoiConfig::default();
    let base = |cov: &[Vec<f64>], cfg| price(&[1.; 3], &[1.; 3], cov, 3., 1., Call, cfg);
    assert!(base(&[vec![1.]], cfg).is_err());
    let bad = [
        vec![1., -0.8, -0.8],
        vec![-0.8, 1., -0.8],
        vec![-0.8, -0.8, 1.],
    ];
    assert!(base(&bad, cfg).is_err());
    assert!(price(&[1.; 3], &[1., 0., 1.], &bad, 1., 1., Call, cfg).is_err());
    let cov = [vec![1., 0., 0.], vec![0., 1., 0.], vec![0., 0., 1.]];
    assert!(matches!(
        base(
            &cov,
            ChoiConfig {
                max_nodes: 0,
                ..cfg
            }
        ),
        Err(ChoiError::InvalidInput(_))
    ));
    assert!(
        base(
            &cov,
            ChoiConfig {
                lambda: f64::NAN,
                ..cfg
            }
        )
        .is_err()
    );
}

#[test]
fn deep_otm_raw_price_survives_a_control_variate_overcorrection() {
    let (f, cov, df) = market(548. / 365.);
    let cfg = ChoiConfig {
        lambda: 9.,
        max_nodes: 10_000,
        control_variate: false,
    };
    let raw = price(&f, &[0.25; 4], &cov, 5., df, Put, cfg).unwrap();
    close(raw.price, 3.585_611_794_043_551e-21, 1e-30);
    // A CV correction larger than the tail premium must not turn it negative.
    match price(
        &f,
        &[0.25; 4],
        &cov,
        5.,
        df,
        Put,
        ChoiConfig {
            control_variate: true,
            ..cfg
        },
    ) {
        Ok(v) => assert!(v.price >= 0.0),
        Err(e) => assert_eq!(e, ChoiError::NumericalFailure),
    }
}

#[test]
fn tiny_vol_atm_preserves_gaussian_premium_and_forward_deltas() {
    // At forward ATM the leading premium is the standard deviation of the
    // linearized basket times the normal density at zero. Includes a spread.
    for sigma in [1e-9, 1e-15, 1e-18, 1e-21] {
        let v = sigma * sigma;
        let cov = [vec![v, 0.], vec![0., v]];
        for (weights, strike) in [([0.5_f64, 0.5], 100.), ([1., -0.5], 50.)] {
            let expected =
                100. * sigma * weights[0].hypot(weights[1]) / std::f64::consts::TAU.sqrt();
            for cv in [true, false] {
                for side in [Call, Put] {
                    let cfg = ChoiConfig {
                        control_variate: cv,
                        ..Default::default()
                    };
                    let out = price(&[100.; 2], &weights, &cov, strike, 1., side, cfg).unwrap();
                    close(out.price, expected, expected * 1e-8);
                    for (&d, w) in out.forward_deltas.iter().zip(weights) {
                        close(d, w * if side.is_call() { 0.5 } else { -0.5 }, 1e-8);
                    }
                }
            }
        }
    }
}

#[test]
fn exchange_limit_uses_represented_covariance_increment() {
    let v = 0.04_f64;
    let c = v.next_down();
    let cov = [vec![v, c], vec![c, v]];
    let sd = (2. * (v - c)).sqrt();
    let expected = 100. * sd / std::f64::consts::TAU.sqrt();
    for side in [Call, Put] {
        let res = price(
            &[100.; 2],
            &[1., -1.],
            &cov,
            0.,
            1.,
            side,
            ChoiConfig::default(),
        )
        .unwrap();
        close(res.price, expected, expected * 1e-14);
        assert_eq!(res.integration_nodes, 1);
    }
}

#[test]
fn single_factor_and_exchange_put_deltas_keep_the_exercised_tail() {
    // At a ten-sigma spread, subtracting one from the call delta returns zero.
    let f = 100. * 2f64.exp();
    for sigma in [0.2, 0.1] {
        let v = sigma * sigma;
        let d1 = 2. / sigma + sigma * 0.5;
        let d2 = d1 - sigma;
        for (f2, w2, cov, k) in [
            (1., 1., [vec![v, 0.], vec![0., 0.]], 101.),
            (100., -1., [vec![v / 2., 0.], vec![0., v / 2.]], 0.),
        ] {
            let p = price(
                &[f, f2],
                &[1., w2],
                &cov,
                k,
                0.95,
                Put,
                ChoiConfig::default(),
            )
            .unwrap();
            assert!(p.price > 0.);
            for (d, expected) in p.forward_deltas.iter().zip([
                -0.95 * ql_math::norm_cdf(-d1),
                -0.95 * w2 * ql_math::norm_cdf(-d2),
            ]) {
                close(d / expected, 1., 2e-13);
            }
        }
    }
}

#[test]
fn analytic_basket_preserves_a_weighted_gap_and_extreme_discount() {
    let v = price(
        &[99_999_999.],
        &[100_000_001.],
        &[vec![1e-40]],
        1e16,
        1.,
        Put,
        ChoiConfig::default(),
    )
    .unwrap();
    // (10^8 - 1)(10^8 + 1) = 10^16 - 1 with conditional standard deviation 1e-4.
    assert_eq!(v.price, 1.);
    assert_eq!(v.forward_deltas, [-100_000_001.]);
    let strike = (-8.4f64).exp();
    let v = price(
        &[1.],
        &[1.],
        &[vec![0.04]],
        strike,
        1e200,
        Put,
        ChoiConfig::default(),
    )
    .unwrap();
    let exact = ql_vol::black76_price(1., strike, 0.2, 1., 1e200, false);
    assert!(exact > 0. && v.forward_deltas[0] < 0.);
    close(v.price / exact, 1., 2e-12);
}
