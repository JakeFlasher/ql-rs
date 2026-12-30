use ql_exotics::{ChoiConfig, ChoiError, try_price_choi_basket};
use ql_instruments::OptionType::Call;

#[test]
fn one_ulp_variance_increment_is_not_a_singular_covariance() {
    let next = 1.0 + f64::EPSILON;
    let price = |a, b, c| {
        try_price_choi_basket(
            &[100.0; 2],
            &[0.5; 2],
            &[vec![a, b], vec![b, c]],
            100.0,
            1.0,
            Call,
            ChoiConfig::default(),
        )
    };
    // The variance between two fixings is one ulp, though sqrt(next) == 1.
    let black = ql_vol::black76_price(100.0, 100.0, 1.0, 1.0, 1.0, true);
    for (a, c) in [(1.0, next), (next, 1.0)] {
        let got = price(a, 1.0, c).unwrap();
        assert!((got.price - black).abs() < 1e-12);
    }
    assert_eq!(price(1.0, 1.0, 1.0), Err(ChoiError::Factorization));
    assert_eq!(price(9.0, 3.0, 1.0), Err(ChoiError::Factorization));
    assert!(price(1.0, next, 1.0).is_err());
}

#[test]
fn exchange_limit_requires_a_positive_semidefinite_covariance() {
    use ql_exotics::{ChoiConfig, try_price_choi_basket};
    use ql_instruments::OptionType::Call;
    let price = |c| {
        try_price_choi_basket(
            &[100., 100.],
            &[1., -1.],
            &[vec![9., c], vec![c, 1.]],
            0.,
            1.,
            Call,
            ChoiConfig::default(),
        )
    };
    assert!(price(3.).is_ok());
    assert!(price(3.0_f64.next_up()).is_err());
}

#[test]
fn exposure_units_can_be_larger_or_smaller_than_the_discounted_cash() {
    for w in [1e-308, 1e-200, 1e200, 1e308] {
        for variance in [0., 0.04] {
            let r = try_price_choi_basket(
                &[w],
                &[w],
                &[vec![variance]],
                0.,
                1. / w,
                Call,
                ChoiConfig::default(),
            )
            .unwrap();
            assert!((r.price / w - 1.).abs() < 1e-14);
            assert!((r.forward_deltas[0] - 1.).abs() < 1e-14);
        }
    }
}

#[test]
fn tail_deltas_use_the_exercised_probability_and_keep_coarse_quadrature_error() {
    use ql_instruments::OptionType::Put;
    let price = |lambda, control_variate| {
        try_price_choi_basket(
            &[1.; 2],
            &[0.5; 2],
            &[vec![0.04, 0.], vec![0., 0.04]],
            0.1,
            1.,
            Put,
            ChoiConfig {
                lambda,
                control_variate,
                ..Default::default()
            },
        )
    };
    // Independent one-dimensional quadrature over the first stock X. With
    // H=(0.2-X)+, the put is half a Black put on stock two at strike H,
    // and delta one is -E[X * Pr(stock two < H | X)] / 2.
    for cv in [false, true] {
        let v = price(80., cv).unwrap();
        assert!((v.price / 3.1540134118600476e-62 - 1.).abs() < 1e-10);
        for d in v.forward_deltas {
            assert!((d / -1.815799047137066e-60 - 1.).abs() < 1e-11);
        }
    }
    // With only the central residual node, both multipliers are exp(-0.01).
    let coarse = price(0.1, false).unwrap();
    assert_eq!(coarse.integration_nodes, 1);
    assert!((coarse.price / 5.727282358096135e-62 - 1.).abs() < 1e-10);
    for d in coarse.forward_deltas {
        assert!((d - 0.5 * (-0.01f64).exp_m1()).abs() < 1e-15);
    }
    assert_eq!(price(0.1, true), Err(ChoiError::NumericalFailure));
}
