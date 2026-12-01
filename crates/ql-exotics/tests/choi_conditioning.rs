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
