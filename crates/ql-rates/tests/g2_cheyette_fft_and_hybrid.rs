use ql_rates::{
    CheyetteCirSmileSpec, G2BermudanFftSpec, try_price_cheyette_cir_smile,
    try_price_g2_bermudan_fft,
};

#[test]
fn bermudan_fft_fixture_is_finite_and_nonnegative() {
    let s = G2BermudanFftSpec {
        forward: 0.03,
        strike: 0.03,
        maturity: 5.0,
        exercise_times: vec![1.0, 2.0, 3.0],
        mean_reversion_a: 0.1,
        mean_reversion_b: 0.2,
        sigma_a: 0.01,
        sigma_b: 0.015,
        correlation: 0.3,
        grid_size: 32,
        grid_width: 8.0,
        discount: 0.9,
    };
    let r = try_price_g2_bermudan_fft(&s).unwrap();
    assert!(r.price.is_finite() && r.price >= 0.0);
    assert_eq!(r.exercise_probability.len(), 3);
}

#[test]
fn cheyette_cir_smile_has_positive_gamma() {
    let s = CheyetteCirSmileSpec {
        forward: 0.03,
        strike: 0.03,
        maturity: 2.0,
        rate_vol: 0.01,
        variance_mean_reversion: 0.3,
        variance_long_run: 0.02,
        variance_vol_of_vol: 0.2,
        correlation: -0.25,
    };
    let r = try_price_cheyette_cir_smile(&s).unwrap();
    assert!(r.price.is_finite() && r.gamma > 0.0);
}

#[test]
fn invalid_g2_grid_is_rejected() {
    let s = G2BermudanFftSpec {
        forward: 0.03,
        strike: 0.03,
        maturity: 5.0,
        exercise_times: vec![1.0],
        mean_reversion_a: 0.1,
        mean_reversion_b: 0.2,
        sigma_a: 0.01,
        sigma_b: 0.015,
        correlation: 0.3,
        grid_size: 2,
        grid_width: 8.0,
        discount: 0.9,
    };
    assert!(try_price_g2_bermudan_fft(&s).is_err());
}
