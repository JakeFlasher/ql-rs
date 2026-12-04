use ql_ad::ScaledJetCoeff as W;
#[test]
fn scaled_coupon_products_and_cell_differences_retain_both_limbs() {
    let a = W::from_f64(1.);
    let x = W::from_f64(2f64.powi(-55));
    assert_eq!(((a + x) * (a - x) - a).to_f64(), -2f64.powi(-110));
    let wage = (a + x).scale_exp2(2000);
    assert_eq!(((wage / 2.) * a.scale_exp2(-1999) - a).to_f64(), x.to_f64());
    assert_eq!((a + W::from_f64(0.5).scale_exp2(-1100)), a);
    assert!((W::ZERO * W::from_f64(f64::INFINITY)).to_f64().is_nan());
    assert_eq!((a / f64::NEG_INFINITY).to_f64(), 0.);
}

#[test]
fn from_log_product_retains_full_mantissa_for_large_logs_and_non_unit_factors() {
    let inv_sqrt_tau = 1. / std::f64::consts::TAU.sqrt();
    let got_neg = W::from_log_product(inv_sqrt_tau, -50_000.0)
        .scale_exp2(72_136)
        .to_f64();
    let want_neg = f64::from_bits(0x3fee_51f8_cbac_deb5); // 9.47506330302494093e-1
    assert!(
        (got_neg.to_bits() as i64 - want_neg.to_bits() as i64).abs() <= 1,
        "got {got_neg:.17e} ({:#x}), want {want_neg:.17e} ({:#x})",
        got_neg.to_bits(),
        want_neg.to_bits()
    );

    let got_pos = W::from_log_product(3.0, 900_000.0)
        .scale_exp2(-1_298_428)
        .to_f64();
    let want_pos = f64::from_bits(0x3fe1_68b5_1fc4_b82c); // 5.44031679198956564e-1
    assert!(
        (got_pos.to_bits() as i64 - want_pos.to_bits() as i64).abs() <= 1,
        "got {got_pos:.17e} ({:#x}), want {want_pos:.17e} ({:#x})",
        got_pos.to_bits(),
        want_pos.to_bits()
    );

    for factor in [
        inv_sqrt_tau,
        -inv_sqrt_tau,
        3.0,
        -3.0,
        1.0,
        -1.0,
        0.0,
        f64::from_bits(1),
        1e300,
    ] {
        assert_eq!(W::from_log_product(factor, 0.0), W::from_f64(factor));
    }
    assert!(W::from_log_product(0.0, f64::NAN).to_f64().is_nan());
    assert!(W::from_log_product(f64::NAN, 0.0).to_f64().is_nan());
    assert!(
        W::from_log_product(f64::INFINITY, f64::NEG_INFINITY)
            .to_f64()
            .is_nan()
    );
    assert_eq!(
        W::from_log_product(f64::NEG_INFINITY, -50_000.0).to_f64(),
        f64::NEG_INFINITY
    );
}
