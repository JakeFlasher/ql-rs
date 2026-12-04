use ql_ad::ScaledJetCoeff as W;
use ql_math::scaled_math::{scaled_exp, scaled_exp_m1, scaled_ln, scaled_ln_1p};

#[test]
fn the_low_log_and_exp_limbs_recover_cash_below_an_ordinary_quote_ulp() {
    // 100-decimal references on the exact binary inputs (rounded high + residual).
    for (x, lh, ll, eh, el) in [
        (
            0.2145724552370063,
            0x3fc8e1d75840bdc0,
            0xbc6995895d07cd70,
            0x3fcea26d9b597263,
            0xbc314d0e0d568fee,
        ),
        (
            -0.24,
            0xbfd1905f8f46d038,
            0x3c7b7e4997d4fbca,
            0xbfcb4fc73b4c615e,
            0x3c4b78865c1e7f35,
        ),
        (
            1.1216522901109924,
            0x3fe811fb9971b3e8,
            0x3c8919f9b6ab2250,
            0x40008f337c03c389,
            0xbca1048fe02f323d,
        ),
        (
            3.840533008849232,
            0x3ff93b7e662c1d74,
            0xbc9f13bc7f0dbd84,
            0x4046c66f8f58d2cb,
            0xbce38d3502fed6c2,
        ),
        (
            0.043707351621612704,
            0x3fa5e72598eea46d,
            0x3c4a00c48e118d67,
            0x3fa6dfd9822ff56a,
            0xbc18cbd924937186,
        ),
    ] {
        let x = W::from_f64(x);
        for (z, h, l) in [(scaled_ln_1p(x), lh, ll), (scaled_exp_m1(x), eh, el)] {
            let target = W::from_f64(f64::from_bits(h)) + W::from_f64(f64::from_bits(l));
            assert!((z - target).to_f64().abs() < 4e-30 * target.to_f64().abs());
        }
    }
}
#[test]
fn range_is_reduced_before_converting_the_coefficient_to_a_cash_mark() {
    let tiny = W::from_f64(0.75).scale_exp2(-1600);
    assert_eq!(scaled_ln_1p(tiny).scale_exp2(1600).to_f64(), 0.75);
    assert_eq!(scaled_exp_m1(tiny).scale_exp2(1600).to_f64(), 0.75);
    let x = W::from_f64(0.75).scale_exp2(2000);
    assert!(((scaled_exp(scaled_ln(x)) - x) / x).to_f64().abs() < 2e-28);
    // Adjacent binary exponents are different even when i64->f64 maps them to one.
    let x = W::from_f64(0.75).scale_exp2(i64::MAX - 2);
    assert!(
        ((scaled_ln(x) - scaled_ln(x.scale_exp2(-1))).to_f64() - std::f64::consts::LN_2).abs()
            < 2e-12
    );
    assert_eq!(scaled_ln_1p(W::from_f64(-1.)).hi, f64::NEG_INFINITY);
    assert!(scaled_ln(W::from_f64(-3.)).hi.is_nan());
}
