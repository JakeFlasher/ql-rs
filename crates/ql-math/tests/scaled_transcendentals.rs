use ql_ad::ScaledJetCoeff as W;
use ql_math::scaled_math::{crr_probability, scaled_exp, scaled_exp_m1, scaled_ln, scaled_ln_1p};

#[test]
fn normal_tail_keeps_the_low_probability_limb_on_both_branches() {
    use ql_math::scaled_math::scaled_normal_tail;
    // Normalized erfc(x/sqrt(2))/2 at 100 decimal digits.
    for (x, hi, lo, e) in [
        (0.125, 0.9005235503397742, 5.482898392018108e-17, -1),
        (2.5, 0.7948371616993453, 3.8740010082060615e-17, -7),
        (3.99999, 0.5189235533765666, 2.4722862729677722e-17, -14),
        (4., 0.5189016261938368, -5.035115482073807e-17, -14),
        (6., 0.5296702087593212, 2.6941293431357083e-17, -29),
        (10., 0.5757398164110171, 4.650085305231398e-17, -76),
        (24., 0.7529488457123431, 4.461120575155377e-17, -421),
        (39., 0.5816907052688627, -9.985419587461679e-18, -1103),
        (50.5, 0.6592791152012968, 5.35639881419966e-17, -1846),
    ] {
        let (q, _) = scaled_normal_tail(W::from_f64(x));
        let error = (q.scale_exp2(-e) - W::from_dd_exp2(hi, lo, 0)).to_f64();
        assert!(error.abs() < 3e-27, "x={x} error={error:e}");
    }
}

#[test]
fn crr_small_jump_keeps_the_zero_carry_jet_and_both_endpoints() {
    use ql_ad::Dual2;
    for h in [1e-20_f64, 5e-15, 1e-10, 1e-6, 0.05] {
        let mut previous = 0.;
        for i in -128..=128 {
            let p = crr_probability(h * (i as f64 / 128.), h);
            assert!((previous..=1.).contains(&p));
            previous = p;
        }
        assert_eq!(crr_probability(-h, h), 0.);
        assert_eq!(previous, 1.);
        // At zero carry p=1/(1+exp(h)), and dp/dc=exp(c)/(2 sinh(h)).
        let p = crr_probability(Dual2::<2>::variable(0., 0), Dual2::variable(h, 1));
        let q = 1. / (1. + (-h).exp());
        let pc = 0.5 / h.sinh();
        let ph = -p.val * q;
        for (got, target) in [
            (p.d1[0], pc),
            (p.d1[1], ph),
            (p.d2[0][0], pc),
            (p.d2[1][1], -ph * (h * 0.5).tanh()),
            (p.d2[0][1], -pc / h.tanh()),
        ] {
            assert!((got / target - 1.).abs() < 1e-13, "{h} {got} {target}");
        }
    }
}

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

#[test]
fn scaled_square_roots_keep_low_bits_and_normalize_before_halving_exponents() {
    use ql_math::scaled_math::scaled_sqrt;
    for x in [
        W::from_f64(1.25),
        W::from_dd_exp2(1., -1e-24, 0),
        W::from_f64(2.),
    ] {
        for k in [-12001, -12000, 0, 12000, 12001] {
            let v = x.scale_exp2(k);
            let root = scaled_sqrt(v);
            assert!(((root * root - v) / v).to_f64().abs() < 5e-32);
        }
    }
    let one = W::from_f64(1.);
    assert_eq!(scaled_sqrt(one).to_f64(), 1.);
    assert!(scaled_sqrt(-one).to_f64().is_nan());
    assert_eq!(scaled_sqrt(W::ZERO), W::ZERO);
    let min = W {
        hi: 0.5,
        lo: 0.,
        exp2: i64::MIN,
    };
    assert_eq!(scaled_sqrt(min).exp2, i64::MIN / 2);
}

#[test]
fn euclidean_norm_retains_radial_and_transverse_risk() {
    use ql_ad::Dual2;
    use ql_math::scaled_math::hypot;
    for scale in [1e-200, 1., 1e200] {
        let d = Dual2::<2>::variable;
        let r = hypot(d(3. * scale, 0), d(4. * scale, 1));
        assert!((r.val / scale - 5.).abs() < 1e-14);
        for (i, u) in [0.6, 0.8].into_iter().enumerate() {
            assert!((r.d1[i] - u).abs() < 2e-15);
            assert!((r.d2[i][i] * scale - (1. - u * u) / 5.).abs() < 2e-15);
            assert!((r.d2[i][1 - i] * scale + 0.096).abs() < 2e-15);
        }
    }
}

#[test]
fn log_ratio_preserves_wings_and_diagonal_curvature_in_disparate_units() {
    use ql_ad::Dual2;
    use ql_math::scaled_math::log_ratio;
    let x = 100_f64;
    let ys = [x, x.next_up(), x.next_up().next_up()].map(|k| log_ratio(k, 220.));
    assert!(ys[0] < ys[1] && ys[1] < ys[2], "{ys:?}");
    let d = Dual2::<2>::variable;
    for (a, b) in [
        (1e-300 * 7.98_f64.exp(), 1e-300),
        (1e-240, 1e280),
        (1e300, 1e-300),
        (1e200_f64.next_up(), 1e200),
    ] {
        let r = log_ratio(d(0., 0) * a + a, d(0., 1) * b + b);
        assert_eq!(r.d1, [1., -1.]);
        assert_eq!(r.d2, [[-1., 0.], [0., 1.]]);
        assert!(r.val.is_finite());
        if a < 1e-290 {
            assert!((r.val - 7.98).abs() < 2e-15);
        }
    }
}
