use ql_ad::{Dual, Dual2, ScaledJetCoeff, TapeScope};
use ql_math::{
    normal_inverse_mills_ratio_ad, normal_mills_ratio, normal_mills_ratio_ad,
    scaled_normal_mills_drop as drop,
};

#[test]
fn mills_ratio_does_not_divide_two_independently_rounded_tails() {
    // Gaussian integrals evaluated at 240 decimal digits.
    for (x, expected) in [
        (8., 0.1231319632579323),
        (12., 0.08276628650136918),
        (16., 0.0622586659950262),
    ] {
        assert!((normal_mills_ratio(x) / expected - 1.).abs() < 1e-15);
    }
}

#[test]
fn mills_ratios_preserve_nested_tail_derivatives() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let seed = |x| J::variable(Jet1::variable(Dual2::variable(x, 0)));
    // Independent derivatives of Phi(-x) / phi(x) and phi(-x) / Phi(-x)
    // using the defining Gaussian integral at 90 decimal digits.
    for (x, third, fourth, inv_third) in [
        (0., -2., 3.7599424119465006, 0.11477068205421886),
        (
            2.,
            -0.10083078996723738,
            0.11887685938634235,
            0.03942199386594682,
        ),
        (
            5.,
            -0.006865339855792917,
            0.004705468515665075,
            0.0050878369738874465,
        ),
        (
            40.,
            -2.3291969780294563e-6,
            2.3219678204266103e-7,
            2.314770043891807e-6,
        ),
    ] {
        let a = normal_mills_ratio_ad(seed(x));
        let b = normal_inverse_mills_ratio_ad(seed(-x));
        for (v, target) in [
            (a.dv.v.d2[0][0], third),
            (a.dv.dv.d2[0][0], fourth),
            (b.dv.v.d2[0][0], inv_third),
        ] {
            assert!(
                (v / target - 1.).abs() < 5e-12,
                "x={x} got {v:e}, expected {target:e}"
            );
        }
    }
}

#[test]
fn mills_jets_keep_scaled_slopes_and_curvature_in_both_tails() {
    // Independent high-precision derivatives of M(x) = Phi(-x) / phi(x).
    for (x, seed, slope, curvature) in [
        (-40., 1e-300, -2.733603035876942e49, 1.0941246151097461e-249),
        (-1., 1., -4.477051811703695, 7.954103623407389),
        (0., 1., -1., 1.2533141373155003),
        (1., 1., -0.34432045758120156, 0.31135908483759694),
        (2., 1., -0.15726154142389107, 0.10684614644027236),
        (4., 1., -0.053390468345757315, 0.023090509530531402),
        (8., 1., -0.01494429393654163, 0.0035776117655992585),
        (40., 1., -0.0006238317711771541, 3.113335863440697e-5),
        (1e4, 1., -9.999999700000015e-9, 1.999999880000009e-12),
        (1e12, 1., -1e-24, 2e-36),
        (1e200, 1e300, -1e-100, 2.),
    ] {
        let first = normal_mills_ratio_ad(Dual { val: x, d: [seed] });
        let second = normal_mills_ratio_ad(Dual2 {
            val: x,
            d1: [seed],
            d2: [[0.]],
        });
        let _guard = TapeScope::guard_with_hessian();
        let v = TapeScope::with_active(|t| t.input(0.));
        let y = normal_mills_ratio_ad(v * seed + x);
        let (value, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&y, &[v]));
        for actual in [value, first.val, second.val, normal_mills_ratio_ad(x)] {
            assert_eq!(actual, normal_mills_ratio(x));
        }
        for actual in [first.d[0], second.d1[0], g[0]] {
            assert!(
                (actual / slope - 1.).abs() < 3e-14,
                "x={x} slope={actual:e}"
            );
        }
        for actual in [second.d2[0][0], h[0][0]] {
            assert!(
                (actual / curvature - 1.).abs() < 3e-14,
                "x={x} curvature={actual:e}"
            );
        }
    }
}

#[test]
fn inverse_mills_jets_keep_scaled_curvature_and_cross_tail_transitions() {
    // H = Phi' / Phi from 240-digit Gaussian integrals and tail expansions.
    #[rustfmt::skip]
    let cases = [
        (-1e200, 1e300, 1e200, -1e300, 2.),
        (-1e12, 1., 1e12, -1., 2e-36),
        (-1e4, 1., 10000.000099999997, -0.9999999900000006, 1.99999976000003e-12),
        (-40.0, 1., 40.02496884720726, -0.9993773316214086, 3.101744039648625e-05),
        (-8.0, 1., 8.121368112236112, -0.9856751165566591, 0.0032918765663441357),
        (-4.0, 1., 4.225607144489471, -0.9533271616025774, 0.017856339307658425),
        (-2.0, 1., 2.373215532822841, -0.8857208995859187, 0.059355861291565816),
        (0.0, 1., 0.7978845608028654, -std::f64::consts::FRAC_2_PI, 0.21801361414499015),
        (2.0, 1., 0.055247862678989956, -0.11354805168857644, 0.1843948150324776),
        (37.0, 1e150, 2.1200065515246056e-298, -7.844024240641041e-147, 290016.89624856604),
        (40.0, 1e200, 0.0, -5.853081003353212e-147, 2.3397691310904467e55),
    ];
    for (x, seed, value, slope, curvature) in cases {
        let _guard = TapeScope::guard_with_hessian();
        let v = TapeScope::with_active(|t| t.input(0.));
        let y = normal_inverse_mills_ratio_ad(v * seed + x);
        let (p, g, h) = TapeScope::with_active(|t| t.value_grad_and_hessian(&y, &[v]));
        for (actual, expected) in [(p, value), (g[0], slope), (h[0][0], curvature)] {
            assert!(
                actual == expected || (actual / expected - 1.).abs() < 4e-14,
                "x={x} got={actual:e} expected={expected:e}"
            );
        }
        for z in [x.next_down(), x, x.next_up()] {
            let arg = Dual2 {
                val: z,
                d1: [seed],
                d2: [[0.]],
            };
            let y = normal_inverse_mills_ratio_ad(arg);
            assert_eq!(y.val, normal_inverse_mills_ratio_ad(z));
            for (actual, expected) in [(y.val, value), (y.d1[0], slope), (y.d2[0][0], curvature)] {
                assert!(
                    actual == expected || (actual / expected - 1.).abs() < 5e-13,
                    "z={z} got={actual:e} expected={expected:e}"
                );
            }
        }
    }
}

#[test]
fn tail_difference_keeps_both_endpoint_derivatives_at_coincidence() {
    use ql_math::normal_mills_tail_slope;
    // At x=y=z integrate t, -t²/2 and t³/6 against exp(-zt-t²/2)
    // for the value, either gradient and the mixed second derivative.
    // Off the diagonal differentiate the erfc quotient at 70 digits.
    for (x, y, expected) in [
        (
            4.,
            4.,
            [
                0.053390468345757315,
                -0.011545254765265701,
                0.002403149761564839,
            ],
        ),
        (
            40.,
            40.,
            [
                6.238317711771541e-4,
                -1.5566679317203485e-5,
                3.8819949633824267e-7,
            ],
        ),
        (
            8.,
            12.,
            [
                0.01009141918914078,
                -0.0012132186868502124,
                9.787609636437145e-5,
            ],
        ),
    ] {
        let a = Dual2::<2>::variable(x, 0);
        let b = Dual2::<2>::variable(y, 1);
        for value in [normal_mills_tail_slope(a, b), normal_mills_tail_slope(b, a)] {
            for (v, want) in [value.val, value.d1[0], value.d2[0][1]]
                .into_iter()
                .zip(expected)
            {
                assert!((v / want - 1.).abs() < 5e-14, "{v:e} vs {want:e}");
            }
        }
    }
    assert!(normal_mills_tail_slope(3., 8.).is_nan());
}

#[test]
fn scaled_mills_intervals_from_center_to_unrepresentable_endpoints() {
    // M(x)−M(x+h) via 150-digit Gaussian integrals, including widths
    // below a floating-point increment at the lower endpoint.
    for (x, h, want) in [
        (0., 1e-20, 1e-20),
        (1.2, 0.03, 0.00855793686142823),
        (3.34, 0.1085, 0.00765333731438805),
        (3.99, 0.125, 0.00652585171949279),
        (3.99, 1e-5, 5.36219801472037e-07),
        (4., 1e-25, 5.339046834575732e-27),
        (8., 1e-25, 1.494429393654163e-27),
        (39.9, 0.2, 0.000124767130639243),
        (40., 1e-300, 6.238317711771541e-304),
        (200., 0.1, 2.498563335429816e-06),
    ] {
        let v = drop(x, h).to_f64();
        assert!((v / want - 1.).abs() < 8e-14, "{x} {h} {v} {want}");
    }
    let huge = 2_f64.powi(1023);
    // M(x)~1/x; x+h overflows and the relative correction is below 2^-2000.
    assert_eq!(drop(huge, huge).scale_exp2(1024).to_f64(), 1.);
    let tiny = f64::from_bits(1);
    assert_eq!(
        (drop(huge, tiny) / ScaledJetCoeff::from_f64(tiny))
            .scale_exp2(2046)
            .to_f64(),
        1.
    );
    assert_eq!(drop(1., 0.).to_f64(), 0.);
    assert_eq!(drop(f64::INFINITY, 1.).to_f64(), 0.);
    assert_eq!(drop(0., f64::INFINITY).to_f64(), normal_mills_ratio(0.));
    assert!(drop(-1., 1.).to_f64().is_nan());
}
