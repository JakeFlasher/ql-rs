use ql_ad::ScaledJetCoeff;
use ql_math::scaled_normal_mills_drop as drop;

#[test]
fn scaled_mills_intervals_from_center_to_unrepresentable_endpoints() {
    // M(x)−M(x+h) via 150-digit Gaussian integrals, including widths
    // below a floating-point increment at the lower endpoint.
    for (x, h, want) in [
        (0., 1e-20, 1e-20),
        (1.2, 0.03, 0.00855793686142823),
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
    assert_eq!(
        drop(0., f64::INFINITY).to_f64(),
        ql_math::normal_mills_ratio(0.)
    );
    assert!(drop(-1., 1.).to_f64().is_nan());
}
