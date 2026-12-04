use ql_ad::Dual2;
use ql_vol::AbcdFunction;

fn relative(got: f64, want: f64) {
    assert!(
        (got - want).abs() <= 2e-13 * want.abs(),
        "{got:e} != {want:e}"
    );
}

#[test]
fn positive_nearly_cancelled_volatilities_and_integrals() {
    // Decimal arithmetic on the exact f64 inputs, using exponential moments.
    for (c, diag, cross) in [
        (1.0, 0.00017344945243830297, 0.0006897819804862832),
        (1e-3, 2.082955250803665e-10, 1.1452135446753442e-9),
        (1e-6, 2.0958579406155207e-16, 1.1508352056201644e-15),
        (1e-8, 3.5833334704727346e-20, 1.6708333692155376e-19),
        (1e-11, 2.5125212480631787e-21, 2.550115001146911e-21),
    ] {
        let q = AbcdFunction::new(-0.2 + 1e-10, 0., c, 0.2).unwrap();
        relative(q.variance(0., 0.25, 0.25).unwrap(), diag);
        relative(q.covariance(0., 0.9, 0.25, 1.).unwrap(), cross);
        relative(q.volatility(0., 0.25, 0.25).unwrap(), (diag / 0.25).sqrt());
    }
    let q = AbcdFunction::new(-1., 0., 7.5, 1.0000000001).unwrap();
    relative(
        q.covariance(
            1. - 2.0_f64.powi(-25),
            1. - 2.0_f64.powi(-26),
            1.,
            1. + 2.0_f64.powi(-25),
        )
        .unwrap(),
        9.93449265275602e-22,
    );
    let far = AbcdFunction::new(1e-10, 1., 1e-8, 0.).unwrap();
    relative(
        far.covariance(0., 0.0625, 0.0625, 1e8).unwrap(),
        71851.45355378387,
    );
    let steep = AbcdFunction::new(-1e200, -1e190, 1e200, 1.00000000001e200).unwrap();
    relative(steep.eval(1e-203) / steep.d, 0.0009995001766150244);
    let q = AbcdFunction::new(-1., -1e-6, 1e-6, 1.000000000001).unwrap();
    relative(q.eval(0.75), 1.2813387599573804e-12);
    relative(
        q.definite_integral(0.0625, 1.0).unwrap(),
        1.104209237526408e-12,
    );
    relative(q.primitive(1.0, 1.0, 1.5), 1.8419067594363947e-24);
}

#[test]
fn small_covariance_parameter_and_time_jets_preserve_endpoint_risk() {
    type D = Dual2<8>;
    let p = [-1.0, 0.0, 1e-12, 1.00000000001, 0.0625, 0.8125, 1.125, 2.25];
    let [a, b, c, d, lo, hi, t, s] = std::array::from_fn(|i| D::variable(p[i], i));
    let f = AbcdFunction::new(a, b, c, d).unwrap();
    let v = f.covariance(lo, hi, t, s).unwrap();
    relative(v.val, 9.471974052492237e-23);
    for (x, y) in v.d1.into_iter().zip([
        1.687500124108343e-11,
        2.0689454676349168e-11,
        2.0689454676349168e-11,
        1.687500124110412e-11,
        -1.3482423798710359e-22,
        1.1794923674602017e-22,
        8.859375620545407e-24,
        8.015625620538024e-24,
    ]) {
        relative(x, y);
    }
    for (i, j, y) in [
        (0, 2, 1.8749999999744824),
        (1, 2, 1.939453124963313),
        (2, 2, 1.939453124963313),
        (3, 4, -2.3250001654804462e-11),
        (1, 5, 1.8398438947933672e-11),
        (5, 5, -2.1750001654787938e-23),
        (4, 6, -1.2187500827388367e-23),
        (6, 7, 7.49999999998125e-25),
    ] {
        relative(v.d2[i][j], y);
    }
    let at = D::variable(lo.val, 5);
    let slice = f.covariance(lo, at, t, s).unwrap();
    let local = f.instantaneous_covariance(lo, t, s);
    assert_eq!(slice.val, 0.0);
    relative(slice.d1[4], -local.val);
    relative(slice.d1[5], local.val);
    relative(slice.d2[5][6], local.d1[6]);
}
