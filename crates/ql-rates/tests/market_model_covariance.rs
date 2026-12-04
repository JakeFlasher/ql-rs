mod common;
use common::near;
use ql_ad::{Dual2, Real};
use ql_math::quadrature::gauss_legendre;
use ql_rates::{MarketModelError as E, TenorCovariance as Cov};
use ql_vol::AbcdFunction;

const R: [f64; 3] = [0.25, 0.75, 1.25];
const ENDS: [f64; 3] = [0.125, 0.50, 1.25];
const CORR: [f64; 27] = [
    1., 0.3, -0.2, 0.3, 1., 0.4, -0.2, 0.4, 1., 1., -0.1, 0.2, -0.1, 1., -0.45, 0.2, -0.45, 1., 0.,
    0., 0., 0., 1., 0.35, 0., 0.35, 1.,
];

fn quadrature<T: Real>(start: f64, end: f64, vol: impl Fn(usize, f64) -> T) -> [T; 9] {
    let rule = gauss_legendre(16);
    let mut c = [T::zero(); 9];
    // Integrate the instantaneous model on an independent union event grid.
    for edges in [0., 0.125, 0.25, 0.5, 0.75, 1.25].windows(2) {
        let (lo, hi) = (start.max(edges[0]), end.min(edges[1]));
        if hi <= lo {
            continue;
        }
        let (m, h) = (0.5 * (lo + hi), 0.5 * (hi - lo));
        let b = ENDS.partition_point(|t| *t < m);
        for (&x, &w) in rule.nodes().iter().zip(rule.weights()) {
            let time = m + h * x;
            for (i, &ti) in R.iter().enumerate() {
                for (j, &tj) in R.iter().enumerate() {
                    if time < ti.min(tj) {
                        c[3 * i + j] += vol(i, ti - time)
                            * vol(j, tj - time)
                            * (CORR[9 * b + 3 * i + j] * w * h);
                    }
                }
            }
        }
    }
    c
}

#[test]
fn flat_steps_split_correlations_and_fixings() {
    let levels = [0.2, 0.38, 0.16];
    let cv = Cov::flat(&R, &levels, &ENDS, &CORR).unwrap();
    for (lo, hi) in [
        (0.01, 2.0),
        (0.125, 0.75),
        (0.49, 0.52),
        (0.75, 1.25),
        (1.3, 2.7),
        (1., 1.),
    ] {
        let c = cv.integrated_covariance(lo, hi).unwrap();
        let wanted = quadrature(lo, hi, |i, _| levels[i]);
        for (&x, y) in c.iter().zip(wanted) {
            near(x, y, 9e-16);
        }
        let root = cv.factor_root(lo, hi, 3).unwrap();
        for i in 0..3 {
            for j in 0..3 {
                near(
                    (0..3).map(|k| root[3 * i + k] * root[3 * j + k]).sum(),
                    c[3 * i + j],
                    7e-15,
                );
            }
        }
    }
    // Squaring this annual level overflows; integrated variance is finite.
    let cv = Cov::flat(&[1.], &[1e200], &[1.], &[1.]).unwrap();
    near(
        cv.integrated_covariance(0., 1e-208).unwrap()[0] / 1e192,
        1.,
        4e-16,
    );
}

#[test]
fn abcd_quote_and_mixed_risk_match_integration_of_instantaneous_loadings() {
    type D = Dual2<2>;
    let a = D::from_value(-0.06);
    let b = D::variable(0.17, 0);
    let c = D::variable(0.54, 1);
    let d = D::from_value(0.17);
    let shape = AbcdFunction::new(a, b, c, d).unwrap();
    let scales = [1.15, 0.92, 1.25];
    let model = Cov::abcd(
        &R,
        shape,
        &scales.map(D::from_value),
        &ENDS,
        &CORR.map(D::from_value),
    )
    .unwrap();
    for (lo, hi) in [(0., 1.4), (0.125, 0.75), (0.749, 0.751)] {
        let values = model.integrated_covariance(lo, hi).unwrap();
        let oracle = quadrature(lo, hi, |i, u| {
            ((a + b * u) * (-c * u).exp() + d) * scales[i]
        });
        for (x, y) in values.iter().zip(oracle) {
            near(x.val, y.val, 5e-14);
            for j in 0..2 {
                near(x.d1[j], y.d1[j], 9e-14);
                for k in 0..2 {
                    near(x.d2[j][k], y.d2[j][k], 1e-12);
                }
            }
        }
    }
}

#[test]
fn zero_primal_volatility_and_correlation_still_carry_quote_risk() {
    type D = Dual2<2>;
    let v = D::variable(0., 0);
    let rho = D::variable(0., 1);
    let one = D::from_value(1.);
    let cv = Cov::flat(
        &[0.5, 0.75],
        &[v, D::from_value(0.2)],
        &[1.],
        &[one, rho, rho, one],
    )
    .unwrap();
    let c = cv.integrated_covariance(0.25, 1.0).unwrap();
    assert_eq!(c[0].val, 0.);
    near(c[0].d2[0][0], 0.5, 2e-16);
    assert_eq!(c[1].d1, [0., 0.]);
    near(c[1].d2[0][1], 0.05, 2e-16);
    assert_eq!(c[1].d2, c[2].d2);
}

#[test]
fn invalid_correlations_shapes_and_live_extrapolations_fail() {
    let v = [0.1; 3];
    for m in [
        [1., 0.9, 0.9, 0.9, 1., -0.9, 0.9, -0.9, 1.],
        [0., 0., 0., 0., 1., 0., 0., 0., 1.],
        [1., 0.1, 0., 0.4, 1., 0., 0., 0., 1.],
        [0.999, 0., 0., 0., 1., 0., 0., 0., 1.],
    ] {
        assert_eq!(Cov::flat(&R, &v, &[1.3], &m).unwrap_err(), E::Domain);
    }
    assert_eq!(Cov::flat(&R, &v, &ENDS, &CORR[..9]).unwrap_err(), E::Shape);
    let bad = AbcdFunction {
        c: -0.25,
        ..Default::default()
    };
    assert_eq!(Cov::abcd(&R, bad, &v, &ENDS, &CORR).unwrap_err(), E::Domain);
    let cv = Cov::flat(&R, &v, &ENDS[..2], &CORR[..18]).unwrap();
    assert_eq!(cv.integrated_covariance(0., 0.51), Err(E::Domain));
    assert_eq!(cv.integrated_covariance(0.6, 0.5), Err(E::Domain));
    assert_eq!(cv.integrated_covariance(1.25, 9.).unwrap(), vec![0.; 9]);
}
