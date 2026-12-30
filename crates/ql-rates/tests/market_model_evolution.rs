mod common;
use common::near;
use ql_ad::Dual2;
use ql_rates::{
    ForwardDynamics::{DisplacedLognormal, Normal},
    ForwardScheme::{Euler, PredictorCorrector},
    ForwardStep, MarketModelError,
};

#[test]
fn forward_steps_match_dense_bond_measure_dynamics() {
    // Unequal accruals, negative rates and signs of correlation; independent
    // O(n² k) reference uses C_ij directly, not the factor accumulation.
    let tau = [0.31, 0.5, 0.75, 0.26];
    let f = [-0.0075, 0.021, 0.039, -0.00225];
    let d = [0.035, 0.040, 0.027, 0.020];
    let z = [-0.4, 1.1, 0.8, -0.33];
    let n = f.len();
    for normal in [true, false] {
        let dynamics = if normal {
            Normal
        } else {
            DisplacedLognormal(d.to_vec())
        };
        for k in [1, 2, n] {
            let root: Vec<_> = (0..n * k)
                .map(|p| {
                    let pattern = ((p / k * 3 + p % k * 5) % 9) as f64 - 3.0;
                    pattern * if normal { 0.003 } else { 0.07 }
                })
                .collect();
            let covariance = |i: usize, j: usize| {
                (0..k)
                    .map(|l| root[i * k + l] * root[j * k + l])
                    .sum::<f64>()
            };
            for alive in 0..n {
                for b in alive..=n {
                    let step =
                        ForwardStep::new(&tau, dynamics.clone(), k, &root, alive, b).unwrap();
                    let drift = |i: usize, state: &[f64]| -> f64 {
                        let j0 = (i + 1).min(b);
                        let j1 = (i + 1).max(b);
                        let s: f64 = (j0..j1)
                            .map(|j| {
                                let h = if normal { 1.0 } else { state[j] + d[j] };
                                covariance(i, j) * h / (1.0 / tau[j] + state[j])
                            })
                            .sum();
                        if b > i + 1 { -s } else { s }
                    };
                    let dr = step.drifts(&f).unwrap();
                    let mut predictor = f;
                    let update = |i: usize, mu: f64| {
                        let shock: f64 = (0..k).map(|l| root[i * k + l] * z[l]).sum();
                        if normal {
                            f[i] + mu + shock
                        } else {
                            (f[i] + d[i]) * (mu + shock - covariance(i, i) * 0.5).exp() - d[i]
                        }
                    };
                    for i in alive..n {
                        near(dr[i], drift(i, &f), 1e-15);
                        predictor[i] = update(i, drift(i, &f));
                    }
                    assert!(dr[..alive].iter().all(|&x| x == 0.0));
                    for scheme in [Euler, PredictorCorrector] {
                        let actual = step.advance(&f, &z[..k], scheme).unwrap();
                        assert_eq!(actual[..alive], f[..alive]);
                        for i in alive..n {
                            let expected = if scheme == Euler {
                                predictor[i]
                            } else {
                                update(i, 0.5 * (drift(i, &f) + drift(i, &predictor)))
                            };
                            near(actual[i], expected, 2e-15);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn nested_bond_measure_drift_survives_offsetting_factor_units() {
    use ql_ad::{Jet1, Real};
    type J = Jet1<Jet1<Dual2<1>>>;
    let t = J::variable(Jet1::variable(Dual2::variable(1., 0)));
    for e in [0, 300, 600, 990] {
        let g = 2f64.powi(e);
        let root = [J::from_f64(g), J::from_f64(1. / g)];
        let step = ForwardStep::new(&[1., 1.], Normal, 1, &root, 0, 2).unwrap();
        // Unit covariance and second gross accrual g*t give drift -1/(g*t).
        let y = step.drifts(&[J::zero(), t * g - 1.]).unwrap()[0] * g;
        assert_eq!((y.val(), y.v.v.d1[0], y.v.v.d2[0][0]), (-1., 1., -2.));
        assert_eq!((y.v.dv.d2[0][0], y.dv.dv.d2[0][0]), (6., -24.));
    }
}

#[test]
fn shifted_drift_transports_later_forward_and_loading_risk() {
    type J = Dual2<2>;
    let (a, b, f, s, tau) = (0.25, -0.18, 0.037, 0.095, 0.72);
    let step = ForwardStep::new(
        &[0.35, tau],
        DisplacedLognormal(vec![J::from_value(0.10), J::from_value(s)]),
        1,
        &[J::from_value(a), J::variable(b, 1)],
        0,
        2,
    )
    .unwrap();
    let m = step
        .drifts(&[J::from_value(-0.02), J::variable(f, 0)])
        .unwrap()[0];
    let g = 1.0 + tau * f;
    let w = tau * (f + s) / g;
    let dw = tau * (1.0 - tau * s) / g.powi(2);
    near(m.val, -a * b * w, 1e-15);
    near(m.d1[0], -a * b * dw, 1e-15);
    near(m.d1[1], -a * w, 1e-15);
    near(m.d2[0][0], 2.0 * a * b * tau * dw / g, 1e-15);
    near(m.d2[0][1], -a * dw, 1e-15);
    assert_eq!(m.d2[1][1], 0.0);
}

#[test]
fn zero_primal_loading_keeps_the_level_and_second_order_exposure() {
    type J = Dual2<2>;
    let f = 2e-19;
    let d = 0.3;
    let z = -0.72;
    let step = ForwardStep::new(
        &[0.4],
        DisplacedLognormal(vec![J::from_value(d)]),
        1,
        &[J::variable(0.0, 1)],
        0,
        1,
    )
    .unwrap();
    for scheme in [Euler, PredictorCorrector] {
        let v = step.advance(&[J::variable(f, 0)], &[z], scheme).unwrap()[0];
        assert_eq!(v.val, f);
        assert_eq!(v.d1[0], 1.0);
        near(v.d1[1], (f + d) * z, 1e-15);
        near(v.d2[0][1], z, 1e-15);
        near(v.d2[1][1], (f + d) * (z * z - 1.0), 1e-15);
    }
    // exp(-800) alone underflows, but the updated unshifted forward does not.
    let tail = ForwardStep::new(&[0.25], DisplacedLognormal(vec![0.0]), 1, &[1.0], 0, 1).unwrap();
    let v = tail.advance(&[1e200], &[-799.5], Euler).unwrap()[0];
    near(v.ln(), 200.0 * 10_f64.ln() - 800.0, 2e-13);
}

#[test]
fn invalid_data_and_nonpositive_predicted_or_corrected_bonds_are_rejected() {
    use MarketModelError::{Domain, Index, Shape};
    let one = [1.0];
    assert!(matches!(
        ForwardStep::new(&one, Normal, usize::MAX, &one, 0, 1),
        Err(Shape)
    ));
    assert!(matches!(
        ForwardStep::new(&one, Normal, 1, &one, 1, 1),
        Err(Index)
    ));
    assert!(matches!(
        ForwardStep::new(&[0.0], Normal, 1, &one, 0, 0),
        Err(Domain)
    ));
    // The true gross is positive, although the rounded product is exactly -1.
    let near_pole =
        ForwardStep::new(&[3.0], Normal, 1, &[Dual2::<1>::from_value(1e-10)], 0, 0).unwrap();
    let rate = -1.0_f64 / 3.0;
    let gross = rate.mul_add(3.0, 1.0);
    let drift = near_pole.drifts(&[Dual2::variable(rate, 0)]).unwrap()[0];
    near(drift.val, 3e-20 / gross, 1e-18);
    near(drift.d1[0] / drift.val, -3.0 / gross, 16.0);

    let dead = ForwardStep::new(
        &[0.5, 0.5],
        DisplacedLognormal(vec![0.0, 0.02]),
        1,
        &[50.0, 0.1],
        1,
        2,
    )
    .unwrap();
    let v = dead
        .advance(&[-0.0, -0.01], &[0.3], PredictorCorrector)
        .unwrap();
    assert_eq!(v[0].to_bits(), (-0.0_f64).to_bits());
    assert_eq!(dead.advance(&[0.0, -0.02], &[0.0], Euler), Err(Domain));
    assert_eq!(dead.advance(&[0.0, 0.0], &[], Euler), Err(Shape));
    assert_eq!(dead.advance(&[0.0, 0.0], &[f64::NAN], Euler), Err(Domain));
    let mut bad = Dual2::<1>::from_value(0.0);
    bad.d2[0][0] = f64::NAN;
    assert!(matches!(
        ForwardStep::new(&one, Normal, 1, &[bad], 0, 1),
        Err(Domain)
    ));

    let normal = ForwardStep::new(&[1.0, 1.0], Normal, 1, &[0.1, 0.8], 0, 2).unwrap();
    let f = [-0.5, 0.0];
    assert!(normal.advance(&f, &[-1.24], Euler).is_ok());
    // Corrector drift is singular as the second predicted bond approaches zero.
    assert_eq!(
        normal.advance(&f, &[-1.24], PredictorCorrector),
        Err(Domain)
    );
    assert_eq!(normal.advance(&f, &[-1.3], Euler), Err(Domain));
}
