use ql_instruments::{
    DatedEquityIndex as Index, EquityDiscountCurve as D, EquityVarianceCurve as V,
};
use ql_mc::*;
use ql_time::{BitsetCalendar, Date, DayCounter as DC};
use std::sync::Arc;
fn t() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}
fn model(vars: &[f64], corr: f64, parts: usize, as_of_row: bool) -> DatedLognormalPath {
    let t = t();
    let e = t.add_days(parts as i32 * 90);
    let dates = if as_of_row { vec![t, e] } else { vec![e] };
    let d = D::new(t, DC::Act360, vec![(e, 1.)]).unwrap();
    let names: Vec<_> = (0..vars.len())
        .map(|i| {
            Index::price_index(
                format!("asset{i}"),
                Arc::new(BitsetCalendar::null_calendar()),
            )
            .unwrap()
        })
        .collect();
    let vs: Vec<_> = vars
        .iter()
        .map(|&v| {
            V::new(
                t,
                DC::Act360,
                (1..=parts)
                    .map(|p| (t.add_days(p as i32 * 90), v * p as f64))
                    .collect(),
            )
            .unwrap()
        })
        .collect();
    let assets: Vec<_> = names
        .iter()
        .zip(&vs)
        .map(|(index, variance)| EquityPathAsset {
            index,
            quote_unit: "USD",
            spot: 1.,
            carry: &d,
            variance,
        })
        .collect();
    let m: Vec<_> = (0..vars.len())
        .map(|r| {
            (0..vars.len())
                .map(|c| if r == c { 1. } else { corr })
                .collect()
        })
        .collect();
    DatedLognormalPath::new(
        t,
        &dates,
        &d,
        &assets,
        EquityCovariance::CommonClock(&[(e, m)]),
        CorrelationRootKind::Cholesky,
    )
    .unwrap()
}
fn config(paths: usize) -> EquityPathSampling {
    EquityPathSampling {
        paths,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 97,
        qmc_skip: 0,
    }
}
fn near(v: f64, x: f64, tol: f64) {
    assert!((v - x).abs() <= tol, "{v:.17e} vs {x:.17e}, tol {tol:e}");
}

#[test]
fn the_two_likelihood_risks_include_the_hard_selection_boundary() {
    let m = model(&[0.04], 0., 1, false);
    let shift = DatedGaussianTilt::from_normal_shift(&m, &[5.]).unwrap();
    near(shift.log_increment_shift()[0], 1., 1e-15);
    let quadrature = ql_math::quadrature::gauss_legendre(64);
    for center in [0., 20., 64.77934047324348] {
        let mut sum = [0.; 3];
        for (l, r) in [(-12., 0.1), (0.1, 12.)] {
            for (&a, &w) in quadrature.nodes().iter().zip(quadrature.weights()) {
                let x = (r + l) / 2. + a * (r - l) / 2.;
                let p = w * (r - l) / 2. * (-x * x / 2.).exp() / std::f64::consts::TAU.sqrt();
                let v = shift
                    .evaluate_scenario(&[x], center, |s| {
                        Ok::<_, EquityPathError>(if s.increments()[0] > 0. {
                            100. * s.increments()[0].exp()
                        } else {
                            20.
                        })
                    })
                    .unwrap();
                for (i, z) in v.into_iter().enumerate() {
                    sum[i] += p * z;
                }
            }
        }
        for (v, w) in sum
            .into_iter()
            .zip([64.77934047324348, 212.7638027185076, 331.8495669616111])
        {
            near(v, w, 2e-11);
        }
    }
    // Ordinary pathwise differentiation with a frozen asset choice gives
    // just 53.9828 for the first risk, missing the jump at the crossing.
    let z = shift.contributions(&[1.], 100., 20.).unwrap();
    assert_eq!(z, [100., 400., 0.]);
}

#[test]
fn singular_laws_and_hidden_cells_report_only_their_actual_observable_shift() {
    let m = model(&[0.0625], 0., 2, true);
    assert_eq!(m.normal_count(), 2);
    let null = DatedGaussianTilt::from_normal_shift(&m, &[1., -1.]).unwrap();
    assert_eq!(null.log_increment_shift(), [0., 0.]);
    let v = null
        .estimate(config(64), 0., |rows| {
            Ok::<_, EquityPathError>(rows[1].exp())
        })
        .unwrap();
    assert_eq!(v[0].paths, 64);
    for x in &v[1..] {
        assert_eq!((x.mean, x.paths, x.standard_error), (0., 0, Some(0.)));
    }
    let tilt = DatedGaussianTilt::from_observation_tilt(&m, &[88., 4.]).unwrap();
    assert_eq!(tilt.normal_shift(), [1., 1.]);
    assert_eq!(tilt.log_increment_shift(), [0., 0.5]);
    let tied = model(&[0.0625, 0.0625], 1., 1, false);
    let orthogonal = DatedGaussianTilt::from_observation_tilt(&tied, &[2., -2.]).unwrap();
    assert_eq!(orthogonal.log_increment_shift(), [0., 0.]);
    assert_eq!(
        orthogonal.contributions(&[0.5, -2.], 3., 7.).unwrap(),
        [3., 0., 0.]
    );
    let deterministic = model(&[0.], 0., 1, false);
    let v = DatedGaussianTilt::from_normal_shift(&deterministic, &[123.])
        .unwrap()
        .estimate(config(64), 0., |_| Ok::<_, EquityPathError>(5.))
        .unwrap();
    assert_eq!(v[0].mean, 5.);
    assert_eq!(v[0].paths, 0);
    // Mathematically exact cancellation, not an absolute rank/shift cutoff.
    let m = model(&[0.0625], 0., 3, false);
    let x = 2f64.powi(700);
    let visible = DatedGaussianTilt::from_normal_shift(&m, &[x, 1., -x]).unwrap();
    assert_eq!(visible.log_increment_shift(), [0.25]);
    assert!(matches!(
        DatedGaussianTilt::from_normal_shift(&m, &[1.]),
        Err(EquityPathError::Shape)
    ));
    assert!(DatedGaussianTilt::from_normal_shift(&m, &[0., f64::NAN, 0.]).is_err());
    assert!(DatedGaussianTilt::from_normal_shift(&m, &[f64::from_bits(1), 0., 0.]).is_err());
}

#[test]
fn scores_do_not_overflow_before_multiplication_or_drop_a_quiet_factor() {
    let m = model(&[0.0625, 0.25], 0., 1, false);
    let big = 2f64.powi(700);
    let t = DatedGaussianTilt::from_normal_shift(&m, &[big, 1.]).unwrap();
    // Both leading squares overflow binary64, and the second coordinate is
    // over a thousand binary exponents away. The exact leftover is still −1.
    assert_eq!(t.contributions(&[1., 0.], 1., 0.).unwrap(), [1., big, -1.]);
    let cash = 2f64.powi(-1000);
    assert_eq!(
        t.contributions(&[2., 0.], cash, 0.).unwrap(),
        [cash, 2f64.powi(-299), 3. * 2f64.powi(400)]
    );
    assert_eq!(t.contributions(&[2., 0.], 1., 1.).unwrap(), [1., 0., 0.]);
    assert!(matches!(
        t.contributions(&[2., 0.], 1., 0.),
        Err(EquityPathError::Numerical)
    ));
    assert!(t.contributions(&[2.], 1., 0.).is_err());
    assert!(t.contributions(&[f64::INFINITY, 0.], 1., 1.).is_err());
    assert!(t.contributions(&[0., 0.], 1., f64::NAN).is_err());
    let small = DatedGaussianTilt::from_normal_shift(&m, &[2f64.powi(-700), 0.]).unwrap();
    let center = -f64::MAX;
    let v = small.contributions(&[1., 0.], f64::MAX, center).unwrap();
    assert_eq!(v[1], (f64::MAX * 2f64.powi(-700)) * 2.);
    assert_eq!(v[2], 0.);
}

#[test]
fn independent_pair_and_scramble_accounting_is_not_a_pathwise_derivative() {
    let m = model(&[0.04], 0., 1, false);
    let tilt = DatedGaussianTilt::from_normal_shift(&m, &[2.]).unwrap();
    let cash = |r: &[f64]| Ok::<_, EquityPathError>(if r[0] > 0. { 1. } else { 0. });
    for plan in [
        EquitySamplingPlan::Single(config(256)),
        EquitySamplingPlan::Scrambles {
            per_net: EquityPathSampling {
                driver: MultiAssetPathDriver::BurleyBridge {
                    family: SobolFamily::Jaeckel,
                    ordering: BridgeOrdering::Diagonal,
                    direction_seed: 2,
                    scramble_seed: 0,
                },
                ..config(64)
            },
            seeds: &[7, 19, 37, 53],
        },
    ] {
        let r = tilt.estimate(plan, 0.25, cash).unwrap();
        let same = m
            .estimate_with_normals(plan, |inc, z| {
                let v = cash(inc)?;
                Ok::<_, EquityPathError>([
                    v,
                    (v - 0.25) * 2. * z[0],
                    (v - 0.25) * 4. * (z[0] * z[0] - 1.),
                ])
            })
            .unwrap();
        for (x, y) in r.into_iter().zip(same) {
            assert_eq!(x.paths, y.paths);
            assert_eq!(x.independent_samples, y.independent_samples);
            near(x.mean, y.mean, 2e-14);
            near(x.standard_error.unwrap(), y.standard_error.unwrap(), 2e-14);
        }
    }
    let q = EquityPathSampling {
        driver: MultiAssetPathDriver::SobolBridge {
            family: SobolFamily::Jaeckel,
            ordering: BridgeOrdering::Diagonal,
            direction_seed: 2,
        },
        ..config(64)
    };
    let one = tilt.estimate(q, 0., cash).unwrap();
    for v in one {
        assert_eq!(v.standard_error, None);
    }
    let err = tilt.evaluate(&[0.1], 0., |_| Err::<f64, _>(EquityPathError::Asset));
    assert_eq!(err, Err(EquityPathError::Asset));
}

#[test]
fn unchanged_marginal_does_not_make_samples_pathwise_zero_or_destroy_a_live_thin_mode() {
    let independent = model(&[1., 1.], 0., 1, false);
    let shift = DatedGaussianTilt::from_normal_shift(&independent, &[0., 2.]).unwrap();
    // The cash depends only on the unshifted marginal. These independent
    // normal cubature nodes integrate its two score moments exactly.
    let mut total = [0.; 3];
    let r = 3f64.sqrt();
    for a in [-1., 1.] {
        for (b, w) in [(-r, 1. / 6.), (0., 2. / 3.), (r, 1. / 6.)] {
            let v = shift
                .evaluate(&[a, b], 0., |row| {
                    Ok::<_, EquityPathError>(if row[0] > 0. { 1. } else { 0. })
                })
                .unwrap();
            for j in 0..3 {
                total[j] += 0.5 * w * v[j];
            }
        }
    }
    near(total[0], 0.5, 2e-16);
    near(total[1], 0., 3e-16);
    near(total[2], 0., 6e-16);
    assert_ne!(shift.contributions(&[1., r], 1., 0.).unwrap()[1], 0.);

    let almost = model(&[1., 1.], 1f64.next_down(), 1, false);
    let tilt = DatedGaussianTilt::from_observation_tilt(&almost, &[1., -1.]).unwrap();
    // A row-space tilt in a near-common factor remains live: no rank cutoff.
    let h = tilt.normal_shift();
    assert!(h.iter().any(|&v| v != 0.));
    let d = tilt.log_increment_shift();
    assert!(d[0] != d[1] && (d[0] - d[1]).abs() < 1e-14);

    let p = model(&[0.04], 0., 1, false);
    let digit = DatedGaussianTilt::from_normal_shift(&p, &[5.]).unwrap();
    let q = ql_math::quadrature::gauss_legendre(64);
    for d2 in [-0.7f64, 0.3] {
        let (lo, hi) = (-d2, 12.);
        let mut val = [0.; 3];
        let strike = -0.02 - 0.2 * d2;
        for (&x, &w) in q.nodes().iter().zip(q.weights()) {
            let z = lo + (hi - lo) * (1. + x) / 2.;
            let prob = (hi - lo) * w / 2. * (-z * z / 2.).exp() / std::f64::consts::TAU.sqrt();
            let sample = digit
                .evaluate(&[z], 0., |inc| {
                    Ok::<_, EquityPathError>(f64::from(inc[0] > strike))
                })
                .unwrap();
            for j in 0..3 {
                val[j] += prob * sample[j];
            }
        }
        let phi = (-d2 * d2 / 2.).exp() / std::f64::consts::TAU.sqrt();
        near(val[0], ql_math::norm_cdf(d2), 2e-14);
        near(val[1], phi / 0.2, 2e-13);
        near(val[2], -d2 * phi / 0.04, 2e-12);
    }
}
