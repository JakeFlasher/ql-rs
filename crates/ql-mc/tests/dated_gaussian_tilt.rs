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
fn scrambles() -> EquitySamplingPlan<'static> {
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
fn cancelling_observation_shift_can_move_a_hidden_bridge() {
    let m = model(&[0.0625], 0., 2, false);
    let b = 0.2;
    let sigma = 0.25;
    // Killed first-step density times survival on the remaining interval.
    // An epsilon shift on the first step is reversed on the second.
    let quadrature = ql_math::quadrature::gauss_legendre(64);
    let price = |epsilon: f64| {
        let u = -0.5 * sigma * sigma + sigma * epsilon;
        let v = -0.5 * sigma * sigma - sigma * epsilon;
        let phi = |z: f64| (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt();
        let half = (b + 3.) / 2.;
        quadrature
            .nodes()
            .iter()
            .zip(quadrature.weights())
            .map(|(&z, &w)| {
                let x = half * (1. + z) - 3.;
                let density = (phi((x - u) / sigma)
                    - (2. * u * b / (sigma * sigma)).exp() * phi((x - u - 2. * b) / sigma))
                    / sigma;
                let gap = b - x;
                let survival = ql_math::norm_cdf((gap - v) / sigma)
                    - (2. * v * gap / (sigma * sigma)).exp()
                        * ql_math::norm_cdf((-gap - v) / sigma);
                w * half * density * survival
            })
            .sum::<f64>()
    };
    let h = 3e-4;
    let p = price(0.);
    let d = (price(h) - price(-h)) / (2. * h);
    let dd = (price(h) + price(-h) - 2. * p) / (h * h);
    let survival = |s: EquityPathScenario<'_>| {
        s.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, b)
            .map(|p| p.survival)
    };
    let mut per_net = config(1024);
    per_net.driver = MultiAssetPathDriver::BurleyBridge {
        family: SobolFamily::JoeKuoD7,
        ordering: BridgeOrdering::Diagonal,
        direction_seed: 2,
        scramble_seed: 0,
    };
    let plan = EquitySamplingPlan::Scrambles {
        per_net,
        seeds: &[2, 3, 7, 9, 13, 16, 19, 21],
    };
    for sign in [1., -1.] {
        let t = DatedGaussianTilt::from_normal_shift(&m, &[sign, -sign]).unwrap();
        let [v, first, second] = t.evaluate_scenario(&[0.1, 0.1], 0., survival).unwrap();
        assert!(v > 0.);
        assert_eq!([first, second], [0., -2. * v]);
        let stats = t.estimate_scenarios(plan, 0., survival).unwrap();
        for (result, target) in stats.iter().zip([p, sign * d, dd]) {
            assert_eq!(result.independent_samples, Some(8));
            near(
                result.mean,
                target,
                6. * result.standard_error.unwrap() + 1e-7,
            );
        }
        let row = t
            .evaluate(&[0.1, 0.1], 0., |_| Ok::<_, EquityPathError>(v))
            .unwrap();
        assert_eq!(row, [v, 0., 0.]);
    }

    // A direction in the null space of every cell has no bridge risk.
    let singular = model(&[0.0625, 0.0625], 1., 1, false);
    let null = DatedGaussianTilt::from_normal_shift(&singular, &[0., 1.]).unwrap();
    let r = null.estimate_scenarios(config(4), 0., survival).unwrap();
    assert_eq!(r[1..], [EquityPathEstimate::exact(0.).unwrap(); 2]);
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
    for plan in [EquitySamplingPlan::Single(config(256)), scrambles()] {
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

#[test]
fn importance_sampling_prices_a_five_sigma_digital() {
    use GaussianImportance::{Defensive, Shift};
    let m = model(&[0.0625], 0., 1, false);
    let tilt = DatedGaussianTilt::from_normal_shift(&m, &[5.]).unwrap();
    let q = ql_math::quadrature::gauss_legendre(64);
    let digital = |s: EquityPathScenario<'_>| {
        Ok::<_, EquityPathError>(f64::from(s.increments()[0] > 1.25 - 0.03125))
    };
    for method in [Shift, Defensive] {
        let mut price = 0.;
        // The shifted, reflected and original indicators jump at 0 or 5.
        for (lo, hi) in [(-12., 0.), (0., 5.), (5., 12.)] {
            for (&x, &w) in q.nodes().iter().zip(q.weights()) {
                let z = lo + (hi - lo) * (1. + x) / 2.;
                let v = tilt.evaluate_importance(&[z], method, digital).unwrap();
                price +=
                    v * w * (hi - lo) / 2. * (-z * z / 2.).exp() / std::f64::consts::TAU.sqrt();
            }
        }
        // Phi(-5), evaluated without subtracting nearly equal probabilities.
        near(price, 2.866515718791939e-7, 2e-19);
        let r = tilt
            .estimate_importance(config(4096), method, digital)
            .unwrap();
        assert_eq!((r.paths, r.independent_samples), (4096, Some(2048)));
        let se = r.standard_error.unwrap();
        assert!(se > 0. && se < 0.1 * price);
        near(r.mean, price, 6. * se);
    }
}

#[test]
fn reflected_importance_uses_the_same_shocks_and_keeps_null_shifts_exact() {
    use GaussianImportance::{Defensive, Shift};
    let m = model(&[0.0625], 0., 2, true);
    let tilt = DatedGaussianTilt::from_normal_shift(&m, &[2., -1.]).unwrap();
    let plan = scrambles();
    let mut calls = 0;
    let r = tilt
        .estimate_importance(plan, Defensive, |s| {
            calls += 1;
            Ok::<_, EquityPathError>(s.increments()[1].tanh())
        })
        .unwrap();
    let [reference] = m
        .estimate_with_normals(plan, |rows, z| {
            let w = 1. / (1. + (2. * z[0] - z[1] - 2.5).exp());
            let reflected = 0.25 * (1. - z[0] - z[1]) - 0.0625;
            Ok::<_, EquityPathError>([w * rows[1].tanh() + (1. - w) * reflected.tanh()])
        })
        .unwrap();
    assert_eq!((calls, r.paths, r.independent_samples), (512, 256, Some(4)));
    near(r.mean, reference.mean, 2e-15);
    near(
        r.standard_error.unwrap(),
        reference.standard_error.unwrap(),
        2e-15,
    );
    let null = DatedGaussianTilt::from_normal_shift(&m, &[1., -1.]).unwrap();
    let direct = m
        .estimate(plan, |r| Ok::<_, EquityPathError>(r[1]))
        .unwrap();
    for method in [Defensive, Shift] {
        let same = null
            .estimate_importance(plan, method, |s| {
                Ok::<_, EquityPathError>(s.increments()[1])
            })
            .unwrap();
        assert_eq!(direct, same);
    }
}

#[test]
fn importance_weights_survive_cancellation_and_extreme_likelihoods() {
    use GaussianImportance::{Defensive, Shift};
    let m = model(&[0.0625, 0.0625], 0., 1, false);
    let h = 2f64.powi(700);
    let t = DatedGaussianTilt::from_normal_shift(&m, &[h, 1.]).unwrap();
    let one = |_: EquityPathScenario<'_>| Ok::<_, EquityPathError>(1.);
    // The leading square and dot product overflow f64 but cancel exactly.
    near(
        t.evaluate_importance(&[-h / 2., 0.], Shift, one).unwrap(),
        (-0.5f64).exp(),
        2e-16,
    );
    let v = t
        .evaluate_importance(&[h / 2., 0.], Defensive, |s| {
            Ok::<_, EquityPathError>(f64::from(s.increments()[1] < 0.))
        })
        .unwrap();
    near(v, 1. / (1. + (-0.5f64).exp()), 2e-16);
    assert_eq!(
        t.evaluate_importance(&[-h, 0.], Shift, |_| Ok::<_, EquityPathError>(0.))
            .unwrap(),
        0.
    );
    assert_eq!(
        t.evaluate_importance(&[-h, 0.], Shift, one),
        Err(EquityPathError::Numerical)
    );
    assert_eq!(
        t.evaluate_importance(&[0.; 2], Defensive, |_| Ok::<_, EquityPathError>(f64::MAX))
            .unwrap(),
        f64::MAX
    );
}

#[test]
fn importance_weights_scale_cash_before_rounding_and_propagate_errors() {
    use GaussianImportance::{Defensive, Shift};
    let m = model(&[0.0625], 0., 1, false);
    let t = DatedGaussianTilt::from_normal_shift(&m, &[40.]).unwrap();
    for method in [Shift, Defensive] {
        // exp(-800) alone rounds to zero. The weighted cash is representable.
        let v = t
            .evaluate_importance(&[0.], method, |s| {
                Ok::<_, EquityPathError>(if s.increments()[0] > 0. {
                    700f64.exp()
                } else {
                    0.
                })
            })
            .unwrap();
        near(v / (-100f64).exp(), 1., 2e-13);
        assert!(
            t.evaluate_importance(&[f64::NAN], method, |_| Ok::<_, EquityPathError>(0.))
                .is_err()
        );
    }
    let mut calls = 0;
    let err = t.evaluate_importance(&[0.], Defensive, |_| {
        calls += 1;
        if calls == 1 {
            Ok(1.)
        } else {
            Err(EquityPathError::Asset)
        }
    });
    assert_eq!(err, Err(EquityPathError::Asset));
}

#[test]
fn defensive_log_odds_retain_signed_cash_residuals() {
    let m = model(&[0.0625], 0., 3, false);
    let price = |h, z: [f64; 3], a, b| {
        DatedGaussianTilt::from_normal_shift(&m, &[1., h, 0.])
            .unwrap()
            .evaluate_importance(&z, GaussianImportance::Defensive, |s| {
                Ok::<_, EquityPathError>(if s.increments()[0] > 0. { a } else { b })
            })
            .unwrap()
    };
    // Log odds 2^-1075 give 2^1000 tanh(2^-1076), representable after scaling.
    let a = 2f64.powi(1000);
    assert_eq!(price(2f64.powi(-537), [0.5, 0., 1.], a, -a), 2f64.powi(-76));
    // Log odds u - u²/4 differ from log(1+u) by u²/4 + O(u³).
    let u = f64::EPSILON;
    let a = 2f64.powi(106);
    near(
        price(u, [0.5 - u, 0.75 * u, 1.], a, -(1. + u) * a),
        0.5,
        1e-15,
    );
}

#[test]
fn small_importance_shifts_break_a_digital_tie_after_drift_cancellation() {
    use GaussianImportance::{Defensive, Shift};
    let m = model(&[1., 1.], 0., 1, false);
    let h = 2f64.powi(-55);
    let t = DatedGaussianTilt::from_normal_shift(&m, &[h, 0.]).unwrap();
    // Rounding 0.5+h before subtracting the 0.5 drift would erase the move.
    for (method, z, expected) in [(Shift, 0.5, 1.), (Defensive, -0.5, 0.5)] {
        let v = t
            .evaluate_importance(&[z, z], method, |s| {
                let x = s.increments()[0];
                assert_eq!(
                    s.log_contrast(0..1, 0, 1)?.to_f64(),
                    if x < 0. { 0. } else { h }
                );
                Ok::<_, EquityPathError>(f64::from(x > 0.))
            })
            .unwrap();
        assert_eq!(v, expected);
    }
}

#[test]
fn gaussian_mixture_integrates_both_digital_tails() {
    let m = model(&[1.], 0., 1, false);
    let mix = DatedGaussianMixture::from_normal_shifts(
        &m,
        &[(0.25, &[-4.]), (1.25, &[0.]), (2.5, &[4.])],
    )
    .unwrap();
    // Split at +/-4 minus each shift so no indicator jumps inside a panel.
    let q = ql_math::quadrature::gauss_legendre(64);
    let mut value = 0.;
    for mid in [-10., -6., -2., 2., 6., 10.] {
        for (&x, &w) in q.nodes().iter().zip(q.weights()) {
            let z = mid + 2. * x;
            let v = mix
                .evaluate(&[z], |s| {
                    Ok::<_, EquityPathError>(f64::from((s.increments()[0] + 0.5).abs() > 4.))
                })
                .unwrap();
            value += 2. * w * v * (-z * z / 2.).exp() / std::f64::consts::TAU.sqrt();
        }
    }
    near(value, 2. * ql_math::norm_cdf(-4.), 2e-17);
}

#[test]
fn gaussian_mixture_weights_each_label_before_pair_or_net_averaging() {
    let m = model(&[0.0625], 0., 2, false);
    // The first shift cancels across hidden cells and must use the original density.
    let mix =
        DatedGaussianMixture::from_normal_shifts(&m, &[(3., &[1., -1.]), (2., &[0.5, -0.25])])
            .unwrap();
    let cash = |s: EquityPathScenario<'_>| Ok::<_, EquityPathError>(s.increments()[0].tanh());
    let reference = |z: &[f64]| {
        let u = 0.5 * z[0] - 0.25 * z[1];
        let r = 0.25 * (z[0] + z[1]);
        // Original density divided by the mixture density at z and z+h.
        [
            5. * (r - 0.0625).tanh() / (3. + 2. * (u - 0.15625).exp()),
            5. * r.tanh() / (3. + 2. * (u + 0.15625).exp()),
        ]
    };
    let z = [0.75, -0.25];
    for (i, v) in reference(&z).into_iter().enumerate() {
        near(mix.evaluate_component(i, &z, cash).unwrap(), v, 2e-16);
    }
    for (plan, n) in [
        (EquitySamplingPlan::Single(config(256)), 128),
        (scrambles(), 4),
    ] {
        let mut calls = 0;
        let r = mix
            .estimate(plan, |s| {
                calls += 1;
                cash(s)
            })
            .unwrap();
        let [expected] = m
            .estimate_with_normals(plan, |_, z| {
                let [a, b] = reference(z);
                Ok::<_, EquityPathError>([0.6 * a + 0.4 * b])
            })
            .unwrap();
        assert_eq!((calls, r.paths, r.independent_samples), (512, 256, Some(n)));
        near(r.mean, expected.mean, 2e-15);
        near(
            r.standard_error.unwrap(),
            expected.standard_error.unwrap(),
            2e-15,
        );
    }
}

#[test]
fn gaussian_mixture_validates_inputs_and_preserves_callback_order() {
    let m = model(&[1.], 0., 1, false);
    assert!(DatedGaussianMixture::from_normal_shifts(&m, &[]).is_err());
    for w in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(DatedGaussianMixture::from_normal_shifts(&m, &[(w, &[0.])]).is_err());
    }
    assert!(DatedGaussianMixture::from_normal_shifts(&m, &[(1., &[])]).is_err());
    let mix = DatedGaussianMixture::from_normal_shifts(&m, &[(1., &[2.]), (1., &[-2.])]).unwrap();
    let zero = |_: EquityPathScenario<'_>| Ok::<_, EquityPathError>(0.);
    assert_eq!(
        mix.evaluate_component(2, &[0.], zero),
        Err(EquityPathError::Shape)
    );
    assert!(mix.evaluate(&[f64::NAN], zero).is_err());
    let mut seen = Vec::new();
    let r = mix.evaluate(&[0.], |s| {
        seen.push(s.increments()[0]);
        if seen.len() == 2 {
            Err(EquityPathError::Asset)
        } else {
            Ok(0.)
        }
    });
    assert_eq!(r, Err(EquityPathError::Asset));
    assert_eq!(seen, [1.5, -2.5]);
}

#[test]
fn mixture_density_keeps_tiny_masses_and_nearly_opposite_cash() {
    let m = model(&[0.0625], 0., 1, false);
    let tiny = f64::from_bits(1);
    let mix = DatedGaussianMixture::from_normal_shifts(&m, &[(1., &[0.]), (tiny, &[41.])]).unwrap();
    let x = mix
        .evaluate(&[0.], |s| {
            Ok::<_, EquityPathError>(if s.increments()[0] > 0. {
                700f64.exp()
            } else {
                0.
            })
        })
        .unwrap();
    // The tiny component still dominates the mixture at the translated point.
    near(x / (-140.5f64).exp(), 1., 2e-15);

    let h = 2f64.powi(-300);
    let mix = DatedGaussianMixture::from_normal_shifts(&m, &[(1., &[0.]), (1., &[h])]).unwrap();
    let mut calls = 0;
    let x = mix
        .evaluate(&[0.125], |s| {
            calls += 1;
            let a = 2f64.powi(600);
            Ok::<_, EquityPathError>(if s.increments()[0] > 0. { -a } else { a })
        })
        .unwrap();
    // The two reciprocals differ by h²/4 to leading order.
    assert_eq!((calls, x), (2, 0.25));
}

#[test]
fn stratified_mixture_matches_stratum_component_aggregation_and_extreme_scales() {
    let m = model(&[0.0625], 0., 2, false);
    let h0 = [1., -1.]; // Hidden null shift (Bh = 0).
    let h1 = [0.5, -0.25];
    let cash = |s: EquityPathScenario<'_>| Ok::<_, EquityPathError>(s.increments()[0].tanh());

    let philox_a = EquityPathSampling {
        paths: 128,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 101,
        qmc_skip: 0,
    };
    let philox_b = EquityPathSampling {
        paths: 384,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 202,
        qmc_skip: 0,
    };
    let burley = EquityPathSampling {
        driver: MultiAssetPathDriver::BurleyBridge {
            family: SobolFamily::Jaeckel,
            ordering: BridgeOrdering::Diagonal,
            direction_seed: 2,
            scramble_seed: 0,
        },
        ..config(32)
    };
    let scrambles_a = EquitySamplingPlan::Scrambles {
        per_net: burley,
        seeds: &[7, 19, 37], // n0 = 96, indep = 3
    };
    let scrambles_b = EquitySamplingPlan::Scrambles {
        per_net: EquityPathSampling {
            paths: 64,
            ..burley
        },
        seeds: &[53, 71, 89, 101], // n1 = 256, indep = 4
    };

    for (plan0, n0, plan1, n1) in [
        (
            EquitySamplingPlan::Single(philox_a),
            128usize,
            EquitySamplingPlan::Single(philox_b),
            384usize,
        ),
        (scrambles_a, 96usize, scrambles_b, 256usize),
    ] {
        let mix =
            DatedGaussianMixture::from_normal_shifts(&m, &[(n0 as f64, &h0), (n1 as f64, &h1)])
                .unwrap();
        let [e0] = m
            .estimate_with_normals(plan0, |_, z| {
                Ok::<_, EquityPathError>([mix.evaluate_component(0, z, cash)?])
            })
            .unwrap();
        let [e1] = m
            .estimate_with_normals(plan1, |_, z| {
                Ok::<_, EquityPathError>([mix.evaluate_component(1, z, cash)?])
            })
            .unwrap();
        let mut calls = 0;
        let strat =
            DatedGaussianMixture::estimate_stratified(&m, &[(plan0, &h0), (plan1, &h1)], |s| {
                calls += 1;
                cash(s)
            })
            .unwrap();
        let total = n0 + n1;
        let w0 = n0 as f64 / total as f64;
        let w1 = n1 as f64 / total as f64;
        let expected_mean = w0 * e0.mean + w1 * e1.mean;
        let expected_se = (w0 * e0.standard_error.unwrap()).hypot(w1 * e1.standard_error.unwrap());
        assert_eq!(calls, total);
        assert_eq!(strat.paths, total);
        assert_eq!(
            strat.independent_samples,
            Some(e0.independent_samples.unwrap() + e1.independent_samples.unwrap())
        );
        near(strat.mean, expected_mean, 2e-15);
        near(strat.standard_error.unwrap(), expected_se, 2e-15);
    }

    // Unbiasedness on a two-tail 4-sigma digital with unequal stratum counts.
    let m1 = model(&[1.], 0., 1, false);
    let p0 = EquitySamplingPlan::Single(EquityPathSampling {
        paths: 1024,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 11,
        qmc_skip: 0,
    });
    let p1 = EquitySamplingPlan::Single(EquityPathSampling {
        paths: 512,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 22,
        qmc_skip: 0,
    });
    let p2 = EquitySamplingPlan::Single(EquityPathSampling {
        paths: 1024,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 33,
        qmc_skip: 0,
    });
    let tail_est = DatedGaussianMixture::estimate_stratified(
        &m1,
        &[(p0, &[-4.]), (p1, &[0.]), (p2, &[4.])],
        |s| Ok::<_, EquityPathError>(f64::from((s.increments()[0] + 0.5).abs() > 4.)),
    )
    .unwrap();
    let exact_tail = 2. * ql_math::norm_cdf(-4.);
    let tail_se = tail_est.standard_error.unwrap();
    assert_eq!(tail_est.paths, 2560);
    assert_eq!(tail_est.independent_samples, Some(1280));
    assert!(tail_se > 0. && tail_se < 0.05 * exact_tail);
    near(tail_est.mean, exact_tail, 6. * tail_se);

    // Extreme cash scales (2^900 and 2^-900) must not overflow/underflow se^2.
    let strata = [
        (EquitySamplingPlan::Single(philox_a), &h0[..]),
        (EquitySamplingPlan::Single(philox_b), &h1[..]),
    ];
    let unit = DatedGaussianMixture::estimate_stratified(&m, &strata, cash).unwrap();
    for shift_exp in [900_i32, -900_i32] {
        let scale = 2f64.powi(shift_exp);
        let scaled = DatedGaussianMixture::estimate_stratified(&m, &strata, |s| {
            Ok::<_, EquityPathError>(cash(s)? * scale)
        })
        .unwrap();
        assert!(scaled.mean.is_finite());
        let se = scaled.standard_error.unwrap();
        assert!(se.is_finite() && se > 0.);
        near(scaled.mean / scale, unit.mean, 2e-15);
        near(se / scale, unit.standard_error.unwrap(), 2e-15);
    }

    // Non-IID stratum (unrandomized Sobol) suppresses standard error and independent_samples.
    let sobol = EquitySamplingPlan::Single(EquityPathSampling {
        driver: MultiAssetPathDriver::SobolBridge {
            family: SobolFamily::Jaeckel,
            ordering: BridgeOrdering::Diagonal,
            direction_seed: 2,
        },
        ..config(64)
    });
    let mixed = DatedGaussianMixture::estimate_stratified(
        &m,
        &[(EquitySamplingPlan::Single(philox_a), &h0), (sobol, &h1)],
        cash,
    )
    .unwrap();
    assert_eq!(mixed.paths, 192);
    assert_eq!(mixed.standard_error, None);
    assert_eq!(mixed.independent_samples, None);

    // Callback error propagation across strata.
    let mut seen = 0usize;
    let err = DatedGaussianMixture::estimate_stratified(&m, &strata, |_| {
        seen += 1;
        if seen == 129 {
            Err(EquityPathError::Asset)
        } else {
            Ok(1.)
        }
    });
    assert_eq!(err, Err(EquityPathError::Asset));
    assert_eq!(seen, 129);
}

#[test]
fn dated_replicates_restart_at_the_requested_ordinal_in_seed_order() {
    let m = model(&[0.04, 0.1, 0.2], 0.25, 4, false);
    let seeds = [97, 0, u32::MAX, 39];
    for ordering in [
        BridgeOrdering::Steps,
        BridgeOrdering::Factors,
        BridgeOrdering::Diagonal,
    ] {
        for qmc_skip in [0, 76, u32::MAX - 3] {
            let net = |scramble_seed| EquityPathSampling {
                paths: 3,
                seed: 0,
                qmc_skip,
                driver: MultiAssetPathDriver::BurleyBridge {
                    family: SobolFamily::JoeKuoD7,
                    ordering,
                    direction_seed: 9,
                    scramble_seed,
                },
            };
            let mut reference = Vec::new();
            for seed in seeds {
                m.estimate_with_normals(net(seed), |row, z| {
                    reference.push((row.to_vec(), z.to_vec()));
                    Ok::<_, EquityPathError>([row[0]])
                })
                .unwrap();
            }
            let plan = EquitySamplingPlan::Scrambles {
                per_net: net(8),
                seeds: &seeds,
            };
            let mut it = reference.iter();
            m.estimate_with_normals(plan, |row, z| {
                let expected = it.next().unwrap();
                assert_eq!(row, expected.0);
                assert_eq!(z, expected.1);
                Ok::<_, EquityPathError>([row[0]])
            })
            .unwrap();
            assert!(it.next().is_none());
            let mut calls = 0;
            let result = m.estimate(plan, |_| {
                calls += 1;
                if calls == 5 {
                    Err(EquityPathError::Asset)
                } else {
                    Ok(1.)
                }
            });
            assert_eq!(result, Err(EquityPathError::Asset));
            assert_eq!(calls, 5);
        }
    }
}

#[test]
fn stratified_mean_keeps_signed_cash_across_unequal_strata() {
    let path = model(&[1.], 0., 1, false);
    let stratum = |seed, paths| {
        let plan = EquitySamplingPlan::Single(EquityPathSampling {
            paths,
            seed,
            qmc_skip: 0,
            driver: MultiAssetPathDriver::Philox { antithetic: false },
        });
        (plan, &[0.][..])
    };
    for sizes in [vec![2, 1], vec![1, 2], vec![1, 1, 1], vec![3; 3]] {
        let paths = sizes.iter().sum::<usize>();
        let plans = sizes
            .into_iter()
            .enumerate()
            .map(|(i, n)| stratum(i as u64, n))
            .collect::<Vec<_>>();
        let mut cash = [1e100, 1., -1e100]
            .into_iter()
            .flat_map(|x| std::iter::repeat_n(x, paths / 3));
        let value = DatedGaussianMixture::estimate_stratified(&path, &plans, |_| {
            Ok::<_, EquityPathError>(cash.next().unwrap())
        })
        .unwrap();
        assert_eq!(cash.next(), None);
        assert_eq!(value.mean, 1. / 3.);
        assert_eq!(value.paths, paths);
        assert_eq!(value.standard_error, (paths == 9).then_some(0.));
    }
    // The total in each stratum exceeds MAX, but the joint cash is one.
    let b = f64::MAX;
    for split in [2, 3] {
        let plans = [stratum(0, split), stratum(1, 5 - split)];
        let mut cash = [b, b, 1., -b, -b].into_iter();
        let value = DatedGaussianMixture::estimate_stratified(&path, &plans, |_| {
            Ok::<_, EquityPathError>(cash.next().unwrap())
        })
        .unwrap();
        assert_eq!(value.mean, 0.2);
    }
}

#[test]
fn stratified_mixture_validates_plans_independence_and_deterministic_paths() {
    let m = model(&[1.], 0., 1, false);
    let zero_cash = |_: EquityPathScenario<'_>| Ok::<_, EquityPathError>(0.);
    let p_philox = |paths, seed, antithetic| {
        EquitySamplingPlan::Single(EquityPathSampling {
            paths,
            driver: MultiAssetPathDriver::Philox { antithetic },
            seed,
            qmc_skip: 0,
        })
    };
    let p_mt = |paths, seed, antithetic| {
        EquitySamplingPlan::Single(EquityPathSampling {
            paths,
            driver: MultiAssetPathDriver::Mt19937 { antithetic },
            seed,
            qmc_skip: 0,
        })
    };
    let burley_cfg = EquityPathSampling {
        paths: 16,
        driver: MultiAssetPathDriver::BurleyBridge {
            family: SobolFamily::Jaeckel,
            ordering: BridgeOrdering::Diagonal,
            direction_seed: 2,
            scramble_seed: 0,
        },
        seed: 0,
        qmc_skip: 0,
    };

    // Empty strata.
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(&m, &[], zero_cash),
        Err(EquityPathError::Sampling)
    );
    // Zero paths.
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(&m, &[(p_philox(0, 1, false), &[0.])], zero_cash),
        Err(EquityPathError::Sampling)
    );
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[(
                EquitySamplingPlan::Scrambles {
                    per_net: EquityPathSampling {
                        paths: 0,
                        ..burley_cfg
                    },
                    seeds: &[7, 19],
                },
                &[0.],
            )],
            zero_cash,
        ),
        Err(EquityPathError::Sampling)
    );
    // Odd paths with antithetic sampling, nonzero qmc_skip for IID, bad Scrambles.
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(&m, &[(p_philox(3, 1, true), &[0.])], zero_cash),
        Err(EquityPathError::Sampling)
    );
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[(
                EquitySamplingPlan::Single(EquityPathSampling {
                    qmc_skip: 1,
                    ..config(4)
                }),
                &[0.],
            )],
            zero_cash,
        ),
        Err(EquityPathError::Sampling)
    );
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[(
                EquitySamplingPlan::Scrambles {
                    per_net: burley_cfg,
                    seeds: &[7],
                },
                &[0.],
            )],
            zero_cash,
        ),
        Err(EquityPathError::Sampling)
    );
    // Total paths exceeding 2^53.
    let over_half = (1usize << 52) + 1;
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[
                (p_philox(over_half, 1, false), &[0.]),
                (p_philox(over_half, 2, false), &[1.]),
            ],
            zero_cash,
        ),
        Err(EquityPathError::Sampling)
    );
    // Duplicate Philox / Mt19937 / Burley scramble seeds across strata.
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[
                (p_philox(4, 42, true), &[0.]),
                (p_philox(4, 42, false), &[1.]),
            ],
            zero_cash,
        ),
        Err(EquityPathError::Sampling)
    );
    for (a, b) in [(42, 42), (42, (1 << 32) + 42), (0, 5489)] {
        assert_eq!(Mt19937UniformRng::new(a), Mt19937UniformRng::new(b));
        assert_eq!(
            DatedGaussianMixture::estimate_stratified(
                &m,
                &[(p_mt(4, a, true), &[0.]), (p_mt(4, b, false), &[1.])],
                |_| -> Result<_, EquityPathError> { panic!("sampled a duplicate MT stream") },
            ),
            Err(EquityPathError::Sampling)
        );
    }
    // Only the literal zero selects the MT default. A nonzero seed may mask to word zero.
    assert!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[(p_mt(4, 0, true), &[0.]), (p_mt(4, 1 << 32, true), &[1.])],
            zero_cash,
        )
        .is_ok()
    );
    // Scramble seed 0 aliases 1 via s.max(1).
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[
                (
                    EquitySamplingPlan::Scrambles {
                        per_net: burley_cfg,
                        seeds: &[0, 19],
                    },
                    &[0.],
                ),
                (
                    EquitySamplingPlan::Scrambles {
                        per_net: burley_cfg,
                        seeds: &[1, 37],
                    },
                    &[1.],
                ),
            ],
            zero_cash,
        ),
        Err(EquityPathError::Sampling)
    );
    // Distinct PRNG families may share the same numeric seed.
    assert!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[(p_philox(4, 42, true), &[0.]), (p_mt(4, 42, true), &[1.])],
            zero_cash,
        )
        .is_ok()
    );
    // Bad shift dimension and non-finite shift.
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(&m, &[(p_philox(4, 1, true), &[])], zero_cash),
        Err(EquityPathError::Shape)
    );
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[(p_philox(4, 1, true), &[f64::NAN])],
            zero_cash,
        ),
        Err(EquityPathError::Numerical)
    );

    // Deterministic zero-vol path validates plans/shifts first, then short-circuits to 1 call.
    let det = model(&[0.], 0., 1, false);
    let mut det_calls = 0usize;
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(
            &det,
            &[(p_philox(4, 7, true), &[0.]), (p_philox(4, 7, true), &[1.])],
            |_| {
                det_calls += 1;
                Ok::<_, EquityPathError>(7.25)
            },
        ),
        Err(EquityPathError::Sampling)
    );
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(&det, &[(p_philox(4, 7, true), &[])], |_| {
            det_calls += 1;
            Ok::<_, EquityPathError>(7.25)
        }),
        Err(EquityPathError::Shape)
    );
    assert_eq!(det_calls, 0);

    let exact = DatedGaussianMixture::estimate_stratified(
        &det,
        &[
            (p_philox(8, 7, true), &[10.]),
            (p_philox(16, 8, true), &[-10.]),
        ],
        |_| {
            det_calls += 1;
            Ok::<_, EquityPathError>(7.25)
        },
    )
    .unwrap();
    assert_eq!(det_calls, 1);
    assert_eq!(
        exact,
        EquityPathEstimate {
            mean: 7.25,
            standard_error: Some(0.),
            paths: 0,
            independent_samples: None,
        }
    );
}

#[test]
fn stratified_replicates_must_use_distinct_randomizations_even_on_disjoint_windows() {
    let m = model(&[1.], 0., 1, false);
    let EquitySamplingPlan::Scrambles { per_net, .. } = scrambles() else {
        unreachable!()
    };
    let plan = |qmc_skip, seeds| EquitySamplingPlan::Scrambles {
        per_net: EquityPathSampling {
            paths: 1,
            qmc_skip,
            ..per_net
        },
        seeds,
    };
    // These disjoint single-point nets give complementary median digital
    // outcomes in each common scramble. Their errors are dependent.
    let a = plan(0, &[1, 2, 3, 4]);
    let b = plan(1, &[0, 2, 3, 4]);
    assert_eq!(
        DatedGaussianMixture::estimate_stratified(
            &m,
            &[(a, &[0.]), (b, &[0.])],
            |_| -> Result<_, EquityPathError> { panic!("sampled a shared scramble") }
        ),
        Err(EquityPathError::Sampling)
    );
    let c = plan(1, &[5, 6, 7, 8]);
    let result = DatedGaussianMixture::estimate_stratified(&m, &[(a, &[0.]), (c, &[0.])], |s| {
        Ok::<_, EquityPathError>(f64::from(s.increments()[0] > -0.5))
    })
    .unwrap();
    assert_eq!(result.independent_samples, Some(8));
    assert!(result.standard_error.is_some());
}

#[test]
fn burley_replicates_must_have_independent_first_groups() {
    // These distinct MT seeds both start at word 2796066228. The first
    // four coordinates coincide, including after a nonzero skip.
    let seeds = [49827, 119702];
    let EquitySamplingPlan::Scrambles { per_net, .. } = scrambles() else {
        unreachable!()
    };
    let plan = |qmc_skip, seeds| EquitySamplingPlan::Scrambles {
        per_net: EquityPathSampling {
            paths: 8,
            qmc_skip,
            ..per_net
        },
        seeds,
    };
    for dim in [1, 4, 5] {
        let path = model(&[1.], 0., dim, false);
        assert_eq!(
            path.estimate(plan(91, &seeds), |_| -> Result<_, EquityPathError> {
                panic!("sampled dependent randomizations")
            }),
            Err(EquityPathError::Sampling)
        );
        let h = vec![0.; dim];
        let a = plan(91, &[49827, 7]);
        let b = plan(99, &[119702, 9]);
        assert_eq!(
            DatedGaussianMixture::estimate_stratified(
                &path,
                &[(a, &h), (b, &h)],
                |_| -> Result<_, EquityPathError> { panic!("sampled dependent strata") }
            ),
            Err(EquityPathError::Sampling)
        );
    }
}

#[test]
fn stratified_qmc_stream_checks_match_the_generated_normals() {
    let net = |family, ordering, scramble_seed, qmc_skip| EquityPathSampling {
        paths: 8,
        driver: MultiAssetPathDriver::BurleyBridge {
            family,
            ordering,
            direction_seed: 3,
            scramble_seed,
        },
        seed: 0,
        qmc_skip,
    };
    let check = |m: &DatedLognormalPath, a, b, identical| {
        let draws = |cfg: EquityPathSampling| {
            let mut out = Vec::new();
            m.estimate_with_normals(cfg, |_, z| {
                out.extend_from_slice(z);
                Ok::<_, EquityPathError>([0.])
            })
            .unwrap();
            out
        };
        assert_eq!(draws(a) == draws(b), identical);
        let h = vec![0.; m.normal_count()];
        let mut calls = 0;
        let result =
            DatedGaussianMixture::estimate_stratified(m, &[(a.into(), &h), (b.into(), &h)], |_| {
                calls += 1;
                Ok::<_, EquityPathError>(1.)
            });
        if identical {
            assert_eq!(result, Err(EquityPathError::Sampling));
            assert_eq!(calls, 0);
        } else {
            assert_eq!(result.unwrap().paths, a.paths + b.paths);
            assert_eq!(calls, a.paths + b.paths);
        }
    };
    use BridgeOrdering::{Diagonal, Factors, Steps};
    use SobolFamily::{JoeKuoD6, SobolLevitan, SobolLevitanLemieux};
    let a = net(SobolLevitan, Steps, 0, 0);
    let one = model(&[1.], 0., 1, false);
    check(&one, a, net(JoeKuoD6, Factors, 1, 0), true);
    check(&one, a, net(SobolLevitan, Steps, 5489, 0), false);
    check(&one, a, net(SobolLevitan, Steps, 1, 8), false);
    let two = model(&[1., 1.], 0., 2, false);
    check(&two, a, net(SobolLevitanLemieux, Steps, 1, 0), true);
    check(&two, a, net(SobolLevitan, Diagonal, 1, 0), true);
    check(&two, a, net(SobolLevitan, Factors, 1, 0), false);
    check(&two, a, net(JoeKuoD6, Steps, 1, 0), false);
    let first = net(JoeKuoD6, Steps, 49827, 91);
    let alias = net(JoeKuoD6, Steps, 119702, 91);
    check(&one, first, alias, true);
    check(&two, first, alias, true);
    // A fifth coordinate uses another MT word. Single nets do not
    // contribute independent-replicate statistics.
    check(&model(&[1.], 0., 5, false), first, alias, false);
}

#[test]
fn mixture_refine_handles_twelve_components_at_110_sigma_and_extreme_ties() {
    let m = model(&[1.], 0., 1, false);

    // Exact symmetric opposite-signed cancellation at ±2^500 (tie_sym_500).
    let sym = DatedGaussianMixture::from_normal_shifts(&m, &[(1., &[-1.]), (1., &[1.])]).unwrap();
    let a500 = 2f64.powi(500);
    let cancelled = sym
        .evaluate(&[0.], |s| {
            Ok::<_, EquityPathError>(if s.increments()[0] + 0.5 < 0. {
                a500
            } else {
                -a500
            })
        })
        .unwrap();
    assert_eq!(cancelled, 0.);

    // Asymmetric near-cancellation at ±2^500 (tie_500) and subnormal 2^-1074 survival.
    let h = 2f64.powi(-250);
    let m_tiny = model(&[0.0625], 0., 1, false);
    let tie =
        DatedGaussianMixture::from_normal_shifts(&m_tiny, &[(1., &[0.]), (1., &[h])]).unwrap();
    let tie_val = tie
        .evaluate(&[0.125], |s| {
            Ok::<_, EquityPathError>(if s.increments()[0] > 0. { -a500 } else { a500 })
        })
        .unwrap();
    assert_eq!(tie_val, 0.25);

    let sub = f64::from_bits(1); // 2^-1074
    let sub_mix =
        DatedGaussianMixture::from_normal_shifts(&m, &[(1., &[-1.]), (1., &[1.]), (1., &[0.])])
            .unwrap();
    let sub_val = sub_mix
        .evaluate(&[0.], |s| {
            let x = s.increments()[0] + 0.5;
            Ok::<_, EquityPathError>(if x < -0.5 {
                a500
            } else if x > 0.5 {
                -a500
            } else {
                // Component 2 at x = 0 has d(0) = 1 + 2*exp(-0.5), so scale cash to land near 2^-1074.
                3. * sub
            })
        })
        .unwrap();
    let expected_sub = 3. * sub / (1. + 2. * (-0.5f64).exp());
    near(sub_val, expected_sub, sub);

    // K = 12 components with 10 active 110-sigma..114.5-sigma negative-x densities:
    // components 0 and 1 at (±1, 0) cancel symmetrically at ±2^800, component 2 at (1, 110)
    // breaks symmetry via exp(-549.5) - exp(-551.5), and components 3..11 at (0, 110.5..114.5)
    // are active negative-x terms in both denominators without altering symmetry.
    let m2 = model(&[1., 1.], 0., 1, false);
    let shifts: &[(f64, &[f64])] = &[
        (1., &[-1., 0.]),
        (1., &[1., 0.]),
        (1., &[1., 110.]),
        (1., &[0., 110.5]),
        (1., &[0., 111.]),
        (1., &[0., 111.5]),
        (1., &[0., 112.]),
        (1., &[0., 112.5]),
        (1., &[0., 113.]),
        (1., &[0., 113.5]),
        (1., &[0., 114.]),
        (1., &[0., 114.5]),
    ];
    let mix12 = DatedGaussianMixture::from_normal_shifts(&m2, shifts).unwrap();
    let a800 = 2f64.powi(800);
    let start = std::time::Instant::now();
    let v = mix12
        .evaluate(&[0., 50.], |s| {
            let x0 = s.increments()[0] + 0.5;
            let x1 = s.increments()[1] + 0.5;
            Ok::<_, EquityPathError>(if (x1 - 50.).abs() < 0.5 {
                if x0 < 0. { a800 } else { -a800 }
            } else {
                0.
            })
        })
        .unwrap();
    let elapsed = start.elapsed();
    assert!(
        elapsed.as_secs_f64() < 0.2,
        "12-component 110-sigma refine took {:.3}s (expected < 0.2s)",
        elapsed.as_secs_f64()
    );

    // Analytic leading-order cancellation from component 2 (h = [1, 110]):
    //   2^800 * (exp(-549.5) - exp(-551.5)) / (exp(0.5) + exp(-1.5))^2
    let d_sym = 0.5f64.exp() + (-1.5f64).exp();
    let expected =
        (800. * std::f64::consts::LN_2 - 549.5).exp() * (1. - (-2f64).exp()) / (d_sym * d_sym);
    near(v / expected, 1., 1e-13);
}
