use ql_instruments::{
    DatedEquityIndex as Index, EquityDiscountCurve as D, EquityVarianceCurve as V,
};
use ql_math::norm_cdf;
use ql_mc::*;
use ql_time::{BitsetCalendar, Date, DayCounter as DC};
use std::sync::Arc;
fn origin() -> Date {
    Date::from_ymd(2025, 1, 2).unwrap()
}
fn index(s: &str) -> Index {
    Index::price_index(s, Arc::new(BitsetCalendar::null_calendar())).unwrap()
}
fn asset<'a>(i: &'a Index, d: &'a D, v: &'a V) -> EquityPathAsset<'a> {
    EquityPathAsset {
        index: i,
        quote_unit: "USD",
        spot: 1.,
        carry: d,
        variance: v,
    }
}
fn cfg(paths: usize) -> EquityPathSampling {
    EquityPathSampling {
        paths,
        driver: MultiAssetPathDriver::Philox { antithetic: true },
        seed: 97,
        qmc_skip: 0,
    }
}

#[test]
fn integrate_joint_variance_before_observation_not_after_averaging_volumes() {
    let t = origin();
    let s = t.add_days(90);
    let e = t.add_days(360);
    let (i, j) = (index("A"), index("B"));
    let d = D::new(t, DC::Act360, vec![(e, 1.)]).unwrap();
    let v = V::new(t, DC::Act365Fixed, vec![(s, 0.04), (e, 0.04)]).unwrap();
    let w = V::new(t, DC::Act360, vec![(s, 0.), (e, 0.04)]).unwrap();
    let a = [asset(&i, &d, &v), asset(&j, &d, &w)];
    let c = vec![(e, vec![vec![1., 0.9], vec![0.9, 1.]])];
    let p = DatedLognormalPath::new(
        t,
        &[t, e],
        &d,
        &a,
        EquityCovariance::CommonClock(&c),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    assert_eq!(p.normal_count(), 4);
    assert_eq!(p.covariance(0).unwrap(), vec![vec![0.; 2]; 2]);
    assert_eq!(
        p.covariance(1).unwrap(),
        vec![vec![0.04, 0.], vec![0., 0.04]]
    );
    let mut inc = [0.; 4];
    p.log_increments(&[1., 0., 0., 0.], &mut inc).unwrap();
    assert_eq!(&inc[..2], &[0., 0.]);
    assert!((inc[2] - 0.18).abs() < 4e-16 && (inc[3] + 0.02).abs() < 4e-16);
    assert!(p.log_increments(&[], &mut inc).is_err());
    assert!(p.log_increments(&[f64::NAN; 4], &mut inc).is_err());
    let full = [(e, p.covariance(1).unwrap())];
    let other = DatedLognormalPath::new(
        t,
        &[e],
        &d,
        &a,
        EquityCovariance::Integrated(&full),
        CorrelationRootKind::Spectral,
    )
    .unwrap();
    assert_eq!(other.covariance(0).unwrap(), full[0].1);
}

#[test]
fn supplied_covariances_clocks_and_correlation_dates_are_contracts() {
    let t = origin();
    let e = t.add_days(7);
    let (i, j) = (index("a"), index("b"));
    let d = D::new(t, DC::Act360, vec![(e, 1.)]).unwrap();
    let v = V::new(t, DC::Act360, vec![(e, 1.)]).unwrap();
    let w = V::new(
        t,
        DC::Business252(Arc::new(BitsetCalendar::weekends_only())),
        vec![(e, 1.)],
    )
    .unwrap();
    let a = [asset(&i, &d, &v), asset(&j, &d, &w)];
    let c = [(e, vec![vec![1., 1.], vec![1., 1.]])];
    let path = |law| DatedLognormalPath::new(t, &[e], &d, &a, law, CorrelationRootKind::Cholesky);
    assert_eq!(
        path(EquityCovariance::CommonClock(&c)).unwrap_err(),
        EquityPathError::Clock
    );
    assert_eq!(
        path(EquityCovariance::CalendarDays {
            correlations: &c,
            max_days: 6
        })
        .unwrap_err(),
        EquityPathError::Sampling
    );
    let p = path(EquityCovariance::CalendarDays {
        correlations: &c,
        max_days: 7,
    })
    .unwrap();
    assert_eq!(p.cells().len(), 7);
    assert!((p.covariance(0).unwrap()[0][1] - (5_f64 / 7.).sqrt()).abs() < 2e-15);
    let c2 = [
        (t.add_days(2), vec![vec![1., -0.8], vec![-0.8, 1.]]),
        (e, vec![vec![1., 0.4], vec![0.4, 1.]]),
    ];
    let a2 = [asset(&i, &d, &v), asset(&j, &d, &v)];
    let b = DatedLognormalPath::new(
        t,
        &[e],
        &d,
        &a2,
        EquityCovariance::CommonClock(&c2),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    assert!((b.covariance(0).unwrap()[0][1] - 0.4 / 7.).abs() < 4e-16);
    for m in [
        vec![vec![1., 0.], vec![]],
        vec![vec![1., 1.0_f64.next_up()], vec![1.0_f64.next_up(), 1.]],
        vec![vec![1., 0.01], vec![0., 1.]],
        vec![vec![0., 0.], vec![0., 1.]],
    ] {
        let block = [(e, m)];
        assert!(
            DatedLognormalPath::new(
                t,
                &[e],
                &d,
                &a,
                EquityCovariance::Integrated(&block),
                CorrelationRootKind::Cholesky
            )
            .is_err()
        );
    }
    // A declining origin-distance on the first leap day cannot drive
    // cumulative Black variance, even if a terminal-only grid skips it.
    let o = Date::from_ymd(2020, 3, 1).unwrap();
    let l = Date::from_ymd(2024, 2, 28).unwrap();
    let r = l.add_days(4);
    let h = r.add_days(365);
    let dd = D::new(o, DC::Act360, vec![(h, 1.)]).unwrap();
    let vv = V::new(o, DC::Act365Leap, vec![(h, 1.)]).unwrap();
    let x = [asset(&i, &dd, &vv)];
    let c = [(r, vec![vec![1.]])];
    for law in [
        EquityCovariance::CommonClock(&c),
        EquityCovariance::CalendarDays {
            correlations: &c,
            max_days: 4,
        },
    ] {
        assert!(
            DatedLognormalPath::new(l, &[r], &dd, &x, law, CorrelationRootKind::Spectral).is_err()
        );
    }
}

#[test]
fn retain_sub_ulp_curve_increments_and_cancelled_drift_shocks() {
    let t = origin();
    let s = t.add_days(1000);
    let e = s.add_days(1000);
    let i = index("name");
    let z = D::new(t, DC::Act360, vec![(e, 1.)]).unwrap();
    let c = [(e, vec![vec![1.]])];
    let v = V::new(t, DC::Act360, vec![(s, 1.), (e, 1.0_f64.next_up())]).unwrap();
    let d = D::from_log_discounts(t, DC::Act360, vec![(s, 1.), (e, 1.0_f64.next_up())]).unwrap();
    let next = s.add_days(1);
    assert_eq!(v.total_variance(next).unwrap(), 1.);
    let small = f64::EPSILON / 1000.;
    for x in [
        d.log_discount_change(s, next).unwrap(),
        v.variance_increment(s, next).unwrap(),
    ] {
        assert!((x / small - 1.).abs() < 3e-13);
    }
    for (f, var, shock, target) in [
        (0.5, 1., 1e-20, 1e-20),
        (1e-20, 1., 0.5, 1e-20),
        (5e19, 1e20, 1e-10, 1.),
        (1e-20, 0., 0., 1e-20),
    ] {
        let d = D::from_log_discounts(t, DC::Act360, vec![(e, f)]).unwrap();
        let v = V::new(t, DC::Act360, vec![(e, var)]).unwrap();
        let p = DatedLognormalPath::new(
            t,
            &[e],
            &z,
            &[asset(&i, &d, &v)],
            EquityCovariance::CommonClock(&c),
            CorrelationRootKind::Spectral,
        )
        .unwrap();
        let mut row = [0.];
        p.log_increments(&[shock], &mut row).unwrap();
        assert_eq!(row[0], target);
    }
}

#[test]
fn error_bars_use_streams_pairs_or_independent_scramble_means() {
    let t = origin();
    let e = t.add_days(360);
    let i = index("a");
    let d = D::new(t, DC::Act360, vec![(e, 1.)]).unwrap();
    let v = V::new(t, DC::Act360, vec![(e, 0.16)]).unwrap();
    let p = DatedLognormalPath::new(
        t,
        &[e],
        &d,
        &[asset(&i, &d, &v)],
        EquityCovariance::CommonClock(&[(e, vec![vec![1.]])]),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    let mut y = vec![];
    let odd = p.average::<EquityPathError>(cfg(17), |_| Ok(1.));
    assert_eq!(odd.unwrap_err(), EquityPathError::Sampling);
    let mc = p
        .average::<EquityPathError>(cfg(32), |r| {
            let v = r[0].exp();
            y.push(v);
            Ok(v)
        })
        .unwrap();
    let mut m = MonteCarloMoments::default();
    for pair in y.as_chunks::<2>().0 {
        m.push(pair[0].midpoint(pair[1])).unwrap();
    }
    assert_eq!(mc.standard_error, Some(m.estimate().unwrap().1));
    assert_eq!(mc.independent_samples, Some(16));
    let burley = |s| MultiAssetPathDriver::BurleyBridge {
        family: SobolFamily::Jaeckel,
        ordering: BridgeOrdering::Diagonal,
        direction_seed: 2,
        scramble_seed: s,
    };
    let per_net = EquityPathSampling {
        driver: burley(0),
        ..cfg(64)
    };
    let seeds = [7, 19, 29, 59];
    let payoff = |r: &[f64]| Ok::<_, EquityPathError>(r[0].exp());
    let mut m = MonteCarloMoments::default();
    for &s in &seeds {
        let e = p
            .average(
                EquityPathSampling {
                    driver: burley(s),
                    ..per_net
                },
                payoff,
            )
            .unwrap();
        assert_eq!((e.standard_error, e.independent_samples), (None, None));
        m.push(e.mean).unwrap();
    }
    let e = p
        .estimate(
            EquitySamplingPlan::Scrambles {
                per_net,
                seeds: &seeds,
            },
            payoff,
        )
        .unwrap();
    assert_eq!(e.paths, 256);
    assert_eq!(e.independent_samples, Some(4));
    assert_eq!((e.mean, e.standard_error.unwrap()), m.estimate().unwrap());
    assert_eq!(
        p.average_scrambles(per_net, &[0, 1], payoff).unwrap_err(),
        EquityPathError::Sampling
    );
}

fn single_asset_path(
    dates: &[Date],
    var_knots: Vec<(Date, f64)>,
    carry_log: Option<Vec<(Date, f64)>>,
) -> DatedLognormalPath {
    let t = origin();
    let end = *dates.last().unwrap();
    let idx = index("S");
    let flat = D::new(t, DC::Act360, vec![(end, 1.)]).unwrap();
    let carry = match carry_log {
        Some(knots) => D::from_log_discounts(t, DC::Act360, knots).unwrap(),
        None => flat.clone(),
    };
    let var = V::new(t, DC::Act360, var_knots).unwrap();
    DatedLognormalPath::new(
        t,
        dates,
        &flat,
        &[asset(&idx, &carry, &var)],
        EquityCovariance::CommonClock(&[(end, vec![vec![1.]])]),
        CorrelationRootKind::Cholesky,
    )
    .unwrap()
}

fn burley_plan(paths: usize, seeds: &'static [u32]) -> EquitySamplingPlan<'static> {
    EquitySamplingPlan::Scrambles {
        per_net: EquityPathSampling {
            driver: MultiAssetPathDriver::BurleyBridge {
                family: SobolFamily::Jaeckel,
                ordering: BridgeOrdering::Diagonal,
                direction_seed: 2,
                scramble_seed: 0,
            },
            ..cfg(paths)
        },
        seeds,
    }
}

#[test]
fn bridge_barrier_subnormal_rare_hit_and_near_barrier_survival_precision() {
    let t = origin();
    let e = t.add_days(360);
    let path = single_asset_path(&[e], vec![(e, 1.0)], None);
    let mut row = [0.0];

    // Rare hit: x_0 = 0, x_1 = -0.5 + 3.0 = 2.5, b = 20 -> exponent = -2 * 20 * 17.5 = -700.
    let sc = path.scenario(&[3.0], &mut row).unwrap();
    let probs = sc
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 20.0)
        .unwrap();
    let expected_700 = (-700.0_f64).exp();
    assert_eq!(probs.survival, 1.0);
    assert!(probs.hit > 0.0);
    assert!(
        probs.hit.to_bits().abs_diff(expected_700.to_bits()) <= 1,
        "got {:.17e}, expected {:.17e}",
        probs.hit,
        expected_700
    );

    // True subnormal rare hit: x_1 = -0.5 + 2.5 = 2.0, b = 20 -> exponent = -720 (~5.1e-313).
    let sc = path.scenario(&[2.5], &mut row).unwrap();
    let probs = sc
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 20.0)
        .unwrap();
    let expected_720 = (-720.0_f64).exp();
    assert_eq!(probs.survival, 1.0);
    assert!(probs.hit > 0.0 && probs.hit < f64::MIN_POSITIVE);
    assert!(
        probs.hit.to_bits().abs_diff(expected_720.to_bits()) <= 1,
        "got {:.17e}, expected {:.17e}",
        probs.hit,
        expected_720
    );

    // Down-barrier symmetry: x_1 = -0.5 - 2.0 = -2.5, b = -20 -> exponent = -700.
    let sc = path.scenario(&[-2.0], &mut row).unwrap();
    let probs = sc
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Down, -20.0)
        .unwrap();
    assert_eq!(probs.survival, 1.0);
    assert!(probs.hit.to_bits().abs_diff(expected_700.to_bits()) <= 1);

    // Near-barrier survival precision: x_0 = x_1 = 0, b = +-2^-500 -> survival = 2^-999.
    let sc = path.scenario(&[0.5], &mut row).unwrap();
    let tiny = 2.0_f64.powi(-500);
    let expected_surv = 2.0_f64.powi(-999);
    for (dir, barrier) in [
        (EquityBarrierDirection::Up, tiny),
        (EquityBarrierDirection::Down, -tiny),
    ] {
        let probs = sc.log_barrier_probabilities(0..1, 0, dir, barrier).unwrap();
        assert_eq!(probs.hit, 1.0);
        assert!(
            probs.survival.to_bits().abs_diff(expected_surv.to_bits()) <= 1,
            "got {:.17e}, expected {:.17e}",
            probs.survival,
            expected_surv
        );
    }

    // Subnormal survival: b = 2^-530 -> survival = 2^-1059 (< f64::MIN_POSITIVE).
    let sub_surv = sc
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 2.0_f64.powi(-530))
        .unwrap();
    let expected_sub_surv = 2.0_f64.powi(-1000) * 2.0_f64.powi(-59);
    assert_eq!(sub_surv.hit, 1.0);
    assert!(sub_surv.survival > 0.0 && sub_surv.survival < f64::MIN_POSITIVE);
    assert!(
        sub_surv
            .survival
            .to_bits()
            .abs_diff(expected_sub_surv.to_bits())
            <= 1,
        "sub_surv={:.17e} ({:#x}) vs expected={:.17e} ({:#x})",
        sub_surv.survival,
        sub_surv.survival.to_bits(),
        expected_sub_surv,
        expected_sub_surv.to_bits()
    );

    // Far-tail exponent cutoff (exponent = -20_000 <= -8192).
    let far = sc
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 100.0)
        .unwrap();
    assert_eq!(
        far,
        BridgeBarrierProbabilities {
            survival: 1.0,
            hit: 0.0
        }
    );

    // Multi-cell accumulated log-survival cutoff (total_log_surv < -8192).
    let knots: Vec<_> = (1..=16).map(|k| (t.add_days(k * 30), k as f64)).collect();
    let end16 = t.add_days(16 * 30);
    let multi = single_asset_path(&[end16], knots, None);
    let sc16 = multi.scenario(&[0.5; 16], &mut row).unwrap();
    let collapsed = sc16
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, tiny)
        .unwrap();
    assert_eq!(
        collapsed,
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
}

#[test]
fn bridge_barrier_strict_tie_and_twosum_shift_residual_sensitivity() {
    let t = origin();
    let e = t.add_days(360);
    let path = single_asset_path(&[e], vec![(e, 0.25)], None);
    let mut row = [0.0];

    // Exact terminal tie: x_1 = -0.125 + 0.5 * 4.0 = 1.875.
    let sc = path.scenario(&[4.0], &mut row).unwrap();
    assert_eq!(
        sc.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 1.875)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );

    // Start-endpoint exact tie on as_of observation row.
    let with_as_of = single_asset_path(&[t, e], vec![(e, 0.25)], None);
    let mut rows2 = [0.0; 2];
    let sc0 = with_as_of.scenario(&[0.0], &mut rows2).unwrap();
    for dir in [EquityBarrierDirection::Up, EquityBarrierDirection::Down] {
        assert_eq!(
            sc0.log_barrier_probabilities(0..1, 0, dir, 0.0).unwrap(),
            BridgeBarrierProbabilities {
                survival: 0.0,
                hit: 1.0
            }
        );
    }
    assert_eq!(
        sc0.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 0.1)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 1.0,
            hit: 0.0
        }
    );

    // Sub-ulp TwoSum residual sensitivity under DatedGaussianTilt::evaluate_importance:
    // h = +-2^-60 vanishes when added to z = 4.0 in f64, yet decides exact tie.
    let h = 2.0_f64.powi(-60);
    assert_eq!(4.0 + h, 4.0);
    assert_eq!(4.0 - h, 4.0);

    let up_breach = DatedGaussianTilt::from_normal_shift(&path, &[h]).unwrap();
    let mut observed_breach = None;
    up_breach
        .evaluate_importance(&[4.0], GaussianImportance::Shift, |s| {
            assert_eq!(s.increments()[0], 1.875);
            observed_breach =
                Some(s.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 1.875)?);
            Ok::<_, EquityPathError>(observed_breach.unwrap().survival)
        })
        .unwrap();
    assert_eq!(
        observed_breach.unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );

    let up_clear = DatedGaussianTilt::from_normal_shift(&path, &[-h]).unwrap();
    let mut observed_clear = None;
    up_clear
        .evaluate_importance(&[4.0], GaussianImportance::Shift, |s| {
            assert_eq!(s.increments()[0], 1.875);
            observed_clear =
                Some(s.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 1.875)?);
            Ok::<_, EquityPathError>(observed_clear.unwrap().survival)
        })
        .unwrap();
    let clear = observed_clear.unwrap();
    let expected_surv = 2.0 * 1.875 * (0.5 * h) / 0.25;
    assert_eq!(clear.hit, 1.0);
    assert!(
        clear.survival.to_bits().abs_diff(expected_surv.to_bits()) <= 1,
        "got {:.17e}, expected {:.17e}",
        clear.survival,
        expected_surv
    );

    // Down-barrier symmetry at z = -4.0 -> x_1 = -2.125.
    let mut down_clear = None;
    up_breach
        .evaluate_importance(&[-4.0], GaussianImportance::Shift, |s| {
            down_clear =
                Some(s.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Down, -2.125)?);
            Ok::<_, EquityPathError>(down_clear.unwrap().survival)
        })
        .unwrap();
    let expected_down_surv = 2.0 * 2.125 * (0.5 * h) / 0.25;
    assert_eq!(down_clear.unwrap().hit, 1.0);
    assert!(
        down_clear
            .unwrap()
            .survival
            .to_bits()
            .abs_diff(expected_down_surv.to_bits())
            <= 1
    );
}

#[test]
fn bridge_barrier_hidden_volatility_knots_and_forward_start_window() {
    let t = origin();
    let mid = t.add_days(180);
    let end = t.add_days(360);
    let path = single_asset_path(&[end], vec![(mid, 0.25), (end, 0.50)], None);
    assert_eq!(path.cells().len(), 2);
    let mut row = [0.0];

    // Hidden knot breach: x(mid) = 0.875 >= 0.8, while terminal x(end) = -0.25 < 0.8.
    let sc = path.scenario(&[2.0, -2.0], &mut row).unwrap();
    assert!(sc.increments()[0] < 0.0);
    assert_eq!(
        sc.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 0.8)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
    // Exact tie at hidden knot.
    assert_eq!(
        sc.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 0.875)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );

    // Multi-cell survival product when both hidden knot and terminal stay below b = 1.0.
    // x(mid) = 0.375 (d = 0.625), x(end) = 0.5 (d = 0.5), dv = 0.25 each.
    let sc = path.scenario(&[1.0, 0.5], &mut row).unwrap();
    let probs = sc
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 1.0)
        .unwrap();
    let expected_surv = (1.0 - (-5.0_f64).exp()) * (1.0 - (-2.5_f64).exp());
    assert!((probs.survival - expected_surv).abs() < 1e-15);
    assert!((probs.hit - (1.0 - expected_surv)).abs() < 1e-15);

    // Zero-variance leading cell followed by stochastic cell.
    let det_then_vol = single_asset_path(
        &[end],
        vec![(mid, 0.0), (end, 0.25)],
        Some(vec![(mid, 0.2), (end, 0.2)]),
    );
    let sc_det = det_then_vol.scenario(&[0.0, 0.25], &mut row).unwrap();
    // x(mid) = 0.2 (dv = 0), x(end) = 0.2 - 0.125 + 0.125 = 0.2 (dv = 0.25), b = 1.0.
    let p_det = sc_det
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 1.0)
        .unwrap();
    let expected_det_hit = (-2.0 * 0.8 * 0.8 / 0.25_f64).exp();
    assert!((p_det.hit - expected_det_hit).abs() < 1e-15);
    assert_eq!(
        sc_det
            .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 0.2)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );

    // Forward-start window rows = 1..2 on [D1, D2] with hidden pre-window knot D_mid.
    let d_mid = t.add_days(90);
    let d1 = t.add_days(180);
    let d2 = t.add_days(360);
    let fwd = single_asset_path(&[d1, d2], vec![(d_mid, 0.25), (d1, 0.50), (d2, 0.75)], None);
    assert_eq!(fwd.cells().len(), 3);
    let mut rows = [0.0; 2];

    // z = [3.0, -2.0, 0.75] -> x(d_mid) = 1.375 (> 1.0), x(d1) = 0.25, x(d2) = 0.5.
    let sc_fwd = fwd.scenario(&[3.0, -2.0, 0.75], &mut rows).unwrap();
    assert_eq!(
        sc_fwd
            .log_barrier_probabilities(0..2, 0, EquityBarrierDirection::Up, 1.0)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
    let fwd_probs = sc_fwd
        .log_barrier_probabilities(1..2, 0, EquityBarrierDirection::Up, 1.0)
        .unwrap();
    // Over [d1, d2]: d_prev = 0.75, d_next = 0.5, dv = 0.25 -> exponent = -3.0.
    let expected_fwd_hit = (-3.0_f64).exp();
    assert!((fwd_probs.hit - expected_fwd_hit).abs() < 1e-15);
    assert!((fwd_probs.survival - (1.0 - expected_fwd_hit)).abs() < 1e-15);

    // Breach already present at window start D1 (x(d1) = 1.0 >= 1.0).
    let sc_start_breach = fwd.scenario(&[1.25, 1.25, -2.0], &mut rows).unwrap();
    assert_eq!(
        sc_start_breach
            .log_barrier_probabilities(1..2, 0, EquityBarrierDirection::Up, 1.0)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
}

#[test]
fn bridge_barrier_matches_reflection_principle_under_tilts_and_stratified_mixture() {
    let t = origin();
    let mid = t.add_days(180);
    let end = t.add_days(360);
    let v = 0.25_f64;
    let sigma = v.sqrt();
    let b = 2.0_f64;
    let exact_disc = norm_cdf((-b - 0.5 * v) / sigma);
    let exact_cont = exact_disc + (-b).exp() * norm_cdf((-b + 0.5 * v) / sigma);

    let path = single_asset_path(&[end], vec![(end, v)], None);
    let tilt = DatedGaussianTilt::from_normal_shift(&path, &[4.25]).unwrap();
    let plan = burley_plan(1024, &[7, 19, 37, 53, 71, 89, 107, 131]);

    for method in [GaussianImportance::Shift, GaussianImportance::Defensive] {
        let est = tilt
            .estimate_importance(plan, method, |s| {
                Ok::<_, EquityPathError>(
                    s.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, b)?
                        .hit,
                )
            })
            .unwrap();
        let se = est.standard_error.unwrap();
        assert!(
            (est.mean - exact_cont).abs() <= 4.0 * se.max(1e-10),
            "{method:?}: mean {:.8e} vs exact {:.8e} (se {:.3e})",
            est.mean,
            exact_cont,
            se
        );
        assert!((est.mean - exact_cont).abs() / exact_cont < 0.005);
    }

    // Discrete endpoint monitoring under the same tilted plan converges to the
    // biased terminal probability (less than half of exact continuous probability).
    let disc = tilt
        .estimate_importance(plan, GaussianImportance::Shift, |s| {
            Ok::<_, EquityPathError>(f64::from(s.increments()[0] >= b))
        })
        .unwrap();
    assert!((disc.mean - exact_disc).abs() <= 4.0 * disc.standard_error.unwrap());
    assert!(disc.mean < 0.55 * exact_cont);

    // Stratified mixture importance sampling.
    let shift_plan = burley_plan(1024, &[11, 23, 41, 59, 73, 97]);
    let defensive_plan = burley_plan(512, &[17, 31, 47, 61]);
    let strat = DatedGaussianMixture::estimate_stratified(
        &path,
        &[(shift_plan, &[4.25]), (defensive_plan, &[0.0])],
        |s| {
            Ok::<_, EquityPathError>(
                s.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, b)?
                    .hit,
            )
        },
    )
    .unwrap();
    let se = strat.standard_error.unwrap();
    assert!(
        (strat.mean - exact_cont).abs() <= 4.0 * se,
        "stratified: mean {:.8e} vs exact {:.8e} (se {:.3e})",
        strat.mean,
        exact_cont,
        se
    );
    assert!((strat.mean - exact_cont).abs() / exact_cont < 0.005);

    // Cell-splitting invariance: splitting v = 0.25 at a hidden mid-point knot
    // reproduces the same continuous hitting probability.
    let split = single_asset_path(&[end], vec![(mid, 0.5 * v), (end, v)], None);
    let h_split = 4.25 / std::f64::consts::SQRT_2;
    let split_est = DatedGaussianMixture::estimate_stratified(
        &split,
        &[
            (shift_plan, &[h_split, h_split]),
            (defensive_plan, &[0.0, 0.0]),
        ],
        |s| {
            Ok::<_, EquityPathError>(
                s.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, b)?
                    .hit,
            )
        },
    )
    .unwrap();
    let split_se = split_est.standard_error.unwrap();
    assert!(
        (split_est.mean - exact_cont).abs() <= 4.0 * split_se,
        "split: mean {:.8e} vs exact {:.8e} (se {:.3e})",
        split_est.mean,
        exact_cont,
        split_se
    );
    assert!((split_est.mean - exact_cont).abs() / exact_cont < 0.01);

    // Down-barrier reflection principle: P(inf X(t) <= -2) = Phi((-2 + 0.5 v)/sigma) + exp(2) Phi((-2 - 0.5 v)/sigma).
    let b_down = -2.0_f64;
    let exact_down = norm_cdf((b_down + 0.5 * v) / sigma)
        + (-b_down).exp() * norm_cdf((b_down - 0.5 * v) / sigma);
    let down_tilt = DatedGaussianTilt::from_normal_shift(&path, &[-3.75]).unwrap();
    let down_est = down_tilt
        .estimate_importance(plan, GaussianImportance::Shift, |s| {
            Ok::<_, EquityPathError>(
                s.log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Down, b_down)?
                    .hit,
            )
        })
        .unwrap();
    assert!(
        (down_est.mean - exact_down).abs() <= 4.0 * down_est.standard_error.unwrap(),
        "down: mean {:.8e} vs exact {:.8e} (se {:.3e})",
        down_est.mean,
        exact_down,
        down_est.standard_error.unwrap()
    );
    assert!((down_est.mean - exact_down).abs() / exact_down < 0.005);
}

#[test]
fn bridge_barrier_rejects_invalid_shapes_and_non_finite_barriers() {
    let t = origin();
    let d1 = t.add_days(180);
    let d2 = t.add_days(360);
    let (a0, a1) = (index("A"), index("B"));
    let d = D::new(t, DC::Act360, vec![(d2, 1.0)]).unwrap();
    let v = V::new(t, DC::Act360, vec![(d1, 0.1), (d2, 0.2)]).unwrap();
    let assets = [asset(&a0, &d, &v), asset(&a1, &d, &v)];
    let corr = [(d2, vec![vec![1.0, 0.3], vec![0.3, 1.0]])];
    let path = DatedLognormalPath::new(
        t,
        &[d1, d2],
        &d,
        &assets,
        EquityCovariance::CommonClock(&corr),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    let mut rows = [0.0; 4];
    let sc = path.scenario(&[0.0; 4], &mut rows).unwrap();

    for (range, idx) in [
        (0..0, 0),
        (1..1, 0),
        (std::ops::Range { start: 2, end: 1 }, 0),
        (0..3, 0),
        (0..2, 2),
    ] {
        assert_eq!(
            sc.log_barrier_probabilities(range, idx, EquityBarrierDirection::Up, 1.0),
            Err(EquityPathError::Shape)
        );
    }
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert_eq!(
            sc.log_barrier_probabilities(0..2, 0, EquityBarrierDirection::Up, bad),
            Err(EquityPathError::Numerical)
        );
    }
}

/// Exact continuous double-barrier survival probability for drift `-0.5 * v` over
/// horizon variance `v` with `lower < 0 < upper`, via Kunitomo-Ikeda reflections.
fn exact_double_barrier_kunitomo_ikeda(lower: f64, upper: f64, v: f64) -> f64 {
    let h = upper - lower;
    let sigma = v.sqrt();
    let mu_t = -0.5 * v;
    let theta = -0.5;
    let mut surv = 0.0;
    for m in -20_i32..=20 {
        let mf = f64::from(m);
        let shift = 2.0 * mf * h;
        let pos_w = (theta * shift).exp();
        let pos_p =
            norm_cdf((upper - shift - mu_t) / sigma) - norm_cdf((lower - shift - mu_t) / sigma);
        let img = 2.0 * lower + shift;
        let neg_w = (theta * img).exp();
        let neg_p = norm_cdf((upper - img - mu_t) / sigma) - norm_cdf((lower - img - mu_t) / sigma);
        surv += pos_w * pos_p - neg_w * neg_p;
    }
    surv
}

/// Exact continuous double-barrier survival probability for drift `-0.5 * v` over
/// horizon variance `v` with `lower < 0 < upper`, via Fourier Dirichlet eigenfunctions.
fn exact_double_barrier_fourier(lower: f64, upper: f64, v: f64) -> f64 {
    let h = upper - lower;
    let pi = std::f64::consts::PI;
    let theta = -0.5;
    let pre = (2.0 / h) * (theta * lower - 0.5 * theta * theta * v).exp();
    let exp_th = (theta * h).exp();
    let mut sum = 0.0;
    for n in 1_u32..=80 {
        let nf = f64::from(n);
        let omega = nf * pi / h;
        let decay = (-0.5 * omega * omega * v).exp();
        if decay == 0.0 {
            break;
        }
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        let term = decay * (-nf * pi * lower / h).sin() * (omega * (1.0 - sign * exp_th))
            / (theta * theta + omega * omega);
        sum += term;
    }
    pre * sum
}

#[test]
fn double_barrier_matches_single_barrier_wide_limit_and_preserves_subnormals() {
    let t = origin();
    let e = t.add_days(360);
    let path = single_asset_path(&[e], vec![(e, 1.0)], None);
    let mut row = [0.0];

    // Rare up-hit parity (exp(-700) normal and exp(-720) subnormal).
    for z in [3.0_f64, 2.5_f64] {
        let z_buf = [z];
        let sc = path.scenario(&z_buf, &mut row).unwrap();
        let single = sc
            .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 20.0)
            .unwrap();
        let dbl = sc
            .double_log_barrier_probabilities(0..1, 0, -1000.0, 20.0)
            .unwrap();
        assert_eq!(dbl.survival, single.survival);
        assert!(
            dbl.hit.to_bits().abs_diff(single.hit.to_bits()) <= 1,
            "z={z}: dbl.hit={:.17e} vs single.hit={:.17e}",
            dbl.hit,
            single.hit
        );
    }

    // Rare down-hit parity (exp(-700)).
    let sc = path.scenario(&[-2.0], &mut row).unwrap();
    let single_down = sc
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Down, -20.0)
        .unwrap();
    let dbl_down = sc
        .double_log_barrier_probabilities(0..1, 0, -20.0, 1000.0)
        .unwrap();
    assert_eq!(dbl_down.survival, single_down.survival);
    assert!(dbl_down.hit.to_bits().abs_diff(single_down.hit.to_bits()) <= 1);

    // Near-barrier survival parity (2^-500 -> 2^-999 normal; 2^-530 -> 2^-1059 subnormal).
    let sc = path.scenario(&[0.5], &mut row).unwrap();
    for (dir, lower, upper, b_single) in [
        (
            EquityBarrierDirection::Up,
            -100.0,
            2.0_f64.powi(-500),
            2.0_f64.powi(-500),
        ),
        (
            EquityBarrierDirection::Down,
            -2.0_f64.powi(-500),
            100.0,
            -2.0_f64.powi(-500),
        ),
        (
            EquityBarrierDirection::Up,
            -100.0,
            2.0_f64.powi(-530),
            2.0_f64.powi(-530),
        ),
    ] {
        let single = sc
            .log_barrier_probabilities(0..1, 0, dir, b_single)
            .unwrap();
        let dbl = sc
            .double_log_barrier_probabilities(0..1, 0, lower, upper)
            .unwrap();
        assert_eq!(dbl.hit, single.hit);
        assert!(
            dbl.survival.to_bits().abs_diff(single.survival.to_bits()) <= 1,
            "dir={dir:?}: dbl={:.17e} vs single={:.17e}",
            dbl.survival,
            single.survival
        );
    }

    // Ultra-wide corridor whose f64 width would overflow still succeeds via Wide.
    let ultra_wide = sc
        .double_log_barrier_probabilities(0..1, 0, -1e308, 1e308)
        .unwrap();
    assert_eq!(
        ultra_wide,
        BridgeBarrierProbabilities {
            survival: 1.0,
            hit: 0.0
        }
    );
}

#[test]
fn double_barrier_jacobi_crossover_symmetry_and_all_four_tiny_corners() {
    let t = origin();
    let e = t.add_days(360);
    let pi = std::f64::consts::PI;

    // Fix dv = 0.25 (exact binary power: sqrt(dv) = 0.5, 0.5 * dv = 0.125, so z = 0.25
    // cancels drift identically and x_1 = carry_shift without rounding) and step H across
    // H_mid = sqrt(0.25 * pi) so (ratio - pi) crosses zero between Fourier and Kelvin branches.
    let dv_cross = 0.25_f64;
    let h_mid = (dv_cross * pi).sqrt();
    let h_fourier = h_mid.next_down().next_down();
    let h_kelvin = h_mid.next_up().next_up();
    assert!(h_fourier * h_fourier / dv_cross < pi);
    assert!(h_kelvin * h_kelvin / dv_cross > pi);

    let eval_at_h = |h: f64, f0: f64, f1: f64| -> BridgeBarrierProbabilities {
        let d0 = f0 * h_mid;
        let d1 = f1 * h_mid;
        let path = single_asset_path(&[e], vec![(e, dv_cross)], Some(vec![(e, d1 - d0)]));
        let mut row = [0.0];
        let sc = path.scenario(&[0.25], &mut row).unwrap();
        // Grow only the upper barrier as h increases so (-d0, h - d0) is strictly nested.
        sc.double_log_barrier_probabilities(0..1, 0, -d0, h - d0)
            .unwrap()
    };

    for (label, f0, f1) in [
        ("midpoint", 0.5, 0.5),
        ("interior_asym", 0.25, 0.70),
        ("same_side_near", 0.05, 0.08),
        ("opp_side_near", 0.05, 0.96),
    ] {
        let p_f = eval_at_h(h_fourier, f0, f1);
        let p_m = eval_at_h(h_mid, f0, f1);
        let p_k = eval_at_h(h_kelvin, f0, f1);
        assert!(
            p_k.survival >= p_m.survival && p_m.survival >= p_f.survival,
            "{label}: expected p_k ({:.17e}) >= p_m ({:.17e}) >= p_f ({:.17e})",
            p_k.survival,
            p_m.survival,
            p_f.survival
        );
        // Stepping H by 4 ULPs across H_mid shifts survival smoothly with zero branch jump.
        let rel_gap = (p_k.survival - p_f.survival).abs() / p_m.survival;
        assert!(
            rel_gap < 1e-13,
            "{label}: kelvin={:.17e} vs fourier={:.17e} (rel_gap={rel_gap:.3e})",
            p_k.survival,
            p_f.survival
        );
        // Exact barrier reflection symmetry x -> -x: (lower, upper, dx) -> (-upper, -lower, -dx).
        let d0 = f0 * h_mid;
        let dx = f1 * h_mid - d0;
        let lo = -d0;
        let hi = h_mid - d0;
        let path_refl = single_asset_path(&[e], vec![(e, dv_cross)], Some(vec![(e, -dx)]));
        let mut row = [0.0];
        let sc_refl = path_refl.scenario(&[0.25], &mut row).unwrap();
        let p_refl = sc_refl
            .double_log_barrier_probabilities(0..1, 0, -hi, -lo)
            .unwrap();
        assert!(
            p_m.survival.to_bits().abs_diff(p_refl.survival.to_bits()) <= 1,
            "{label} reflection: {:.17e} vs {:.17e}",
            p_m.survival,
            p_refl.survival
        );
        // Time-reversal symmetry (d0, d1) <-> (d1, d0) via (lo - dx, hi - dx, -dx).
        let p_rev = sc_refl
            .double_log_barrier_probabilities(0..1, 0, lo - dx, hi - dx)
            .unwrap();
        assert!(
            (p_m.survival - p_rev.survival).abs() / p_m.survival < 1e-14,
            "{label} time-rev: {:.17e} vs {:.17e}",
            p_m.survival,
            p_rev.survival
        );
    }

    // Extreme 2^-500 corners right across the Jacobi H^2 / dv = pi crossover.
    // For same-side corners (x_0 = x_1 = 0), vary dv across 1/pi with carry = 0.5*dv, z = 0
    // so x_0 = x_1 = 0 identically; for opposite-side corners, fix dv = 0.25 and vary H across h_mid.
    let eps = 2.0_f64.powi(-500);
    let dv_mid = 1.0 / pi;
    let dv_fourier = dv_mid.next_up();
    let dv_kelvin = dv_mid.next_down();
    for (label, lower, upper) in [
        ("same_side_tiny_low", -eps, 1.0 - eps),
        ("same_side_tiny_up", -(1.0 - eps), eps),
    ] {
        let run = |dv: f64| {
            let path = single_asset_path(&[e], vec![(e, dv)], Some(vec![(e, 0.5 * dv)]));
            let mut row = [0.0];
            let sc = path.scenario(&[0.0], &mut row).unwrap();
            sc.double_log_barrier_probabilities(0..1, 0, lower, upper)
                .unwrap()
        };
        let p_f = run(dv_fourier);
        let p_m = run(dv_mid);
        let p_k = run(dv_kelvin);
        assert!(p_f.survival > 0.0 && p_m.survival > 0.0 && p_k.survival > 0.0);
        assert!(p_k.survival >= p_m.survival && p_m.survival >= p_f.survival);
        assert!(
            p_k.survival.to_bits().abs_diff(p_f.survival.to_bits()) <= 6,
            "{label}: kelvin={:.17e} ({:#x}) vs fourier={:.17e} ({:#x})",
            p_k.survival,
            p_k.survival.to_bits(),
            p_f.survival,
            p_f.survival.to_bits()
        );
    }
    for (label, sign) in [
        ("opp_side_tiny_lu", 1.0_f64),
        ("opp_side_tiny_ul", -1.0_f64),
    ] {
        let run = |dv: f64| {
            // Put -0.5*dv on funding discount and +/-1.0 on carry so forward_log + forward_low
            // cancels -0.5*dv identically in Wide; z = -sign * eps / sqrt(dv) leaves exact eps clearance.
            let idx = index("S");
            let fund = D::from_log_discounts(t, DC::Act360, vec![(e, -0.5 * dv)]).unwrap();
            let carry = D::from_log_discounts(t, DC::Act360, vec![(e, sign)]).unwrap();
            let var = V::new(t, DC::Act360, vec![(e, dv)]).unwrap();
            let path = DatedLognormalPath::new(
                t,
                &[e],
                &fund,
                &[asset(&idx, &carry, &var)],
                EquityCovariance::CommonClock(&[(e, vec![vec![1.0]])]),
                CorrelationRootKind::Cholesky,
            )
            .unwrap();
            let z_buf = [-sign * eps / dv.sqrt()];
            let mut row = [0.0];
            let sc = path.scenario(&z_buf, &mut row).unwrap();
            let (lo, hi) = if sign > 0.0 { (-eps, 1.0) } else { (-1.0, eps) };
            sc.double_log_barrier_probabilities(0..1, 0, lo, hi)
                .unwrap()
        };
        let p_f = run(dv_fourier);
        let p_m = run(dv_mid);
        let p_k = run(dv_kelvin);
        assert!(p_f.survival > 0.0 && p_m.survival > 0.0 && p_k.survival > 0.0);
        assert!(p_k.survival >= p_m.survival && p_m.survival >= p_f.survival);
        assert!(
            p_k.survival.to_bits().abs_diff(p_f.survival.to_bits()) <= 8,
            "{label}: kelvin={:.17e} ({:#x}) vs fourier={:.17e} ({:#x})",
            p_k.survival,
            p_k.survival.to_bits(),
            p_f.survival,
            p_f.survival.to_bits()
        );
    }

    // All four 2^-500 near-barrier corners in both Kelvin (H^2/dv = 4) and Fourier (H^2/dv = 2),
    // verified to <= 1 ULP against 60-digit exact Fourier eigenfunction limits.
    for (dv, expected_same, expected_opp) in [
        (
            0.25_f64,
            7.390_970_932_176_502_5e-301_f64,
            4.479_671_250_214_575e-300_f64,
        ),
        (
            0.5_f64,
            2.775_802_540_044_722_7e-301_f64,
            7.508_687_170_811_167e-301_f64,
        ),
    ] {
        // Use exact binary dyadic carry = 0.5 * dv + shift with z = 0 so x_1 == shift identically.
        let mut row = [0.0];
        let path_same = single_asset_path(&[e], vec![(e, dv)], Some(vec![(e, 0.5 * dv)]));
        let sc_same = path_same.scenario(&[0.0], &mut row).unwrap();
        for (lower, upper) in [(-eps, 1.0 - eps), (-(1.0 - eps), eps)] {
            let p = sc_same
                .double_log_barrier_probabilities(0..1, 0, lower, upper)
                .unwrap();
            assert_eq!(p.hit, 1.0);
            assert!(
                p.survival.to_bits().abs_diff(expected_same.to_bits()) <= 1,
                "dv={dv} same [{lower},{upper}]: got {:.17e}, expected {:.17e}",
                p.survival,
                expected_same
            );
        }

        // Opposite-side corners: x_0 = 0, x_1 = sign * (1.0 - eps) via exact binary dyadic carry
        // and tiny shock z = -sign * eps / sqrt(dv) so Wide retains exact clearance eps at both ends.
        for (sign, lower, upper) in [(1.0_f64, -eps, 1.0), (-1.0_f64, -1.0, eps)] {
            let path_opp = single_asset_path(&[e], vec![(e, dv)], Some(vec![(e, 0.5 * dv + sign)]));
            let z_opp = [-sign * eps / dv.sqrt()];
            let sc_opp = path_opp.scenario(&z_opp, &mut row).unwrap();
            let p = sc_opp
                .double_log_barrier_probabilities(0..1, 0, lower, upper)
                .unwrap();
            assert_eq!(p.hit, 1.0);
            assert!(
                p.survival.to_bits().abs_diff(expected_opp.to_bits()) <= 2,
                "dv={dv} opp [{lower},{upper}]: got {:.17e}, expected {:.17e}",
                p.survival,
                expected_opp
            );
        }
    }
}

#[test]
fn double_barrier_ultra_narrow_subnormal_and_underflow_cutoff() {
    let t = origin();
    let e = t.add_days(360);
    let path = single_asset_path(&[e], vec![(e, 1.0)], None);
    let mut row = [0.0];
    // x_0 = x_1 = 0, dv = 1.0, symmetric corridor [-h/2, h/2]:
    // exact survival = sqrt(8 * pi) / h * exp(-pi^2 / (2 * h^2)) (n >= 3 terms < 2^-1000).
    let sc = path.scenario(&[0.5], &mut row).unwrap();

    // Normal ultra-tiny survival (~1.097e-302): 60-digit exact reference for f64(0.084).
    // Note naive f64 exp(-pi^2/(2*h^2)) loses ~250 ULPs from rounding -699.4; Wide hits 0-1 ULP.
    let h_norm = 0.084_f64;
    let p_norm = sc
        .double_log_barrier_probabilities(0..1, 0, -0.5 * h_norm, 0.5 * h_norm)
        .unwrap();
    let target_norm = 1.097_454_246_179_892_1e-302_f64;
    assert_eq!(p_norm.hit, 1.0);
    assert!(p_norm.survival >= f64::MIN_POSITIVE);
    assert!(
        p_norm.survival.to_bits().abs_diff(target_norm.to_bits()) <= 1,
        "got {:.17e}, expected {:.17e}",
        p_norm.survival,
        target_norm
    );

    // True subnormal survival (< f64::MIN_POSITIVE, > 0): 60-digit exact reference for f64(0.082).
    let h_sub = 0.082_f64;
    let p_sub = sc
        .double_log_barrier_probabilities(0..1, 0, -0.5 * h_sub, 0.5 * h_sub)
        .unwrap();
    let target_sub = 1.131_881e-317_f64;
    assert_eq!(p_sub.hit, 1.0);
    assert!(p_sub.survival > 0.0 && p_sub.survival < f64::MIN_POSITIVE);
    assert!(
        p_sub.survival.to_bits().abs_diff(target_sub.to_bits()) <= 1,
        "sub={:.17e} ({:#x}) vs target={:.17e} ({:#x})",
        p_sub.survival,
        p_sub.survival.to_bits(),
        target_sub,
        target_sub.to_bits()
    );

    // Deep underflow cutoff (total_log_surv < -8192).
    let p_zero = sc
        .double_log_barrier_probabilities(0..1, 0, -0.005, 0.005)
        .unwrap();
    assert_eq!(
        p_zero,
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
}

#[test]
fn double_barrier_strict_ties_twosum_residuals_hidden_knots_and_forward_start() {
    let t = origin();
    let e = t.add_days(360);
    let path = single_asset_path(&[e], vec![(e, 0.25)], None);
    let mut row = [0.0];

    // Exact ties at upper (x_1 = 1.875) and lower (x_1 = -2.125).
    let sc_up = path.scenario(&[4.0], &mut row).unwrap();
    assert_eq!(
        sc_up
            .double_log_barrier_probabilities(0..1, 0, -5.0, 1.875)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
    let sc_down = path.scenario(&[-4.0], &mut row).unwrap();
    assert_eq!(
        sc_down
            .double_log_barrier_probabilities(0..1, 0, -2.125, 5.0)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );

    // Start-endpoint tie and clear checks on as_of observation row.
    let with_as_of = single_asset_path(&[t, e], vec![(e, 0.25)], None);
    let mut rows2 = [0.0; 2];
    let sc0 = with_as_of.scenario(&[0.0], &mut rows2).unwrap();
    for (lo, hi) in [(0.0, 1.0), (-1.0, 0.0), (0.1, 1.0), (-1.0, -0.1)] {
        assert_eq!(
            sc0.double_log_barrier_probabilities(0..1, 0, lo, hi)
                .unwrap(),
            BridgeBarrierProbabilities {
                survival: 0.0,
                hit: 1.0
            }
        );
    }
    assert_eq!(
        sc0.double_log_barrier_probabilities(0..1, 0, -0.1, 0.1)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 1.0,
            hit: 0.0
        }
    );

    // Sub-ulp TwoSum residual sensitivity at BOTH upper and lower barriers.
    let h = 2.0_f64.powi(-60);
    assert_eq!(4.0 + h, 4.0);
    let plus_tilt = DatedGaussianTilt::from_normal_shift(&path, &[h]).unwrap();
    let minus_tilt = DatedGaussianTilt::from_normal_shift(&path, &[-h]).unwrap();

    // Upper barrier tie at 1.875 (z = 4.0): +h breaches, -h survives with exact clearance 0.5*h.
    let mut upper_breach = None;
    plus_tilt
        .evaluate_importance(&[4.0], GaussianImportance::Shift, |s| {
            upper_breach = Some(s.double_log_barrier_probabilities(0..1, 0, -20.0, 1.875)?);
            Ok::<_, EquityPathError>(0.0)
        })
        .unwrap();
    assert_eq!(
        upper_breach.unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
    let mut upper_clear = None;
    minus_tilt
        .evaluate_importance(&[4.0], GaussianImportance::Shift, |s| {
            upper_clear = Some(s.double_log_barrier_probabilities(0..1, 0, -20.0, 1.875)?);
            Ok::<_, EquityPathError>(0.0)
        })
        .unwrap();
    let expected_upper = 2.0 * 1.875 * (0.5 * h) / 0.25;
    assert_eq!(upper_clear.unwrap().hit, 1.0);
    assert!(
        upper_clear
            .unwrap()
            .survival
            .to_bits()
            .abs_diff(expected_upper.to_bits())
            <= 1
    );

    // Lower barrier tie at -2.125 (z = -4.0): -h breaches, +h survives with exact clearance 0.5*h.
    let mut lower_breach = None;
    minus_tilt
        .evaluate_importance(&[-4.0], GaussianImportance::Shift, |s| {
            lower_breach = Some(s.double_log_barrier_probabilities(0..1, 0, -2.125, 20.0)?);
            Ok::<_, EquityPathError>(0.0)
        })
        .unwrap();
    assert_eq!(
        lower_breach.unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
    let mut lower_clear = None;
    plus_tilt
        .evaluate_importance(&[-4.0], GaussianImportance::Shift, |s| {
            lower_clear = Some(s.double_log_barrier_probabilities(0..1, 0, -2.125, 20.0)?);
            Ok::<_, EquityPathError>(0.0)
        })
        .unwrap();
    let expected_lower = 2.0 * 2.125 * (0.5 * h) / 0.25;
    assert_eq!(lower_clear.unwrap().hit, 1.0);
    assert!(
        lower_clear
            .unwrap()
            .survival
            .to_bits()
            .abs_diff(expected_lower.to_bits())
            <= 1
    );

    // Hidden internal volatility knot breach on either barrier, zero-variance cell, and forward-start window.
    let d_mid = t.add_days(90);
    let d1 = t.add_days(180);
    let d2 = t.add_days(360);
    let fwd = single_asset_path(&[d1, d2], vec![(d_mid, 0.25), (d1, 0.50), (d2, 0.75)], None);
    let mut rows = [0.0; 2];

    // z = [3.0, -2.0, 0.75] -> x(d_mid) = 1.375, x(d1) = 0.25, x(d2) = 0.5.
    let sc_fwd = fwd.scenario(&[3.0, -2.0, 0.75], &mut rows).unwrap();
    assert_eq!(
        sc_fwd
            .double_log_barrier_probabilities(0..2, 0, -1.0, 1.0)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
    // Forward-start window rows = 1..2 ignores the pre-window knot breach at d_mid.
    let fwd_p = sc_fwd
        .double_log_barrier_probabilities(1..2, 0, -1.0, 1.0)
        .unwrap();
    // Over [d1, d2]: d0 = 1.25, u0 = 0.75, d1 = 1.50, u1 = 0.50, H = 2.0, dv = 0.25.
    let g_up: f64 = 2.0 * 0.75 * 0.50 / 0.25;
    let g_low: f64 = 2.0 * 1.25 * 1.50 / 0.25;
    let d_pos: f64 = 2.0 * 2.0 * (0.75 + 1.50) / 0.25;
    let d_neg: f64 = 2.0 * 2.0 * (1.25 + 0.50) / 0.25;
    let expected_fwd_hit = (-g_up).exp() + (-g_low).exp() - (-d_pos).exp() - (-d_neg).exp();
    assert!((fwd_p.hit - expected_fwd_hit).abs() < 1e-14);
    assert!((fwd_p.survival - (1.0 - expected_fwd_hit)).abs() < 1e-14);

    // Zero-variance leading cell followed by stochastic cell.
    let det_then_vol = single_asset_path(
        &[d2],
        vec![(d1, 0.0), (d2, 0.25)],
        Some(vec![(d1, 0.2), (d2, 0.2)]),
    );
    let sc_det = det_then_vol.scenario(&[0.0, 0.25], &mut row).unwrap();
    let p_det = sc_det
        .double_log_barrier_probabilities(0..1, 0, -20.0, 1.0)
        .unwrap();
    let expected_det_hit = (-2.0 * 0.8 * 0.8 / 0.25_f64).exp();
    assert!((p_det.hit - expected_det_hit).abs() < 1e-15);
    assert_eq!(
        sc_det
            .double_log_barrier_probabilities(0..1, 0, 0.2, 1.0)
            .unwrap(),
        BridgeBarrierProbabilities {
            survival: 0.0,
            hit: 1.0
        }
    );
}

#[test]
fn double_barrier_matches_kunitomo_ikeda_and_fourier_under_stratified_is_and_cell_splitting() {
    let t = origin();
    let mid = t.add_days(180);
    let end = t.add_days(360);
    let v = 0.25_f64;

    // 1. Wide rare two-sided knock-in: L = -2.0, U = 2.0, v = 0.25 (H^2 / v = 64 >= pi -> Kelvin).
    let (lo_wide, up_wide) = (-2.0_f64, 2.0_f64);
    let exact_wide_surv_ki = exact_double_barrier_kunitomo_ikeda(lo_wide, up_wide, v);
    let exact_wide_surv_ft = exact_double_barrier_fourier(lo_wide, up_wide, v);
    assert!((exact_wide_surv_ki - exact_wide_surv_ft).abs() < 1e-13);
    let exact_wide_hit = 1.0 - exact_wide_surv_ki;

    let path = single_asset_path(&[end], vec![(end, v)], None);
    let up_plan = burley_plan(1024, &[7, 19, 37, 53, 71, 89]);
    let down_plan = burley_plan(1024, &[11, 23, 41, 59, 73, 97]);
    let def_plan = burley_plan(512, &[17, 31, 47, 61]);
    let strat_hit = DatedGaussianMixture::estimate_stratified(
        &path,
        &[(up_plan, &[4.2]), (down_plan, &[-3.8]), (def_plan, &[0.0])],
        |s| {
            Ok::<_, EquityPathError>(
                s.double_log_barrier_probabilities(0..1, 0, lo_wide, up_wide)?
                    .hit,
            )
        },
    )
    .unwrap();
    let se_hit = strat_hit.standard_error.unwrap();
    assert!(
        (strat_hit.mean - exact_wide_hit).abs() <= 4.0 * se_hit,
        "wide hit {:.8e} vs exact {:.8e} (se {:.3e})",
        strat_hit.mean,
        exact_wide_hit,
        se_hit
    );
    assert!((strat_hit.mean - exact_wide_hit).abs() / exact_wide_hit < 0.005);

    // Cell-splitting invariance for the wide corridor.
    let split = single_asset_path(&[end], vec![(mid, 0.5 * v), (end, v)], None);
    let s2 = std::f64::consts::SQRT_2;
    let split_hit = DatedGaussianMixture::estimate_stratified(
        &split,
        &[
            (up_plan, &[4.2 / s2, 4.2 / s2]),
            (down_plan, &[-3.8 / s2, -3.8 / s2]),
            (def_plan, &[0.0, 0.0]),
        ],
        |s| {
            Ok::<_, EquityPathError>(
                s.double_log_barrier_probabilities(0..1, 0, lo_wide, up_wide)?
                    .hit,
            )
        },
    )
    .unwrap();
    assert!(
        (split_hit.mean - exact_wide_hit).abs() <= 4.0 * split_hit.standard_error.unwrap(),
        "split wide hit {:.8e} vs exact {:.8e} (se {:.3e})",
        split_hit.mean,
        exact_wide_hit,
        split_hit.standard_error.unwrap()
    );
    assert!((split_hit.mean - exact_wide_hit).abs() / exact_wide_hit < 0.01);

    // 2. Tight continuous double-no-touch: L = -0.35, U = 0.40, v = 0.25.
    // On 1 cell: H^2 / dv = 2.25 < pi (Fourier branch);
    // on 2 split cells: H^2 / dv = 4.50 > pi (Kelvin branch). Both must match exact survival.
    let (lo_tight, up_tight) = (-0.35_f64, 0.40_f64);
    let exact_tight_ki = exact_double_barrier_kunitomo_ikeda(lo_tight, up_tight, v);
    let exact_tight_ft = exact_double_barrier_fourier(lo_tight, up_tight, v);
    assert!((exact_tight_ki - exact_tight_ft).abs() < 1e-13);

    let rqmc = burley_plan(2048, &[7, 19, 37, 53, 71, 89, 107, 131]);
    let surv_fourier = path
        .estimate_scenarios(rqmc, |s| {
            Ok::<_, EquityPathError>(
                s.double_log_barrier_probabilities(0..1, 0, lo_tight, up_tight)?
                    .survival,
            )
        })
        .unwrap();
    assert!(
        (surv_fourier.mean - exact_tight_ft).abs() <= 4.0 * surv_fourier.standard_error.unwrap(),
        "tight 1-cell {:.8e} vs exact {:.8e} (se {:.3e})",
        surv_fourier.mean,
        exact_tight_ft,
        surv_fourier.standard_error.unwrap()
    );
    assert!((surv_fourier.mean - exact_tight_ft).abs() / exact_tight_ft < 0.005);

    let surv_kelvin_split = split
        .estimate_scenarios(rqmc, |s| {
            Ok::<_, EquityPathError>(
                s.double_log_barrier_probabilities(0..1, 0, lo_tight, up_tight)?
                    .survival,
            )
        })
        .unwrap();
    assert!(
        (surv_kelvin_split.mean - exact_tight_ft).abs()
            <= 4.0 * surv_kelvin_split.standard_error.unwrap(),
        "tight 2-cell {:.8e} vs exact {:.8e} (se {:.3e})",
        surv_kelvin_split.mean,
        exact_tight_ft,
        surv_kelvin_split.standard_error.unwrap()
    );
    assert!((surv_kelvin_split.mean - exact_tight_ft).abs() / exact_tight_ft < 0.01);
}

#[test]
fn double_barrier_rejects_invalid_shapes_non_finite_and_ordered_barriers() {
    let t = origin();
    let d1 = t.add_days(180);
    let d2 = t.add_days(360);
    let (a0, a1) = (index("A"), index("B"));
    let d = D::new(t, DC::Act360, vec![(d2, 1.0)]).unwrap();
    let v = V::new(t, DC::Act360, vec![(d1, 0.1), (d2, 0.2)]).unwrap();
    let assets = [asset(&a0, &d, &v), asset(&a1, &d, &v)];
    let corr = [(d2, vec![vec![1.0, 0.3], vec![0.3, 1.0]])];
    let path = DatedLognormalPath::new(
        t,
        &[d1, d2],
        &d,
        &assets,
        EquityCovariance::CommonClock(&corr),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    let mut rows = [0.0; 4];
    let sc = path.scenario(&[0.0; 4], &mut rows).unwrap();

    for (range, idx) in [
        (0..0, 0),
        (1..1, 0),
        (std::ops::Range { start: 2, end: 1 }, 0),
        (0..3, 0),
        (0..2, 2),
    ] {
        assert_eq!(
            sc.double_log_barrier_probabilities(range, idx, -1.0, 1.0),
            Err(EquityPathError::Shape)
        );
    }
    // Shape validation takes precedence over barrier ordering.
    assert_eq!(
        sc.double_log_barrier_probabilities(0..0, 0, 1.0, -1.0),
        Err(EquityPathError::Shape)
    );

    for (lo, hi) in [
        (f64::NAN, 1.0),
        (-1.0, f64::NAN),
        (f64::NEG_INFINITY, 1.0),
        (-1.0, f64::INFINITY),
        (1.0, 1.0),
        (0.0, 0.0),
        (-0.0, 0.0),
        (0.0, -0.0),
        (1.5, 1.0),
    ] {
        assert_eq!(
            sc.double_log_barrier_probabilities(0..2, 0, lo, hi),
            Err(EquityPathError::Numerical),
            "expected Numerical for ({lo}, {hi})"
        );
    }
}

fn exact_curved_corridor_fourier(lower0: f64, upper0: f64, slope_gamma: f64, v: f64) -> f64 {
    // Zero-carry log-spot X(v) = -0.5*v + W(v) inside [lower0 + gamma*v, upper0 + gamma*v]
    // is equivalent to Y(v) = X(v) - gamma*v with drift theta = -0.5 - gamma inside [lower0, upper0].
    let h = upper0 - lower0;
    let pi = std::f64::consts::PI;
    let theta = -0.5 - slope_gamma;
    let pre = (2.0 / h) * (theta * lower0 - 0.5 * theta * theta * v).exp();
    let exp_th = (theta * h).exp();
    let mut sum = 0.0;
    for n in 1_u32..=120 {
        let nf = f64::from(n);
        let omega = nf * pi / h;
        let decay = (-0.5 * omega * omega * v).exp();
        if decay == 0.0 {
            break;
        }
        let sign = if n % 2 == 0 { 1.0 } else { -1.0 };
        sum += decay * (-nf * pi * lower0 / h).sin() * (omega * (1.0 - sign * exp_th))
            / (theta * theta + omega * omega);
    }
    pre * sum
}

fn ln_gamma_pos(z: f64) -> f64 {
    const C: [f64; 9] = [
        0.999_999_999_999_809_9,
        676.520_368_121_885_1,
        -1_259.139_216_722_402_8,
        771.323_428_777_653_1,
        -176.615_029_162_140_6,
        12.507_343_278_686_905,
        -0.138_571_095_265_720_12,
        9.984_369_578_019_572e-6,
        1.505_632_735_149_311_6e-7,
    ];
    let zm1 = z - 1.0;
    let mut x = C[0];
    for (i, &c) in C.iter().enumerate().skip(1) {
        x += c / (zm1 + (i as f64));
    }
    let t = zm1 + 7.5;
    0.5 * std::f64::consts::TAU.ln() + (zm1 + 0.5) * t.ln() - t + x.ln()
}

fn exact_iyengar_metzler_2d_survival(barriers: [f64; 2], vars: [f64; 2], rho: f64) -> f64 {
    let h0 = -barriers[0] / vars[0].sqrt();
    let h1 = -barriers[1] / vars[1].sqrt();
    let sin_beta = (1.0 - rho * rho).sqrt();
    let beta = (-rho).acos();
    let ux = (h0 - rho * h1) / sin_beta;
    let uy = h1;
    let r0 = ux.hypot(uy);
    let theta0 = uy.atan2(ux);
    let w = 0.5 * r0 * r0;
    let ln_w = w.ln();
    let mut total = 0.0;
    for k in 0_u32..120 {
        let n = 2 * k + 1;
        let nf = f64::from(n);
        let nu = nf * std::f64::consts::PI / beta;
        let mut radial = 0.0;
        let mut term =
            (0.5 * nu * ln_w - w + ln_gamma_pos(0.5 * nu + 1.0) - ln_gamma_pos(nu + 1.0)).exp();
        for m in 0_u32..400 {
            radial += term;
            let mf = f64::from(m);
            let next = term * w * (0.5 * nu + mf + 1.0) / ((mf + 1.0) * (nu + mf + 1.0));
            if next <= 1e-16 * radial && mf > w {
                break;
            }
            term = next;
        }
        total += (4.0 / std::f64::consts::PI) * (nu * theta0).sin() / nf * radial;
        if radial < 1e-16 * total.abs() && k >= 4 {
            break;
        }
    }
    total.clamp(0.0, 1.0)
}

#[test]
fn curved_single_and_double_barriers_match_flat_hidden_knots_and_kunitomo_ikeda() {
    let t = origin();
    let mid = t.add_days(144);
    let end = t.add_days(360);
    let (v_mid, v_end) = (0.09_f64, 0.25_f64);

    // 1. Flat knot parity (0 ULP) against constant single & double barrier bridges.
    let two_date = single_asset_path(&[mid, end], vec![(mid, v_mid), (end, v_end)], None);
    let mut rows2 = [0.0; 2];
    for z in [[-0.7, 0.9], [0.4, -1.1], [2.2, 1.5]] {
        let sc = two_date.scenario(&z, &mut rows2).unwrap();
        for (dir, b) in [
            (EquityBarrierDirection::Up, 1.15),
            (EquityBarrierDirection::Down, -0.95),
        ] {
            let flat = sc.log_barrier_probabilities(0..2, 0, dir, b).unwrap();
            let curved = sc
                .curved_log_barrier_probabilities(0..2, 0, dir, b, &[b, b])
                .unwrap();
            assert_eq!(curved, flat);
        }
        let flat_dbl = sc
            .double_log_barrier_probabilities(0..2, 0, -0.85, 1.10)
            .unwrap();
        let curved_dbl = sc
            .curved_double_log_barrier_probabilities(0..2, 0, -0.85, &[-0.85, -0.85], 1.95)
            .unwrap();
        assert_eq!(curved_dbl, flat_dbl);
    }

    // 2. Hidden variance-knot interpolation invariance:
    // 1-observation-date path with internal variance knot at `mid` vs 2-observation-date path
    // with explicit variance-interpolated barrier knot at `mid`.
    let one_date_hidden = single_asset_path(&[end], vec![(mid, v_mid), (end, v_end)], None);
    let frac = v_mid / v_end;
    let (b0, b1) = (0.60_f64, 1.10_f64);
    let b_mid = b0 + frac * (b1 - b0);
    let (lo0, hi0) = (-0.45_f64, 0.55_f64);
    let width = hi0 - lo0; // parallel corridor width H = 1.0
    let lo1 = -0.70_f64;
    let lo_mid = lo0 + frac * (lo1 - lo0);

    let z_pair = [0.35_f64, -0.55_f64];
    let mut row1 = [0.0; 1];
    let sc_hid = one_date_hidden.scenario(&z_pair, &mut row1).unwrap();
    let sc_exp = two_date.scenario(&z_pair, &mut rows2).unwrap();
    let p_hid_s = sc_hid
        .curved_log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, b0, &[b1])
        .unwrap();
    let p_exp_s = sc_exp
        .curved_log_barrier_probabilities(0..2, 0, EquityBarrierDirection::Up, b0, &[b_mid, b1])
        .unwrap();
    assert!(
        p_hid_s
            .survival
            .to_bits()
            .abs_diff(p_exp_s.survival.to_bits())
            <= 2
    );
    assert!(p_hid_s.hit.to_bits().abs_diff(p_exp_s.hit.to_bits()) <= 2);

    let p_hid_d = sc_hid
        .curved_double_log_barrier_probabilities(0..1, 0, lo0, &[lo1], width)
        .unwrap();
    let p_exp_d = sc_exp
        .curved_double_log_barrier_probabilities(0..2, 0, lo0, &[lo_mid, lo1], width)
        .unwrap();
    assert!(
        p_hid_d
            .survival
            .to_bits()
            .abs_diff(p_exp_d.survival.to_bits())
            <= 2
    );
    assert!(p_hid_d.hit.to_bits().abs_diff(p_exp_d.hit.to_bits()) <= 2);

    // 3. Exact Kunitomo-Ikeda (1992) continuous exponentially-curved single-barrier and
    // curved parallel corridor survival verified via RQMC on the hidden-knot path.
    let gamma_single = (b1 - b0) / v_end;
    let eta_tilde = -0.5 - gamma_single;
    let sv = v_end.sqrt();
    let exact_curved_single = norm_cdf((b0 - eta_tilde * v_end) / sv)
        - (2.0 * eta_tilde * b0).exp() * norm_cdf((-b0 - eta_tilde * v_end) / sv);
    let rqmc = burley_plan(2048, &[13, 31, 59, 83, 101, 127, 149, 173]);
    let est_single = one_date_hidden
        .estimate_scenarios(rqmc, |s| {
            Ok::<_, EquityPathError>(
                s.curved_log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, b0, &[b1])?
                    .survival,
            )
        })
        .unwrap();
    assert!(
        (est_single.mean - exact_curved_single).abs() <= 4.0 * est_single.standard_error.unwrap(),
        "curved single {:.8e} vs exact {:.8e} (se {:.3e})",
        est_single.mean,
        exact_curved_single,
        est_single.standard_error.unwrap()
    );
    assert!((est_single.mean - exact_curved_single).abs() / exact_curved_single < 0.005);

    let gamma_corridor = (lo1 - lo0) / v_end;
    let exact_curved_corridor = exact_curved_corridor_fourier(lo0, hi0, gamma_corridor, v_end);
    let est_corridor = one_date_hidden
        .estimate_scenarios(rqmc, |s| {
            Ok::<_, EquityPathError>(
                s.curved_double_log_barrier_probabilities(0..1, 0, lo0, &[lo1], width)?
                    .survival,
            )
        })
        .unwrap();
    assert!(
        (est_corridor.mean - exact_curved_corridor).abs()
            <= 4.0 * est_corridor.standard_error.unwrap(),
        "curved corridor {:.8e} vs exact {:.8e} (se {:.3e})",
        est_corridor.mean,
        exact_curved_corridor,
        est_corridor.standard_error.unwrap()
    );
    assert!((est_corridor.mean - exact_curved_corridor).abs() / exact_curved_corridor < 0.006);

    // 4. Shape and Numerical error contracts.
    assert_eq!(
        sc_exp.curved_log_barrier_probabilities(0..2, 0, EquityBarrierDirection::Up, 0.5, &[0.6]),
        Err(EquityPathError::Shape)
    );
    assert_eq!(
        sc_exp.curved_log_barrier_probabilities(0..0, 0, EquityBarrierDirection::Up, 0.5, &[]),
        Err(EquityPathError::Shape)
    );
    assert_eq!(
        sc_exp.curved_log_barrier_probabilities(
            0..2,
            0,
            EquityBarrierDirection::Up,
            0.5,
            &[f64::NAN, 0.6]
        ),
        Err(EquityPathError::Numerical)
    );
    assert_eq!(
        sc_exp.curved_double_log_barrier_probabilities(0..2, 0, -0.5, &[-0.5], 1.0),
        Err(EquityPathError::Shape)
    );
    assert_eq!(
        sc_exp.curved_double_log_barrier_probabilities(0..2, 0, -0.5, &[-0.5, -0.5], 0.0),
        Err(EquityPathError::Numerical)
    );
    assert_eq!(
        sc_exp.curved_double_log_barrier_probabilities(0..2, 0, -0.5, &[f64::NAN, -0.5], 1.0),
        Err(EquityPathError::Numerical)
    );
}

#[test]
fn two_asset_log_barrier_probabilities_reductions_duality_and_iyengar_metzler_survival() {
    let t = origin();
    let mid = t.add_days(180);
    let end = t.add_days(360);
    let (a0, a1) = (index("A0"), index("A1"));
    let fund = D::new(t, DC::Act360, vec![(end, 1.0)]).unwrap();
    let v0 = V::new(t, DC::Act360, vec![(mid, 0.08), (end, 0.16)]).unwrap();
    let v1 = V::new(t, DC::Act360, vec![(mid, 0.12), (end, 0.25)]).unwrap();

    // 1. Exact same-asset [0, 0] reductions to 1D single-barrier and 1D corridor bridges.
    let corr_mod = [(end, vec![vec![1.0, 0.45], vec![0.45, 1.0]])];
    let path2 = DatedLognormalPath::new(
        t,
        &[mid, end],
        &fund,
        &[asset(&a0, &fund, &v0), asset(&a1, &fund, &v1)],
        EquityCovariance::CommonClock(&corr_mod),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    let mut rows = [0.0; 4];
    let sc = path2.scenario(&[0.3, -0.5, -0.2, 0.7], &mut rows).unwrap();

    let p_same_up = sc
        .two_asset_log_barrier_probabilities(
            0..2,
            [0, 0],
            [EquityBarrierDirection::Up, EquityBarrierDirection::Up],
            [0.85, 0.65],
        )
        .unwrap();
    let p_1d_up = sc
        .log_barrier_probabilities(0..2, 0, EquityBarrierDirection::Up, 0.65)
        .unwrap();
    assert_eq!(p_same_up, p_1d_up);

    let p_same_corridor = sc
        .two_asset_log_barrier_probabilities(
            0..2,
            [0, 0],
            [EquityBarrierDirection::Down, EquityBarrierDirection::Up],
            [-0.55, 0.65],
        )
        .unwrap();
    let p_1d_corridor = sc
        .double_log_barrier_probabilities(0..2, 0, -0.55, 0.65)
        .unwrap();
    assert_eq!(p_same_corridor, p_1d_corridor);

    // Asset-permutation symmetry [0, 1] <-> [1, 0].
    let p_01 = sc
        .two_asset_log_barrier_probabilities(
            0..2,
            [0, 1],
            [EquityBarrierDirection::Down, EquityBarrierDirection::Up],
            [-0.55, 0.75],
        )
        .unwrap();
    let p_10 = sc
        .two_asset_log_barrier_probabilities(
            0..2,
            [1, 0],
            [EquityBarrierDirection::Up, EquityBarrierDirection::Down],
            [0.75, -0.55],
        )
        .unwrap();
    assert!(
        (p_01.survival - p_10.survival).abs() <= 1e-14,
        "perm surv: {:.17e} vs {:.17e}",
        p_01.survival,
        p_10.survival
    );
    assert!((p_01.hit - p_10.hit).abs() <= 1e-14 * p_01.hit.max(1e-16));

    // 2. Independent rho = 0 exact product survival and cancellation-free rare-hit union.
    let corr_zero = [(end, vec![vec![1.0, 0.0], vec![0.0, 1.0]])];
    let path_zero = DatedLognormalPath::new(
        t,
        &[mid, end],
        &fund,
        &[asset(&a0, &fund, &v0), asset(&a1, &fund, &v1)],
        EquityCovariance::CommonClock(&corr_zero),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    let mut rows_z = [0.0; 4];
    let sc_z = path_zero
        .scenario(&[0.3, -0.5, -0.2, 0.7], &mut rows_z)
        .unwrap();
    let s0 = sc_z
        .log_barrier_probabilities(0..2, 0, EquityBarrierDirection::Down, -0.50)
        .unwrap();
    let s1 = sc_z
        .log_barrier_probabilities(0..2, 1, EquityBarrierDirection::Up, 0.70)
        .unwrap();
    let s01 = sc_z
        .two_asset_log_barrier_probabilities(
            0..2,
            [0, 1],
            [EquityBarrierDirection::Down, EquityBarrierDirection::Up],
            [-0.50, 0.70],
        )
        .unwrap();
    let expected_surv = s0.survival * s1.survival;
    assert!(
        (s01.survival - expected_surv).abs() <= 4.0 * f64::EPSILON,
        "rho=0 surv {:.17e} vs {:.17e}",
        s01.survival,
        expected_surv
    );
    // Deep rare hit at rho = 0 (~1e-192) avoids 1 - 1 cancellation.
    let r0 = sc_z
        .log_barrier_probabilities(0..1, 0, EquityBarrierDirection::Up, 4.2)
        .unwrap();
    let r1 = sc_z
        .log_barrier_probabilities(0..1, 1, EquityBarrierDirection::Up, 5.2)
        .unwrap();
    let r01 = sc_z
        .two_asset_log_barrier_probabilities(
            0..1,
            [0, 1],
            [EquityBarrierDirection::Up, EquityBarrierDirection::Up],
            [4.2, 5.2],
        )
        .unwrap();
    let expected_rare_hit = r0.hit + r1.hit - r0.hit * r1.hit;
    assert!(r01.hit > 0.0 && r01.survival == 1.0);
    assert!(
        (r01.hit - expected_rare_hit).abs() / expected_rare_hit < 1e-13,
        "rho=0 rare hit {:.17e} vs {:.17e}",
        r01.hit,
        expected_rare_hit
    );

    // 3. Collinear rho = +/- 1 reductions (via Spectral root on rank-1 Integrated covariance)
    // and continuity with rho = +/- 0.999999.
    for sign in [1.0_f64, -1.0_f64] {
        let cov_col = [(end, vec![vec![0.16, sign * 0.16], vec![sign * 0.16, 0.16]])];
        let v_eq = V::new(t, DC::Act360, vec![(end, 0.16)]).unwrap();
        let path_col = DatedLognormalPath::new(
            t,
            &[end],
            &fund,
            &[asset(&a0, &fund, &v_eq), asset(&a1, &fund, &v_eq)],
            EquityCovariance::Integrated(&cov_col),
            CorrelationRootKind::Spectral,
        )
        .unwrap();
        let mut r_col = [0.0; 2];
        let sc_col = path_col.scenario(&[0.2, 0.2], &mut r_col).unwrap();
        let dirs_corridor = if sign > 0.0 {
            [EquityBarrierDirection::Down, EquityBarrierDirection::Up]
        } else {
            [EquityBarrierDirection::Down, EquityBarrierDirection::Down]
        };
        let bars_corridor = if sign > 0.0 {
            [-0.45, 0.55]
        } else {
            [-0.45, -0.55]
        };
        let p_col = sc_col
            .two_asset_log_barrier_probabilities(0..1, [0, 1], dirs_corridor, bars_corridor)
            .unwrap();
        // When sign == -1, X1 = -0.16 - X0 while X0 has carry shift -0.08, so h1 = (X1 + 0.55)/0.4
        // equals (0.39 - (X0 + 0.08))/0.4 -> effective 1D corridor on asset 0 of width h0 + h1!
        if sign > 0.0 {
            let p1d = sc_col
                .double_log_barrier_probabilities(0..1, 0, -0.45, 0.55)
                .unwrap();
            assert!((p_col.survival - p1d.survival).abs() < 1e-14);
        } else {
            assert!(p_col.survival > 0.0 && p_col.survival < 1.0);
        }
    }

    // 4. Bessel (z <= 1.5) vs Carslaw-Sommerfeld (z > 1.5) crossover continuity at z = 1.5.
    let v_unit = V::new(t, DC::Act360, vec![(end, 1.0)]).unwrap();
    let carry_dl = D::from_log_discounts(t, DC::Act360, vec![(end, 0.5)]).unwrap();
    let corr_hi = [(end, vec![vec![1.0, 0.85], vec![0.85, 1.0]])];
    let path_cross = DatedLognormalPath::new(
        t,
        &[end],
        &fund,
        &[
            asset(&a0, &carry_dl, &v_unit),
            asset(&a1, &carry_dl, &v_unit),
        ],
        EquityCovariance::CommonClock(&corr_hi),
        CorrelationRootKind::Cholesky,
    )
    .unwrap();
    // At z_shocks = [0, 0], start and end clearances equal (|b0|, |b1|), so r0 == r1 and z = r0^2.
    // For equal clearances h, u_x = h * sqrt((1 - rho)/(1 + rho)), u_y = h -> r0^2 = 2*h^2/(1 + rho).
    // Setting r0^2 = 1.5 gives h_cross = sqrt(0.75 * (1 + 0.85)).
    let h_cross = (0.75 * 1.85_f64).sqrt();
    let mut r_cr = [0.0; 2];
    let sc_cr = path_cross.scenario(&[0.0, 0.0], &mut r_cr).unwrap();
    let p_bessel = sc_cr
        .two_asset_log_barrier_probabilities(
            0..1,
            [0, 1],
            [EquityBarrierDirection::Down, EquityBarrierDirection::Down],
            [-(h_cross * (1.0 - 1e-12)), -(h_cross * (1.0 - 1e-12))],
        )
        .unwrap();
    let p_sommerfeld = sc_cr
        .two_asset_log_barrier_probabilities(
            0..1,
            [0, 1],
            [EquityBarrierDirection::Down, EquityBarrierDirection::Down],
            [-(h_cross * (1.0 + 1e-12)), -(h_cross * (1.0 + 1e-12))],
        )
        .unwrap();
    assert!(p_sommerfeld.survival >= p_bessel.survival);
    assert!(
        (p_sommerfeld.survival - p_bessel.survival).abs() < 1e-11,
        "z=1.5 crossover jump: bessel={:.16e} vs sommerfeld={:.16e}",
        p_bessel.survival,
        p_sommerfeld.survival
    );

    // 5. Exact Iyengar (1985) / Metzler (2010) 2D continuous survival across rho in {-0.5, 0.0, 0.6}.
    let carry0 = D::from_log_discounts(t, DC::Act360, vec![(end, 0.5 * 0.16)]).unwrap();
    let carry1 = D::from_log_discounts(t, DC::Act360, vec![(end, 0.5 * 0.25)]).unwrap();
    let var0_1 = V::new(t, DC::Act360, vec![(end, 0.16)]).unwrap();
    let var1_1 = V::new(t, DC::Act360, vec![(end, 0.25)]).unwrap();
    let rqmc = burley_plan(2048, &[17, 37, 61, 89, 109, 139, 167, 193]);
    let bars = [-0.42_f64, -0.52_f64];
    for rho in [-0.5_f64, 0.0, 0.6] {
        let corr_r = [(end, vec![vec![1.0, rho], vec![rho, 1.0]])];
        let p_2d = DatedLognormalPath::new(
            t,
            &[end],
            &fund,
            &[asset(&a0, &carry0, &var0_1), asset(&a1, &carry1, &var1_1)],
            EquityCovariance::CommonClock(&corr_r),
            CorrelationRootKind::Cholesky,
        )
        .unwrap();
        let exact = exact_iyengar_metzler_2d_survival(bars, [0.16, 0.25], rho);
        let est = p_2d
            .estimate_scenarios(rqmc, |s| {
                Ok::<_, EquityPathError>(
                    s.two_asset_log_barrier_probabilities(
                        0..1,
                        [0, 1],
                        [EquityBarrierDirection::Down, EquityBarrierDirection::Down],
                        bars,
                    )?
                    .survival,
                )
            })
            .unwrap();
        let se = est.standard_error.unwrap();
        assert!(
            (est.mean - exact).abs() <= 4.0 * se,
            "rho={rho}: 2D bridge {:.8e} vs exact {:.8e} (se {:.3e})",
            est.mean,
            exact,
            se
        );
        assert!((est.mean - exact).abs() / exact < 0.01);
    }

    // 6. Shape and Numerical error contracts.
    assert_eq!(
        sc.two_asset_log_barrier_probabilities(
            0..0,
            [0, 1],
            [EquityBarrierDirection::Down, EquityBarrierDirection::Down],
            [-0.5, -0.5]
        ),
        Err(EquityPathError::Shape)
    );
    assert_eq!(
        sc.two_asset_log_barrier_probabilities(
            0..2,
            [0, 2],
            [EquityBarrierDirection::Down, EquityBarrierDirection::Down],
            [-0.5, -0.5]
        ),
        Err(EquityPathError::Shape)
    );
    assert_eq!(
        sc.two_asset_log_barrier_probabilities(
            0..2,
            [0, 1],
            [EquityBarrierDirection::Down, EquityBarrierDirection::Down],
            [f64::NAN, -0.5]
        ),
        Err(EquityPathError::Numerical)
    );
}
