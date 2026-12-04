use ql_instruments::{
    DatedEquityIndex as Index, EquityDiscountCurve as D, EquityVarianceCurve as V,
};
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
