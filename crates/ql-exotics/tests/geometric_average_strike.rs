use ql_ad::Dual;
use ql_exotics::{
    GeometricAsianError, GeometricAsianFixing as Point,
    try_price_discrete_geometric_average_strike as price,
};
use ql_instruments::OptionType::{Call, Put};

fn flat(t: f64) -> Point {
    Point {
        time: t,
        forward: 100.0 * (0.03 * t).exp(),
        total_variance: 0.04 * t,
    }
}
fn close(got: f64, expected: f64, tol: f64) {
    assert!(
        (got - expected).abs() <= tol,
        "{got} != {expected} (tol {tol})"
    );
}

#[test]
fn quantlib_average_strike_and_delayed_fixing() {
    // QuantLib asianoptions.cpp, deb55dc: first fixing is 36 days *after* valuation.
    let pts: Vec<_> = (1..=10).map(|i| flat(f64::from(i) / 10.0)).collect();
    let df = (-0.06_f64).exp();
    close(
        price(&[], &pts, flat(1.0), df, Call).unwrap(),
        4.95620,
        1e-5,
    );
    close(
        price(&[], &pts, flat(1.0), df, Put).unwrap(),
        3.33947165675125,
        1e-12,
    );

    for side in [Call, Put] {
        let expected = 100.0
            * (-0.03_f64 * 0.5).exp()
            * ql_vol::black76_price(
                (0.03_f64 * 0.5).exp(),
                1.0,
                0.2,
                0.5,
                (-0.06_f64 * 0.5).exp(),
                side.is_call(),
            );
        close(
            price(&[], &[flat(0.5)], flat(1.0), df, side).unwrap(),
            expected,
            2e-13,
        );
    }
}

#[test]
fn nonflat_zero_vol_and_coincident_fixings() {
    let term = Point {
        total_variance: 0.0,
        ..flat(1.0)
    };
    let early = Point {
        time: 0.5,
        forward: 100.0 * (-0.01_f64).exp(),
        total_variance: 0.0,
    };
    let df = (-0.06_f64).exp();
    let average = (early.forward * term.forward).sqrt();
    for side in [Call, Put] {
        let gap = if side.is_call() {
            term.forward - average
        } else {
            average - term.forward
        };
        close(
            price(&[], &[early, term], term, df, side).unwrap(),
            df * gap.max(0.0),
            2e-14,
        );
        let terminal = flat(157.0 / 360.0);
        assert_eq!(price(&[], &[terminal; 7], terminal, df, side).unwrap(), 0.0);
    }
}

#[test]
fn nearly_coincident_variances_preserve_small_positive_time_value() {
    let t = Point {
        time: 1.0,
        forward: 100.0,
        total_variance: 1.0,
    };
    let t1 = f64::from_bits(1.0_f64.to_bits() - 1);
    let p = Point {
        time: t1,
        total_variance: t1,
        ..t
    };
    // E[S_T] = E[S_1] = 100, Black ATM with variance V_T - V_1.
    let v = (1.0 - t1).sqrt();
    let expected = 100.0 * v / std::f64::consts::TAU.sqrt();
    for side in [Call, Put] {
        close(
            price(&[], &[p], t, 1.0, side).unwrap(),
            expected,
            expected * 1e-6,
        );
    }
}

#[test]
fn tiny_atm_spread_does_not_subtract_coincident_black_cdfs() {
    let today = Point {
        time: 0.0,
        total_variance: 0.0,
        forward: 100.0,
    };
    for vol in [1e-9, 1e-21] {
        let terminal = Point {
            time: 1.0,
            total_variance: vol * vol,
            ..today
        };
        let expected = 100.0 * vol / std::f64::consts::TAU.sqrt();
        for side in [Call, Put] {
            close(
                price(&[], &[today], terminal, 1.0, side).unwrap(),
                expected,
                expected * 1e-13,
            );
        }
    }
}

#[test]
fn history_and_nonflat_variance_match_pairwise_covariance() {
    let past: [f64; 2] = [87.0, 105.0];
    let terminal: Point = Point {
        time: 2.0,
        forward: 101.0,
        total_variance: 0.13,
    };
    let pts = [
        Point {
            time: 0.2,
            forward: 97.0,
            total_variance: 0.009,
        },
        Point {
            time: 0.77,
            forward: 103.0,
            total_variance: 0.04,
        },
        terminal,
    ];
    let n = 5.0;
    let mut log_g = past.iter().map(|p| p.ln()).sum::<f64>();
    let mut var_g = 0.0;
    let mut cov = 0.0;
    for p in &pts {
        log_g += p.forward.ln() - 0.5 * p.total_variance;
        cov += p.total_variance / n;
        for q in &pts {
            var_g += p.total_variance.min(q.total_variance) / (n * n);
        }
    }
    let eg = (log_g / n + 0.5 * var_g).exp();
    let v = terminal.total_variance + var_g - 2.0 * cov;
    for side in [Call, Put] {
        close(
            price(&past, &pts, terminal, 0.91, side).unwrap(),
            ql_vol::black76_price(101.0, eg, v.sqrt(), 1.0, 0.91, side.is_call()),
            1e-12,
        );
        close(
            price(&past, &[], terminal, 0.91, side).unwrap(),
            ql_vol::black76_price(
                101.0,
                (87.0_f64 * 105.0).sqrt(),
                0.13_f64.sqrt(),
                1.0,
                0.91,
                side.is_call(),
            ),
            1e-12,
        );
    }
    close(
        price(&past, &pts, terminal, 0.91, Call).unwrap()
            - price(&past, &pts, terminal, 0.91, Put).unwrap(),
        0.91 * (terminal.forward - eg),
        2e-13,
    );
}

#[test]
fn forward_and_variance_sensitivities_agree_with_bumps() {
    let p = flat(0.25);
    let t = flat(1.0);
    let d = Dual::<2>::from_value;
    let p_ad = Point {
        time: p.time,
        forward: Dual::variable(p.forward, 0),
        total_variance: Dual::variable(p.total_variance, 1),
    };
    let t_ad = Point {
        time: t.time,
        forward: d(t.forward),
        total_variance: d(t.total_variance),
    };
    let y = price(&[d(88.)], &[p_ad], t_ad, d(0.9), Put).unwrap();
    let value = |forward, total_variance| {
        price(
            &[88.],
            &[Point {
                forward,
                total_variance,
                ..p
            }],
            t,
            0.9,
            Put,
        )
        .unwrap()
    };
    let h = 1e-4;
    close(
        y.d[0],
        (value(p.forward + h, p.total_variance) - value(p.forward - h, p.total_variance))
            / (2. * h),
        1e-8,
    );
    let h = 1e-6;
    close(
        y.d[1],
        (value(p.forward, p.total_variance + h) - value(p.forward, p.total_variance - h))
            / (2. * h),
        1e-7,
    );
}

#[test]
fn rejects_invalid_fixings_and_nonfinite_lanes() {
    let t = flat(1.0);
    for pts in [
        vec![flat(0.7), flat(0.5)],
        vec![flat(2.0)],
        vec![Point { time: 0., ..t }],
        vec![Point { forward: 1.0, ..t }],
        vec![Point {
            time: 0.5,
            total_variance: 0.06,
            ..t
        }],
    ] {
        assert_eq!(
            price(&[], &pts, t, 1., Call),
            Err(GeometricAsianError::InvalidSchedule)
        );
    }
    assert_eq!(
        price(&[], &[], t, 1., Call),
        Err(GeometricAsianError::EmptyAverage)
    );
    for p in [0., -1., f64::NAN, f64::INFINITY] {
        assert!(price(&[p], &[], t, 1., Call).is_err());
        assert!(price(&[100.], &[], t, p, Call).is_err());
    }
    let t = Point {
        time: 1.,
        forward: Dual::<1>::from_value(100.),
        total_variance: Dual::from_value(0.04),
    };
    let mut past = Dual::from_value(99.);
    past.d[0] = f64::NAN;
    assert!(price(&[past], &[], t, Dual::from_value(1.), Call).is_err());

    // Out-of-order schedule error must leave active ArenaTape unmodified.
    let guard = ql_ad::TapeScope::guard();
    let (p0, f1, v1, f2, v2, ft, vt, df) = ql_ad::TapeScope::with_active(|tape| {
        (
            tape.input(98.0),
            tape.input(101.0),
            tape.input(0.02),
            tape.input(102.0),
            tape.input(0.03),
            tape.input(103.0),
            tape.input(0.04),
            tape.input(0.97),
        )
    });
    let before = ql_ad::TapeScope::with_active(|tape| tape.len());
    let err = price(
        &[p0],
        &[
            Point {
                time: 0.7,
                forward: f1,
                total_variance: v1,
            },
            Point {
                time: 0.5,
                forward: f2,
                total_variance: v2,
            },
        ],
        Point {
            time: 1.0,
            forward: ft,
            total_variance: vt,
        },
        df,
        Call,
    );
    assert_eq!(err, Err(GeometricAsianError::InvalidSchedule));
    assert_eq!(ql_ad::TapeScope::with_active(|tape| tape.len()), before);
    drop(guard.stop());
}

#[test]
fn opposite_fixing_moves_retain_the_quadratic_geometric_shortfall() {
    let h = f64::EPSILON;
    let terminal = Point {
        time: 1.,
        forward: 1.,
        total_variance: 0.,
    };
    // 1 - sqrt((1+h)(1-h)) = h²/(1+sqrt(1-h²)).
    let expected = h * h / 2.;
    let prices = [1. + h, 1. - h];
    close(
        price(&prices, &[], terminal, 1., Call).unwrap(),
        expected,
        1e-46,
    );
    let known = prices.map(Dual::<1>::from_value);
    let terminal = Point {
        time: 1.,
        forward: Dual::new(1., 0),
        total_variance: Dual::from_value(0.),
    };
    let pv = price(&known, &[], terminal, Dual::from_value(1.), Call).unwrap();
    close(pv.val, expected, 1e-46);
    close(pv.d[0], 1., 1e-14);
}

#[test]
fn tiny_weighted_variance_retains_its_representable_standard_deviation() {
    let v = f64::from_bits(1);
    let terminal = Point {
        time: 1.,
        forward: 1.,
        total_variance: v,
    };
    // Half fixed, half terminal. The spread standard deviation is sqrt(v)/2.
    let expected = v.sqrt() * 0.5 / std::f64::consts::TAU.sqrt();
    let got = price(&[1.], &[terminal], terminal, 1., Call).unwrap();
    close(got / expected, 1., 3e-14);
}

#[test]
fn geometric_asian_time_units_do_not_force_squaring_extreme_volatilities() {
    use ql_exotics::{price_geometric_asian_continuous, price_geometric_asian_discrete};
    for (t, v) in [(1e-308_f64, 1.5e154), (1e308, 1e-154)] {
        let sd = v * t.sqrt();
        let continuous =
            |vol, time| price_geometric_asian_continuous(100., 100., 0., 0., vol, time, Call);
        close(continuous(v, t), continuous(sd, 1.), 2e-12);
        let discrete = price_geometric_asian_discrete(100., 100., 0., 0., v, &[t, t, t], t, Call);
        close(
            discrete,
            ql_vol::black76_undiscounted(100., 100., sd, 1., true),
            2e-12,
        );
    }
}
