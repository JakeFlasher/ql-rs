use ql_exotics::{AsianFixing, ChoiConfig, ChoiError, try_price_choi_arithmetic_asian as price};
use ql_instruments::OptionType::{Call, Put};
use ql_vol::black76_price;

fn fixing(time: f64, forward: f64, total_variance: f64) -> AsianFixing {
    AsianFixing {
        time,
        forward,
        total_variance,
    }
}

fn compare(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "{a} vs {b}");
}

#[test]
fn daily_strips_match_quantlib_at_the_same_node_budget() {
    // deb55dc ChoiAsianEngine, Actual365Fixed, lambda 15 and control variate off.
    for (n, expected) in [
        (4, [0.8644290954303515, 0.8644290954303515]),
        (10, [1.2431090869106394, 1.2434422835655752]),
        (100, [3.748173712909002, 3.7510367995415743]),
    ] {
        let fixings: Vec<_> = (1..=n)
            .map(|i| {
                let t = f64::from(i) / 365.;
                fixing(t, 100. * (0.02 * t).exp(), 0.09 * t)
            })
            .collect();
        let expiry = f64::from(n) / 365.;
        let df = (-0.03 * expiry).exp();
        for (max_nodes, pv) in [256, 4096].into_iter().zip(expected) {
            let cfg = ChoiConfig {
                max_nodes,
                lambda: 15.,
                control_variate: false,
            };
            compare(
                price(&[], &fixings, 100., expiry, df, Call, cfg).unwrap(),
                pv,
                3e-10,
            );
        }
    }
}

#[test]
fn flat_variance_interval_has_one_random_multiplier_not_two() {
    let past = [70.];
    let fix = [
        fixing(0., 95., 0.),
        fixing(0.25, 92., 0.09),
        fixing(0.75, 165., 0.09),
    ];
    let df = 0.93;
    for side in [Call, Put] {
        let value = price(&past, &fix, 100., 1.5, df, side, ChoiConfig::default()).unwrap();
        let expected = black76_price(
            (92. + 165.) / 4.,
            100. - (95. + 70.) / 4.,
            0.3,
            1.,
            df,
            side.is_call(),
        );
        compare(value, expected, 1e-12);
    }
}

#[test]
fn two_stochastic_fixings_match_conditional_black_integral() {
    // Condition on the first Brownian increment, price the one remaining increment by Black.
    let fix = [fixing(0.2, 95., 0.04), fixing(0.5, 120., 0.13)];
    let known = [82.];
    let cfg = ChoiConfig {
        lambda: 25.,
        max_nodes: 2048,
        control_variate: false,
    };
    for side in [Call, Put] {
        let h = 0.005;
        let mut integral = 0.;
        for i in -1800..=1800 {
            let z = f64::from(i) * h;
            let multiplier = (-0.02 + 0.2 * z).exp();
            let k = 100. - (82. + 95. * multiplier) / 3.;
            let forward = 120. * multiplier / 3.;
            let conditional = black76_price(forward, k, 0.3, 1., 0.97, side.is_call());
            integral += h * (-0.5 * z * z).exp() / std::f64::consts::TAU.sqrt() * conditional;
        }
        compare(
            price(&known, &fix, 100., 1.5, 0.97, side, cfg).unwrap(),
            integral,
            1e-8,
        );
    }
}

#[test]
fn deterministic_fixings_and_guaranteed_exercise() {
    let cfg = ChoiConfig::default();
    compare(
        price(&[88., 113.], &[], 102., 0.3, 0.9, Put, cfg).unwrap(),
        0.9 * 1.5,
        1e-14,
    );
    let mixed = [fixing(0.3, 90., 0.), fixing(1.0, 98., 0.16)];
    compare(
        price(&[100.], &mixed, 20., 1., 0.91, Call, cfg).unwrap(),
        0.91 * (96. - 20.),
        1e-12,
    );
    assert_eq!(price(&[100.], &mixed, 20., 1., 0.91, Put, cfg).unwrap(), 0.);
}

#[test]
fn invalid_term_structures_and_excess_work_are_not_repaired() {
    let cfg = ChoiConfig::default();
    let f = fixing(0.5, 100., 0.04);
    for fix in [
        vec![f, f],
        vec![f, fixing(0.3, 110., 0.08)],
        vec![f, fixing(0.8, 101., 0.025)],
        vec![fixing(0., 100., 0.1)],
        vec![fixing(1.1, 100., 0.01)],
        vec![fixing(0.2, f64::NAN, 0.)],
    ] {
        assert!(matches!(
            price(&[], &fix, 100., 1., 0.98, Call, cfg),
            Err(ChoiError::InvalidInput(_))
        ));
    }
    assert!(price(&[], &[], 100., 1., 0.98, Call, cfg).is_err());
    assert!(price(&[0.], &[f], 100., 1., 0.98, Call, cfg).is_err());
    assert!(price(&[100.], &[], 100., 1., f64::NAN, Call, cfg).is_err());
    let huge: Vec<_> = (1..=1025)
        .map(|i| {
            let t = f64::from(i) / 1025.;
            fixing(t, 100., 0.04 * t)
        })
        .collect();
    assert!(matches!(
        price(&[], &huge, 100., 1., 1., Put, cfg),
        Err(ChoiError::WorkLimit)
    ));
}

#[test]
fn the_unrounded_sum_decides_exercise_for_known_and_flat_variance_fixings() {
    let cfg = ChoiConfig::default();
    for (historical, expected) in [
        ([1., 1f64.next_up()], f64::EPSILON / 2.),
        ([2., 1e-200], 0.5e-200),
    ] {
        for order in [historical, [historical[1], historical[0]]] {
            assert_eq!(price(&order, &[], 1., 1., 1., Call, cfg).unwrap(), expected);
            let today = fixing(0., order[1], 0.);
            assert_eq!(
                price(&order[..1], &[today], 1., 1., 1., Call, cfg).unwrap(),
                expected
            );
        }
    }
    let fixings = [fixing(0.5, 1., 1e-40), fixing(1., 1f64.next_up(), 1e-40)];
    compare(
        price(&[], &fixings, 1., 1., 1., Call, cfg).unwrap(),
        f64::EPSILON / 2.,
        1e-30,
    );
}
