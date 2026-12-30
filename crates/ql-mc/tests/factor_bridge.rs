use ql_mc::{
    BridgeError, BridgeOrdering as Order, BridgeUnits as Units, BrownianBridge,
    FactorBrownianBridge,
};
fn times(n: usize) -> Vec<f64> {
    (0..n).map(|k| ((k + 1) * (k + 2)) as f64 / 512.).collect()
}

#[test]
fn variate_orders_and_irregular_path_agree_with_quantlib() {
    // Compiled QuantLib deb55dc, 3 factors × 5 irregular steps. The three
    // orders differ; increments in our output have adjacent factor lanes.
    for (order, expected) in [
        (
            Order::Factors,
            [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14],
        ),
        (
            Order::Steps,
            [0, 3, 6, 9, 12, 1, 4, 7, 10, 13, 2, 5, 8, 11, 14],
        ),
        (
            Order::Diagonal,
            [0, 2, 5, 8, 11, 1, 4, 7, 10, 13, 3, 6, 9, 12, 14],
        ),
    ] {
        let p = FactorBrownianBridge::try_new(3, times(5), order).unwrap();
        let indices = (0..3)
            .flat_map(|f| p.ordered_indices(f).unwrap())
            .collect::<Vec<_>>();
        assert_eq!(indices, expected);
        assert!(p.ordered_indices(3).is_none());
    }
    let p = FactorBrownianBridge::try_new(3, times(5), Order::Diagonal).unwrap();
    let z: Vec<_> = (0..15).map(|k| f64::from(k - 9) / 8.).collect();
    let mut out = [0.; 15];
    let mut work = [0.; 15];
    p.transform_with_scratch(&z, &mut out, &mut work, Units::Normalized)
        .unwrap();
    let expected = [
        -1.1505700984869511,
        -0.7850716471630441,
        -0.3872983346207417,
        -0.7611264339567557,
        -0.6772462689603427,
        -0.5477225575051661,
        -0.41571252237927586,
        -0.1992061714331663,
        0.07320187895043818,
        -0.12701780861069722,
        -0.024_012_143_819_048_15,
        0.050373744346899896,
        -0.5170102272032891,
        -0.7768463929324467,
        -0.8811804416795681,
    ];
    for (a, b) in out.iter().zip(expected) {
        assert!((a - b).abs() < 5e-15);
    }
    p.transform_with_scratch(&z, &mut out, &mut work, Units::Physical)
        .unwrap();
    for (i, t) in p.times().iter().enumerate() {
        let dt = t - if i == 0 { 0. } else { p.times()[i - 1] };
        for f in 0..3 {
            assert!((out[i * 3 + f] - expected[3 * i + f] * dt.sqrt()).abs() < 3e-16);
        }
    }
}

#[test]
fn normalized_covariance_and_terminal_factor_identities_on_daily_strip() {
    let f = 3;
    let n = 252;
    let p = FactorBrownianBridge::try_new(f, times(n), Order::Diagonal).unwrap();
    let cols = [0, 1, 2, 3, 150, 151, 752, 755];
    // The transformation is linear; its columns are images of the Gaussian
    // coordinate basis. This covariance check has no sampling tolerance.
    let mut z = vec![0.; p.dimension()];
    let mut out = z.clone();
    let mut work = out.clone();
    let mut gram = [[0.; 8]; 8];
    for k in 0..z.len() {
        z[k] = 1.;
        p.transform_with_scratch(&z, &mut out, &mut work, Units::Normalized)
            .unwrap();
        for (i, &a) in cols.iter().enumerate() {
            for (j, &b) in cols.iter().enumerate() {
                gram[i][j] += out[a] * out[b];
            }
        }
        z[k] = 0.;
    }
    for (i, row) in gram.into_iter().enumerate() {
        for (j, v) in row.into_iter().enumerate() {
            assert!((v - f64::from(i == j)).abs() < 1e-12);
        }
    }
    for (i, zi) in z.iter_mut().enumerate() {
        *zi = (i % 19) as f64 / 8. - 1.;
    }
    p.transform_with_scratch(&z, &mut out, &mut work, Units::Physical)
        .unwrap();
    for factor in 0..f {
        let end: f64 = out.iter().skip(factor).step_by(f).sum();
        let zt = z[p.ordered_indices(factor).unwrap().next().unwrap()];
        assert!((end - zt * p.times()[n - 1].sqrt()).abs() < 1e-13);
    }
}

#[test]
fn extreme_time_scales_do_not_distort_conditional_variance() {
    for scale in [1e300, 1e-300, f64::from_bits(1)] {
        let plan = FactorBrownianBridge::try_new(1, vec![scale, scale * 2.], Order::Steps).unwrap();
        let mut out = [0.; 2];
        let mut tmp = [0.; 2];
        plan.transform_with_scratch(&[0., 1.], &mut out, &mut tmp, Units::Normalized)
            .unwrap();
        assert!((out[0] - std::f64::consts::FRAC_1_SQRT_2).abs() < 3e-16);
        assert!((out[1] + std::f64::consts::FRAC_1_SQRT_2).abs() < 3e-16);
    }
    let plan = BrownianBridge::try_new(vec![1e-200, 1e200]).unwrap();
    let mut out = [0.; 2];
    let mut tmp = [0.; 2];
    plan.transform_with_scratch(&[1., 0.], &mut out, &mut tmp)
        .unwrap();
    assert!((out[0] / 1e-300 - 1.).abs() < 1e-14);
}

#[test]
fn checked_failures_leave_output_untouched() {
    assert_eq!(
        FactorBrownianBridge::try_new(usize::MAX, times(2), Order::Steps),
        Err(BridgeError::InvalidDimension)
    );
    assert!(BrownianBridge::try_new(vec![]).is_err());
    for t in [
        vec![0.],
        vec![2., 1.],
        vec![1., f64::INFINITY],
        vec![0.1, 0.1],
    ] {
        assert_eq!(
            FactorBrownianBridge::try_new(1, t, Order::Steps),
            Err(BridgeError::InvalidGrid)
        );
    }
    let plan = FactorBrownianBridge::try_new(2, times(3), Order::Diagonal).unwrap();
    let mut z = [0.; 6];
    let mut out = [3.; 6];
    let mut work = [0.; 6];
    assert_eq!(
        plan.transform_with_scratch(&z, &mut out, &mut work[..2], Units::Physical),
        Err(BridgeError::BufferLength)
    );
    z[5] = f64::NAN;
    assert_eq!(
        plan.transform_with_scratch(&z, &mut out, &mut work, Units::Physical),
        Err(BridgeError::NonFinite)
    );
    assert_eq!(out, [3.; 6]);
    let mut mutated = BrownianBridge::new(times(3));
    mutated.times[1] *= 1.001;
    assert_eq!(
        mutated.transform_with_scratch(&[0.; 3], &mut out, &mut work),
        Err(BridgeError::InvalidGrid)
    );
    assert_eq!(out, [3.; 6]);
}

#[test]
fn extreme_normalized_bridge_preserves_representable_interval_shocks() {
    // A one-step normalized bridge is the identity even when its physical
    // Brownian increment cannot be represented.
    for (time, z) in [(4., 1e308), (1e-200, 1e-300)] {
        let p = FactorBrownianBridge::try_new(1, vec![time], Order::Steps).unwrap();
        let mut out = [0.];
        p.transform_with_scratch(&[z], &mut out, &mut [0.], Units::Normalized)
            .unwrap();
        assert_eq!(out, [z]);
    }
    for (t1, t2, a, b) in [
        (1e-300, 1e300, 1e-300, 1.),
        (1e-250, 1e40, 1e-145, 1.),
        (1., 1f64.next_up(), 1., f64::EPSILON.sqrt()),
    ] {
        let p = FactorBrownianBridge::try_new(1, vec![t1, t2], Order::Steps).unwrap();
        let mut out = [0.; 2];
        for (z0, z1) in [(1., 0.), (0., 1.), (1., 1e-9), (1e-80, 0.)] {
            p.transform_with_scratch(&[z0, z1], &mut out, &mut [0.; 2], Units::Normalized)
                .unwrap();
            for (v, expected) in out.into_iter().zip([a * z0 + b * z1, b * z0 - a * z1]) {
                assert!(
                    v == expected || (v / expected - 1.).abs() < 1e-14,
                    "{v} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn narrow_bridge_preserves_physical_contrasts_and_rejects_true_overflow() {
    for end in [1f64.next_up(), 1. + 1e-11, 1. + 1e-7] {
        let p = BrownianBridge::try_new(vec![1., end]).unwrap();
        let mut out = [0.; 2];
        let dt = end - 1.;
        p.transform_with_scratch(&[1., 1e-9], &mut out, &mut [0.; 2])
            .unwrap();
        let expected = (dt - dt.sqrt() * 1e-9) / end.sqrt();
        assert!((out[1] / expected - 1.).abs() < 1e-14);
    }

    let p = FactorBrownianBridge::try_new(1, vec![1., 2.], Order::Steps).unwrap();
    for units in [Units::Physical, Units::Normalized] {
        let mut out = [7.; 2];
        assert_eq!(
            p.transform_with_scratch(&[f64::MAX; 2], &mut out, &mut [0.; 2], units),
            Err(BridgeError::NonFinite)
        );
        assert_eq!(out, [7.; 2]);
    }
}

#[test]
fn unequal_bridge_children_retain_the_intermediate_shock() {
    // At t1 the first bridge variate creates W(t1) = sqrt(t1 (1 - t1)).
    // The following conditional mean decreases by (t2 - t1)/(1 - t1)
    // of that level, too little to survive subtraction of rounded levels.
    let p = FactorBrownianBridge::try_new(1, vec![1e-60, 1e-30, 1.], Order::Steps).unwrap();
    for (units, expected) in [(Units::Physical, -1e-60), (Units::Normalized, -1e-45)] {
        let mut out = [0.; 3];
        p.transform_with_scratch(&[0., 1., 0.], &mut out, &mut [0.; 3], units)
            .unwrap();
        assert!((out[1] / expected - 1.).abs() < 1e-14);
    }
}

#[test]
fn finite_physical_increments_can_sum_to_an_overflowing_level() {
    for step in [1., 2.] {
        let p = BrownianBridge::try_new(vec![step, 2. * step]).unwrap();
        let mut out = [0.; 2];
        p.transform_with_scratch(&[f64::MAX, 0.], &mut out, &mut [0.; 2])
            .unwrap();
        let expected = (step / 2.).sqrt();
        for value in out {
            assert!((value / f64::MAX - expected).abs() <= f64::EPSILON);
        }
    }
}

#[test]
fn subnormal_bridge_rounds_the_combined_increment_once() {
    let p = FactorBrownianBridge::try_new(1, vec![1., 2.], Order::Steps).unwrap();
    for units in [Units::Physical, Units::Normalized] {
        let mut out = [0.; 2];
        p.transform_with_scratch(&[f64::from_bits(5); 2], &mut out, &mut [0.; 2], units)
            .unwrap();
        // The equal-interval rotation maps (5, 5) to (5 sqrt(2), 0).
        assert_eq!(out, [f64::from_bits(7), 0.]);
    }
}
