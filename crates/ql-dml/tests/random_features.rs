use ql_dml::{
    RandomFeatureActivation, RandomFeatureError, RandomFeatureFitOptions, RandomFeatureRegressor,
};

fn options(seed: u64, activation: RandomFeatureActivation) -> RandomFeatureFitOptions {
    RandomFeatureFitOptions {
        hidden_units: 24,
        seed,
        lambda: 1e-10,
        activation,
    }
}

#[test]
fn seeded_fit_is_reproducible_and_predicts_multioutput() {
    let x = (0..32)
        .map(|i| {
            let t = (i as f64 - 16.0) / 8.0;
            vec![t, t * t]
        })
        .collect::<Vec<_>>();
    let y = x
        .iter()
        .map(|r| vec![r[0] + 0.2 * r[1], (r[0] * 0.7).sin()])
        .collect::<Vec<_>>();
    let a = RandomFeatureRegressor::fit(&x, &y, None, options(17, RandomFeatureActivation::Tanh))
        .unwrap();
    let b = RandomFeatureRegressor::fit(&x, &y, None, options(17, RandomFeatureActivation::Tanh))
        .unwrap();
    assert_eq!(a, b);
    let p = a.predict(&[0.25, 0.0625]).unwrap();
    assert!(p.iter().all(|v| v.is_finite()));
    assert_eq!(p.len(), 2);
    assert!((p[0] - 0.2625).abs() < 0.03);
}

#[test]
fn weighted_integer_rows_match_expanded_rows() {
    let x: Vec<Vec<f64>> = vec![vec![-1.0], vec![0.3], vec![1.2]];
    let y = x.iter().map(|r| vec![r[0].sin()]).collect::<Vec<_>>();
    let weights = vec![1.0, 2.0, 3.0];
    let mut xe = Vec::new();
    let mut ye = Vec::new();
    for i in 0..x.len() {
        for _ in 0..weights[i] as usize {
            xe.push(x[i].clone());
            ye.push(y[i].clone());
        }
    }
    let opts = options(9, RandomFeatureActivation::Sine);
    let weighted = RandomFeatureRegressor::fit(&x, &y, Some(&weights), opts).unwrap();
    let expanded = RandomFeatureRegressor::fit(&xe, &ye, None, opts).unwrap();
    for z in [-0.8, 0.0, 0.9] {
        let a = weighted.predict(&[z]).unwrap()[0];
        let b = expanded.predict(&[z]).unwrap()[0];
        assert!((a - b).abs() < 1e-10, "{a} != {b}");
    }
}

#[test]
fn smooth_jacobian_matches_finite_difference() {
    let x = (0..20)
        .map(|i| vec![(i as f64 - 10.0) / 5.0, (i as f64).cos()])
        .collect::<Vec<_>>();
    let y = x
        .iter()
        .map(|r| vec![r[0].sin() + 0.3 * r[1]])
        .collect::<Vec<_>>();
    let model =
        RandomFeatureRegressor::fit(&x, &y, None, options(42, RandomFeatureActivation::Tanh))
            .unwrap();
    let at = [0.23, 0.41];
    let jac = model.jacobian(&at).unwrap();
    let h = 1e-6;
    for j in 0..2 {
        let mut up = at;
        let mut dn = at;
        up[j] += h;
        dn[j] -= h;
        let fd = (model.predict(&up).unwrap()[0] - model.predict(&dn).unwrap()[0]) / (2.0 * h);
        assert!((fd - jac[0][j]).abs() < 1e-6, "{fd} != {}", jac[0][j]);
    }
}

#[test]
fn malformed_inputs_are_rejected() {
    let opts = options(1, RandomFeatureActivation::Relu);
    assert_eq!(
        RandomFeatureRegressor::fit(&[], &[], None, opts),
        Err(RandomFeatureError::EmptySamples)
    );
    assert!(matches!(
        RandomFeatureRegressor::fit(&[vec![1.0], vec![2.0]], &[vec![1.0]], None, opts),
        Err(RandomFeatureError::SampleCountMismatch)
    ));
    assert!(matches!(
        RandomFeatureRegressor::fit(
            &[vec![1.0], vec![f64::NAN]],
            &[vec![1.0], vec![2.0]],
            None,
            opts
        ),
        Err(RandomFeatureError::NonFinite)
    ));
    assert!(matches!(
        RandomFeatureRegressor::fit(
            &[vec![1.0], vec![2.0]],
            &[vec![1.0], vec![2.0]],
            Some(&[1.0, -1.0]),
            opts
        ),
        Err(RandomFeatureError::InvalidWeights)
    ));
    assert!(matches!(
        RandomFeatureRegressor::fit(
            &[vec![1.0], vec![2.0]],
            &[vec![1.0], vec![2.0]],
            None,
            RandomFeatureFitOptions {
                lambda: 0.0,
                ..opts
            }
        ),
        Err(RandomFeatureError::InvalidRegularization)
    ));
    assert!(matches!(
        RandomFeatureRegressor::fit(
            &[vec![1.0], vec![2.0]],
            &[vec![1.0], vec![2.0, 3.0]],
            None,
            opts
        ),
        Err(RandomFeatureError::TargetDimensionMismatch)
    ));
    let model =
        RandomFeatureRegressor::fit(&[vec![1.0], vec![2.0]], &[vec![1.0], vec![2.0]], None, opts)
            .unwrap();
    assert!(matches!(
        model.predict(&[1.0, 2.0]),
        Err(RandomFeatureError::PredictionDimensionMismatch)
    ));
}
