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

    // Multiplying every weight by the same positive factor leaves the fit unchanged.
    let x = [vec![-2.0], vec![2.0]];
    let y = [vec![-1.0], vec![1.0]];
    let reference = RandomFeatureRegressor::fit(&x, &y, None, opts).unwrap();
    for scale in [5e307, f64::MAX, f64::from_bits(1)] {
        let scaled = RandomFeatureRegressor::fit(&x, &y, Some(&[scale; 2]), opts).unwrap();
        assert_eq!(scaled, reference);
    }
}

#[test]
fn weighted_constant_columns_keep_their_exact_origin_and_unit_scale() {
    let opts = RandomFeatureFitOptions {
        hidden_units: 3,
        ..Default::default()
    };
    for n in [3, 6, 11] {
        let x = vec![vec![0.1]; n];
        let y = vec![vec![1.]; n];
        let model = RandomFeatureRegressor::fit(&x, &y, None, opts).unwrap();
        assert_eq!(model.feature_mean, [0.1]);
        assert_eq!(model.feature_std, [1.]);
        let at_mean = model.predict(&[0.1]).unwrap()[0];
        let bumped = model.predict(&[0.1 + 1e-9]).unwrap()[0];
        let slope = model.jacobian(&[0.1]).unwrap()[0][0];
        assert!((bumped - at_mean - slope * 1e-9).abs() < 1e-14);
    }

    // Ignore the disabled outlier and retain the tiny variation in column two.
    let x = [
        vec![-1., 0.],
        vec![0.1, 0.],
        vec![0.1, 1e-200],
        vec![0.1, 2e-200],
    ];
    let y = [vec![0.], vec![1.], vec![2.], vec![3.]];
    let model = RandomFeatureRegressor::fit(&x, &y, Some(&[0., 1., 2., 1.]), opts).unwrap();
    assert_eq!(model.feature_mean[0], 0.1);
    assert_eq!(model.feature_std[0], 1.);
    assert!((model.feature_std[1] / 1e-200 - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-14);
}

#[test]
fn weighted_standardization_handles_extreme_feature_units() {
    let opts = options(9, RandomFeatureActivation::Tanh);
    let y = [vec![-1.0], vec![1.0]];
    for magnitude in [1e154, 1e-200] {
        let x = [vec![-magnitude], vec![magnitude]];
        for weight in [0.5, 1.0, f64::MAX, f64::from_bits(1)] {
            let fit = RandomFeatureRegressor::fit(&x, &y, Some(&[weight; 2]), opts).unwrap();
            assert_eq!(fit.feature_mean[0], 0.0);
            assert!((fit.feature_std[0] / magnitude - 1.0).abs() < 1e-14);
        }
    }
    let x = [vec![0.0], vec![1e-300]];
    let tiny = RandomFeatureRegressor::fit(&x, &y, Some(&[f64::from_bits(1); 2]), opts).unwrap();
    assert_eq!(
        tiny,
        RandomFeatureRegressor::fit(&x, &y, None, opts).unwrap()
    );
}

#[test]
fn positive_rows_contribute_even_when_their_weight_ratio_underflows() {
    let opts = RandomFeatureFitOptions {
        hidden_units: 1,
        activation: RandomFeatureActivation::Relu,
        lambda: 1.0,
        ..Default::default()
    };
    let x = [vec![0.0], vec![1e160]];
    let y = [vec![0.0], vec![1e164]];
    let fit = RandomFeatureRegressor::fit(&x, &y, Some(&[1e308, 1e-20]), opts).unwrap();
    assert!((fit.feature_mean[0] / 1e-168 - 1.0).abs() < 1e-14);
    assert!((fit.feature_std[0] / 1e-4 - 1.0).abs() < 1e-14);
    // The second row's weighted activation and target are w and 1.
    let w = fit.hidden_weights[0][0];
    assert!(w > 0.0 && fit.hidden_bias[0] < 0.0);
    assert!((fit.readout[0][1] - w / (1.0 + w * w)).abs() < 1e-14);
}

#[test]
fn zero_weight_rows_are_validated_but_do_not_affect_the_fit() {
    let opts = options(9, RandomFeatureActivation::Sine);
    let mut x = [vec![0.0], vec![1e-10], vec![1e308]];
    let y = [vec![1.0], vec![2.0], vec![1e308]];
    let w = [1.0, 1.0, 0.0];
    let expected = RandomFeatureRegressor::fit(&x[..2], &y[..2], None, opts).unwrap();
    assert_eq!(
        RandomFeatureRegressor::fit(&x, &y, Some(&w), opts).unwrap(),
        expected
    );
    x[2][0] = f64::NAN;
    assert_eq!(
        RandomFeatureRegressor::fit(&x, &y, Some(&w), opts),
        Err(RandomFeatureError::NonFinite)
    );
    x[2].clear();
    assert_eq!(
        RandomFeatureRegressor::fit(&x, &y, Some(&w), opts),
        Err(RandomFeatureError::InputDimensionMismatch)
    );
}

#[test]
fn unrepresentable_training_dimensions_are_rejected() {
    let max_square = (isize::MAX as usize / size_of::<f64>()).isqrt();
    for hidden_units in [usize::MAX, usize::MAX - 1, max_square] {
        let opts = RandomFeatureFitOptions {
            hidden_units,
            ..Default::default()
        };
        assert_eq!(
            RandomFeatureRegressor::fit(&[vec![1.0]], &[vec![2.0]], None, opts),
            Err(RandomFeatureError::InvalidDimension)
        );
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

#[test]
fn tanh_jacobian_preserves_small_slopes_after_input_rescaling() {
    for (bias, amplitude, scale) in [(200., 1e-200, 1e-200), (375., 1., 1e-300)] {
        let model = RandomFeatureRegressor {
            activation: RandomFeatureActivation::Tanh,
            seed: 1,
            lambda: 0.1,
            input_dim: 1,
            output_dim: 1,
            feature_mean: vec![0.0],
            feature_std: vec![scale],
            hidden_weights: vec![vec![1.0]],
            hidden_bias: vec![bias],
            readout: vec![vec![0.0, amplitude]],
        };
        let sech = 1.0 / bias.cosh();
        let expected = (amplitude / scale * sech) * sech;
        let actual = model.jacobian(&[0.0]).unwrap()[0][0];
        assert!((actual / expected - 1.0).abs() < 1e-14);
    }
}

#[test]
fn tanh_jacobian_survives_saturation_in_small_feature_units() {
    let model = RandomFeatureRegressor {
        activation: RandomFeatureActivation::Tanh,
        seed: 1,
        lambda: 1e-8,
        input_dim: 1,
        output_dim: 1,
        feature_mean: vec![0.],
        feature_std: vec![1e-16],
        hidden_weights: vec![vec![0.5]],
        hidden_bias: vec![0.],
        readout: vec![vec![0., 1.]],
    };
    for x in [-4e-15, 4e-15] {
        let expected = 0.5 / (20.0_f64.cosh().powi(2) * 1e-16);
        let got = model.jacobian(&[x]).unwrap()[0][0];
        assert!((got - expected).abs() < 1e-14, "{got} vs {expected}");
    }
}
