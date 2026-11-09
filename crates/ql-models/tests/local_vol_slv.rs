use ql_ad::{Dual, Dual2, Real};
use ql_models::{
    CalibratedSlvModel, HestonParams, SlvLeverageSlice, calibrate_slv_particle_leverage,
    dupire_local_vol_from_total_variance_derivatives, price_slv_european_mc, slv_particle_shock,
};

#[test]
fn dupire_preserves_total_variance_parameter_jets() {
    type D = Dual2<3>;
    let t = D::variable(1.0, 0);
    let a = D::variable(0.04, 1);
    let b = D::variable(0.02, 2);
    let y = D::zero();
    let slope = a + b * y * y;
    let vol = dupire_local_vol_from_total_variance_derivatives(
        t * slope,
        slope,
        y,
        b * t * y * 2.0,
        b * t * 2.0,
    )
    .unwrap();
    let expected = (a / (D::one() + b * t)).sqrt();
    assert!((vol.val - 0.198029509).abs() < 1e-9);
    assert!((vol.d1[0] + 0.001941466).abs() < 1e-9);
    assert!((vol.val - expected.val).abs() < 1e-14);
    for i in 0..3 {
        assert!((vol.d1[i] - expected.d1[i]).abs() < 1e-13);
        for j in 0..3 {
            assert!((vol.d2[i][j] - expected.d2[i][j]).abs() < 1e-12);
        }
    }
    // Away from ATM, every quotient input (including y and w_y) contributes.
    let inputs = [0.045, 0.043, 0.3, 0.012, 0.04];
    let jets: [Dual<5>; 5] = std::array::from_fn(|i| Dual::variable(inputs[i], i));
    let ad = dupire_local_vol_from_total_variance_derivatives(
        jets[0], jets[1], jets[2], jets[3], jets[4],
    )
    .unwrap();
    let evaluate = |x: [f64; 5]| {
        dupire_local_vol_from_total_variance_derivatives(x[0], x[1], x[2], x[3], x[4]).unwrap()
    };
    for i in 0..5 {
        let mut up = inputs;
        let mut down = inputs;
        up[i] += 1e-6;
        down[i] -= 1e-6;
        let fd = (evaluate(up) - evaluate(down)) / 2e-6;
        assert!((ad.d[i] - fd).abs() < 1e-8, "lane {i}: {} {fd}", ad.d[i]);
    }
}

#[test]
fn dupire_rejects_invalid_variances_and_density() {
    let evaluate = |x: [f64; 5]| {
        dupire_local_vol_from_total_variance_derivatives(x[0], x[1], x[2], x[3], x[4])
    };
    let valid = [0.04, 0.04, 0.0, 0.0, 0.04];
    for i in 0..5 {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut x = valid;
            x[i] = invalid;
            assert!(evaluate(x).is_err());
        }
    }
    for x in [
        [0.0, 0.04, 0.0, 0.0, 0.04],
        [-0.04, 0.04, 0.0, 0.0, 0.04],
        [0.04, -0.04, 0.0, 0.0, 0.04],
        [0.04, 0.04, 0.0, 0.0, -2.0],
        [0.04, 0.04, 0.0, 0.0, -3.0],
    ] {
        assert!(evaluate(x).is_err());
    }
    assert_eq!(evaluate([0.04, 0.0, 0.0, 0.0, 0.0]), Ok(0.0));
}

#[test]
fn slv_shocks_use_full_width_coordinates_and_philox_reference() {
    // Philox4x64-10 zero-counter/zero-key vector:
    // https://github.com/DEShawResearch/random123/blob/main/tests/kat_vectors
    let u = ((0x1655_4d9e_ca36_314c_u64 >> 12) as f64 + 0.5) / 4503599627370496.0;
    let v = ((0xdb20_fe9d_672d_0fdc_u64 >> 12) as f64 + 0.5) / 4503599627370496.0;
    let expected = (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos();
    assert_eq!(slv_particle_shock(0, 0, 0, 0), expected);
    assert_ne!(
        slv_particle_shock(7, 3, 11, 1),
        slv_particle_shock(7, 4, 11, 0)
    );
    let coordinates = [0, 1, 11, 1000, 1_u64 << 32, 1_u64 << 63, u64::MAX];
    for seed in [7, u64::MAX] {
        let mut samples = std::collections::HashSet::new();
        for step in coordinates {
            for particle in coordinates {
                for factor in coordinates {
                    let z = slv_particle_shock(seed, step, particle, factor);
                    assert!(z.is_finite());
                    assert_eq!(z, slv_particle_shock(seed, step, particle, factor));
                    assert!(samples.insert(z.to_bits()));
                }
            }
        }
    }
}

#[test]
fn slv_shocks_have_normal_moments_and_no_adjacent_step_reuse() {
    let n = 40_000;
    let mut sums = [0.0; 5];
    for particle in 0..n {
        let z1 = slv_particle_shock(7, 3, particle, 0);
        let z2 = slv_particle_shock(7, 3, particle, 1);
        let next = slv_particle_shock(7, 4, particle, 0);
        for (sum, x) in sums.iter_mut().zip([z1, z2, z1 * z1, z1 * z2, z2 * next]) {
            *sum += x / n as f64;
        }
    }
    assert!(sums[0].abs() < 0.02 && sums[1].abs() < 0.02, "{sums:?}");
    assert!((sums[2] - 1.0).abs() < 0.03, "{sums:?}");
    assert!(sums[3].abs() < 0.02 && sums[4].abs() < 0.02, "{sums:?}");
}

#[test]
fn slv_pricing_uses_addressed_shocks_and_calibration_is_repeatable() {
    let heston = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.5,
    };
    let model = CalibratedSlvModel {
        heston,
        mixing_fraction: 0.0,
        slices: (0..3)
            .map(|step| SlvLeverageSlice {
                time: step as f64 / 3.0,
                log_moneyness_grid: vec![0.0],
                leverage: vec![1.0],
            })
            .collect(),
    };
    // Constant variance gives an exact reference for the shared shock layout,
    // including both signs of each antithetic pair and an odd final path.
    for paths in [10, 11] {
        let expected = (0..paths)
            .map(|path| {
                let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
                let z = (0..3)
                    .map(|step| slv_particle_shock(7, step, path / 2, 0))
                    .sum::<f64>();
                let st = 100.0 * (-0.01 + 0.2 / 3.0_f64.sqrt() * sign * z).exp();
                (st - 100.0).max(0.0)
            })
            .sum::<f64>()
            / paths as f64
            * (-0.02_f64).exp();
        let price = price_slv_european_mc(
            &model,
            100.0,
            100.0,
            0.02,
            0.01,
            1.0,
            paths as usize,
            true,
            7,
        );
        assert!((price - expected).abs() < 1e-12);
    }
    let calibrate = |seed| {
        calibrate_slv_particle_leverage(
            100.0,
            0.02,
            0.01,
            1.0,
            &heston,
            0.5,
            |_, _| 0.2,
            4,
            1000,
            5,
            seed,
        )
    };
    let calibrated = calibrate(7);
    assert_eq!(calibrated, calibrate(7));
    assert_ne!(calibrated, calibrate(8));
}

#[test]
fn slv_calibration_uses_both_addressed_factors() {
    let heston = HestonParams {
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.5,
    };
    let model =
        calibrate_slv_particle_leverage(100.0, 0.0, 0.0, 2.0, &heston, 0.5, |_, _| 0.2, 2, 2, 3, 7);
    // Two particles after the first dt=1 step give a direct kernel reference.
    let particles: [(f64, f64); 2] = std::array::from_fn(|i| {
        let z1 = slv_particle_shock(7, 0, i as u64, 0);
        let z2 = slv_particle_shock(7, 0, i as u64, 1);
        (
            -0.02 + 0.2 * z1,
            (0.04 + 0.03 * (-0.5 * z1 + 0.75_f64.sqrt() * z2)).max(0.0),
        )
    });
    let shift = ((particles[0].0.exp() + particles[1].0.exp()) * 0.5).ln();
    let spread = (particles[0].0 - particles[1].0).abs();
    let bandwidth = (0.75 * spread * 2.0_f64.powf(-0.2)).max(0.02);
    let mean_variance = (particles[0].1 + particles[1].1) * 0.5;
    let slice = &model.slices[1];
    for (&grid, &leverage) in slice.log_moneyness_grid.iter().zip(&slice.leverage) {
        let mut numerator = 1e-4 * mean_variance;
        let mut denominator = 1e-4;
        for &(x, variance) in &particles {
            let weight = (-0.5 * ((x - shift - grid) / bandwidth).powi(2)).exp();
            numerator += variance * weight;
            denominator += weight;
        }
        let expected = (0.2 / (numerator / denominator).max(1e-8).sqrt()).clamp(0.1, 5.0);
        assert!((leverage - expected).abs() < 1e-12);
    }
}
