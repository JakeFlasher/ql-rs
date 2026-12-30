use ql_ad::{Dual, Dual2, Real};
use ql_models::{
    AndreasenHugeGridSpec, CalibratedSlvModel, HestonParams, SlvLeverageSlice,
    calibrate_slv_particle_leverage, dupire_local_vol_from_total_variance_derivatives,
    interpolate_andreasen_huge_call, price_slv_european_mc, slv_particle_shock,
    solve_andreasen_huge_step,
};

#[test]
fn andreasen_huge_zero_diffusion_preserves_the_payoff_and_right_jet() {
    type D = Dual2<1>;
    let spec = AndreasenHugeGridSpec {
        forward: D::from_f64(100.),
        rate: D::zero(),
        dt: D::one(),
        strike_min: D::from_f64(98.),
        strike_max: D::from_f64(102.),
        n_grid: 5,
        local_vol_atm: D::variable(0., 0),
        local_vol_skew: D::zero(),
        local_vol_smile: D::zero(),
    };
    let zero = solve_andreasen_huge_step(&spec, None);
    for (c, payoff) in zero.call_prices.iter().zip([2., 1., 0., 0., 0.]) {
        assert_eq!(c.val, payoff);
        assert_eq!(c.d1[0], 0.);
    }
    // At zero the second sigma derivative is dt * K² times the payoff curvature.
    assert_eq!(zero.call_prices[2].d2[0][0], 10_000.);
    let small = solve_andreasen_huge_step(
        &AndreasenHugeGridSpec {
            local_vol_atm: D::from_f64(0.005),
            ..spec
        },
        None,
    );
    assert_eq!(small.local_vols[2].val, 0.005);
    assert!(small.call_prices[2].val > 0. && small.call_prices[2].val < 0.125);
}

#[test]
fn andreasen_huge_step_respects_intrinsic_boundary_and_currency_units() {
    let solve = |unit: f64, dt| {
        solve_andreasen_huge_step(
            &AndreasenHugeGridSpec {
                forward: 100. * unit,
                rate: 0.03,
                dt,
                strike_min: 60. * unit,
                strike_max: 140. * unit,
                n_grid: 81,
                local_vol_atm: 0.2,
                local_vol_skew: -0.07,
                local_vol_smile: 0.12,
            },
            None,
        )
    };
    let reference = solve(1., 1.);
    for unit in [1., 1e-12, 1e-20, 1e-180, 1e180] {
        let surface = solve(unit, 1.);
        let calls = &surface.undiscounted_calls;
        assert!((calls[0] / unit - 40.).abs() < 1e-12);
        assert_eq!(calls[80], 0.);
        for i in 1..80 {
            // Apply the discrete Dupire operator in the original currency, dK = 1.
            let k = 60. + i as f64;
            let m = (k - 100.) / 100.;
            let sigma = 0.2 - 0.07 * m + 0.06 * m * m;
            let density = ((calls[i + 1] - calls[i]) - (calls[i] - calls[i - 1])) / unit;
            let rhs = calls[i] / unit - 0.5 * (sigma * k).powi(2) * density;
            assert!(
                (rhs - (100. - k).max(0.)).abs() < 2e-11,
                "unit={unit} k={k}"
            );
            assert!((surface.implied_densities[i] * unit - density).abs() < 1e-12);
        }
        let at_quarter = interpolate_andreasen_huge_call(&surface, 100.25 * unit);
        let expected = 0.75 * reference.call_prices[40] + 0.25 * reference.call_prices[41];
        assert!((at_quarter / unit - expected).abs() < 2e-12, "unit={unit}");
    }
    let expiry = solve(1., 0.);
    assert_eq!(expiry.call_prices[40], 0.);
    assert_eq!(expiry.implied_densities[40], 1.);
}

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
fn dupire_does_not_square_a_tiny_total_variance() {
    let c = Dual2::<1>::from_value;
    let w = c(1e-200);
    for slope in [0., 0.25] {
        let relative = Dual2::variable(slope, 0);
        let vol = dupire_local_vol_from_total_variance_derivatives(
            w,
            c(0.04),
            c(0.5),
            w * relative,
            c(0.),
        )
        .unwrap();
        let expected = c(0.2) / (c(1.) - relative * 0.25);
        assert!((vol.val - expected.val).abs() < 1e-14);
        assert!((vol.d1[0] - expected.d1[0]).abs() < 1e-14);
        assert!((vol.d2[0][0] - expected.d2[0][0]).abs() < 1e-14);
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
fn slv_uniform_calendar_grids_keep_every_calibration_shock_address() {
    let heston = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.,
        rho: 0.,
    };
    for steps in [52, 252, 365] {
        let model = calibrate_slv_particle_leverage(
            100.,
            0.02,
            0.01,
            1.,
            &heston,
            0.,
            |_, _| 0.2,
            steps,
            8,
            3,
            7,
        );
        let expected = (0..11)
            .map(|path| {
                let sign = if path % 2 == 0 { 1. } else { -1. };
                let z = (0..steps)
                    .map(|m| slv_particle_shock(7, m as u64, path / 2, 0))
                    .sum::<f64>();
                let st = 100. * (-0.01 + 0.2 * sign * z / (steps as f64).sqrt()).exp();
                (st - 100.).max(0.)
            })
            .sum::<f64>()
            / 11.
            * (-0.02_f64).exp();
        let price = price_slv_european_mc(&model, 100., 100., 0.02, 0.01, 1., 11, true, 7);
        assert!(
            (price - expected).abs() < 1e-12,
            "{steps}: {price} vs {expected}"
        );
    }
}

#[test]
fn slv_calibration_and_repricing_include_the_bandwidth_sensitivity() {
    fn evaluate<T: Real>(mix: T, sigma: T) -> [T; 2] {
        let c = T::from_f64;
        let heston = HestonParams {
            v0: c(0.04),
            kappa: c(1.5),
            theta: c(0.04),
            sigma_v: sigma,
            rho: c(-0.65),
        };
        let model = calibrate_slv_particle_leverage(
            c(100.),
            c(0.03),
            c(0.01),
            1.,
            &heston,
            mix,
            |_, _| c(0.2),
            12,
            512,
            13,
            7,
        );
        [
            model.leverage_at_time(0.5, c(-0.15)),
            price_slv_european_mc(&model, c(100.), c(100.), c(0.03), c(0.01), 1., 256, true, 5),
        ]
    }
    let result = evaluate(Dual::<2>::variable(0.5, 0), Dual::variable(0.3, 1));
    let h = 1e-5;
    for (lane, up, down) in [
        (0, evaluate(0.5 + h, 0.3), evaluate(0.5 - h, 0.3)),
        (1, evaluate(0.5, 0.3 + h), evaluate(0.5, 0.3 - h)),
    ] {
        for i in 0..2 {
            let fd = (up[i] - down[i]) / (2. * h);
            assert!(
                (result[i].d[lane] - fd).abs() < 1e-7,
                "{i} {lane}: {fd} vs {:?}",
                result[i]
            );
        }
    }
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

mod double_heston_cumulants {
    use ql_ad::{Dual, Dual2, Real};
    use ql_models::{
        Complex, DoubleHestonKernelSlvSpec, HestonParams,
        evaluate_double_heston_cumulants_and_kernel_slv as evaluate,
    };

    fn spec<T: Real>(a: [T; 5], b: [T; 5], t: f64) -> DoubleHestonKernelSlvSpec<T> {
        DoubleHestonKernelSlvSpec {
            spot: T::from_f64(100.0),
            strike: T::from_f64(100.0),
            maturity: T::from_f64(t),
            risk_free_rate: T::from_f64(0.03),
            dividend_yield: T::zero(),
            v1_0: a[0],
            kappa1: a[1],
            theta1: a[2],
            sigma1: a[3],
            rho1: a[4],
            v2_0: b[0],
            kappa2: b[1],
            theta2: b[2],
            sigma2: b[3],
            rho2: b[4],
            target_dupire_local_vol: T::from_f64(0.2),
        }
    }

    #[test]
    fn gaussian_limit_and_non_gaussian_closed_form() {
        let zero = [0.0; 5];
        for k in [0.0, 1e-10, 1.5] {
            let report = evaluate(&spec(
                [0.04, k, 0.06, 0.0, -0.7],
                [0.02, 0.8, 0.03, 0.0, 0.3],
                1.0,
            ));
            let b = if k == 0.0 { 1.0 } else { -(-k).exp_m1() / k };
            let variance = 0.06 - 0.02 * b + 0.03 + 0.01 * (-0.8_f64).exp_m1() / 0.8;
            assert_eq!(report.cumulant_c4_fourth, 0.0);
            assert!((report.cumulant_c2_variance - variance).abs() < 1e-11);
            assert!((report.total_integrated_var_mean - variance).abs() < 1e-15);
        }
        // kappa=rho=0: K_I(w)=v0*sqrt(2w)/sigma*tan(sigma*t*sqrt(w/2)).
        // Substitute w=(z²-z)/2 to obtain the log-return cumulants.
        for (v, sigma, t) in [(0.04_f64, 0.3_f64, 1.0_f64), (0.09, 0.6, 2.0)] {
            let report = evaluate(&spec([v, 0.0, 0.1, sigma, 0.0], zero, t));
            let c2 = v * (t + sigma.powi(2) * t.powi(3) / 12.0);
            let c4 = v
                * (sigma.powi(2) * t.powi(3)
                    + 0.3 * sigma.powi(4) * t.powi(5)
                    + 17.0 * sigma.powi(6) * t.powi(7) / 1680.0);
            assert!((report.cumulant_c2_variance - c2).abs() < 1e-11);
            assert!((report.cumulant_c4_fourth - c4).abs() < 1e-10);
            assert!(report.cumulant_c4_fourth > 0.0);
        }
    }

    #[test]
    fn correlated_cumulants_match_closed_characteristic_function() {
        for factor in [
            [0.04, 0.0, 0.05, 0.3, -0.7],
            [0.04, 0.0, 0.05, 0.3, 0.0],
            [0.04, 1e-8, 0.05, 0.3, -0.7],
            [0.04, 1.2, 0.05, 0.3, -0.7],
            [0.02, 0.4, 0.03, 0.2, 0.3],
            [0.09, 2.5, 0.02, 0.6, 0.8],
        ] {
            let model = HestonParams {
                v0: Dual2::<1>::from_value(factor[0]),
                kappa: Dual2::from_value(factor[1]),
                theta: Dual2::from_value(factor[2]),
                sigma_v: Dual2::from_value(factor[3]),
                rho: Dual2::from_value(factor[4]),
            };
            for t in [0.25, 2.0, 6.0] {
                let report = evaluate(&spec(factor, [0.0; 5], t));
                // Re log(phi(u)) = -c2*u²/2 + c4*u⁴/24 + ... .
                // Differentiate twice with AD before differencing to avoid h^-4 cancellation.
                let curvature = |u| {
                    model
                        .char_func_unit_spot(
                            Complex::from_real(Dual2::variable(u, 0)),
                            Dual2::zero(),
                            Dual2::zero(),
                            Dual2::from_value(t),
                        )
                        .ln()
                        .re
                        .d2[0][0]
                };
                let at_zero = curvature(0.0);
                assert!((report.cumulant_c2_variance + at_zero).abs() < 1e-9);
                let fourth = |h: f64| 2.0 * (curvature(h) - at_zero) / h.powi(2);
                let richardson = |h| (4.0 * fourth(h) - fourth(2.0 * h)) / 3.0;
                let expected = (16.0 * richardson(0.005) - richardson(0.01)) / 15.0;
                assert!(
                    (report.cumulant_c4_fourth - expected).abs() < 1e-9,
                    "{factor:?}, t={t}: {} vs {expected}",
                    report.cumulant_c4_fourth
                );
            }
        }
    }

    #[test]
    fn zero_mean_reversion_cumulants_retain_ad_limits() {
        let at_kappa = |k| {
            evaluate(&spec(
                [
                    Dual::from_value(0.04),
                    k,
                    Dual::from_value(0.05),
                    Dual::from_value(0.3),
                    Dual::from_value(-0.7),
                ],
                [Dual::<1>::zero(); 5],
                2.0,
            ))
        };
        let zero = at_kappa(Dual::variable(0.0, 0));
        let near = at_kappa(Dual::variable(1e-10, 0));
        let h = 1e-5;
        let one = at_kappa(Dual::from_value(h));
        let two = at_kappa(Dual::from_value(2.0 * h));
        for (a, b, c, d) in [
            (
                zero.cumulant_c2_variance,
                near.cumulant_c2_variance,
                one.cumulant_c2_variance,
                two.cumulant_c2_variance,
            ),
            (
                zero.cumulant_c4_fourth,
                near.cumulant_c4_fourth,
                one.cumulant_c4_fourth,
                two.cumulant_c4_fourth,
            ),
        ] {
            let fd = (-3.0 * a.val + 4.0 * c.val - d.val) / (2.0 * h);
            assert!((a.d[0] - fd).abs() < 1e-8);
            assert!((a.val - b.val).abs() < 1e-10);
            assert!((a.d[0] - b.d[0]).abs() < 1e-10);
        }
        let expired = evaluate(&spec([0.04, 0.0, 0.05, 0.3, -0.7], [0.0; 5], 0.0));
        assert_eq!(expired.cumulant_c2_variance, 0.0);
        assert_eq!(expired.cumulant_c4_fourth, 0.0);
    }

    #[test]
    fn zero_mean_reversion_skew_and_conditional_variance_retain_curvature() {
        type D = Dual2<1>;
        let at = |k| {
            let mut s = spec(
                [
                    D::from_value(0.04),
                    k,
                    D::from_value(0.05),
                    D::from_value(0.1),
                    D::from_value(-0.3),
                ],
                [D::zero(); 5],
                1.3,
            );
            s.strike = D::from_value(105.0);
            evaluate(&s)
        };
        let k = D::variable(0.0, 0);
        let zero = at(k);
        let t: f64 = 1.3;
        let x = k * t;
        let integrated =
            D::from_value(0.04 * t) + k * (0.01 * t * t / 2.0) - k * k * (0.01 * t.powi(3) / 6.0);
        let csv = (D::from_value(0.05) * (x / 3.0 - x * x / 4.0)
            + D::from_value(0.04) * (D::from_value(0.5) - x / 3.0 + x * x / 8.0))
            * (-0.3 * 0.1 * t * t);
        let expected_skew = csv * t.sqrt() / (integrated.powf(1.5) * 2.0);
        assert!((zero.double_heston_atm_skew.val - expected_skew.val).abs() < 1e-14);
        assert!((zero.double_heston_atm_skew.d1[0] - expected_skew.d1[0]).abs() < 1e-13);
        assert!((zero.double_heston_atm_skew.d2[0][0] - expected_skew.d2[0][0]).abs() < 1e-12);
        let h = 1e-5;
        let one = at(D::from_value(h));
        let two = at(D::from_value(2.0 * h));
        let h2 = 1e-4;
        let coarse_one = at(D::from_value(h2));
        let coarse_two = at(D::from_value(2.0 * h2));
        let coarse_three = at(D::from_value(3.0 * h2));
        for (a, b, c, coarse_b, coarse_c, coarse_d) in [
            (
                zero.double_heston_atm_skew,
                one.double_heston_atm_skew,
                two.double_heston_atm_skew,
                coarse_one.double_heston_atm_skew,
                coarse_two.double_heston_atm_skew,
                coarse_three.double_heston_atm_skew,
            ),
            (
                zero.nadaraya_watson_conditional_var,
                one.nadaraya_watson_conditional_var,
                two.nadaraya_watson_conditional_var,
                coarse_one.nadaraya_watson_conditional_var,
                coarse_two.nadaraya_watson_conditional_var,
                coarse_three.nadaraya_watson_conditional_var,
            ),
        ] {
            let d1 = (-3.0 * a.val + 4.0 * b.val - c.val) / (2.0 * h);
            // A 1e-5 value stencil amplifies binary64 price roundoff by 1e10.
            let d2 =
                (2.0 * a.val - 5.0 * coarse_b.val + 4.0 * coarse_c.val - coarse_d.val) / (h2 * h2);
            assert!((a.d1[0] - d1).abs() < 1e-8, "{a:?} vs {d1}");
            assert!((a.d2[0][0] - d2).abs() < 1e-7, "{a:?} vs {d2}");
        }
        for k in [1e-12, 1e-10, 1e-8] {
            let near = at(D::variable(k, 0));
            for (a, b) in [
                (zero.double_heston_atm_skew, near.double_heston_atm_skew),
                (
                    zero.nadaraya_watson_conditional_var,
                    near.nadaraya_watson_conditional_var,
                ),
            ] {
                assert!((a.val - b.val).abs() < 1e-9);
                assert!((a.d1[0] - b.d1[0]).abs() < 1e-9);
                assert!((a.d2[0][0] - b.d2[0][0]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn independent_factor_additivity_swap_and_ad() {
        let a = [0.04, 1.2, 0.05, 0.3, -0.7];
        let b = [0.02, 0.4, 0.03, 0.2, 0.3];
        let zero = [0.0; 5];
        let combined = evaluate(&spec(a, b, 2.0));
        let swapped = evaluate(&spec(b, a, 2.0));
        let first = evaluate(&spec(a, zero, 2.0));
        let second = evaluate(&spec(zero, b, 2.0));
        assert!(first.cumulant_c4_fourth > 0.0 && second.cumulant_c4_fourth > 0.0);
        assert_eq!(
            combined.cumulant_c2_variance,
            first.cumulant_c2_variance + second.cumulant_c2_variance
        );
        assert_eq!(
            combined.cumulant_c4_fourth,
            first.cumulant_c4_fourth + second.cumulant_c4_fourth
        );
        assert_eq!(combined.cumulant_c4_fourth, swapped.cumulant_c4_fourth);
        let mut ad_spec = spec(
            std::array::from_fn(|i| Dual::<6>::variable(a[i], i)),
            b.map(Dual::from_value),
            2.0,
        );
        ad_spec.maturity = Dual::variable(2.0, 5);
        let ad = evaluate(&ad_spec);
        assert!((ad.cumulant_c4_fourth.val - combined.cumulant_c4_fourth).abs() < 1e-14);
        for i in 0..6 {
            let mut up = a;
            let mut down = a;
            let mut dt = 0.0;
            if i < 5 {
                up[i] += 1e-6;
                down[i] -= 1e-6;
            } else {
                dt = 1e-6;
            }
            let upper = evaluate(&spec(up, b, 2.0 + dt));
            let lower = evaluate(&spec(down, b, 2.0 - dt));
            let fd2 = (upper.cumulant_c2_variance - lower.cumulant_c2_variance) / 2e-6;
            let fd4 = (upper.cumulant_c4_fourth - lower.cumulant_c4_fourth) / 2e-6;
            assert!((ad.cumulant_c2_variance.d[i] - fd2).abs() < 1e-8);
            assert!((ad.cumulant_c4_fourth.d[i] - fd4).abs() < 1e-8);
        }
    }
}

#[test]
fn dupire_small_positive_times_use_one_sided_parameter_jets() {
    type D = Dual2<2>;
    for t in [1e-10, 1e-7, 1e-5, 2e-5] {
        let expiry = D::variable(t, 0);
        let a = D::variable(0.04, 1);
        let surface = |time: D, _: D| {
            assert!(time.val >= 0.0, "surface queried at negative time");
            a * time + time * time * 0.03
        };
        let vol = ql_models::DupireLocalVol::dupire_local_vol(surface, expiry, D::zero());
        let expected = (a + expiry * 0.06).sqrt();
        assert!((vol.val - expected.val).abs() < 1e-12);
        for i in 0..2 {
            assert!((vol.d1[i] - expected.d1[i]).abs() < 1e-9);
            for j in 0..2 {
                assert!((vol.d2[i][j] - expected.d2[i][j]).abs() < 1e-8);
            }
        }
    }
    let at_zero = ql_models::DupireLocalVol::dupire_local_vol(|t, _| 0.04 * t, 0.0, 0.0);
    assert!(
        at_zero.is_nan(),
        "zero total variance has no assumed analytic limit"
    );
}

#[test]
fn slv_calendar_time_interpolation_and_nonuniform_expiry_mesh_match_addressed_oracles() {
    let mut model = CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.04,
            kappa: 0.0,
            theta: 0.04,
            sigma_v: 0.0,
            rho: 0.0,
        },
        mixing_fraction: 0.0,
        slices: [(0.0, 1.0), (0.1, 2.0), (0.9, 0.5)]
            .into_iter()
            .map(|(time, l)| SlvLeverageSlice {
                time,
                log_moneyness_grid: vec![0.0],
                leverage: vec![l],
            })
            .collect(),
    };
    for (time, expected) in [
        (0.0, 1.0),
        (0.05, 1.5),
        (0.1, 2.0),
        (0.5, 1.25),
        (0.9, 0.5),
        (2.0, 0.5),
    ] {
        assert!((model.leverage_at_time(time, 0.2) - expected).abs() < 1e-14);
    }
    assert_eq!(model.leverage_at(1, 0.0), 2.0);
    let leverage = |time: f64| {
        if time <= 0.1 {
            1.0 + 10.0 * time
        } else if time < 0.9 {
            2.0 - 1.5 * (time - 0.1) / 0.8
        } else {
            0.5
        }
    };
    for grid in [
        vec![0.0, 0.05 / 3.0, 0.1 / 3.0, 0.05],
        vec![0.0, 0.1, 0.1 + 0.8 / 3.0, 0.1 + 1.6 / 3.0, 0.9, 1.0],
        vec![0.0, 0.1, 0.5, 0.9, 1.2, 1.5],
    ] {
        let expiry = *grid.last().unwrap();
        let expected = (0..11)
            .map(|p| {
                let sign = if p % 2 == 0 { 1.0 } else { -1.0 };
                let mut x = 0.0;
                for (step, times) in grid.windows(2).enumerate() {
                    let dt = times[1] - times[0];
                    let sigma = 0.2 * leverage(times[0]);
                    x += -0.5 * sigma * sigma * dt
                        + sigma * dt.sqrt() * sign * slv_particle_shock(17, step as u64, p / 2, 0);
                }
                (100.0 * (0.01 * expiry + x).exp() - 100.0).max(0.0)
            })
            .sum::<f64>()
            / 11.0
            * (-0.02 * expiry).exp();
        let actual = price_slv_european_mc(&model, 100.0, 100.0, 0.02, 0.01, expiry, 11, true, 17);
        assert!(
            (actual - expected).abs() < 1e-12,
            "{expiry}: {actual} {expected}"
        );
    }
    let before = price_slv_european_mc(&model, 100.0, 100.0, 0.0, 0.0, 1.0, 1024, true, 17);
    model.slices[1].time = 0.5;
    let after = price_slv_european_mc(&model, 100.0, 100.0, 0.0, 0.0, 1.0, 1024, true, 17);
    assert!((after - before).abs() > 0.01);
    let ad_model = CalibratedSlvModel {
        heston: HestonParams {
            v0: Dual2::from_value(0.04),
            kappa: Dual2::zero(),
            theta: Dual2::from_value(0.04),
            sigma_v: Dual2::zero(),
            rho: Dual2::zero(),
        },
        mixing_fraction: Dual2::zero(),
        slices: vec![
            SlvLeverageSlice {
                time: 0.0,
                log_moneyness_grid: vec![-1.0, 1.0],
                leverage: vec![Dual2::one(), Dual2::from_value(3.0)],
            },
            SlvLeverageSlice {
                time: 1.0,
                log_moneyness_grid: vec![-2.0, 2.0],
                leverage: vec![Dual2::from_value(2.0), Dual2::from_value(4.0)],
            },
        ],
    };
    let value = ad_model.leverage_at_time(0.5, Dual2::<1>::variable(0.0, 0));
    assert_eq!(value.val, 2.5);
    assert_eq!(value.d1[0], 0.75);
    assert_eq!(value.d2[0][0], 0.0);
}

#[test]
fn slv_pricing_validates_model_shape_financial_inputs_and_work_sizes() {
    use ql_models::try_price_slv_european_mc as price;
    let model = CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.5,
        },
        mixing_fraction: 0.5,
        slices: vec![
            SlvLeverageSlice {
                time: 0.0,
                log_moneyness_grid: vec![-0.1, 0.1],
                leverage: vec![1.0, 1.0],
            },
            SlvLeverageSlice {
                time: 0.5,
                log_moneyness_grid: vec![0.0],
                leverage: vec![1.0],
            },
        ],
    };
    let mutations: [fn(&mut CalibratedSlvModel<f64>); 12] = [
        |m| m.slices[1].time = 0.0,
        |m| m.slices[1].time = f64::NAN,
        |m| m.slices[0].time = -0.1,
        |m| m.slices[0].leverage.truncate(1),
        |m| m.slices[0].log_moneyness_grid.reverse(),
        |m| m.slices[0].log_moneyness_grid[0] = f64::NAN,
        |m| m.slices[1].leverage[0] = 0.0,
        |m| m.slices[1].leverage[0] = f64::INFINITY,
        |m| m.heston.v0 = -0.1,
        |m| m.heston.sigma_v = -0.1,
        |m| m.heston.rho = 1.1,
        |m| m.mixing_fraction = f64::NAN,
    ];
    for mutate in mutations {
        let mut bad = model.clone();
        mutate(&mut bad);
        assert!(price(&bad, 100.0, 100.0, 0.0, 0.0, 1.0, 10, true, 7).is_err());
    }
    for (spot, strike, rate, expiry, paths) in [
        (0.0, 100.0, 0.0, 1.0, 10),
        (100.0, -1.0, 0.0, 1.0, 10),
        (100.0, 100.0, f64::NAN, 1.0, 10),
        (100.0, 100.0, 0.0, -1.0, 10),
        (100.0, 100.0, 0.0, 1.0, 0),
        (100.0, 100.0, 0.0, 1.0, usize::MAX),
    ] {
        assert!(price(&model, spot, strike, rate, 0.0, expiry, paths, true, 7).is_err());
    }
    assert_eq!(
        price(&model, 110.0, 100.0, 0.0, 0.0, 0.0, 0, true, 7),
        Ok(10.0)
    );
}

#[test]
fn zabr_exact_normal_and_log_distance_limits_preserve_parameter_jets() {
    use ql_models::{ZabrParams, evaluate_zabr_smile};
    for (f, k) in [(4.0, 1.0), (100.0, 100.0), (1.0, 4.0), (100.000001, 100.0)] {
        let p = ZabrParams {
            alpha: Dual2::<1>::variable(0.7, 0),
            beta: Dual2::zero(),
            nu: Dual2::zero(),
            rho: Dual2::zero(),
            gamma: Dual2::one(),
        };
        let v = evaluate_zabr_smile(&p, Dual2::from_value(f), Dual2::from_value(k), Dual2::one())
            .normal_vol;
        assert!((v.val - 0.7).abs() < 1e-14);
        assert!((v.d1[0] - 1.0).abs() < 1e-14);
        assert!(v.d2[0][0].abs() < 1e-14);
    }
    let p = ZabrParams {
        alpha: 0.3,
        beta: 1.0,
        nu: 0.0,
        rho: 0.0,
        gamma: 1.0,
    };
    let scale = 0.3 * (1.0 - 0.3 * 0.3 * 0.7 / 24.0);
    assert!(
        (evaluate_zabr_smile(&p, 4.0, 1.0, 0.7).normal_vol - scale * 3.0 / 4.0_f64.ln()).abs()
            < 1e-14
    );
    let pd = ZabrParams {
        alpha: Dual2::from_value(0.3),
        beta: Dual2::one(),
        nu: Dual2::zero(),
        rho: Dual2::zero(),
        gamma: Dual2::one(),
    };
    let atm = evaluate_zabr_smile(
        &pd,
        Dual2::<1>::variable(4.0, 0),
        Dual2::from_value(4.0),
        Dual2::from_value(0.7),
    );
    assert!((atm.normal_vol.val - scale * 4.0).abs() < 1e-14);
    assert!((atm.normal_vol.d1[0] - scale / 2.0).abs() < 1e-14);
    assert!((atm.normal_vol.d2[0][0] + scale / 24.0).abs() < 1e-14);
    let inverted = ql_vol::implied_black_vol(
        Dual2::<1>::variable(4.0, 0),
        Dual2::from_value(4.0),
        Dual2::from_value(0.7),
        atm.call_price,
        true,
    )
    .unwrap();
    assert!((atm.black_vol.val - inverted.val).abs() < 1e-14);
    assert!((atm.black_vol.d1[0] - inverted.d1[0]).abs() < 1e-14);
    assert!((atm.black_vol.d2[0][0] - inverted.d2[0][0]).abs() < 1e-14);
    assert!((atm.black_vol.d2[0][0] + 8.22763e-7).abs() < 1e-12);
    let reprice = ql_vol::black76_undiscounted(
        Dual2::<1>::variable(4.0, 0),
        Dual2::from_value(4.0),
        atm.black_vol,
        Dual2::from_value(0.7),
        true,
    );
    assert!((reprice.val - atm.call_price.val).abs() < 1e-14);
    assert!((reprice.d1[0] - atm.call_price.d1[0]).abs() < 1e-14);
    assert!((reprice.d2[0][0] - atm.call_price.d2[0][0]).abs() < 1e-14);
    for h in [0.001, 0.002, 0.004] {
        let up = evaluate_zabr_smile(&p, 4.0 + h, 4.0, 0.7).black_vol;
        let dn = evaluate_zabr_smile(&p, 4.0 - h, 4.0, 0.7).black_vol;
        assert!((atm.black_vol.d1[0] - (up - dn) / (2.0 * h)).abs() < 1e-10);
        assert!(
            (atm.black_vol.d2[0][0] - (up - 2.0 * atm.black_vol.val + dn) / (h * h)).abs() < 2e-9
        );
    }
    for beta in [1.0 - 1e-7, 1.0, 1.0 + 1e-7] {
        let pd = ZabrParams {
            alpha: Dual2::from_value(0.3),
            beta: Dual2::<1>::variable(beta, 0),
            nu: Dual2::from_value(0.2),
            rho: Dual2::from_value(-0.3),
            gamma: Dual2::one(),
        };
        let ad = evaluate_zabr_smile(
            &pd,
            Dual2::from_value(4.0),
            Dual2::one(),
            Dual2::from_value(0.7),
        )
        .normal_vol;
        let value = |b| {
            evaluate_zabr_smile(
                &ZabrParams {
                    beta: b,
                    nu: 0.2,
                    rho: -0.3,
                    ..p
                },
                4.0,
                1.0,
                0.7,
            )
            .normal_vol
        };
        let h = 1e-4;
        assert!((ad.d1[0] - (value(beta + h) - value(beta - h)) / (2.0 * h)).abs() < 1e-8);
        assert!(
            (ad.d2[0][0] - (value(beta + h) - 2.0 * value(beta) + value(beta - h)) / (h * h)).abs()
                < 2e-6
        );
    }
}

#[test]
fn zabr_normal_prices_and_equivalent_black_jets_reprice_exactly() {
    use ql_models::{ZabrParams, try_evaluate_zabr_smile};
    let p = ZabrParams {
        alpha: 0.7,
        beta: 0.0,
        nu: 0.0,
        rho: 0.0,
        gamma: 1.0,
    };
    let atm = try_evaluate_zabr_smile(&p, 1.0, 1.0, 1.0).unwrap();
    assert!((atm.call_price - 0.2792595962810029).abs() < 1e-15);
    assert!(atm.black_vol.unwrap() > p.alpha);
    for (f, k, t) in [
        (1.0, 1.0, 1.0),
        (4.0, 1.0, 1.0),
        (1.0, 4.0, 1.0),
        (1e-10, 1e-10, 1.0),
        (1.0, 1.0, 1e-10),
    ] {
        let p = ZabrParams {
            alpha: if f < 1e-8 { 1e-11 } else { 0.7 },
            ..p
        };
        let quote = try_evaluate_zabr_smile(&p, f, k, t).unwrap();
        let exact = ql_vol::bachelier_price(f, k, p.alpha, t, 1.0, true);
        assert!((quote.call_price - exact).abs() < 2e-15);
        let iv = quote.black_vol.unwrap();
        assert!((ql_vol::black76_undiscounted(f, k, iv, t, true) - exact).abs() < 2e-15);
    }
    type D = Dual2<3>;
    let p = ZabrParams {
        alpha: D::variable(0.7, 0),
        beta: D::zero(),
        nu: D::zero(),
        rho: D::zero(),
        gamma: D::one(),
    };
    let f = D::variable(1.0, 1);
    let t = D::variable(0.8, 2);
    let q = try_evaluate_zabr_smile(&p, f, D::one(), t).unwrap();
    let iv = q.black_vol.unwrap();
    let exact = ql_vol::bachelier_price(f, D::one(), p.alpha, t, D::one(), true);
    let repriced = ql_vol::black76_undiscounted(f, D::one(), iv, t, true);
    for v in [exact, repriced] {
        assert!((v.val - q.call_price.val).abs() < 1e-14);
        for i in 0..3 {
            assert!((v.d1[i] - q.call_price.d1[i]).abs() < 1e-13);
            for j in 0..3 {
                assert!((v.d2[i][j] - q.call_price.d2[i][j]).abs() < 1e-12);
            }
        }
    }
    let value = |x: [f64; 3]| {
        try_evaluate_zabr_smile(
            &ZabrParams {
                alpha: x[0],
                beta: 0.0,
                nu: 0.0,
                rho: 0.0,
                gamma: 1.0,
            },
            x[1],
            1.0,
            x[2],
        )
        .unwrap()
        .black_vol
        .unwrap()
    };
    let x = [0.7, 1.0, 0.8];
    for h in [1e-4, 2e-4, 4e-4] {
        for i in 0..3 {
            let mut up = x;
            up[i] += h;
            let mut dn = x;
            dn[i] -= h;
            assert!((iv.d1[i] - (value(up) - value(dn)) / (2.0 * h)).abs() < 2e-7);
            assert!(
                (iv.d2[i][i] - (value(up) - 2.0 * value(x) + value(dn)) / (h * h)).abs() < 5e-7
            );
        }
    }
}

#[test]
fn checked_zabr_marks_unavailable_iv_and_rejects_invalid_inputs_without_floors() {
    use ql_models::{ZabrParams, evaluate_zabr_smile, try_evaluate_zabr_smile as quote};
    let p = ZabrParams {
        alpha: 3.0,
        beta: 0.0,
        nu: 0.0,
        rho: 0.0,
        gamma: 1.0,
    };
    let above = quote(&p, 1.0, 1.0, 1.0).unwrap();
    assert!(above.call_price > 1.0 && above.black_vol.is_none());
    let legacy = evaluate_zabr_smile(&p, 1.0, 1.0, 1.0);
    assert_eq!(legacy.call_price, above.call_price);
    assert!(legacy.black_vol.is_nan());
    for (alpha, t, f, k) in [
        (0.0, 1.0, 2.0, 1.0),
        (0.7, 0.0, 1.0, 2.0),
        (0.01, 1.0, 10.0, 1.0),
    ] {
        let q = quote(&ZabrParams { alpha, ..p }, f, k, t).unwrap();
        assert_eq!(q.call_price, (f - k).max(0.0));
        assert!(q.black_vol.is_none());
    }
    for (f, k, t) in [
        (0.0, 1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, -1.0),
        (f64::NAN, 1.0, 1.0),
        (1.0, 1.0, f64::INFINITY),
    ] {
        assert!(quote(&p, f, k, t).is_err());
    }
    for bad in [
        ZabrParams { alpha: -0.1, ..p },
        ZabrParams { rho: 1.0, ..p },
        ZabrParams { nu: -0.1, ..p },
        ZabrParams {
            gamma: f64::NAN,
            ..p
        },
        ZabrParams {
            beta: 1.0,
            alpha: 20.0,
            ..p
        },
    ] {
        assert!(quote(&bad, 1.0, 1.0, 1.0).is_err());
    }
}

#[test]
fn zabr_zero_alpha_cev_limit_preserves_right_and_mixed_jets() {
    use ql_models::{ZabrParams, try_evaluate_zabr_smile as quote};
    fn factor(f: f64, k: f64, beta: f64) -> f64 {
        if f == k {
            f.powf(beta)
        } else if beta == 1.0 {
            (f - k) / (f / k).ln()
        } else {
            (f - k) * (1.0 - beta) / (k.powf(1.0 - beta) * ((1.0 - beta) * (f / k).ln()).exp_m1())
        }
    }
    for beta in [0.0, 0.5, 1.0 - 1e-7, 1.0, 1.0 + 1e-7] {
        for (f, k) in [(4.0, 4.0), (4.0, 1.0), (1.0, 4.0), (4.000001, 4.0)] {
            type D = Dual2<3>;
            let p = ZabrParams {
                alpha: D::variable(0.0, 0),
                beta: D::variable(beta, 1),
                nu: D::zero(),
                rho: D::zero(),
                gamma: D::one(),
            };
            let q = quote(&p, D::variable(f, 2), D::from_value(k), D::one()).unwrap();
            let expected = factor(f, k, beta);
            assert_eq!(q.normal_vol.val, 0.0);
            assert!((q.normal_vol.d1[0] - expected).abs() < 1e-13);
            assert_eq!(q.normal_vol.d2[0][0], 0.0);
            assert!(q.black_vol.is_none());
            let h = 1e-4;
            let db = (factor(f, k, beta + h) - factor(f, k, beta - h)) / (2.0 * h);
            let df = (factor(f + h, k, beta) - factor(f - h, k, beta)) / (2.0 * h);
            assert!((q.normal_vol.d2[0][1] - db).abs() < 3e-8);
            assert!((q.normal_vol.d2[0][2] - df).abs() < 3e-8);
            let call_slope = if f == k {
                expected / std::f64::consts::TAU.sqrt()
            } else {
                0.0
            };
            assert!((q.call_price.d1[0] - call_slope).abs() < 1e-14);
            let scalar = ZabrParams {
                alpha: 0.0,
                beta,
                nu: 0.0,
                rho: 0.0,
                gamma: 1.0,
            };
            for alpha in [1e-7, 2e-7] {
                let bumped = quote(&ZabrParams { alpha, ..scalar }, f, k, 1.0).unwrap();
                assert!((bumped.normal_vol / alpha - expected).abs() < 1e-12);
                if f == k {
                    assert!((bumped.call_price / alpha - call_slope).abs() < 1e-12);
                }
            }
            let zero_time = quote(&p, D::from_value(f), D::from_value(k), D::zero()).unwrap();
            assert_eq!(zero_time.call_price.d1[0], 0.0);
            assert!(quote(&ZabrParams { nu: 0.1, ..scalar }, f, k, 1.0).is_err());
        }
    }
    let p = ZabrParams {
        alpha: Dual::<1>::variable(0.0, 0),
        beta: Dual::zero(),
        nu: Dual::zero(),
        rho: Dual::zero(),
        gamma: Dual::one(),
    };
    let q = quote(&p, Dual::one(), Dual::one(), Dual::one()).unwrap();
    assert_eq!(q.normal_vol.d[0], 1.0);
    assert!((q.call_price.d[0] - 1.0 / std::f64::consts::TAU.sqrt()).abs() < 1e-15);
}

#[test]
fn heston_zero_frequency_and_kappa_retain_parameter_and_frequency_jets() {
    use ql_models::Complex;
    for t in [0.25_f64, 1.0, 2.0] {
        type D = Dual2<2>;
        for sigma in [0.0, 0.3] {
            let p = HestonParams {
                v0: D::from_value(0.04),
                kappa: D::variable(0.0, 1),
                theta: D::from_value(0.06),
                sigma_v: D::from_value(sigma),
                rho: D::from_value(-0.5),
            };
            let log_phi = p
                .char_func_unit_spot(
                    Complex::from_real(D::variable(0.0, 0)),
                    D::from_value(0.02),
                    D::zero(),
                    D::from_value(t),
                )
                .ln();
            let variance =
                0.04 * (t + 0.5 * sigma * t * t / 2.0 + sigma * sigma * t.powi(3) / 12.0);
            assert_eq!(log_phi.re.val, 0.0);
            assert_eq!(log_phi.im.val, 0.0);
            assert!((log_phi.im.d1[0] - (0.02 - 0.5 * 0.04) * t).abs() < 1e-15);
            assert!((log_phi.re.d2[0][0] + variance).abs() < 1e-14);
            assert!((log_phi.im.d2[0][1] + (0.06 - 0.04) * t * t / 4.0).abs() < 1e-14);
        }
        type P = Dual2<5>;
        let p = HestonParams {
            v0: P::variable(0.04, 0),
            kappa: P::variable(0.0, 1),
            theta: P::variable(0.06, 2),
            sigma_v: P::variable(0.3, 3),
            rho: P::variable(-0.5, 4),
        };
        let phi = p.char_func_unit_spot(
            Complex::zero(),
            P::from_value(0.02),
            P::zero(),
            P::from_value(t),
        );
        assert_eq!(phi.re.val, 1.0);
        assert_eq!(phi.im.val, 0.0);
        for part in [phi.re, phi.im] {
            assert_eq!(part.d1, [0.0; 5]);
            assert_eq!(part.d2, [[0.0; 5]; 5]);
        }
        let p = HestonParams {
            v0: Dual::from_value(0.04),
            kappa: Dual::zero(),
            theta: Dual::from_value(0.06),
            sigma_v: Dual::from_value(0.3),
            rho: Dual::from_value(-0.5),
        };
        let phi = p.char_func_unit_spot(
            Complex::from_real(Dual::<1>::variable(0.0, 0)),
            Dual::from_value(0.03),
            Dual::zero(),
            Dual::from_value(t),
        );
        assert_eq!(phi.re.val, 1.0);
        assert!((phi.im.d[0] - 0.01 * t).abs() < 1e-15);
    }
}

fn boundary_riccati<T: Real>(p: &HestonParams<T>, u: T, t: T) -> ql_models::Complex<T> {
    use ql_models::Complex;
    let u = Complex::from_real(u);
    let xi = Complex::from_real(p.kappa) - Complex::i() * u * (p.rho * p.sigma_v);
    let q = u * u + Complex::i() * u;
    let rhs = |b: Complex<T>| b * b * (p.sigma_v * p.sigma_v * 0.5) - xi * b - q * T::from_f64(0.5);
    let steps = if cfg!(debug_assertions) {
        // The long-horizon curvature spot check is sensitive at 1e-11; keep
        // its oracle at full resolution while using the calibrated short
        // mesh for the broad boundary sweep.
        if t.val().abs() >= 5.0 { 2048 } else { 256 }
    } else {
        2048
    };
    let dt = t / steps as f64;
    let (mut a, mut b) = (Complex::zero(), Complex::zero());
    for _ in 0..steps {
        let k1 = rhs(b);
        let b2 = b + k1 * (dt * 0.5);
        let k2 = rhs(b2);
        let b3 = b + k2 * (dt * 0.5);
        let k3 = rhs(b3);
        let b4 = b + k3 * dt;
        a = a
            + (b + b2 * T::from_f64(2.0) + b3 * T::from_f64(2.0) + b4)
                * (p.kappa * p.theta * dt / 6.0);
        b = b + (k1 + k2 * T::from_f64(2.0) + k3 * T::from_f64(2.0) + rhs(b4)) * (dt / 6.0);
    }
    (a + b * p.v0).exp()
}

#[test]
fn heston_zero_vol_of_vol_retains_riccati_first_second_and_mixed_jets() {
    use ql_models::Complex;
    type D = Dual2<4>;
    for kappa in [0.0, 1e-5, 0.0499999, 0.0500001, 0.4999999, 0.5000001, 1.1] {
        for rho in [-0.7, 0.7] {
            for sigma in [0.0, 0.999e-12, 1.001e-12, 1e-6] {
                let p = HestonParams {
                    v0: D::from_value(0.04),
                    theta: D::from_value(0.06),
                    kappa: D::variable(kappa, 2),
                    sigma_v: D::variable(sigma, 0),
                    rho: D::variable(rho, 1),
                };
                let t = D::variable(2.0, 3);
                let got = p.char_func_unit_spot(
                    Complex::from_real(D::from_value(1.3)),
                    D::zero(),
                    D::zero(),
                    t,
                );
                let expected = boundary_riccati(&p, D::from_value(1.3), t);
                for (a, b) in [(got.re, expected.re), (got.im, expected.im)] {
                    assert!(
                        (a.val - b.val).abs() < 3e-12,
                        "k={kappa} sigma={sigma}: {a:?} vs {b:?}"
                    );
                    for i in 0..4 {
                        assert!(
                            (a.d1[i] - b.d1[i]).abs() < 3e-11,
                            "k={kappa} sigma={sigma}: {a:?} vs {b:?}"
                        );
                        for j in 0..4 {
                            assert!(
                                (a.d2[i][j] - b.d2[i][j]).abs() < 3e-10,
                                "k={kappa} sigma={sigma}: {a:?} vs {b:?}"
                            );
                        }
                    }
                }
                if kappa == 1.1 && rho == -0.7 && sigma == 0.0 {
                    for (got, expected) in [
                        (got.re.d1[0], -0.026789078871714538),
                        (got.re.d2[0][0], 0.04319567490632362),
                        (got.im.d1[0], 0.04016606160797167),
                        (got.im.d2[0][0], 0.05269669180386357),
                    ] {
                        assert!((got - expected).abs() < 2e-13);
                    }
                }
            }
        }
    }
    let p = HestonParams {
        v0: Dual::from_value(0.04),
        theta: Dual::from_value(0.06),
        kappa: Dual::from_value(1.1),
        sigma_v: Dual::<1>::variable(0.0, 0),
        rho: Dual::from_value(-0.7),
    };
    let cf = p.char_func_unit_spot(
        Complex::from_real(Dual::from_value(1.3)),
        Dual::zero(),
        Dual::zero(),
        Dual::from_value(2.0),
    );
    assert!((cf.re.d[0] + 0.026789078871714538).abs() < 2e-13);
    assert!((cf.im.d[0] - 0.04016606160797167).abs() < 2e-13);
    for t in [0.0, 1e-10, 5.0] {
        // Also check the master plan's distinct deterministic fixture.
        let p = HestonParams {
            v0: D::from_value(0.04),
            theta: D::from_value(0.04),
            kappa: D::one(),
            sigma_v: D::variable(0.0, 0),
            rho: D::from_value(-0.7),
        };
        let cf = p.char_func_unit_spot(
            Complex::from_real(D::one()),
            D::zero(),
            D::zero(),
            D::from_value(t),
        );
        let expected = boundary_riccati(&p, D::one(), D::from_value(t));
        assert!((cf.re.d1[0] - expected.re.d1[0]).abs() < 1e-11);
        assert!((cf.im.d2[0][0] - expected.im.d2[0][0]).abs() < 1e-11);
    }
}

#[test]
fn stochastic_zero_kappa_cos_strips_refine_with_corrected_window() {
    use ql_models::CosHestonEngine;
    let p = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 0.0,
        sigma_v: 0.9,
        rho: -0.8,
    };
    let strikes = [80.0, 100.0, 120.0];
    let quote = |n_terms, l_trunc| {
        CosHestonEngine { n_terms, l_trunc }.price_strikes(&p, 100.0, 0.0, 0.0, 5.0, &strikes, true)
    };
    let coarse = quote(4096, 12.0);
    let fine = quote(8192, 24.0);
    let wider = quote(16384, 48.0);
    let reference = quote(32768, 96.0);
    // Window refinement, not a claim that the largest window is an exact oracle.
    for i in 0..strikes.len() {
        assert!((wider[i] - reference[i]).abs() < (coarse[i] - reference[i]).abs());
        assert!((wider[i] - reference[i]).abs() < (fine[i] - reference[i]).abs());
        assert!((wider[i] - reference[i]).abs() < 2e-6);
        let put = CosHestonEngine {
            n_terms: 16384,
            l_trunc: 48.0,
        }
        .price(&p, 100.0, strikes[i], 0.0, 0.0, 5.0, false);
        assert!((wider[i] - put - 100.0 + strikes[i]).abs() < 2e-6);
    }
}

#[test]
fn models_reject_nonfinite_ad_derivative_lanes() {
    use ql_ad::{Dual, Real};
    use ql_models::{
        BatesParams, CalibratedSlvModel, HestonParams, JacquierDeepRoughVolSurrogateSpec,
        QrhLiftedRiccati, QrhLiftedRiccatiSpec, SlvLeverageSlice, ZabrParams,
        dupire_local_vol_from_total_variance_derivatives,
        evaluate_jacquier_chebyshev_rough_vol_surrogate, heston_bates_vix_future_and_option_price,
        replicate_cboe_vix_index, try_evaluate_zabr_smile, try_price_slv_european_mc,
    };

    let nan_lane = |v: f64| Dual::<1> {
        val: v,
        d: [f64::NAN],
    };

    // local_vol.rs
    assert!(
        dupire_local_vol_from_total_variance_derivatives(
            nan_lane(0.04),
            Dual::from_value(0.04),
            Dual::from_value(0.0),
            Dual::from_value(0.0),
            Dual::from_value(0.0),
        )
        .is_err()
    );
    assert!(
        try_evaluate_zabr_smile(
            &ZabrParams {
                alpha: nan_lane(0.2),
                beta: Dual::from_value(0.5),
                nu: Dual::from_value(0.3),
                rho: Dual::from_value(-0.2),
                gamma: Dual::from_value(1.0),
            },
            Dual::from_value(100.0),
            Dual::from_value(100.0),
            Dual::from_value(1.0),
        )
        .is_err()
    );

    // slv.rs
    let slv_bad = CalibratedSlvModel {
        heston: HestonParams {
            v0: nan_lane(0.04),
            kappa: Dual::from_value(1.5),
            theta: Dual::from_value(0.04),
            sigma_v: Dual::from_value(0.3),
            rho: Dual::from_value(-0.5),
        },
        mixing_fraction: Dual::from_value(0.5),
        slices: vec![SlvLeverageSlice {
            time: 0.0,
            log_moneyness_grid: vec![-0.1, 0.0, 0.1],
            leverage: vec![Dual::one(); 3],
        }],
    };
    assert!(slv_bad.validate().is_err());
    assert!(
        try_price_slv_european_mc(
            &slv_bad,
            Dual::from_value(100.0),
            Dual::from_value(100.0),
            Dual::from_value(0.02),
            Dual::from_value(0.0),
            1.0,
            16,
            true,
            7,
        )
        .is_err()
    );

    // vix.rs
    let vix_rep = replicate_cboe_vix_index(
        nan_lane(30.0 / 365.0),
        Dual::from_value(0.02),
        Dual::from_value(100.0),
        &[
            (Dual::from_value(95.0), Dual::from_value(1.0)),
            (Dual::from_value(105.0), Dual::from_value(1.0)),
        ],
    );
    assert!(vix_rep.all_lanes_finite() && vix_rep.val == 0.0);
    let bates = BatesParams {
        heston: HestonParams {
            v0: Dual::<1>::from_value(0.04),
            kappa: Dual::from_value(1.5),
            theta: Dual::from_value(0.04),
            sigma_v: Dual::from_value(0.3),
            rho: Dual::from_value(-0.5),
        },
        lambda: Dual::from_value(0.1),
        mu_j: Dual::from_value(-0.05),
        sigma_j: Dual::from_value(0.1),
    };
    let hb_vix = heston_bates_vix_future_and_option_price(
        &bates,
        nan_lane(0.25),
        30.0 / 365.0,
        Dual::from_value(0.2),
        Dual::from_value(0.99),
    );
    assert!(hb_vix.vix_future.all_lanes_finite() && hb_vix.vix_future.val == 0.0);

    // qrh_lifted_riccati.rs
    let qrh_bad = QrhLiftedRiccatiSpec {
        spot: nan_lane(100.0),
        ..QrhLiftedRiccatiSpec::<Dual<1>>::default()
    };
    assert!(QrhLiftedRiccati::new(&qrh_bad).is_err());

    // rough.rs: singular Jacobian fallback must not bypass non-finite AD lanes
    let rough_bad = JacquierDeepRoughVolSurrogateSpec {
        forward: nan_lane(100.0),
        maturity: Dual::from_value(0.5),
        initial_var_xi0: Dual::from_value(0.04),
        hurst_h: Dual::from_value(0.1),
        vol_of_vol_eta: Dual::from_value(1.0),
        spot_vol_corr_rho: Dual::from_value(-0.7),
        target_market_vols_3_strikes: [
            Dual::from_value(0.25),
            Dual::from_value(0.20),
            Dual::from_value(0.22),
        ],
        log_moneyness_strikes: [
            Dual::from_value(-0.1),
            Dual::from_value(0.0),
            Dual::from_value(0.1),
        ],
    };
    assert!(
        std::panic::catch_unwind(|| {
            evaluate_jacquier_chebyshev_rough_vol_surrogate(&rough_bad)
        })
        .is_err()
    );
}

#[test]
fn slv_monte_carlo_keeps_tiny_carry_and_large_price_units() {
    use ql_models::{CalibratedSlvModel, HestonParams, try_price_slv_european_mc};
    let m = CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.,
            theta: 0.,
            kappa: 1.,
            sigma_v: 0.,
            rho: 0.,
        },
        mixing_fraction: 0.,
        slices: vec![],
    };
    let p = try_price_slv_european_mc(&m, 1e16, 1e16, 1e-18, 0., 1., 5, true, 42).unwrap();
    assert!((p - 0.01_f64).abs() < 1e-16);
    let m = CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.04,
            theta: 0.04,
            ..m.heston
        },
        ..m
    };
    let price =
        |s| try_price_slv_european_mc(&m, s, 0.5 * s, 0.02, 0., 1., 128, true, 42).unwrap() / s;
    assert!((price(1e307) - price(1.)).abs() < 1e-14);
}

#[test]
fn dupire_large_relative_slope_keeps_finite_volatility_and_derivatives() {
    let c = Dual2::<1>::from_value;
    let s = Dual2::variable(0.4, 0);
    let v = dupire_local_vol_from_total_variance_derivatives(c(1e-200), c(0.04), c(0.5), s, c(0.))
        .unwrap();
    // In this limit the denominator is (y w_y/(2w))^2 to 199 digits.
    let target = c(0.8e-200) / s;
    for (x, y) in [
        (v.val, target.val),
        (v.d1[0], target.d1[0]),
        (v.d2[0][0], target.d2[0][0]),
    ] {
        assert!((x / y - 1.).abs() < 1e-13);
    }
}

#[test]
fn feldman_uniform_grid_recovers_shifted_sabr_parameters_in_cash_units() {
    // Independent 90-digit fixtures. On the uniform mesh the row equation is
    // OTM = T κ_h α² K^(2β) (1−2ρν y+ν² y²) Δ²C/h². The center row uses κ₀=1.
    let center = [
        0.122_898_581_898_431_68,
        0.079_788_456_080_286_54,
        0.047_898_581_898_431_686,
    ];
    for (beta, lo, hi, nu, rho) in [
        (
            0.,
            0.174_677_180_891_737_78,
            0.027_734_501_031_892_51,
            0.6,
            -0.35,
        ),
        (
            0.5,
            0.175_340_930_516_522_4,
            0.026_903_815_590_803_865,
            0.6,
            -0.35,
        ),
        (
            1.,
            0.176_054_253_771_863_6,
            0.026_131_909_858_563_85,
            0.6,
            -0.35,
        ),
        (
            0.5,
            0.178_749_025_834_179_73,
            0.024_757_956_123_431_218,
            0.15,
            0.9995,
        ),
    ] {
        let c = [lo, center[0], center[1], center[2], hi];
        for unit in [1., 1e-200, 1e200] {
            let fit = ql_models::feldman_analytic_sabr_calibration(
                0.75 * unit,
                0.25 * unit,
                beta,
                1.,
                0.075 * unit,
                c.map(|v| v * unit),
            );
            assert!((fit.alpha / unit.powf(1. - beta) - 0.2).abs() < 2e-14);
            assert!(
                (fit.nu - nu).abs() < 2e-12 && (fit.rho - rho).abs() < 2e-11,
                "{fit:?}"
            );
        }
        let cst = Dual2::<1>::from_value;
        let scale = Dual2::variable(1., 0);
        let fit = ql_models::feldman_analytic_sabr_calibration(
            scale * 0.75,
            scale * 0.25,
            cst(beta),
            cst(1.),
            scale * 0.075,
            c.map(|v| scale * v),
        );
        assert!((fit.alpha.d1[0] - 0.2 * (1. - beta)).abs() < 1e-13);
        assert!((fit.alpha.d2[0][0] + 0.2 * beta * (1. - beta)).abs() < 1e-13);
        for x in [fit.nu, fit.rho] {
            assert!(x.d1[0].abs() < 1e-11 && x.d2[0][0].abs() < 1e-10);
        }
    }
}

#[test]
fn zabr_sabr_limit_keeps_normal_and_black_quotes_under_cash_rescaling() {
    use ql_models::{ZabrParams, try_evaluate_zabr_smile as quote};
    for beta in [0., 0.5, 1.] {
        let eval = |unit: f64| {
            let p = ZabrParams {
                alpha: 0.2 * unit.powf(1. - beta),
                beta,
                nu: 0.35,
                rho: -0.35,
                gamma: 1.,
            };
            quote(&p, unit, 0.95 * unit, 1.).unwrap()
        };
        let base = eval(1.);
        for unit in [1e-18, 1e-200, 1e200] {
            let v = eval(unit);
            assert!((v.normal_vol / unit - base.normal_vol).abs() < 2e-14);
            assert!((v.call_price / unit - base.call_price).abs() < 2e-14);
            assert!((v.black_vol.unwrap() - base.black_vol.unwrap()).abs() < 2e-13);
        }
    }
    let c = Dual2::<1>::from_value;
    for unit in [1e-200, 1., 1e200] {
        let x = Dual2::variable(1., 0);
        let p = ZabrParams {
            alpha: x * (0.2 * unit),
            beta: c(0.),
            nu: c(0.),
            rho: c(0.),
            gamma: c(1.),
        };
        let q = quote(&p, x * unit, x * unit, c(1.)).unwrap();
        let sigma = q.black_vol.unwrap();
        assert!(
            sigma.d1[0].abs() < 2e-14 && sigma.d2[0][0].abs() < 2e-13,
            "{sigma:?}"
        );
    }
}

#[test]
fn slv_discounted_path_value_survives_extreme_rates() {
    let model = CalibratedSlvModel {
        heston: HestonParams {
            v0: 0.,
            theta: 0.,
            kappa: 1.,
            sigma_v: 0.,
            rho: 0.,
        },
        mixing_fraction: 0.,
        slices: vec![],
    };
    for (s, k, r, q, call, expected) in [
        (1., 1., 800., 0., true, 1.),
        (1., 1., -800., 0., true, 0.),
        (1e-200, 1., 0., -800., true, 2.726_374_572_112_566_6e147),
        (1., 1e-200, -800., 0., false, 2.726_374_572_112_566_6e147),
    ] {
        let p = ql_models::try_price_slv_european_mc(&model, s, k, r, q, 1., 5, call, 3).unwrap();
        assert!(
            (p - expected).abs() <= 2e-14 * expected,
            "{p} vs {expected}"
        );
    }
}

#[test]
fn double_heston_preserves_tiny_immigration_and_conditions_in_remote_wings() {
    use ql_models::{
        DoubleHestonKernelSlvSpec, evaluate_double_heston_cumulants_and_kernel_slv as evaluate,
    };
    let params = DoubleHestonKernelSlvSpec {
        spot: 1.,
        strike: 1e12,
        maturity: 1.,
        risk_free_rate: 0.,
        dividend_yield: 0.,
        v1_0: 0.04,
        kappa1: 0.,
        theta1: 0.04,
        sigma1: 0.,
        rho1: 0.,
        v2_0: 0.02,
        kappa2: 0.,
        theta2: 0.02,
        sigma2: 0.,
        rho2: 0.,
        target_dupire_local_vol: 0.2,
    };
    let report = evaluate(&params);
    assert!((report.nadaraya_watson_conditional_var - 0.06).abs() < 1e-14);
    assert!((report.slv_reconstructed_local_vol - 0.2).abs() < 1e-14);
    let tiny = evaluate(&DoubleHestonKernelSlvSpec {
        v1_0: 0.,
        kappa1: 1e-18,
        ..params
    });
    assert!((tiny.fast_integrated_var_mean / 2e-20 - 1.).abs() < 1e-14);
}
