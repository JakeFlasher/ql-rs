use ql_ad::{Dual, Dual2, Real};
use ql_instruments::OptionType;
use ql_levy::{
    CgmyProcess, KouJumpDiffusion, LevyModel, MertonJumpDiffusion, VarianceGamma, cos_levy_price,
};
use ql_vol::black_scholes_price;

#[test]
fn narrow_gaussian_strips_preserve_price_and_right_vega() {
    use ql_levy::{
        BlackScholesLevy, lewis_levy_price_strip, try_carr_madan_fft_levy_price_strip,
        try_cos_levy_price,
    };
    let c = Dual::<1>::from_value;
    for kind in [OptionType::Call, OptionType::Put] {
        for sigma in [0., 1e-14, 1e-12, 1e-8, 1e-5] {
            let m = BlackScholesLevy {
                sigma: Dual::variable(sigma, 0),
            };
            let s = c(100.);
            let k = [s];
            let vega = 100. * (-sigma * sigma / 8.).exp() / std::f64::consts::TAU.sqrt();
            let expected = 100. * sigma * (1. - sigma * sigma / 24.) / std::f64::consts::TAU.sqrt();
            for value in [
                try_cos_levy_price(&m, s, s, c(0.), c(0.), c(1.), kind, 256).unwrap(),
                try_carr_madan_fft_levy_price_strip(&m, s, &k, c(0.), c(0.), c(1.), kind, 11, 1.5)
                    .unwrap()[0],
                lewis_levy_price_strip(&m, s, &k, c(0.), c(0.), c(1.), kind, 256)[0],
            ] {
                assert!((value.val - expected).abs() < 1e-16, "{sigma}: {value:?}");
                assert!((value.d[0] - vega).abs() < 1e-12, "{sigma}: {value:?}");
            }
        }
    }
}

#[test]
fn small_merton_jumps_recover_diffusion_with_the_same_variance() {
    for (mu_j, delta_j) in [(0., 1e-8), (1e-8, 0.)] {
        let m = MertonJumpDiffusion {
            sigma: 0.1,
            lambda_j: 1e14,
            mu_j,
            delta_j,
        };
        let (c1, c2, _) = m.cumulants(0., 0., 1.);
        assert!((c1 + 0.01).abs() < 5e-10, "{c1}");
        assert!((c2 - 0.02).abs() < 1e-14);
        assert!((m.char_exponent(1.).0 + 0.01).abs() < 1e-14);
        assert!((m.char_exponent_shifted(0., 1.).0 + m.martingale_compensator()).abs() < 1e-14);
        let price = cos_levy_price(&m, 100., 100., 0., 0., 1., OptionType::Call, 256);
        let expected = black_scholes_price(100., 100., c2.sqrt(), 1., 0., 0., true);
        assert!((price - expected).abs() < 1e-7, "{price} vs {expected}");
    }
}

#[test]
fn small_jumps_cancel_before_adding_carry() {
    fn check(model: impl LevyModel<f64>) {
        use ql_levy::{ProjSplineOrder, project_levy_transition_density};
        let c1 = model.cumulants(0.03, 0.01, 1.).0;
        assert!((c1 - 0.01).abs() < 1e-14, "{c1}");
        let expected = black_scholes_price(100., 100., 0.02_f64.sqrt(), 1., 0.03, 0.01, true);
        for price in [
            cos_levy_price(&model, 100., 100., 0.03, 0.01, 1., OptionType::Call, 256),
            ql_levy::lewis_levy_price_strip(
                &model,
                100.,
                &[100.],
                0.03,
                0.01,
                1.,
                OptionType::Call,
                256,
            )[0],
        ] {
            assert!((price - expected).abs() < 1e-10, "{price} vs {expected}");
        }
        let order = ProjSplineOrder::Cubic;
        let projection =
            project_levy_transition_density(&model, 0.03, 0.01, 1., 12, order).unwrap();
        assert!(projection.diagnostics.martingale_mean_error < 1e-10);
        let pdf = projection.evaluate(0.01, order);
        assert!(
            (pdf * (std::f64::consts::TAU * 0.02).sqrt() - 1.).abs() < 1e-9,
            "{pdf}"
        );
    }
    check(VarianceGamma {
        sigma: 0.1,
        theta: 1e15,
        nu: 1e-32,
    });
    let sqrt_pi = std::f64::consts::PI.sqrt();
    for (y, gamma) in [(0.5, 0.5 * sqrt_pi), (1., 1.), (1.5, sqrt_pi)] {
        let rate = 1e8_f64;
        let model = CgmyProcess {
            sigma: 0.1,
            c: 0.005 * rate.powf(2. - y) / gamma,
            g: rate,
            m: rate,
            y,
        };
        // At fixed variance the symmetric CGMY fourth cumulant is O(rate^-2).
        assert!((model.char_exponent(1.).0 + 0.01).abs() < 1e-14);
        assert!((model.martingale_compensator() + 0.01).abs() < 1e-14);
        check(model);
    }
    check(MertonJumpDiffusion {
        sigma: 0.1,
        lambda_j: 1e28,
        mu_j: 1e-15,
        delta_j: 0.,
    });
    check(KouJumpDiffusion {
        sigma: 0.1,
        lambda_j: 5e27,
        p_up: 1.,
        eta1: 1e15,
        eta2: 1e15,
    });
}

#[test]
fn kou_small_jumps_retain_compensator_variance_and_price() {
    // At symmetric rate a, E exp(z J) - 1 = z²/(a² - z²).
    let m = KouJumpDiffusion {
        sigma: 0.1,
        lambda_j: 5e13,
        p_up: 0.5,
        eta1: 1e8,
        eta2: 1e8,
    };
    let (c1, c2, _) = m.cumulants(0., 0., 1.);
    assert!((c1 + 0.01).abs() < 1e-16, "{c1}");
    assert!((c2 - 0.02).abs() < 1e-16);
    assert!((m.char_exponent(1.).0 + 0.01).abs() < 1e-16);
    let (stock, _) = m.char_exponent_shifted(0., 1.);
    assert!((stock + m.martingale_compensator()).abs() < 1e-16);
    let (re, im) = m.char_exponent_shifted(1., 0.5);
    assert!((re + 0.0075).abs() < 1e-16 && (im - 0.01).abs() < 1e-16);
    let p = cos_levy_price(&m, 100., 100., 0., 0., 1., OptionType::Call, 256);
    let expected = black_scholes_price(100., 100., c2.sqrt(), 1., 0., 0., true);
    assert!((p - expected).abs() < 1e-11, "{p} vs {expected}");
}

#[test]
fn merton_cos_matches_poisson_series() {
    let m = MertonJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.3,
        mu_j: -0.1,
        delta_j: 0.2,
    };
    for &k in &[80.0, 100.0, 120.0] {
        for kind in [OptionType::Call, OptionType::Put] {
            let series = m.merton_series_price(100.0, k, 0.03, 0.0, 1.0, kind, 40);
            let cos = cos_levy_price(&m, 100.0, k, 0.03, 0.0, 1.0, kind, 256);
            assert!((series - cos).abs() < 1e-8, "{k} {kind:?}: {series} {cos}");
        }
    }
}

fn assert_cumulants_from_characteristic<M: LevyModel<f64>>(model: M) {
    let r = 0.03;
    let q = 0.01;
    let t = 1.7;
    let h = 1e-4;
    let (rp, ip) = model.char_exponent(h);
    let (rm, im) = model.char_exponent(-h);
    let (r0, _) = model.char_exponent(0.0);
    let (c1, c2, _) = model.cumulants(r, q, t);
    let c1_fd = (r - q + model.martingale_compensator() + (ip - im) / (2.0 * h)) * t;
    let c2_fd = -(rp - 2.0 * r0 + rm) / (h * h) * t;
    assert!((c1 - c1_fd).abs() < 1e-6, "c1 {c1} {c1_fd}");
    assert!((c2 - c2_fd).abs() < 1e-5, "c2 {c2} {c2_fd}");
}

#[test]
fn cumulants_match_char_exponent_derivatives() {
    assert_cumulants_from_characteristic(MertonJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.3,
        mu_j: -0.1,
        delta_j: 0.2,
    });
    assert_cumulants_from_characteristic(KouJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.2,
        p_up: 0.4,
        eta1: 5.0,
        eta2: 8.0,
    });
    assert_cumulants_from_characteristic(VarianceGamma {
        sigma: 0.18,
        nu: 0.2,
        theta: -0.1,
    });
    for y in [0.7, 1.0 - 5e-7, 1.0, 1.0 + 5e-7] {
        assert_cumulants_from_characteristic(cgmy(y));
    }
}

fn cgmy<T: Real>(y: T) -> CgmyProcess<T> {
    CgmyProcess {
        sigma: T::from_f64(0.1),
        c: T::from_f64(0.5),
        g: T::from_f64(5.0),
        m: T::from_f64(10.0),
        y,
    }
}

#[test]
fn cgmy_near_log_limit_and_asymmetric_tempering() {
    // At Y=0 a pair of gamma processes gives -C ln[(1-z/M)(1+z/G)].
    let model = cgmy(1e-16);
    let z = model.char_exponent_shifted(1., 0.5);
    let (a, b) = (0.95 * 1.1 + 0.02_f64, 0.95 * 0.2 - 0.1 * 1.1);
    assert!(
        (z.0 - (-0.00375 - 0.5 * a.hypot(b).ln())).abs() < 1e-14,
        "{z:?}"
    );
    assert!((z.1 - (0.005 - 0.5 * b.atan2(a))).abs() < 1e-14);
    // Direct 75-digit evaluation of the compensated CGMY log moment at z=1/2+i.
    for (g, m, c, y, re, im) in [
        (
            8.,
            1e13,
            1e-8,
            1.9,
            -0.006250050979628912,
            1.880268866736038e-10,
        ),
        (
            1e-17,
            1e14,
            0.1,
            0.2,
            -0.29579371266933996,
            0.45115143588796526,
        ),
        (1e12, 1e12 + 1., 5e9, 1., -0.012499999999996875, 0.),
    ] {
        let p = CgmyProcess {
            sigma: 0.1,
            c,
            g,
            m,
            y,
        };
        let cf = ql_levy::SatoProcess::new(p, 0.5)
            .marginal_log_cf_shifted(1., 0.5, 0., 0., 1.)
            .unwrap();
        assert!((cf.0 - re).hypot(cf.1 - im) < 1e-14, "{p:?} {cf:?}");
    }
}

#[test]
fn cgmy_origin_reflection_and_high_frequency_limits() {
    // At vanishing activity the high-frequency imaginary part is O(1/u).
    let p = CgmyProcess {
        sigma: 0.,
        c: 0.2,
        g: 2.,
        m: 1.00001,
        y: 1e-16,
    };
    let (re, im) = p.char_exponent(1e15);
    assert!(
        (re + 13.67687912186231).abs() < 1e-13 && im.abs() < 1e-13,
        "{re}, {im}"
    );
    let tiny = CgmyProcess {
        g: 1e-180,
        m: 1e12,
        ..p
    };
    assert_eq!(tiny.char_exponent(0.), (0., 0.));
    // At z=M-G the two jump powers simply exchange places.
    let symmetric = CgmyProcess {
        g: 1e8,
        m: 1e8 + 1.,
        c: 5e3,
        y: 1.999999,
        ..p
    };
    assert_eq!(symmetric.char_exponent_shifted(0., 1.), (0., 0.));
}

#[test]
fn cgmy_y_one_limit_and_two_sided_continuity() {
    let model = cgmy(1.0);
    let z_log_z = |re: f64, im: f64| {
        let log_r = re.hypot(im).ln();
        let angle = im.atan2(re);
        (re * log_r - im * angle, im * log_r + re * angle)
    };
    for beta in [0.0, 0.7, 1.0] {
        for u in [0.0, 0.2, 1.0, 5.0] {
            let (mr, mi) = z_log_z(model.m - beta, -u);
            let (gr, gi) = z_log_z(model.g + beta, u);
            let expected = (
                model.sigma.powi(2) * (beta * beta - u * u) * 0.5
                    + model.c * (mr - model.m * model.m.ln() + gr - model.g * model.g.ln()),
                model.sigma.powi(2) * u * beta + model.c * (mi + gi),
            );
            let actual = model.char_exponent_shifted(u, beta);
            assert!((actual.0 - expected.0).abs() < 1e-12);
            assert!((actual.1 - expected.1).abs() < 1e-12);
            let lo = cgmy(1.0 - 1e-4).char_exponent_shifted(u, beta);
            let hi = cgmy(1.0 + 1e-4).char_exponent_shifted(u, beta);
            for delta in [-9e-7, -1e-10, 0.0, 1e-10, 9e-7] {
                let near = cgmy(1.0 + delta).char_exponent_shifted(u, beta);
                // Interpolate the wider bracket: different Y values need not
                // equal the limit, but must lie on the same smooth curve.
                let weight = 0.5 + delta / 2e-4;
                assert!((near.0 - (lo.0 * (1.0 - weight) + hi.0 * weight)).abs() < 1e-7);
                assert!((near.1 - (lo.1 * (1.0 - weight) + hi.1 * weight)).abs() < 1e-7);
            }
            for boundary in [1.0 - 1e-3, 1.0 + 1e-3] {
                let left = cgmy(boundary - 1e-10).char_exponent_shifted(u, beta);
                let right = cgmy(boundary + 1e-10).char_exponent_shifted(u, beta);
                assert!((left.0 - right.0).abs() < 1e-7);
                assert!((left.1 - right.1).abs() < 1e-7);
            }
        }
    }
    assert_eq!(model.char_exponent(0.0), (0.0, 0.0));
    let (c1, c2, c4) = model.cumulants(0.03, 0.01, 1.7);
    let mean = model.c * (model.g / model.m).ln();
    assert!((c1 - (0.02 + model.martingale_compensator() + mean) * 1.7).abs() < 1e-13);
    assert!((c2 - (0.01 + 0.5 * (1.0 / 10.0 + 1.0 / 5.0)) * 1.7).abs() < 1e-13);
    assert!((c4 - (1.0 / 1000.0 + 1.0 / 125.0) * 1.7).abs() < 1e-13);
}

#[test]
fn cgmy_y_one_retains_first_and_second_parameter_derivatives() {
    fn outputs<T: Real>(y: T) -> [T; 7] {
        let model = cgmy(y);
        let (re, im) = model.char_exponent_shifted(T::from_f64(1.3), T::from_f64(0.7));
        let (c1, c2, c4) = model.cumulants(T::from_f64(0.03), T::zero(), T::one());
        let price = cos_levy_price(
            &model,
            T::from_f64(100.0),
            T::from_f64(100.0),
            T::from_f64(0.03),
            T::zero(),
            T::one(),
            OptionType::Call,
            128,
        );
        [re, im, model.martingale_compensator(), c1, c2, c4, price]
    }
    let h = 1e-4;
    for y in [1.0 - 5e-7, 1.0, 1.0 + 5e-7] {
        let ad = outputs(Dual2::<1>::variable(y, 0));
        let mid = outputs(y);
        let up = outputs(y + h);
        let down = outputs(y - h);
        for i in 0..ad.len() {
            assert!((ad[i].val - mid[i]).abs() < 1e-12);
            let d1 = (up[i] - down[i]) / (2.0 * h);
            let d2 = (up[i] - 2.0 * mid[i] + down[i]) / (h * h);
            assert!((ad[i].d1[0] - d1).abs() < 1e-6, "{y} {i}: {ad:?} {d1}");
            assert!((ad[i].d2[0][0] - d2).abs() < 2e-4, "{y} {i}: {ad:?} {d2}");
        }
    }
}

#[test]
fn cgmy_y_one_fractional_fft_and_pide_remain_finite() {
    let model = cgmy(1.0);
    let report =
        ql_levy::evaluate_cgmy_fractional_fft_and_pide(&ql_levy::CgmyFractionalFftAndPideSpec {
            process: model,
            spot: 100.0,
            strikes: vec![80.0, 100.0, 120.0],
            risk_free_rate: 0.03,
            dividend_yield: 0.01,
            expiry: 1.0,
            damping_alpha: 1.5,
            fourier_step_eta: 0.1,
            log_strike_step_lambda: 0.05,
            small_jump_cutoff_eps: 0.01,
        });
    let (c1, c2, c4) = model.cumulants(0.03, 0.01, 1.0);
    assert_eq!(
        (report.cumulant_c1, report.cumulant_c2, report.cumulant_c4),
        (c1, c2, c4)
    );
    assert!((report.cumulant_c3 + 0.015).abs() < 1e-14);
    assert_eq!(report.exact_variance_swap_rate, c2);
    assert!(report.pide_nonlocal_jump_generator_atm.is_finite());
    assert!(report.small_jump_diffusion_variance > 0.0);
    for price in report
        .frft_call_prices
        .iter()
        .chain(&report.cos_reference_call_prices)
    {
        assert!(price.is_finite() && *price > 0.0);
    }
    assert!(report.max_frft_vs_cos_abs_error < 0.1, "{report:?}");
}

#[test]
fn exponential_moment_domains_reject_invalid_parameters() {
    let kou = KouJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.3,
        p_up: 0.4,
        eta1: 5.0,
        eta2: 8.0,
    };
    let vg = VarianceGamma {
        sigma: 1.0,
        nu: 1.0,
        theta: 0.0,
    };
    for invalid in [0.5, 1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cg = CgmyProcess {
            m: invalid,
            ..cgmy(1.0)
        };
        let k = KouJumpDiffusion {
            eta1: invalid,
            ..kou
        };
        assert!(cg.validate_martingale_domain().is_err());
        assert!(k.validate_martingale_domain().is_err());
        assert!(std::panic::catch_unwind(|| cg.martingale_compensator()).is_err());
        assert!(std::panic::catch_unwind(|| k.martingale_compensator()).is_err());
    }
    for theta in [0.5, 0.6, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let v = VarianceGamma { theta, ..vg };
        assert!(v.validate_martingale_domain().is_err());
        assert!(std::panic::catch_unwind(|| v.martingale_compensator()).is_err());
    }
    assert!(
        CgmyProcess {
            g: 0.0,
            ..cgmy(1.0)
        }
        .validate_martingale_domain()
        .is_err()
    );
    assert!(cgmy(2.0).validate_martingale_domain().is_err());
    assert!(
        KouJumpDiffusion { p_up: 1.1, ..kou }
            .validate_martingale_domain()
            .is_err()
    );
    assert!(
        VarianceGamma { nu: -0.1, ..vg }
            .validate_martingale_domain()
            .is_err()
    );
    fn assert_martingale(model: impl LevyModel<f64>) {
        let (moment, im) = model.char_exponent_shifted(0.0, 1.0);
        assert!(model.martingale_compensator().is_finite());
        assert!((moment + model.martingale_compensator()).abs() < 1e-12);
        assert_eq!(im, 0.0);
    }
    let cg = CgmyProcess {
        m: 1.0 + 1e-8,
        ..cgmy(1.0)
    };
    let k = KouJumpDiffusion {
        eta1: 1.0 + 1e-8,
        ..kou
    };
    let v = VarianceGamma {
        theta: 0.5 - 1e-8,
        ..vg
    };
    assert!(cg.validate_martingale_domain().is_ok());
    assert!(k.validate_martingale_domain().is_ok());
    assert!(v.validate_martingale_domain().is_ok());
    for y in [1.0 - 1e-4, 1.0, 1.0 + 1e-4] {
        assert_martingale(cgmy(y));
    }
    assert_martingale(cg);
    assert_martingale(kou);
    assert_martingale(v);
    assert_martingale(VarianceGamma { nu: 0.0, ..vg });
}

#[test]
fn zero_jump_models_reduce_to_black_scholes() {
    let reference = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.0, true);
    let m = MertonJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.0,
        mu_j: -0.1,
        delta_j: 0.2,
    };
    let k = KouJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.0,
        p_up: 0.4,
        eta1: 5.0,
        eta2: 8.0,
    };
    let vg = VarianceGamma {
        sigma: 0.2,
        nu: 1e-6,
        theta: 0.0,
    };
    for value in [
        cos_levy_price(&m, 100.0, 100.0, 0.03, 0.0, 1.0, OptionType::Call, 256),
        cos_levy_price(&k, 100.0, 100.0, 0.03, 0.0, 1.0, OptionType::Call, 256),
        cos_levy_price(&vg, 100.0, 100.0, 0.03, 0.0, 1.0, OptionType::Call, 256),
    ] {
        assert!((value - reference).abs() < 1e-6, "{value} vs {reference}");
    }
}

fn fd<M: LevyModel<f64> + Copy>(mk: impl Fn(f64) -> M, base: f64) -> f64 {
    let h = 1e-5;
    let up = cos_levy_price(
        &mk(base + h),
        100.0,
        100.0,
        0.03,
        0.0,
        1.0,
        OptionType::Call,
        192,
    );
    let dn = cos_levy_price(
        &mk(base - h),
        100.0,
        100.0,
        0.03,
        0.0,
        1.0,
        OptionType::Call,
        192,
    );
    (up - dn) / (2.0 * h)
}

#[test]
fn levy_dual_sensitivities_match_fd() {
    let vg = VarianceGamma {
        sigma: Dual::<5>::variable(0.18, 0),
        nu: Dual::<5>::variable(0.2, 1),
        theta: Dual::<5>::variable(-0.1, 2),
    };
    let x = cos_levy_price(
        &vg,
        Dual::<5>::variable(100.0, 3),
        Dual::from_f64(100.0),
        Dual::<5>::variable(0.03, 4),
        Dual::zero(),
        Dual::one(),
        OptionType::Call,
        192,
    );
    let vg0 = VarianceGamma {
        sigma: 0.18,
        nu: 0.2,
        theta: -0.1,
    };
    let fds = [
        fd(|v| VarianceGamma { sigma: v, ..vg0 }, 0.18),
        fd(|v| VarianceGamma { nu: v, ..vg0 }, 0.2),
        fd(|v| VarianceGamma { theta: v, ..vg0 }, -0.1),
    ];
    for i in 0..3 {
        assert!((x.d[i] - fds[i]).abs() < 1e-5, "{} {}", x.d[i], fds[i]);
    }
    let kd = KouJumpDiffusion {
        sigma: Dual::<5>::variable(0.18, 0),
        lambda_j: Dual::<5>::variable(0.2, 1),
        p_up: Dual::<5>::variable(0.4, 2),
        eta1: Dual::<5>::variable(5.0, 3),
        eta2: Dual::<5>::variable(8.0, 4),
    };
    let kprice = cos_levy_price(
        &kd,
        Dual::from_f64(100.0),
        Dual::from_f64(100.0),
        Dual::from_f64(0.03),
        Dual::zero(),
        Dual::one(),
        OptionType::Call,
        128,
    );
    let kv = [0.18, 0.2, 0.4, 5.0, 8.0];
    for j in 0..5 {
        let h = 1e-5;
        let mut up = kv;
        let mut dn = kv;
        up[j] += h;
        dn[j] -= h;
        let mup = KouJumpDiffusion {
            sigma: up[0],
            lambda_j: up[1],
            p_up: up[2],
            eta1: up[3],
            eta2: up[4],
        };
        let mdn = KouJumpDiffusion {
            sigma: dn[0],
            lambda_j: dn[1],
            p_up: dn[2],
            eta1: dn[3],
            eta2: dn[4],
        };
        let fd = (cos_levy_price(&mup, 100.0, 100.0, 0.03, 0.0, 1.0, OptionType::Call, 128)
            - cos_levy_price(&mdn, 100.0, 100.0, 0.03, 0.0, 1.0, OptionType::Call, 128))
            / (2.0 * h);
        assert!(
            (kprice.d[j] - fd).abs() < 1e-5,
            "Kou {j}: {} {fd}",
            kprice.d[j]
        );
    }
    let cg = CgmyProcess {
        sigma: Dual::<5>::variable(0.1, 0),
        c: Dual::<5>::variable(0.5, 1),
        g: Dual::<5>::variable(5.0, 2),
        m: Dual::<5>::variable(10.0, 3),
        y: Dual::<5>::variable(0.7, 4),
    };
    let cprice = cos_levy_price(
        &cg,
        Dual::from_f64(100.0),
        Dual::from_f64(100.0),
        Dual::from_f64(0.03),
        Dual::zero(),
        Dual::one(),
        OptionType::Call,
        128,
    );
    assert!(cprice.val().is_finite());
    assert!(cprice.d.iter().all(|x| x.is_finite()));
    let base = CgmyProcess {
        sigma: 0.1,
        c: 0.5,
        g: 5.0,
        m: 10.0,
        y: 0.7,
    };
    let vals = [base.sigma, base.c, base.g, base.m, base.y];
    for j in 0..5 {
        let h = 1e-5;
        let mut up = vals;
        let mut dn = vals;
        up[j] += h;
        dn[j] -= h;
        let mup = CgmyProcess {
            sigma: up[0],
            c: up[1],
            g: up[2],
            m: up[3],
            y: up[4],
        };
        let mdn = CgmyProcess {
            sigma: dn[0],
            c: dn[1],
            g: dn[2],
            m: dn[3],
            y: dn[4],
        };
        let fd = (cos_levy_price(&mup, 100.0, 100.0, 0.03, 0.0, 1.0, OptionType::Call, 128)
            - cos_levy_price(&mdn, 100.0, 100.0, 0.03, 0.0, 1.0, OptionType::Call, 128))
            / (2.0 * h);
        assert!(
            (cprice.d[j] - fd).abs() < 1e-4,
            "CGMY {j}: {} {fd}",
            cprice.d[j]
        );
    }
}

#[test]
fn cos_extreme_strikes_share_safe_density_support_and_jets() {
    let strikes = [0.01, 1.0, 10.0, 100.0, 1000.0, 1e6];
    let model = MertonJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.0,
        mu_j: 0.0,
        delta_j: 0.0,
    };
    for kind in [OptionType::Call, OptionType::Put] {
        let strip =
            ql_levy::cos_levy_price_strip(&model, 100.0, &strikes, 0.03, 0.01, 1.0, kind, 256);
        for (&k, &value) in strikes.iter().zip(&strip) {
            let expected = black_scholes_price(100.0, k, 0.2, 1.0, 0.03, 0.01, kind.is_call());
            let scalar = cos_levy_price(&model, 100.0, k, 0.03, 0.01, 1.0, kind, 256);
            assert!(
                (value - expected).abs() < 2e-8,
                "{kind:?} {k}: {value} vs {expected}"
            );
            assert!(
                (scalar - value).abs() < 2e-8,
                "{kind:?} {k}: {scalar} vs {value}"
            );
            assert!(value >= -2e-8);
        }
    }
    type D = Dual2<2>;
    let spot = D::variable(100.0, 0);
    let sigma = D::variable(0.2, 1);
    let model = MertonJumpDiffusion {
        sigma,
        lambda_j: D::zero(),
        mu_j: D::zero(),
        delta_j: D::zero(),
    };
    let ks = strikes.map(D::from_value);
    let strip = ql_levy::cos_levy_price_strip(
        &model,
        spot,
        &ks,
        D::from_value(0.03),
        D::from_value(0.01),
        D::one(),
        OptionType::Call,
        256,
    );
    for (&k, value) in ks.iter().zip(strip) {
        let expected = black_scholes_price(
            spot,
            k,
            sigma,
            D::one(),
            D::from_value(0.03),
            D::from_value(0.01),
            true,
        );
        for i in 0..2 {
            assert!(
                (value.d1[i] - expected.d1[i]).abs() < 1e-6,
                "{k}: {value:?} vs {expected:?}"
            );
            for j in 0..2 {
                assert!((value.d2[i][j] - expected.d2[i][j]).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn checked_fft_certifies_open_moment_domains_and_legacy_falls_back() {
    use ql_levy::{
        carr_madan_fft_levy_price_strip as legacy, lewis_levy_price_strip as lewis,
        try_carr_madan_fft_levy_price_strip as checked,
    };
    let kou = KouJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.01,
        p_up: 0.3,
        eta1: 1.05,
        eta2: 5.0,
    };
    assert_eq!(kou.exponential_moment_is_finite(1.05), Ok(Some(false)));
    assert_eq!(kou.exponential_moment_is_finite(-5.0), Ok(Some(false)));
    assert_eq!(kou.exponential_moment_is_finite(1.01), Ok(Some(true)));
    assert!(
        checked(
            &kou,
            100.0,
            &[100.0],
            0.03,
            0.0,
            1.0,
            OptionType::Call,
            11,
            1.5
        )
        .is_err()
    );
    assert!(
        checked(
            &kou,
            100.0,
            &[100.0],
            0.03,
            0.0,
            1.0,
            OptionType::Call,
            11,
            0.01
        )
        .is_err()
    );
    let ks = [80.0, 100.0, 120.0];
    for alpha in [1.5, 0.01] {
        assert_eq!(
            legacy(
                &kou,
                100.0,
                &ks,
                0.03,
                0.0,
                1.0,
                OptionType::Call,
                11,
                alpha
            ),
            lewis(&kou, 100.0, &ks, 0.03, 0.0, 1.0, OptionType::Call, 2048)
        );
    }
    let cg = CgmyProcess {
        m: 1.5,
        ..cgmy(0.7)
    };
    assert_eq!(cg.exponential_moment_is_finite(-cg.g), Ok(Some(false)));
    assert!(checked(&cg, 100.0, &ks, 0.03, 0.0, 1.0, OptionType::Call, 11, 0.5).is_err());
    let vg = VarianceGamma {
        sigma: 1.0,
        nu: 1.0,
        theta: 0.0,
    };
    assert_eq!(vg.exponential_moment_is_finite(1.4), Ok(Some(true)));
    assert_eq!(vg.exponential_moment_is_finite(1.5), Ok(Some(false)));
    assert!(checked(&vg, 100.0, &ks, 0.03, 0.0, 1.0, OptionType::Call, 11, 0.5).is_err());
    let merton = MertonJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.1,
        mu_j: -0.1,
        delta_j: 0.2,
    };
    assert_eq!(merton.exponential_moment_is_finite(1e6), Ok(Some(true)));
    assert_eq!(
        VarianceGamma { nu: 0.0, ..vg }.exponential_moment_is_finite(1e6),
        Ok(Some(true))
    );
    assert!(
        checked(
            &merton,
            100.0,
            &ks,
            0.03,
            0.0,
            1.0,
            OptionType::Call,
            11,
            1.5
        )
        .is_ok()
    );
    for alpha in [0.0, -0.1, f64::NAN, f64::INFINITY] {
        assert!(
            checked(
                &merton,
                100.0,
                &ks,
                0.03,
                0.0,
                1.0,
                OptionType::Call,
                11,
                alpha
            )
            .is_err()
        );
    }
    let invalid = KouJumpDiffusion { eta1: 1.0, ..kou };
    assert!(
        checked(
            &invalid,
            100.0,
            &ks,
            0.03,
            0.0,
            1.0,
            OptionType::Call,
            11,
            1.5
        )
        .is_err()
    );
    assert!(
        std::panic::catch_unwind(|| legacy(
            &invalid,
            100.0,
            &ks,
            0.03,
            0.0,
            1.0,
            OptionType::Call,
            11,
            1.5
        ))
        .is_err()
    );
    // An old external implementer does not acquire an implicitly unbounded strip.
    struct Unknown(MertonJumpDiffusion<f64>);
    impl LevyModel<f64> for Unknown {
        fn martingale_compensator(&self) -> f64 {
            self.0.martingale_compensator()
        }
        fn char_exponent(&self, u: f64) -> (f64, f64) {
            self.0.char_exponent(u)
        }
        fn char_exponent_shifted(&self, u: f64, beta: f64) -> (f64, f64) {
            self.0.char_exponent_shifted(u, beta)
        }
        fn cumulants(&self, r: f64, q: f64, t: f64) -> (f64, f64, f64) {
            self.0.cumulants(r, q, t)
        }
    }
    let unknown = Unknown(merton);
    assert_eq!(unknown.exponential_moment_is_finite(2.5), Ok(None));
    assert!(
        checked(
            &unknown,
            100.0,
            &ks,
            0.03,
            0.0,
            1.0,
            OptionType::Call,
            11,
            1.5
        )
        .is_err()
    );
    assert_eq!(
        legacy(
            &unknown,
            100.0,
            &ks,
            0.03,
            0.0,
            1.0,
            OptionType::Call,
            11,
            1.5
        ),
        lewis(&unknown, 100.0, &ks, 0.03, 0.0, 1.0, OptionType::Call, 2048)
    );
}

#[test]
fn fft_lewis_fallback_retains_parameter_derivatives_near_stock_moment_boundary() {
    fn price<T: Real>(eta: T) -> T {
        let kou = KouJumpDiffusion {
            sigma: T::from_f64(0.2),
            lambda_j: T::from_f64(0.01),
            p_up: T::from_f64(0.3),
            eta1: eta,
            eta2: T::from_f64(5.0),
        };
        ql_levy::carr_madan_fft_levy_price_strip(
            &kou,
            T::from_f64(100.0),
            &[T::from_f64(100.0)],
            T::from_f64(0.03),
            T::zero(),
            T::one(),
            OptionType::Call,
            12,
            1.5,
        )[0]
    }
    let ad = price(Dual2::<1>::variable(1.05, 0));
    let h = 1e-5;
    let (mid, up, dn) = (price(1.05), price(1.05 + h), price(1.05 - h));
    assert!((ad.val - mid).abs() < 1e-12);
    assert!((ad.d1[0] - (up - dn) / (2.0 * h)).abs() < 1e-5);
    // A wider fourth-order stencil avoids cancellation of the quadrature sum.
    let h2 = 1e-4;
    let fd2 = (-price(1.05 + 2.0 * h2) + 16.0 * price(1.05 + h2) - 30.0 * mid
        + 16.0 * price(1.05 - h2)
        - price(1.05 - 2.0 * h2))
        / (12.0 * h2 * h2);
    assert!((ad.d2[0][0] - fd2).abs() < 1e-3, "{} vs {fd2}", ad.d2[0][0]);
}

fn merton_report<T: Real>(
    m: MertonJumpDiffusion<T>,
    expiry: T,
) -> ql_levy::ContTankovMertonJumpDiffusionReport<T> {
    ql_levy::evaluate_cont_tankov_merton_jump_diffusion(
        &ql_levy::ContTankovMertonJumpDiffusionSpec {
            spot_price: T::from_f64(100.0),
            strike_price: T::from_f64(100.0),
            risk_free_rate: T::from_f64(0.03),
            dividend_yield: T::zero(),
            diffusion_vol_sigma: m.sigma,
            jump_intensity_lambda: m.lambda_j,
            log_jump_mean_mu: m.mu_j,
            log_jump_std_delta: m.delta_j,
            maturity_years: expiry,
        },
    )
}

#[test]
fn merton_centered_series_controls_cash_and_stock_tails_without_renormalizing() {
    for lambda in [20.0, 1000.0] {
        let identity = MertonJumpDiffusion {
            sigma: 0.2,
            lambda_j: lambda,
            mu_j: 0.0,
            delta_j: 0.0,
        };
        let bs = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.03, 0.0, true);
        assert!(
            (identity.merton_series_price(100.0, 100.0, 0.03, 0.0, 1.0, OptionType::Call, 2000)
                - bs)
                .abs()
                < 1e-10
        );
        assert!((merton_report(identity, 1.0).merton_jump_diffusion_call - bs).abs() < 1e-10);
        for (mu, delta) in [(-0.02, 0.03), (0.2, 0.1)] {
            let m = MertonJumpDiffusion {
                mu_j: mu,
                delta_j: delta,
                ..identity
            };
            let jump_drift = mu + delta * delta * 0.5;
            let base_r = 0.03 - lambda * (jump_drift.exp() - 1.0);
            let mut log_factorial = 0.0;
            let mut reference = [0.0; 2];
            // Independent full log-factorial sum (no mode recurrence or normalization).
            for n in 0..2200 {
                if n > 0 {
                    log_factorial += (n as f64).ln();
                }
                let log_weight = -lambda + n as f64 * lambda.ln() - log_factorial;
                let rn = base_r + n as f64 * jump_drift;
                let sigma = (0.04 + n as f64 * delta * delta).sqrt();
                for (i, is_call) in [true, false].into_iter().enumerate() {
                    reference[i] += (log_weight + rn - 0.03).exp()
                        * black_scholes_price(100.0, 100.0, sigma, 1.0, rn, 0.0, is_call);
                }
            }
            for (i, kind) in [OptionType::Call, OptionType::Put].into_iter().enumerate() {
                let value = m.merton_series_price(100.0, 100.0, 0.03, 0.0, 1.0, kind, 2000);
                assert!(
                    (value - reference[i]).abs() < 2e-8,
                    "{lambda} {mu} {kind:?}: {value} vs {}",
                    reference[i]
                );
            }
            let report = merton_report(m, 1.0);
            assert!((report.merton_jump_diffusion_call - reference[0]).abs() < 2e-8);
            assert!((report.risk_neutral_jump_intensity - lambda * jump_drift.exp()).abs() < 1e-12);
            assert!(
                m.try_merton_series_price(100.0, 100.0, 0.03, 0.0, 1.0, OptionType::Call, 7)
                    .is_err()
            );
        }
    }
}

#[test]
fn nested_zero_intensity_includes_all_reachable_jump_counts() {
    use ql_ad::Jet1;
    type D = Jet1<Jet1<Dual2<1>>>;
    let c = D::from_f64;
    for lambda in [0., 1e-14] {
        let m = MertonJumpDiffusion {
            sigma: c(0.2),
            lambda_j: D::variable(Jet1::variable(Dual2::variable(lambda, 0))),
            mu_j: c(-0.15),
            delta_j: c(0.3),
        };
        let price = m
            .try_merton_series_price(c(100.), c(100.), c(0.), c(0.), c(1.), OptionType::Call, 64)
            .unwrap();
        // Differentiate the cash-measure Poisson sum for n=0..4,
        // with conditional forward 100 exp(n h - lambda expm1(h)),
        // h=-0.105 and conditional variance 0.04+0.09 n.
        assert!((price.dv.v.d2[0][0] + 0.2602547304866284).abs() < 2e-12);
        assert!((price.dv.dv.d2[0][0] - 1.3305515155781924).abs() < 2e-12);
        // For upward exponential jumps the two conditional tails are
        // Erlang(n,2) and Erlang(n,3) at ln(1.1) + lambda/2.
        let kou = KouJumpDiffusion {
            sigma: c(0.),
            lambda_j: m.lambda_j,
            p_up: c(1.),
            eta1: c(3.),
            eta2: c(5.),
        };
        let price = ql_levy::try_cos_levy_price(
            &kou,
            c(1.),
            c(1.1),
            c(0.),
            c(0.),
            c(1.),
            OptionType::Call,
            512,
        )
        .unwrap();
        assert!((price.dv.v.d2[0][0] - 3.24844026430563).abs() < 2e-12);
        assert!((price.dv.dv.d2[0][0] + 13.13215077736554).abs() < 2e-12);
    }
}

#[test]
fn inactive_jump_models_agree_on_diffusion_at_high_frequency() {
    use ql_levy::{BlackScholesLevy, LevyComponent};
    type D = Dual2<1>;
    let c = D::from_value;
    let sigma = c(1e-200);
    let u = D::variable(1., 0) * 1e200;
    let zero = c(0.);
    let kou = KouJumpDiffusion {
        sigma,
        lambda_j: zero,
        p_up: c(0.3),
        eta1: c(4.),
        eta2: c(5.),
    };
    for m in [
        LevyComponent::from(BlackScholesLevy { sigma }),
        MertonJumpDiffusion {
            sigma,
            lambda_j: zero,
            mu_j: zero,
            delta_j: zero,
        }
        .into(),
        kou.into(),
        CgmyProcess {
            sigma,
            c: zero,
            g: c(4.),
            m: c(5.),
            y: c(0.65),
        }
        .into(),
        VarianceGamma {
            sigma,
            theta: zero,
            nu: zero,
        }
        .into(),
    ] {
        let half = c(0.5);
        for (i, (re, im)) in [
            m.char_exponent(u),
            m.char_exponent_shifted(u, half),
            m.centered_increment(u, half, zero, c(1.), c(1.)).unwrap(),
        ]
        .into_iter()
        .enumerate()
        {
            assert!(
                (re.val + 0.5).abs() < 2e-15
                    && (re.d1[0] + 1.).abs() < 2e-15
                    && (re.d2[0][0] + 1.).abs() < 2e-15,
                "{m:?} {i} {re:?}"
            );
            let want = if i == 0 { 0. } else { 0.5 };
            assert!(
                (im.val * 1e200 - want).abs() < 2e-15
                    && (im.d1[0] * 1e200 - want).abs() < 2e-15
                    && im.d2[0][0] == 0.,
                "{m:?} {i} {im:?}"
            );
        }
    }
    // At u=x*1e200 the scaled imaginary part is
    // 0.5x + 0.75 (0.3*4 - 0.7*5)/x up to unrepresentable terms.
    let active = KouJumpDiffusion {
        lambda_j: c(0.75),
        ..kou
    };
    let (re, im) = active.char_exponent_shifted(u, c(0.5));
    let im = im * 1e200;
    assert!((re.val + 1.25).abs() < 2e-15 && (im.val + 1.225).abs() < 2e-15);
    assert!((im.d1[0] - 2.225).abs() < 3e-15 && (im.d2[0][0] + 3.45).abs() < 3e-15);
}

#[test]
fn levy_exponents_keep_dimensionless_products_and_clock_scaled_cumulants() {
    let law = VarianceGamma {
        sigma: 1e-200,
        theta: 0.,
        nu: 1e300,
    };
    assert_eq!(law.exponential_moment_is_finite(2e50), Ok(Some(false)));
    assert_eq!(law.exponential_moment_is_finite(1.2e50), Ok(Some(true)));
    assert!((law.char_exponent_shifted(0., 1.2e50).0 * law.nu + 0.28_f64.ln()).abs() < 2e-15);
    for sigma in [1., 1e-200] {
        let u = 1. / sigma;
        let vg = VarianceGamma {
            sigma,
            nu: 0.25,
            theta: 0.,
        };
        let m = MertonJumpDiffusion {
            sigma,
            lambda_j: 0.75,
            mu_j: 0.,
            delta_j: sigma,
        };
        let v = vg.char_exponent(u);
        let p = m.char_exponent(u);
        assert!((v.0 + 4. * 1.125_f64.ln()).abs() < 2e-15 && v.1 == 0.);
        assert!((p.0 + 0.5 - 0.75 * (-0.5_f64).exp_m1()).abs() < 2e-15 && p.1 == 0.);
    }
    let m = MertonJumpDiffusion {
        sigma: 0.,
        lambda_j: 1e150,
        mu_j: 0.,
        delta_j: 1e-85,
    };
    assert!((m.cumulants(0., 0., 1.).2 / 3e-190 - 1.).abs() < 2e-15);
    for (sigma, nu, c4) in [(1e80, 1e-200, 3e120), (1e-85, 1e150, 3e-190)] {
        let vg = VarianceGamma {
            sigma,
            nu,
            theta: 0.,
        };
        assert!((vg.cumulants(0., 0., 1.).2 / c4 - 1.).abs() < 2e-15);
    }
}

#[test]
fn merton_zero_intensity_and_large_intensity_preserve_second_order_jets() {
    type D = Dual2<2>;
    let m = MertonJumpDiffusion {
        sigma: D::from_value(0.2),
        lambda_j: D::variable(0.0, 0),
        mu_j: D::variable(-0.1, 1),
        delta_j: D::from_value(0.2),
    };
    let jump_drift = m.mu_j + m.delta_j * m.delta_j * 0.5;
    let base_rate = D::from_value(0.03) - m.lambda_j * (jump_drift.exp() - 1.0);
    let mut reference = D::zero();
    let mut weight = (-m.lambda_j).exp();
    for n in 0..3 {
        let rn = base_rate + jump_drift * n as f64;
        let sigma = (m.sigma * m.sigma + m.delta_j * m.delta_j * n as f64).sqrt();
        reference += weight
            * (rn - 0.03).exp()
            * black_scholes_price(
                D::from_value(100.0),
                D::from_value(100.0),
                sigma,
                D::one(),
                rn,
                D::zero(),
                true,
            );
        weight *= m.lambda_j / (n + 1) as f64;
    }
    let series = m.merton_series_price(
        D::from_value(100.0),
        D::from_value(100.0),
        D::from_value(0.03),
        D::zero(),
        D::one(),
        OptionType::Call,
        40,
    );
    for price in [
        series,
        merton_report(m, D::one()).merton_jump_diffusion_call,
    ] {
        assert!((price.val - reference.val).abs() < 1e-12);
        for i in 0..2 {
            assert!((price.d1[i] - reference.d1[i]).abs() < 1e-11);
            for j in 0..2 {
                assert!((price.d2[i][j] - reference.d2[i][j]).abs() < 1e-10);
            }
        }
    }
    let expired = m.merton_series_price(
        D::variable(105.0, 1),
        D::from_value(100.0),
        D::from_value(0.03),
        D::zero(),
        D::zero(),
        OptionType::Call,
        0,
    );
    assert_eq!(expired.val, 5.0);
    assert_eq!(expired.d1, [0.0, 1.0]);
    fn at<T: Real>(lambda: T) -> T {
        merton_report(
            MertonJumpDiffusion {
                sigma: T::from_f64(0.2),
                lambda_j: lambda,
                mu_j: T::from_f64(-0.002),
                delta_j: T::from_f64(0.01),
            },
            T::one(),
        )
        .merton_jump_diffusion_call
    }
    let ad = at(Dual2::<1>::variable(1000.0, 0));
    let h = 0.1;
    let (mid, up, dn) = (at(1000.0), at(1000.0 + h), at(1000.0 - h));
    assert!((ad.d1[0] - (up - dn) / (2.0 * h)).abs() < 1e-8);
    assert!((ad.d2[0][0] - (up - 2.0 * mid + dn) / (h * h)).abs() < 1e-8);
}

#[test]
fn vg_stock_moment_preserves_the_small_positive_margin_and_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let sigma = 2e-8_f64;
    let margin = (-0.5 * sigma).mul_add(sigma, f64::EPSILON);
    let model = VarianceGamma {
        sigma: c(sigma),
        nu: c(1.),
        theta: D::variable(1. - f64::EPSILON, 0),
    };
    assert_eq!(model.exponential_moment_is_finite(1.), Ok(Some(true)));
    for jet in [
        model.martingale_compensator(),
        -model.char_exponent_shifted(c(0.), c(1.)).0,
    ] {
        assert!((jet.val - margin.ln()).abs() < 1e-13, "{jet:?}");
        assert!((jet.d1[0] * margin + 1.).abs() < 1e-13);
        assert!((jet.d2[0][0] * margin * margin + 1.).abs() < 1e-13);
    }
    assert!(model.cumulants(c(0.), c(0.), c(1.)).0.all_lanes_finite());
}

#[test]
fn vg_shifted_zero_nu_retains_analytic_curvature_and_one_sided_limits() {
    let sigma = 0.3_f64;
    let theta = -0.2;
    let u = 1.3;
    let beta = 0.7;
    let cr = -theta * beta + sigma * sigma * (u * u - beta * beta) * 0.5;
    let ci = -u * (theta + sigma * sigma * beta);
    let c2 = (cr * cr - ci * ci, 2.0 * cr * ci);
    let c3 = (c2.0 * cr - c2.1 * ci, c2.0 * ci + c2.1 * cr);
    let eval = |nu| VarianceGamma { sigma, theta, nu }.char_exponent_shifted(u, beta);
    for nu in [0.0, 1e-12] {
        let m = VarianceGamma {
            sigma: Dual2::<1>::from_value(sigma),
            theta: Dual2::from_value(theta),
            nu: Dual2::variable(nu, 0),
        };
        let (re, im) = m.char_exponent_shifted(Dual2::from_value(u), Dual2::from_value(beta));
        for (jet, c, square, cube) in [(re, cr, c2.0, c3.0), (im, ci, c2.1, c3.1)] {
            assert!((jet.val + c - nu * square / 2.0).abs() < 1e-14);
            assert!((jet.d1[0] - square / 2.0 + 2.0 * nu * cube / 3.0).abs() < 1e-14);
            assert!((jet.d2[0][0] + 2.0 * cube / 3.0).abs() < 1e-14);
        }
    }
    let h = 0.002;
    let values = [eval(0.0), eval(h), eval(2.0 * h), eval(3.0 * h)];
    for (v, square, cube) in [
        (values.map(|z| z.0), c2.0, c3.0),
        (values.map(|z| z.1), c2.1, c3.1),
    ] {
        assert!(((-3.0 * v[0] + 4.0 * v[1] - v[2]) / (2.0 * h) - square / 2.0).abs() < 1e-7);
        assert!(
            ((2.0 * v[0] - 5.0 * v[1] + 4.0 * v[2] - v[3]) / (h * h) + 2.0 * cube / 3.0).abs()
                < 2e-6
        );
    }
}

#[test]
fn checked_fft_rejects_grid_escape_and_keeps_black_prices_and_parity() {
    use ql_levy::{QlError, try_carr_madan_fft_levy_price_strip as price};
    let m = MertonJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.0,
        mu_j: 0.0,
        delta_j: 0.0,
    };
    for strike in [1e-300, 1e-12, 1e12, 1e300] {
        assert!(matches!(
            price(
                &m,
                100.0,
                &[strike],
                0.0,
                0.0,
                1.0,
                OptionType::Call,
                10,
                1.5
            ),
            Err(QlError::InvalidArgument(
                "strike outside Carr-Madan interpolation stencil"
            ))
        ));
    }
    let n = 1024.0;
    let lambda = std::f64::consts::TAU / (n * 0.15);
    let b = n * lambda / 2.0;
    for (x, accepted) in [
        (-b + 1.01 * lambda, false), // In-stencil, but catastrophic undamping.
        (-b + 0.99 * lambda, false),
        (-b + (n - 2.01) * lambda, true),
        (-b + (n - 1.99) * lambda, false),
    ] {
        assert_eq!(
            price(
                &m,
                1.0,
                &[x.exp()],
                0.0,
                0.0,
                1.0,
                OptionType::Call,
                10,
                1.5
            )
            .is_ok(),
            accepted
        );
    }
    let strikes = [60.0, 80.0, 100.0, 120.0, 150.0];
    let calls = price(
        &m,
        100.0,
        &strikes,
        0.03,
        0.01,
        1.0,
        OptionType::Call,
        13,
        1.5,
    )
    .unwrap();
    let puts = price(
        &m,
        100.0,
        &strikes,
        0.03,
        0.01,
        1.0,
        OptionType::Put,
        13,
        1.5,
    )
    .unwrap();
    for (i, &k) in strikes.iter().enumerate() {
        let bs = ql_vol::black_scholes_price(100.0, k, 0.2, 1.0, 0.03, 0.01, true);
        assert!((calls[i] - bs).abs() < 1e-4, "{k}: {} {bs}", calls[i]);
        assert!(
            (calls[i] - puts[i] - 100.0 * (-0.01_f64).exp() + k * (-0.03_f64).exp()).abs() < 2e-14
        );
    }
}

#[test]
fn checked_cos_validates_inputs_and_bounds_union_work_before_allocation() {
    use ql_levy::{cos_levy_price, try_cos_levy_price as price};
    let m = MertonJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.0,
        mu_j: 0.0,
        delta_j: 0.0,
    };
    for terms in [0, 65_537, usize::MAX] {
        assert!(price(&m, 100.0, 200.0, 0.0, 0.0, 1.0, OptionType::Call, terms).is_err());
    }
    assert!(
        std::panic::catch_unwind(|| cos_levy_price(
            &m,
            100.0,
            200.0,
            0.0,
            0.0,
            1.0,
            OptionType::Call,
            0
        ))
        .is_err()
    );
    for input in [
        [0.0, 100.0, 0.0, 0.0, 1.0],
        [100.0, -1.0, 0.0, 0.0, 1.0],
        [100.0, 100.0, f64::NAN, 0.0, 1.0],
        [100.0, 100.0, 0.0, f64::INFINITY, 1.0],
        [100.0, 100.0, 0.0, 0.0, -1.0],
    ] {
        assert!(
            price(
                &m,
                input[0],
                input[1],
                input[2],
                input[3],
                input[4],
                OptionType::Call,
                128
            )
            .is_err()
        );
    }
    let tiny = MertonJumpDiffusion { sigma: 1e-10, ..m };
    assert!(price(&tiny, 100.0, 200.0, 0.0, 0.0, 1.0, OptionType::Call, 128).is_err());
    let deterministic = MertonJumpDiffusion { sigma: 0.0, ..m };
    let expected = 100.0 * (-0.01_f64).exp() - 90.0 * (-0.03_f64).exp();
    assert!(
        (price(
            &deterministic,
            100.0,
            90.0,
            0.03,
            0.01,
            1.0,
            OptionType::Call,
            1
        )
        .unwrap()
            - expected)
            .abs()
            < 1e-13
    );
    assert_eq!(
        price(&m, 100.0, 90.0, 0.0, 0.0, 0.0, OptionType::Call, 0),
        Ok(10.0)
    );
    assert!(
        price(
            &MertonJumpDiffusion { sigma: -0.1, ..m },
            100.0,
            90.0,
            0.0,
            0.0,
            1.0,
            OptionType::Call,
            128
        )
        .is_err()
    );
}

fn bates_spec<T: Real>(sigma: T, time: T) -> ql_levy::ContTankovBatesSvjPideSpec<T> {
    ql_levy::ContTankovBatesSvjPideSpec {
        spot: T::from_f64(100.0),
        strike: T::from_f64(100.0),
        maturity: time,
        risk_free_rate: T::from_f64(0.03),
        dividend_yield: T::from_f64(0.01),
        v0: T::from_f64(0.04),
        kappa: T::zero(),
        theta: T::from_f64(0.04),
        sigma_v: sigma,
        rho: T::zero(),
        jump_intensity_lambda: T::zero(),
        jump_mean_mu_j: T::from_f64(-0.1),
        jump_std_sigma_j: T::from_f64(0.25),
    }
}

fn bates_cumulants<T: Real>(s: &ql_levy::ContTankovBatesSvjPideSpec<T>) -> [T; 4] {
    let r = ql_levy::evaluate_cont_tankov_bates_svj_characteristic_and_pide(s);
    assert!(r.bates_svj_call_price.val().is_finite());
    [
        r.cumulant_c1_mean,
        r.cumulant_c2_variance,
        r.cumulant_c3_skewness_term,
        r.cumulant_c4_excess_kurtosis_term,
    ]
}

fn reference_bates_heston_cumulants(s: &ql_levy::ContTankovBatesSvjPideSpec<f64>) -> [f64; 4] {
    let rhs = |state: [f64; 8]| {
        let mut out = [0.0; 8];
        for n in 0..4 {
            out[n] = -s.kappa * state[n];
            if n == 0 {
                out[n] -= 0.5;
            }
            if n == 1 {
                out[n] += 0.5;
            }
            if n > 0 {
                out[n] += s.rho * s.sigma_v * state[n - 1];
                for j in 0..n {
                    out[n] += 0.5 * s.sigma_v * s.sigma_v * state[j] * state[n - 1 - j];
                }
            }
            out[n + 4] = s.kappa * s.theta * state[n];
        }
        out
    };
    let integrate = |steps: usize| {
        let dt = s.maturity / steps as f64;
        let mut state = [0.0; 8];
        for _ in 0..steps {
            let a = rhs(state);
            let b = rhs(std::array::from_fn(|i| state[i] + 0.5 * dt * a[i]));
            let c = rhs(std::array::from_fn(|i| state[i] + 0.5 * dt * b[i]));
            let d = rhs(std::array::from_fn(|i| state[i] + dt * c[i]));
            for i in 0..8 {
                state[i] += dt * (a[i] + 2.0 * b[i] + 2.0 * c[i] + d[i]) / 6.0;
            }
        }
        std::array::from_fn::<_, 4, _>(|i| {
            (state[i + 4] + s.v0 * state[i]) * [1.0, 2.0, 6.0, 24.0][i]
        })
    };
    let coarse = integrate(4096);
    let fine = integrate(8192);
    std::array::from_fn(|i| fine[i] + (fine[i] - coarse[i]) / 15.0)
}

#[test]
fn bates_try_boundaries_match_high_order_cumulant_reference() {
    let zero_time = bates_spec(0.8, 0.0);
    assert!(
        ql_levy::try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&zero_time).is_ok()
    );
    let report =
        ql_levy::try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&zero_time).unwrap();
    assert_eq!(
        [
            report.cumulant_c1_mean,
            report.cumulant_c2_variance,
            report.cumulant_c3_skewness_term,
            report.cumulant_c4_excess_kurtosis_term,
        ],
        [0.0; 4]
    );

    for (sigma, kappa, maturity, rho) in [
        (0.0, 0.8, 0.7, -0.4),  // deterministic variance
        (0.8, 0.0, 0.7, 0.0),   // zero mean reversion
        (0.8, 1e-4, 1.0, -0.2), // kappa*T = 1e-4, short-time branch
        (0.8, 0.5, 1.0, -0.6),  // kappa*T = 0.5, TruncPoly4 branch
    ] {
        let mut s = bates_spec(sigma, maturity);
        s.kappa = kappa;
        s.rho = rho;
        if (kappa - 0.5).abs() < f64::EPSILON {
            s.jump_intensity_lambda = 0.2;
        }
        let report =
            ql_levy::try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&s).unwrap();
        let heston = reference_bates_heston_cumulants(&s);
        let mu = s.jump_mean_mu_j;
        let delta2 = s.jump_std_sigma_j * s.jump_std_sigma_j;
        let lambda = s.jump_intensity_lambda;
        let omega = lambda * (mu + 0.5 * delta2).exp() - lambda;
        let expected = [
            heston[0]
                + (s.risk_free_rate - s.dividend_yield - omega) * s.maturity
                + lambda * mu * s.maturity,
            heston[1] + lambda * (mu * mu + delta2) * s.maturity,
            heston[2] + lambda * (mu * mu * mu + 3.0 * mu * delta2) * s.maturity,
            heston[3]
                + lambda
                    * (mu.powi(4) + 6.0 * mu * mu * delta2 + 3.0 * delta2 * delta2)
                    * s.maturity,
        ];
        let actual = [
            report.cumulant_c1_mean,
            report.cumulant_c2_variance,
            report.cumulant_c3_skewness_term,
            report.cumulant_c4_excess_kurtosis_term,
        ];
        for (a, b) in actual.into_iter().zip(expected) {
            assert!((a - b).abs() < 1e-13, "{sigma} {kappa} {maturity}: {a} {b}");
        }
    }

    let first = bates_cumulants(&bates_spec(
        Dual::<2>::variable(0.8, 0),
        Dual::variable(0.7, 1),
    ));
    let first_sigma_up = bates_cumulants(&bates_spec(0.8 + 1e-5, 0.7));
    let first_sigma_dn = bates_cumulants(&bates_spec(0.8 - 1e-5, 0.7));
    let first_time_up = bates_cumulants(&bates_spec(0.8, 0.7 + 1e-5));
    let first_time_dn = bates_cumulants(&bates_spec(0.8, 0.7 - 1e-5));
    for i in 0..4 {
        assert!((first[i].d[0] - (first_sigma_up[i] - first_sigma_dn[i]) / 2e-5).abs() < 2e-6);
        assert!((first[i].d[1] - (first_time_up[i] - first_time_dn[i]) / 2e-5).abs() < 2e-6);
    }
    let second = bates_cumulants(&bates_spec(
        Dual2::<2>::variable(0.8, 0),
        Dual2::variable(0.7, 1),
    ));
    for i in 0..4 {
        assert!(second[i].all_lanes_finite());
        assert!((second[i].d1[0] - first[i].d[0]).abs() < 2e-10);
        assert!((second[i].d1[1] - first[i].d[1]).abs() < 2e-10);
    }

    let mut bad = zero_time;
    bad.maturity = -1.0;
    assert!(ql_levy::try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&bad).is_err());
    bad = zero_time;
    bad.rho = 1.000_000_1;
    assert!(ql_levy::try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&bad).is_err());
    bad = zero_time;
    bad.maturity = f64::NAN;
    assert!(ql_levy::try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&bad).is_err());
}

#[test]
fn bates_cumulants_match_integrated_cir_law_and_compound_poisson_moments() {
    // At kappa=rho=0, log M_I(z)=v0*sqrt(2z)/sigma*tan(sigma*T*sqrt(z/2)).
    // Substitution z=(u²-u)/2 gives independent exact log-return cumulants.
    for t in [1e-4, 0.5, 2.0] {
        let s = bates_spec(0.8, t);
        let m1 = s.v0 * t;
        let m2 = s.v0 * s.sigma_v.powi(2) * t.powi(3) / 3.0;
        let m3 = s.v0 * s.sigma_v.powi(4) * t.powi(5) / 5.0;
        let m4 = 17.0 / 105.0 * s.v0 * s.sigma_v.powi(6) * t.powi(7);
        let expected = [
            0.02 * t - m1 / 2.0,
            m1 + m2 / 4.0,
            -1.5 * m2 - m3 / 8.0,
            3.0 * m2 + 1.5 * m3 + m4 / 16.0,
        ];
        for (a, b) in bates_cumulants(&s).into_iter().zip(expected) {
            assert!((a - b).abs() < 2e-12, "{a} {b}");
        }
        let mut jumps = s;
        jumps.jump_intensity_lambda = 0.3;
        let mu = jumps.jump_mean_mu_j;
        let v = jumps.jump_std_sigma_j.powi(2);
        let jump_cumulants = [
            mu - (mu + v / 2.0).exp_m1(),
            mu * mu + v,
            mu.powi(3) + 3.0 * mu * v,
            mu.powi(4) + 6.0 * mu * mu * v + 3.0 * v * v,
        ];
        for (i, a) in bates_cumulants(&jumps).into_iter().enumerate() {
            assert!((a - expected[i] - 0.3 * t * jump_cumulants[i]).abs() < 2e-12);
        }
    }
    let mut s = bates_spec(0.8, 1.0);
    s.kappa = 1.0;
    let variance_i = 0.04
        * 0.8_f64.powi(2)
        * (1.0 - 2.0 * (1.0 - (-1.0_f64).exp()) + (1.0 - (-2.0_f64).exp()) / 2.0);
    let c = bates_cumulants(&s);
    assert!((c[1] - 0.04 - variance_i / 4.0).abs() < 1e-12);
    assert!(c[2] < -1.5 * variance_i);
    // Independent 90-digit differentiation of the closed Heston CGF plus jumps.
    s.v0 = 0.07;
    s.kappa = 1.3;
    s.rho = -0.6;
    s.maturity = 1.7;
    s.jump_intensity_lambda = 0.2;
    let reference = [
        -0.021683098736638747,
        0.13749767736957265,
        -0.11058444824949331,
        0.1831480021814126,
    ];
    for (a, b) in bates_cumulants(&s).into_iter().zip(reference) {
        assert!((a - b).abs() < 3e-12, "{a} {b}");
    }
    s.maturity = 0.0;
    assert_eq!(bates_cumulants(&s), [0.0; 4]);
}

#[test]
fn bates_cumulants_retain_gaussian_limit_and_first_second_parameter_jets() {
    type D = Dual2<2>;
    for sigma in [0.0, 0.4] {
        let sig = D::variable(sigma, 0);
        let t = D::variable(0.7, 1);
        let s = bates_spec(sig, t);
        let m1 = t * 0.04;
        let m2 = sig * sig * t.powf(3.0) * (0.04 / 3.0);
        let m3 = sig.powf(4.0) * t.powf(5.0) * (0.04 / 5.0);
        let m4 = sig.powf(6.0) * t.powf(7.0) * (0.04 * 17.0 / 105.0);
        let expected = [
            t * 0.02 - m1 / 2.0,
            m1 + m2 / 4.0,
            -m2 * 1.5 - m3 / 8.0,
            m2 * 3.0 + m3 * 1.5 + m4 / 16.0,
        ];
        for (a, b) in bates_cumulants(&s).into_iter().zip(expected) {
            assert!((a.val - b.val).abs() < 2e-12);
            for i in 0..2 {
                assert!((a.d1[i] - b.d1[i]).abs() < 2e-11);
                for j in 0..2 {
                    assert!((a.d2[i][j] - b.d2[i][j]).abs() < 2e-10, "{a:?} {b:?}");
                }
            }
        }
        if sigma == 0.0 {
            let scalar = bates_cumulants(&bates_spec(0.0, 0.7));
            assert_eq!(scalar[2], 0.0);
            assert_eq!(scalar[3], 0.0);
        }
    }
}

#[test]
fn cgmy_chirp_z_matches_direct_independent_spacing_quadrature_and_jets() {
    use ql_levy::{
        CgmyFractionalFftAndPideSpec, evaluate_cgmy_fractional_fft_and_pide as evaluate,
        try_evaluate_cgmy_fractional_fft_and_pide as checked,
    };
    let mut s = CgmyFractionalFftAndPideSpec {
        process: cgmy(1.0),
        spot: 100.0,
        strikes: vec![100.0 * 0.1234_f64.exp()],
        risk_free_rate: 0.03,
        dividend_yield: 0.01,
        expiry: 1.0,
        damping_alpha: 1.5,
        fourier_step_eta: 0.1,
        log_strike_step_lambda: 0.04,
        small_jump_cutoff_eps: 0.01,
    };
    // Independent O(N) Fourier sums at the four interpolation nodes, not an FFT.
    let direct = |s: &CgmyFractionalFftAndPideSpec<f64>| {
        let eta = s.fourier_step_eta;
        let lambda = s.log_strike_step_lambda;
        let n = ((std::f64::consts::TAU / (eta * lambda)).max(256.0).ceil() as usize)
            .next_power_of_two();
        let b = n as f64 * lambda / 2.0;
        let x = s.strikes[0].ln() - s.spot.ln();
        let position = (x + b) / lambda;
        let idx = position.floor();
        let t = position - idx;
        let alpha = s.damping_alpha;
        let drift = s.risk_free_rate - s.dividend_yield + s.process.martingale_compensator();
        let y: [f64; 4] = std::array::from_fn(|i| {
            let k = -b + (idx + i as f64 - 1.0) * lambda;
            let sum = (0..n)
                .map(|j| {
                    let u = j as f64 * eta;
                    let (re, im) = s.process.char_exponent_shifted(u, alpha + 1.0);
                    let amp = (-s.risk_free_rate * s.expiry
                        + (drift * (alpha + 1.0) + re) * s.expiry)
                        .exp();
                    let phase = (u * drift + im) * s.expiry - u * k;
                    let dr = alpha * alpha + alpha - u * u;
                    let di = (2.0 * alpha + 1.0) * u;
                    let weight = eta / 3.0
                        * if j == 0 {
                            1.0
                        } else if j % 2 == 1 {
                            4.0
                        } else {
                            2.0
                        };
                    amp * (phase.cos() * dr + phase.sin() * di) / (dr * dr + di * di) * weight
                })
                .sum::<f64>();
            sum * (-alpha * k).exp() / std::f64::consts::PI
        });
        let c1 = (y[2] - y[0]) / 2.0;
        let c2 = y[0] - 2.5 * y[1] + 2.0 * y[2] - 0.5 * y[3];
        let c3 = (y[3] - y[0]) / 2.0 + 1.5 * (y[1] - y[2]);
        s.spot * (y[1] + t * (c1 + t * (c2 + t * c3)))
    };
    let mut results = vec![];
    for (eta, lambda) in [(0.1, 0.04), (0.1, 0.05), (0.6, 0.07), (0.7, 0.07)] {
        s.fourier_step_eta = eta;
        s.log_strike_step_lambda = lambda;
        let actual = evaluate(&s).frft_call_prices[0];
        assert!(
            (actual - direct(&s)).abs() < 2e-9,
            "{eta} {lambda}: {actual} {}",
            direct(&s)
        );
        results.push(actual);
    }
    assert!((results[0] - results[1]).abs() > 1e-7);
    assert!((results[2] - results[3]).abs() > 1e-7);
    for (eta, lambda, alpha) in [
        (0.0, 0.05, 1.5),
        (0.1, -0.05, 1.5),
        (0.1, 0.05, f64::NAN),
        (0.1, 0.05, s.process.m - 1.0),
        (1e-10, 1e-10, 1.5),
    ] {
        let bad = CgmyFractionalFftAndPideSpec {
            fourier_step_eta: eta,
            log_strike_step_lambda: lambda,
            damping_alpha: alpha,
            ..s.clone()
        };
        assert!(checked(&bad).is_err());
    }
    fn quote<T: Real>(rate: T) -> T {
        evaluate(&CgmyFractionalFftAndPideSpec {
            process: CgmyProcess {
                sigma: T::from_f64(0.1),
                c: T::from_f64(0.1),
                g: T::from_f64(5.0),
                m: T::from_f64(5.0),
                y: T::from_f64(0.7),
            },
            spot: T::from_f64(100.0),
            strikes: vec![T::from_f64(110.0)],
            risk_free_rate: rate,
            dividend_yield: T::zero(),
            expiry: T::one(),
            damping_alpha: 1.5,
            fourier_step_eta: 0.1,
            log_strike_step_lambda: 0.04,
            small_jump_cutoff_eps: T::from_f64(0.01),
        })
        .frft_call_prices[0]
    }
    let ad = quote(Dual2::<1>::variable(0.03, 0));
    let h = 1e-4;
    let (up, mid, down) = (quote(0.03 + h), quote(0.03), quote(0.03 - h));
    assert!((ad.d1[0] - (up - down) / (2.0 * h)).abs() < 2e-6);
    assert!((ad.d2[0][0] - (up - 2.0 * mid + down) / (h * h)).abs() < 2e-4);
}

#[test]
fn checked_fourier_rejects_requested_arbitrage_but_not_unused_ordinates() {
    use ql_levy::{QlError, try_carr_madan_fft_levy_price_strip as price};
    let m = MertonJumpDiffusion {
        sigma: 0.2,
        lambda_j: 0.0,
        mu_j: 0.0,
        delta_j: 0.0,
    };
    for scale in [0.01, 1.0, 1e6] {
        for strike in [1e-7, 1e-6] {
            for kind in [OptionType::Call, OptionType::Put] {
                assert!(matches!(
                    price(
                        &m,
                        100.0 * scale,
                        &[strike * scale],
                        0.0,
                        0.0,
                        1.0,
                        kind,
                        10,
                        1.5
                    ),
                    Err(QlError::InvalidArgument(
                        "Carr-Madan price violates no-arbitrage bounds"
                    ))
                ));
            }
        }
    }
    for kind in [OptionType::Call, OptionType::Put] {
        for (spot, rate, div) in [
            (1e308, 0.0, -1.0),
            (1e308, -1.0, 0.0),
            (100.0, 0.0, -1000.0),
            (100.0, -1000.0, 0.0),
        ] {
            assert!(matches!(
                price(&m, spot, &[spot], rate, div, 1.0, kind, 10, 1.5),
                Err(QlError::InvalidArgument(
                    "non-finite discounted spot or strike"
                ))
            ));
        }
    }
    // Same shared check on a fractional grid, including the original witness.
    let mut s = cgmy_cutoff_spec(1.5, 0.01);
    s.process.c = 0.0;
    s.fourier_step_eta = 0.15;
    s.log_strike_step_lambda = std::f64::consts::TAU / (1024.0 * 0.15);
    s.strikes = vec![1e-7];
    assert!(matches!(
        ql_levy::try_evaluate_cgmy_fractional_fft_and_pide(&s),
        Err(QlError::InvalidArgument(
            "Carr-Madan price violates no-arbitrage bounds"
        ))
    ));
    // At this wide grid's unused extreme nodes exp(-alpha*k) overflows.
    // The four nodes used by the ATM request remain representable.
    s.strikes = vec![100.0];
    s.log_strike_step_lambda = 8.0;
    let report = ql_levy::try_evaluate_cgmy_fractional_fft_and_pide(&s).unwrap();
    let bs = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.02, 0.0, true);
    assert!((report.frft_call_prices[0] - bs).abs() < 1e-7);
}

#[test]
fn checked_fft_refinement_and_ad_match_black_on_admitted_strikes() {
    use ql_levy::try_carr_madan_fft_levy_price_strip as price;
    fn quote<T: Real>(sigma: T, power: usize, kind: OptionType) -> Vec<T> {
        let m = MertonJumpDiffusion {
            sigma,
            lambda_j: T::zero(),
            mu_j: T::zero(),
            delta_j: T::zero(),
        };
        price(
            &m,
            T::from_f64(100.0),
            &[T::from_f64(80.0), T::from_f64(100.0), T::from_f64(120.0)],
            T::from_f64(-0.02),
            T::from_f64(0.01),
            T::one(),
            kind,
            power,
            1.5,
        )
        .unwrap()
    }
    for kind in [OptionType::Call, OptionType::Put] {
        let oracle: Vec<_> = [80.0, 100.0, 120.0]
            .into_iter()
            .map(|k| black_scholes_price(100.0, k, 0.2, 1.0, -0.02, 0.01, kind.is_call()))
            .collect();
        let errors: Vec<f64> = [10, 11, 13]
            .into_iter()
            .map(|n| {
                quote(0.2, n, kind)
                    .iter()
                    .zip(&oracle)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max)
            })
            .collect();
        assert!(errors[2] < errors[1] && errors[1] < errors[0], "{errors:?}");
        assert!(errors[2] < 1e-4);
        let d1 = quote(Dual::<1>::variable(0.2, 0), 13, kind);
        let d2 = quote(Dual2::<1>::variable(0.2, 0), 13, kind);
        for (i, k) in [80.0, 100.0, 120.0].into_iter().enumerate() {
            let exact: Dual2<1> = black_scholes_price(
                Dual2::from_value(100.0),
                Dual2::from_value(k),
                Dual2::variable(0.2, 0),
                Dual2::one(),
                Dual2::from_value(-0.02),
                Dual2::from_value(0.01),
                kind.is_call(),
            );
            assert!((d1[i].val - d2[i].val).abs() < 1e-12);
            assert!((d1[i].d[0] - d2[i].d1[0]).abs() < 1e-12);
            assert!((d2[i].d1[0] - exact.d1[0]).abs() < 1e-3);
            assert!((d2[i].d2[0][0] - exact.d2[0][0]).abs() < 0.02);
        }
    }
}

fn cgmy_cutoff_spec<T: Real>(y: T, eps: T) -> ql_levy::CgmyFractionalFftAndPideSpec<T> {
    ql_levy::CgmyFractionalFftAndPideSpec {
        process: CgmyProcess {
            sigma: T::from_f64(0.2),
            c: T::from_f64(0.05),
            g: T::from_f64(5.0),
            m: T::from_f64(6.0),
            y,
        },
        spot: T::from_f64(100.0),
        strikes: vec![T::from_f64(100.0)],
        risk_free_rate: T::from_f64(0.02),
        dividend_yield: T::zero(),
        expiry: T::one(),
        damping_alpha: 1.5,
        fourier_step_eta: 0.15,
        log_strike_step_lambda: 0.01,
        small_jump_cutoff_eps: eps,
    }
}

#[test]
fn cgmy_actual_small_cutoff_preserves_variance_and_parameter_jets() {
    use ql_levy::try_evaluate_cgmy_fractional_fft_and_pide_with_jets as checked;
    for y in [1.0 - 1e-7, 1.0, 1.0 + 1e-7, 1.5, 1.99, 2.0 - 1e-8] {
        // Scale C near two so the Fourier problem stays centrally admissible.
        let c = if y > 1.9 { 0.01 * (2.0 - y) } else { 0.05 };
        let mut s = cgmy_cutoff_spec(y, 1e-20);
        s.process.c = c;
        let got = checked(&s).unwrap();
        let p = 2.0 - y;
        let leading = 2.0 * c * 1e-20_f64.powf(p) / p;
        assert!((got.small_jump_diffusion_variance / leading - 1.0).abs() < 2e-10);
        s.small_jump_cutoff_eps = 1e-12;
        let larger = checked(&s).unwrap();
        assert!(
            (larger.small_jump_diffusion_variance
                / got.small_jump_diffusion_variance
                / 1e8_f64.powf(p)
                - 1.0)
                .abs()
                < 1e-10
        );
        assert_eq!(larger.frft_call_prices, got.frft_call_prices);

        let mut ad_spec = cgmy_cutoff_spec(Dual2::<2>::variable(y, 1), Dual2::variable(1e-20, 0));
        ad_spec.process.c = Dual2::from_value(c);
        let ad = checked(&ad_spec).unwrap().small_jump_diffusion_variance;
        let log_eps = 1e-20_f64.ln();
        let expected_first = [leading * p / 1e-20, leading * (1.0 / p - log_eps)];
        let expected_second = [
            [
                leading * p * (p - 1.0) / 1e-40,
                -leading * p * log_eps / 1e-20,
            ],
            [
                -leading * p * log_eps / 1e-20,
                leading * ((1.0 / p - log_eps).powi(2) + 1.0 / (p * p)),
            ],
        ];
        for i in 0..2 {
            assert!((ad.d1[i] / expected_first[i] - 1.0).abs() < 3e-10);
            for j in 0..2 {
                if expected_second[i][j] != 0.0 {
                    assert!(
                        (ad.d2[i][j] / expected_second[i][j] - 1.0).abs() < 3e-9,
                        "Y={y} ({i},{j}) {ad:?}"
                    );
                } else {
                    // At Y=1 the next (tempering) term supplies the curvature.
                    assert!((ad.d2[0][0] + c * (5.0 + 6.0)).abs() < 1e-9);
                }
            }
        }
        let mut first_spec = cgmy_cutoff_spec(Dual::<1>::from_value(y), Dual::variable(1e-20, 0));
        first_spec.process.c = Dual::from_value(c);
        let first = checked(&first_spec).unwrap().small_jump_diffusion_variance;
        assert!((first.d[0] / ad.d1[0] - 1.0).abs() < 1e-14);
    }
}

#[test]
fn cgmy_cutoff_diagnostics_match_integrals_fd_and_zero_intensity() {
    use ql_levy::try_evaluate_cgmy_fractional_fft_and_pide_with_jets as checked;
    let eps = 0.2;
    let s = cgmy_cutoff_spec(1.0, eps);
    let q = checked(&s).unwrap();
    // At Y=1 the local variance integral has an elementary exact oracle.
    let exact = s.process.c * (-(-5.0_f64 * eps).exp_m1() / 5.0 - (-6.0_f64 * eps).exp_m1() / 6.0);
    assert!((q.small_jump_diffusion_variance - exact).abs() < 3e-12);
    let ad = checked(&cgmy_cutoff_spec(
        Dual2::<1>::one(),
        Dual2::variable(eps, 0),
    ))
    .unwrap();
    let d1 = 0.05 * ((-5.0_f64 * eps).exp() + (-6.0_f64 * eps).exp());
    let d2 = -0.05 * (5.0 * (-5.0_f64 * eps).exp() + 6.0 * (-6.0_f64 * eps).exp());
    assert!((ad.small_jump_diffusion_variance.d1[0] - d1).abs() < 1e-11);
    assert!((ad.small_jump_diffusion_variance.d2[0][0] - d2).abs() < 1e-10);
    for h in [1e-4, 2e-4, 4e-4] {
        let up = checked(&cgmy_cutoff_spec(1.0, eps + h)).unwrap();
        let dn = checked(&cgmy_cutoff_spec(1.0, eps - h)).unwrap();
        assert!(up.small_jump_diffusion_variance > dn.small_jump_diffusion_variance);
        assert!(up.pide_nonlocal_jump_generator_atm < dn.pide_nonlocal_jump_generator_atm);
        let (u, d, m) = (
            up.pide_nonlocal_jump_generator_atm,
            dn.pide_nonlocal_jump_generator_atm,
            q.pide_nonlocal_jump_generator_atm,
        );
        assert!((ad.pide_nonlocal_jump_generator_atm.d1[0] - (u - d) / (2.0 * h)).abs() < 2e-5);
        assert!(
            (ad.pide_nonlocal_jump_generator_atm.d2[0][0] - (u - 2.0 * m + d) / (h * h)).abs()
                < 2e-4
        );
    }
    let full = checked(&cgmy_cutoff_spec(1.0, 3.0)).unwrap();
    assert_eq!(full.pide_nonlocal_jump_generator_atm, 0.0);
    let mut zero = cgmy_cutoff_spec(Dual2::<1>::from_value(1.5), Dual2::from_value(1e-20));
    zero.process.c = Dual2::variable(0.0, 0);
    let zero = checked(&zero).unwrap();
    assert_eq!(zero.small_jump_diffusion_variance.val, 0.0);
    assert!((zero.small_jump_diffusion_variance.d1[0] / 4e-10 - 1.0).abs() < 2e-10);
    assert_eq!(zero.pide_nonlocal_jump_generator_atm.val, 0.0);
    assert!(zero.pide_nonlocal_jump_generator_atm.d1[0] > 0.0);
}

#[test]
fn cgmy_checked_cutoff_distinguishes_underflow_and_derivative_overflow() {
    use ql_levy::{
        try_evaluate_cgmy_fractional_fft_and_pide as checked,
        try_evaluate_cgmy_fractional_fft_and_pide_with_jets as jets,
    };
    for eps in [0.0, -1.0, 3.01, f64::NAN, f64::INFINITY] {
        assert!(checked(&cgmy_cutoff_spec(1.5, eps)).is_err());
    }
    assert!(checked(&cgmy_cutoff_spec(0.5, 1e-300)).is_err()); // Positive variance underflows.
    assert!(jets(&cgmy_cutoff_spec(1.5, 1e-220)).is_ok());
    assert!(
        jets(&cgmy_cutoff_spec(
            Dual::<1>::from_value(1.5),
            Dual::variable(1e-220, 0)
        ))
        .is_ok()
    );
    assert!(
        jets(&cgmy_cutoff_spec(
            Dual2::<1>::from_value(1.5),
            Dual2::variable(1e-220, 0)
        ))
        .is_err()
    ); // Finite primal, overflowing epsilon curvature.
    let mut bad = cgmy_cutoff_spec(Dual2::<1>::from_value(1.5), Dual2::from_value(1e-20));
    bad.process.c.d2[0][0] = f64::NAN;
    assert!(jets(&bad).is_err());
    bad.process.c = Dual2::from_value(0.05);
    bad.small_jump_cutoff_eps.d1[0] = 1e308;
    assert!(jets(&bad).is_err());
    let mut zero = cgmy_cutoff_spec(0.5, 1e-300);
    zero.process.c = 0.0;
    assert_eq!(checked(&zero).unwrap().small_jump_diffusion_variance, 0.0);
    let mut zero_ad = cgmy_cutoff_spec(Dual2::<1>::from_value(0.5), Dual2::from_value(1e-300));
    zero_ad.process.c = Dual2::zero();
    assert_eq!(
        jets(&zero_ad).unwrap().small_jump_diffusion_variance.val,
        0.0
    );
    zero_ad.process.c = Dual2::variable(0.0, 0);
    assert!(jets(&zero_ad).is_err()); // A required C derivative, not the zero-C value, underflows.
}

#[test]
fn cgmy_stationary_moments_are_unfloored_at_short_times_and_small_scales() {
    use ql_levy::try_evaluate_cgmy_fractional_fft_and_pide_with_jets as checked;
    let gamma = std::f64::consts::PI.sqrt();
    let k2 = 0.04 + 0.05 * gamma * (6.0_f64.powf(-0.5) + 5.0_f64.powf(-0.5));
    let k3 = 0.05 * 0.5 * gamma * (6.0_f64.powf(-1.5) - 5.0_f64.powf(-1.5));
    let k4 = 0.05 * 0.75 * gamma * (6.0_f64.powf(-2.5) + 5.0_f64.powf(-2.5));
    for t in [0.0, 1e-200, 1e-14, 0.3, 1.0] {
        let mut s = cgmy_cutoff_spec(1.5, 1e-4);
        s.expiry = t;
        let r = checked(&s).unwrap();
        assert!((r.exact_variance_swap_rate / k2 - 1.0).abs() < 2e-14);
        if t > 0.0 {
            assert!((r.return_skewness * t.sqrt() / (k3 / k2.powf(1.5)) - 1.0).abs() < 2e-14);
            assert!((r.return_excess_kurtosis * t / (k4 / k2 / k2) - 1.0).abs() < 2e-14);
        } else {
            // Explicit point-mass convention; the stationary variance rate is not zero.
            assert_eq!(r.return_skewness, 0.0);
            assert_eq!(r.return_excess_kurtosis, 0.0);
        }
    }
    for sigma in [0.0, 1e-100, 0.2] {
        let mut s = cgmy_cutoff_spec(1.5, 1e-4);
        s.process.c = 0.0;
        s.process.sigma = sigma;
        let r = checked(&s).unwrap();
        assert_eq!(r.exact_variance_swap_rate, sigma * sigma);
        assert_eq!(r.return_skewness, 0.0);
        assert_eq!(r.return_excess_kurtosis, 0.0);
    }
    type D = Dual2<2>;
    let mut s = cgmy_cutoff_spec(D::from_value(1.5), D::from_value(1e-4));
    s.expiry = D::variable(1e-14, 0);
    s.process.c = D::variable(0.05, 1);
    let r = checked(&s).unwrap();
    let k2_ad =
        D::from_value(0.04) + s.process.c * (gamma * (6.0_f64.powf(-0.5) + 5.0_f64.powf(-0.5)));
    let k3_ad = s.process.c * (k3 / 0.05);
    let k4_ad = s.process.c * (k4 / 0.05);
    for (got, exact) in [
        (r.exact_variance_swap_rate, k2_ad),
        (r.return_skewness, k3_ad / k2_ad.powf(1.5) / s.expiry.sqrt()),
        (r.return_excess_kurtosis, k4_ad / (k2_ad * k2_ad) / s.expiry),
    ] {
        assert!((got.val - exact.val).abs() < 1e-13 * (1.0 + exact.val.abs()));
        for i in 0..2 {
            assert!((got.d1[i] - exact.d1[i]).abs() < 1e-13 * (1.0 + exact.d1[i].abs()));
            for j in 0..2 {
                assert!(
                    (got.d2[i][j] - exact.d2[i][j]).abs() < 1e-12 * (1.0 + exact.d2[i][j].abs())
                );
            }
        }
    }
}

#[test]
fn cgmy_nonlocal_option_generator_matches_independent_finite_cutoff_integral() {
    use ql_levy::try_evaluate_cgmy_fractional_fft_and_pide_with_jets as checked;
    let variance = 0.11581333570397351_f64;
    let sigma = variance.sqrt();
    let v0 = black_scholes_price(100.0, 100.0, sigma, 1.0, 0.02, 0.0, true);
    let vx = 100.0 * ((0.02 + 0.5 * variance) / sigma).norm_cdf();
    // Independent composite Simpson oracle after z=u², using the original
    // option values (no production GL nodes, power panels or Taylor branch).
    let reference = |eps: f64, panels: usize| {
        let lower = eps.sqrt();
        let du = (3.0_f64.sqrt() - lower) / panels as f64;
        let integrand = |u: f64| {
            let z = u * u;
            let plus = black_scholes_price(100.0 * z.exp(), 100.0, sigma, 1.0, 0.02, 0.0, true)
                - v0
                - z.exp_m1() * vx;
            let minus = black_scholes_price(100.0 * (-z).exp(), 100.0, sigma, 1.0, 0.02, 0.0, true)
                - v0
                - (-z).exp_m1() * vx;
            0.1 * u * z.powf(-2.5) * ((-6.0 * z).exp() * plus + (-5.0 * z).exp() * minus)
        };
        let mut sum = integrand(lower) + integrand(3.0_f64.sqrt());
        for i in 1..panels {
            sum += if i % 2 == 0 { 2.0 } else { 4.0 } * integrand(lower + du * i as f64);
        }
        sum * du / 3.0
    };
    for (eps, golden) in [(1e-2, 3.1320637564959686), (1e-4, 4.139238009113337)] {
        let coarse = reference(eps, 16384);
        let fine = reference(eps, 32768);
        assert!((fine - coarse).abs() < 2e-10);
        assert!((fine - golden).abs() < 2e-10);
        let actual = checked(&cgmy_cutoff_spec(1.5, eps))
            .unwrap()
            .pide_nonlocal_jump_generator_atm;
        assert!(
            (actual / fine - 1.0).abs() < 1e-9,
            "eps={eps}: {actual} vs {fine}"
        );
    }
    let total = |eps| {
        let r = checked(&cgmy_cutoff_spec(1.5, eps)).unwrap();
        let h = 100.0 * ((0.02 + 0.5 * variance) / sigma).norm_pdf() / sigma;
        r.pide_nonlocal_jump_generator_atm + 0.5 * r.small_jump_diffusion_variance * h
    };
    // Only the omitted small-jump replacement error is compared; the cutoff at 3 stays fixed.
    let fine = total(1e-8);
    assert!((total(1e-4) - fine).abs() < 1e-7);
    assert!((total(1e-4) - fine).abs() < (total(1e-2) - fine).abs() * 1e-3);
}

#[test]
fn cgmy_resolved_nonlocal_generator_preserves_activity_and_intensity_jets() {
    use ql_levy::try_evaluate_cgmy_fractional_fft_and_pide_with_jets as checked;
    type D = Dual2<2>;
    let mut s = cgmy_cutoff_spec(D::variable(1.5, 0), D::from_value(1e-4));
    s.process.c = D::variable(0.05, 1);
    let ad = checked(&s).unwrap().pide_nonlocal_jump_generator_atm;
    let value = |y, c| {
        let mut s = cgmy_cutoff_spec(y, 1e-4);
        s.process.c = c;
        checked(&s).unwrap().pide_nonlocal_jump_generator_atm
    };
    let x = [1.5, 0.05];
    // Fourth-order stencils avoid amplifying Black-profile roundoff by tiny h².
    for h in [5e-4, 1e-3] {
        for i in 0..2 {
            let at = |step: f64| {
                let mut bumped = x;
                bumped[i] += step;
                value(bumped[0], bumped[1])
            };
            let first = (at(-2.0 * h) - 8.0 * at(-h) + 8.0 * at(h) - at(2.0 * h)) / (12.0 * h);
            let second = (-at(2.0 * h) + 16.0 * at(h) - 30.0 * ad.val + 16.0 * at(-h)
                - at(-2.0 * h))
                / (12.0 * h * h);
            assert!(
                (ad.d1[i] - first).abs() < 2e-6 * (1.0 + first.abs()),
                "{i}: {ad:?} vs {first}"
            );
            assert!(
                (ad.d2[i][i] - second).abs() < 2e-4 * (1.0 + second.abs()),
                "{i}: {ad:?} vs {second}"
            );
        }
        let mixed = |h: f64| {
            (value(x[0] + h, x[1] + h) - value(x[0] + h, x[1] - h) - value(x[0] - h, x[1] + h)
                + value(x[0] - h, x[1] - h))
                / (4.0 * h * h)
        };
        let mixed = (4.0 * mixed(h / 2.0) - mixed(h)) / 3.0;
        assert!((ad.d2[0][1] - mixed).abs() < 2e-4 * (1.0 + mixed.abs()));
    }
}

#[test]
fn cgmy_tiny_cutoff_nonlocal_jets_match_the_compensated_boundary_density() {
    use ql_levy::try_evaluate_cgmy_fractional_fft_and_pide_with_jets as checked;
    let variance = 0.11581333570397351_f64;
    let sigma = variance.sqrt();
    let c_h = 0.05 * 100.0 * ((0.02 + 0.5 * variance) / sigma).norm_pdf() / sigma;
    for eps in [1e-20_f64, 1e-220] {
        let r = checked(&cgmy_cutoff_spec(
            Dual::<1>::from_value(1.5),
            Dual::variable(eps, 0),
        ))
        .unwrap();
        let expected = -c_h * eps.powf(-0.5);
        assert!((r.pide_nonlocal_jump_generator_atm.d[0] / expected - 1.0).abs() < 1e-10);
    }
    let eps = 1e-20_f64;
    let r = checked(&cgmy_cutoff_spec(
        Dual2::<1>::from_value(1.5),
        Dual2::variable(eps, 0),
    ))
    .unwrap();
    let expected = 0.5 * c_h * eps.powf(-1.5);
    assert!((r.pide_nonlocal_jump_generator_atm.d2[0][0] / expected - 1.0).abs() < 1e-10);
}

#[test]
fn cgmy_full_cutoff_variance_matches_convergent_independent_integral() {
    use ql_levy::try_evaluate_cgmy_fractional_fft_and_pide_with_jets as checked;
    // Separate the analytically integrated singular leading term and apply
    // Simpson to the remainder with z=eps*u^4 (no production gamma series).
    let oracle = |y: f64, eps: f64, c: f64| {
        let p = 2.0 - y;
        let n = 16384;
        let mut sum = 0.0;
        for i in 1..=n {
            let u = i as f64 / n as f64;
            let z = eps * u.powi(4);
            let f = u.powf(4.0 * p - 1.0) * ((-5.0 * z).exp_m1() + (-7.0 * z).exp_m1());
            sum += f * if i == n {
                1.0
            } else if i % 2 == 0 {
                2.0
            } else {
                4.0
            };
        }
        c * eps.powf(p) * (2.0 / p + 4.0 * sum / (3.0 * n as f64))
    };
    for y in [0.01, 0.5, 1.0, 1.5, 1.99, 2.0 - 1e-8] {
        for eps in [1e-12, 1e-4, 0.2, 1.0, 3.0] {
            let mut s = cgmy_cutoff_spec(y, eps);
            s.process.c = if y > 1.9 { 0.2 * (2.0 - y) } else { 0.2 };
            s.process.m = 7.0;
            let got = checked(&s).unwrap().small_jump_diffusion_variance;
            let expected = oracle(y, eps, s.process.c);
            assert!(
                (got / expected - 1.0).abs() < 8e-13,
                "Y={y} eps={eps}: {got} vs {expected}"
            );
            if y == 0.5 && eps == 3.0 {
                assert!((got / 0.025423638497708317 - 1.0).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn cgmy_large_cutoff_preserves_all_parameter_and_boundary_jets() {
    use ql_levy::try_evaluate_cgmy_fractional_fft_and_pide_with_jets as checked;
    type D = Dual2<5>; // epsilon, Y, C, G, M
    let mut s = cgmy_cutoff_spec(D::variable(0.5, 1), D::variable(3.0, 0));
    s.process.c = D::variable(0.2, 2);
    s.process.g = D::variable(5.0, 3);
    s.process.m = D::variable(7.0, 4);
    let got = checked(&s).unwrap().small_jump_diffusion_variance;
    // Independent Simpson after z=u², with log moments for Y derivatives.
    let mut expected = D::zero();
    let n = 32768;
    let end = 3.0_f64.sqrt();
    for i in 1..=n {
        let u = end * i as f64 / n as f64;
        let z = u * u;
        let value = s.process.c
            * D::from_value(z).pow(D::one() - s.process.y)
            * ((-s.process.g * z).exp() + (-s.process.m * z).exp())
            * (2.0 * u);
        expected += value
            * if i == n {
                1.0
            } else if i % 2 == 0 {
                2.0
            } else {
                4.0
            };
    }
    expected *= D::from_value(end / (3.0 * n as f64));
    for i in 1..5 {
        assert!(
            (got.d1[i] - expected.d1[i]).abs() < 2e-11,
            "{got:?} vs {expected:?}"
        );
        for j in 1..5 {
            assert!((got.d2[i][j] - expected.d2[i][j]).abs() < 2e-10);
        }
    }
    let boundary = s.process.c
        * s.small_jump_cutoff_eps.pow(D::one() - s.process.y)
        * ((-s.process.g * s.small_jump_cutoff_eps).exp()
            + (-s.process.m * s.small_jump_cutoff_eps).exp());
    assert!((got.d1[0] - boundary.val).abs() < 2e-15);
    for i in 0..5 {
        assert!((got.d2[0][i] - boundary.d1[i]).abs() < 2e-14);
    }
    let mut first = cgmy_cutoff_spec(Dual::<1>::variable(0.5, 0), Dual::from_value(3.0));
    first.process.c = Dual::from_value(0.2);
    first.process.m = Dual::from_value(7.0);
    assert!(
        (checked(&first).unwrap().small_jump_diffusion_variance.d[0] - got.d1[1]).abs() < 1e-14
    );
}

#[test]
fn cgmy_large_tempering_gamma_switch_matches_elementary_value_and_jets() {
    use ql_levy::try_evaluate_cgmy_fractional_fft_and_pide_with_jets as checked;
    type D = Dual2<2>;
    for y in [0.5, 1.0, 1.5] {
        for a in [39.99999 / 3.0, 40.00001 / 3.0, 100.0, 10000.0] {
            let mut s = cgmy_cutoff_spec(D::from_value(y), D::variable(3.0, 0));
            s.process.g = D::variable(a, 1);
            s.process.m = s.process.g + 2.0;
            let got = checked(&s).unwrap().small_jump_diffusion_variance;
            let integral = |a: D| {
                let eps = s.small_jump_cutoff_eps;
                if y == 1.0 {
                    (D::one() - (-a * eps).exp()) / a
                } else {
                    let erf = (a * eps * 2.0).sqrt().norm_cdf() * 2.0 - 1.0;
                    let half_gamma = erf * std::f64::consts::PI.sqrt() / a.sqrt();
                    if y == 1.5 {
                        half_gamma
                    } else {
                        (half_gamma * 0.5 - eps.sqrt() * (-a * eps).exp()) / a
                    }
                }
            };
            let exact = s.process.c * (integral(s.process.g) + integral(s.process.m));
            assert!((got.val / exact.val - 1.0).abs() < 2e-14);
            for i in 0..2 {
                assert!((got.d1[i] - exact.d1[i]).abs() < 1e-14);
                for j in 0..2 {
                    assert!((got.d2[i][j] - exact.d2[i][j]).abs() < 1e-13);
                }
            }
            if a > 40.0 / 3.0 && a < 100.0 {
                assert!((got.d1[0] / exact.d1[0] - 1.0).abs() < 1e-13);
            }
        }
    }
}

#[test]
fn merton_zero_variance_retains_fixed_forward_atm_right_vega() {
    type D = Dual2<2>;
    for kind in [OptionType::Call, OptionType::Put] {
        for (r, q, t) in [(0.0, 0.0, 1.0), (0.03, 0.01, 2.0), (-0.02, 0.03, 0.25)] {
            let time = D::variable(t, 1);
            let strike = D::from_value(100.0) * (time * (r - q)).exp();
            let m = MertonJumpDiffusion {
                sigma: D::variable(0.0, 0),
                lambda_j: D::zero(),
                mu_j: D::zero(),
                delta_j: D::zero(),
            };
            let got = m
                .try_merton_series_price(
                    D::from_value(100.0),
                    strike,
                    D::from_value(r),
                    D::from_value(q),
                    time,
                    kind,
                    40,
                )
                .unwrap();
            let vega = 100.0 * (-q * t).exp() * (t / std::f64::consts::TAU).sqrt();
            assert!(got.val.abs() < 2e-14);
            assert!((got.d1[0] - vega).abs() < 1e-13);
            assert_eq!(got.d2[0][0], 0.0);
            assert!((got.d2[0][1] - vega * (0.5 / t - q)).abs() < 1e-13);
            let scalar = MertonJumpDiffusion {
                sigma: 1e-5,
                lambda_j: 0.0,
                mu_j: 0.0,
                delta_j: 0.0,
            };
            let up = scalar.merton_series_price(100.0, strike.val, r, q, t, kind, 40);
            assert!((up / 1e-5 - vega).abs() < 3e-9);
            assert!(
                m.try_merton_series_price(
                    D::from_value(100.0),
                    strike,
                    D::from_value(r),
                    D::from_value(q),
                    time,
                    kind,
                    1
                )
                .is_err()
            );
        }
        let m = MertonJumpDiffusion {
            sigma: Dual::<1>::variable(0.0, 0),
            lambda_j: Dual::zero(),
            mu_j: Dual::zero(),
            delta_j: Dual::zero(),
        };
        let got = m.merton_series_price(
            Dual::from_value(100.0),
            Dual::from_value(100.0),
            Dual::zero(),
            Dual::zero(),
            Dual::one(),
            kind,
            40,
        );
        assert!((got.d[0] - 39.894228040143275).abs() < 1e-13);
        for (spot, t) in [(90.0, 1.0), (110.0, 1.0), (100.0, 0.0)] {
            assert_eq!(
                m.merton_series_price(
                    Dual::from_value(spot),
                    Dual::from_value(100.0),
                    Dual::zero(),
                    Dual::zero(),
                    Dual::from_value(t),
                    kind,
                    40
                )
                .d[0],
                0.0
            );
        }
    }
}

#[test]
fn merton_atm_right_vega_does_not_erase_poisson_intensity_jets() {
    type D = Dual2<2>;
    for kind in [OptionType::Call, OptionType::Put] {
        // Unit jump stock moment keeps every component forward ATM while
        // intensity changes; the mixed sigma/lambda derivative exists here.
        for lambda in [0.0, 0.3] {
            let m = MertonJumpDiffusion {
                sigma: D::variable(0.0, 0),
                lambda_j: D::variable(lambda, 1),
                mu_j: D::from_value(-0.02),
                delta_j: D::from_value(0.2),
            };
            let got = m.merton_series_price(
                D::from_value(100.0),
                D::from_value(100.0),
                D::zero(),
                D::zero(),
                D::one(),
                kind,
                80,
            );
            let vega = (-lambda).exp() * 100.0 / std::f64::consts::TAU.sqrt();
            assert!((got.d1[0] - vega).abs() < 1e-13);
            assert!((got.d2[0][1] + vega).abs() < 1e-13);
            if lambda == 0.0 {
                let c1 = black_scholes_price(100.0, 100.0, 0.2, 1.0, 0.0, 0.0, kind.is_call());
                let c2 = black_scholes_price(
                    100.0,
                    100.0,
                    0.2 * 2.0_f64.sqrt(),
                    1.0,
                    0.0,
                    0.0,
                    kind.is_call(),
                );
                assert!((got.d1[1] - c1).abs() < 2e-14);
                assert!((got.d2[1][1] - c2 + 2.0 * c1).abs() < 3e-14);
            }
        }
        let m = MertonJumpDiffusion {
            sigma: D::variable(0.0, 0),
            lambda_j: D::variable(0.0, 1),
            mu_j: D::zero(),
            delta_j: D::zero(),
        };
        let got = m.merton_series_price(
            D::from_value(100.0),
            D::from_value(100.0),
            D::zero(),
            D::zero(),
            D::one(),
            kind,
            40,
        );
        assert!((got.d1[0] - 39.894228040143275).abs() < 1e-13);
        assert_eq!(got.d1[1], 0.0);
        assert!(got.d2[0][1].abs() < 1e-13);
        assert_eq!(got.d2[1][1], 0.0);
    }
}

#[test]
fn merton_checked_jump_volatility_right_slope_curvature_and_mixed_jets() {
    type D = Dual2<3>;
    let delta = D::variable(0.0, 0);
    let lambda = D::variable(1.0, 1);
    let time = D::variable(1.0, 2);
    let model = MertonJumpDiffusion {
        sigma: D::zero(),
        lambda_j: lambda,
        mu_j: D::zero(),
        delta_j: delta,
    };
    let mean = lambda * time;
    let mut weight = (-mean).exp();
    let mut root_count = D::zero();
    for n in 1..80 {
        weight *= mean / n as f64;
        root_count += weight * (n as f64).sqrt();
    }
    let expected = delta * root_count * (100.0 / std::f64::consts::TAU.sqrt())
        + delta * delta * mean * (-mean).exp() * 25.0;
    for kind in [OptionType::Call, OptionType::Put] {
        let got = model
            .try_merton_series_price_dual2(
                D::from_value(100.0),
                D::from_value(100.0),
                D::zero(),
                D::zero(),
                time,
                kind,
                128,
            )
            .unwrap();
        assert!(got.val.abs() < 2e-14);
        assert!((got.d1[0] - 30.845924152559377).abs() < 2e-13);
        assert!(
            (got.d2[0][0] - 18.393972058572118).abs() < 2e-13,
            "{kind:?}: {got:?}"
        );
        for i in 0..3 {
            assert!((got.d1[i] - expected.d1[i]).abs() < 2e-13);
            for j in 0..3 {
                assert!(
                    (got.d2[i][j] - expected.d2[i][j]).abs() < 2e-13,
                    "{kind:?}: {got:?} vs {expected:?}"
                );
            }
        }
        let first_model = MertonJumpDiffusion {
            sigma: Dual::zero(),
            lambda_j: Dual::one(),
            mu_j: Dual::zero(),
            delta_j: Dual::<1>::variable(0.0, 0),
        };
        let first = first_model
            .try_merton_series_price_dual(
                Dual::from_value(100.0),
                Dual::from_value(100.0),
                Dual::zero(),
                Dual::zero(),
                Dual::one(),
                kind,
                128,
            )
            .unwrap();
        assert!((first.d[0] - got.d1[0]).abs() < 1e-13);
        for h in [1e-3, 3e-4] {
            let scalar = MertonJumpDiffusion {
                sigma: 0.0,
                lambda_j: 1.0,
                mu_j: 0.0,
                delta_j: h,
            };
            let up = scalar.merton_series_price(100.0, 100.0, 0.0, 0.0, 1.0, kind, 128);
            let curvature = 2.0 * (up - h * got.d1[0]) / (h * h);
            assert!((curvature - got.d2[0][0]).abs() < 0.012);
        }
    }
}

#[test]
fn merton_right_ray_uses_conditional_norm_not_sum_of_volatilities() {
    for lambda in [0.0_f64, 1.0] {
        let model = MertonJumpDiffusion {
            sigma: 0.0,
            lambda_j: lambda,
            mu_j: 0.0,
            delta_j: 0.0,
        };
        for time in [0.25_f64, 1.0, 2.0] {
            for direction in [[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]] {
                let [sigma_dot, delta_dot] = direction;
                let mut weight = (-lambda * time).exp();
                let mut speed = weight * time.sqrt() * sigma_dot;
                for n in 1..80 {
                    weight *= lambda * time / n as f64;
                    speed += weight
                        * (time * sigma_dot * sigma_dot + n as f64 * delta_dot * delta_dot).sqrt();
                }
                let slope = 100.0 * speed / std::f64::consts::TAU.sqrt();
                let curvature = if sigma_dot == 0.0 {
                    50.0 * lambda * time * (-lambda * time).exp() * delta_dot * delta_dot
                } else {
                    0.0
                };
                for kind in [OptionType::Call, OptionType::Put] {
                    let got = model
                        .try_merton_series_price_right_ray(
                            100.0, 100.0, 0.0, 0.0, time, kind, 128, direction,
                        )
                        .unwrap();
                    assert!(got.val.abs() < 2e-14);
                    assert!((got.d1[0] - slope).abs() < 3e-13);
                    assert!(
                        (got.d2[0][0] - curvature).abs() < 3e-13,
                        "lambda={lambda}, time={time}, direction={direction:?}, {got:?} vs {curvature}"
                    );
                    let h = 3e-4;
                    let bumped = MertonJumpDiffusion {
                        sigma: h * sigma_dot,
                        delta_j: h * delta_dot,
                        ..model
                    };
                    let up = bumped.merton_series_price(100.0, 100.0, 0.0, 0.0, time, kind, 128);
                    assert!((2.0 * (up - slope * h) / (h * h) - curvature).abs() < 0.03);
                }
            }
        }
        for direction in [[-1.0, 0.0], [0.0, 0.0], [1.0, f64::NAN]] {
            assert!(
                model
                    .try_merton_series_price_right_ray(
                        100.0,
                        100.0,
                        0.0,
                        0.0,
                        1.0,
                        OptionType::Call,
                        128,
                        direction
                    )
                    .is_err()
            );
        }
        assert!(
            model
                .try_merton_series_price_right_ray(
                    100.0,
                    100.0,
                    0.0,
                    0.0,
                    1.0,
                    OptionType::Call,
                    1,
                    [0.6, 0.8]
                )
                .is_err()
        );
    }
}

#[test]
fn merton_checked_boundary_rejects_joint_and_moneyness_kinks_only() {
    type D = Dual2<2>;
    let price = |m: MertonJumpDiffusion<D>, spot: D| {
        m.try_merton_series_price_dual2(
            spot,
            D::from_value(100.0),
            D::zero(),
            D::zero(),
            D::one(),
            OptionType::Call,
            128,
        )
    };
    let mut model = MertonJumpDiffusion {
        sigma: D::variable(0.0, 0),
        lambda_j: D::one(),
        mu_j: D::zero(),
        delta_j: D::variable(0.0, 1),
    };
    assert!(price(model, D::from_value(100.0)).is_err());
    model.delta_j = D::variable(0.0, 0); // A shared lane is not an implicit ray declaration.
    assert!(price(model, D::from_value(100.0)).is_err());
    model.delta_j = D::zero();
    model.delta_j.d2[1][1] = 2.0;
    assert!(price(model, D::from_value(100.0)).is_err());
    model.delta_j = D::zero();
    assert!(price(model, D::variable(100.0, 1)).is_err());
    assert!(price(model, D::from_value(90.0)).is_ok());
    model.sigma = D::variable(0.2, 0);
    model.delta_j = D::variable(0.3, 1);
    let checked = price(model, D::variable(100.0, 1)).unwrap();
    let generic = model
        .try_merton_series_price(
            D::variable(100.0, 1),
            D::from_value(100.0),
            D::zero(),
            D::zero(),
            D::one(),
            OptionType::Call,
            128,
        )
        .unwrap();
    assert_eq!(checked.val, generic.val);
    assert_eq!(checked.d1, generic.d1);
    assert_eq!(checked.d2, generic.d2);
    for lambda in [0.0, 0.3] {
        let model = MertonJumpDiffusion {
            sigma: D::variable(0.0, 0),
            lambda_j: D::variable(lambda, 1),
            mu_j: D::from_value(-0.02),
            delta_j: D::from_value(0.2),
        };
        let checked = price(model, D::from_value(100.0)).unwrap();
        let generic = model.merton_series_price(
            D::from_value(100.0),
            D::from_value(100.0),
            D::zero(),
            D::zero(),
            D::one(),
            OptionType::Call,
            128,
        );
        assert_eq!(checked.d1, generic.d1);
        assert_eq!(checked.d2, generic.d2);
    }
    let time = D::variable(2.0, 1);
    let model = MertonJumpDiffusion {
        sigma: D::variable(0.0, 0),
        lambda_j: D::zero(),
        mu_j: D::zero(),
        delta_j: D::zero(),
    };
    let strike = D::from_value(100.0) * (time * (0.03 - 0.01)).exp();
    let checked = model
        .try_merton_series_price_dual2(
            D::from_value(100.0),
            strike,
            D::from_value(0.03),
            D::from_value(0.01),
            time,
            OptionType::Call,
            40,
        )
        .unwrap();
    let expected = 100.0 * (-0.02_f64).exp() * (2.0 / std::f64::consts::TAU).sqrt();
    assert!((checked.d1[0] - expected).abs() < 1e-13);
    assert!((checked.d2[0][1] - expected * 0.24).abs() < 1e-13);
    let first = MertonJumpDiffusion {
        sigma: Dual::<2>::variable(0.0, 0),
        lambda_j: Dual::one(),
        mu_j: Dual::zero(),
        delta_j: Dual::variable(0.0, 1),
    };
    assert!(
        first
            .try_merton_series_price_dual(
                Dual::from_value(100.0),
                Dual::from_value(100.0),
                Dual::zero(),
                Dual::zero(),
                Dual::one(),
                OptionType::Call,
                128
            )
            .is_err()
    );
}

#[test]
fn vg_compensator_small_nu_and_crossover_jets() {
    use ql_ad::{Dual, Dual2};
    type D = Dual2<3>;
    fn oracle(sigma: f64, theta: f64, nu: f64) -> D {
        let a = theta + 0.5 * sigma * sigma;
        let x = a * nu;
        let mut value = 0.0;
        let mut dn = 0.0;
        let mut dnn = 0.0;
        for k in 0..64_i32 {
            value -= a * x.powi(k) / (k + 1) as f64;
            if k >= 1 {
                dn -= k as f64 / (k + 1) as f64 * a.powi(k + 1) * nu.powi(k - 1);
            }
            if k >= 2 {
                dnn -= (k * (k - 1)) as f64 / (k + 1) as f64 * a.powi(k + 1) * nu.powi(k - 2);
            }
        }
        let da = -1.0 / (1.0 - x);
        let daa = -nu / (1.0 - x).powi(2);
        let dan = -a / (1.0 - x).powi(2);
        D {
            val: value,
            d1: [da * sigma, da, dn],
            d2: [
                [daa * sigma * sigma + da, daa * sigma, dan * sigma],
                [daa * sigma, daa, dan],
                [dan * sigma, dan, dnn],
            ],
        }
    }
    fn error(a: D, b: D) -> f64 {
        assert!(a.val.is_finite() && b.val.is_finite());
        assert!(
            a.d1.iter()
                .chain(a.d2.iter().flatten())
                .chain(b.d1.iter())
                .chain(b.d2.iter().flatten())
                .all(|v| v.is_finite())
        );
        let mut e = (a.val - b.val).abs();
        for i in 0..3 {
            e = e.max((a.d1[i] - b.d1[i]).abs());
            for j in 0..3 {
                e = e.max((a.d2[i][j] - b.d2[i][j]).abs());
            }
        }
        e
    }
    let eval = |sigma, theta, nu| {
        VarianceGamma {
            sigma: D::variable(sigma, 0),
            theta: D::variable(theta, 1),
            nu: D::variable(nu, 2),
        }
        .martingale_compensator()
    };
    let mut residual = 0.0_f64;
    for nu in [0.0, 1e-11, 1e-10, 1e-9, 1e-8, 1e-6, 0.05] {
        let got = eval(0.2, 0.1, nu);
        residual = residual.max(error(got, oracle(0.2, 0.1, nu)));
        let first = VarianceGamma {
            sigma: Dual::<1>::from_value(0.2),
            theta: Dual::from_value(0.1),
            nu: Dual::variable(nu, 0),
        }
        .martingale_compensator();
        assert!((first.d[0] - got.d1[2]).abs() < 1e-15);
        assert!(
            (VarianceGamma {
                sigma: 0.2,
                theta: 0.1,
                nu
            }
            .martingale_compensator()
                - got.val)
                .abs()
                < 1e-15
        );
    }
    assert!(residual < 5e-16, "{residual:e}");
    let mut crossover = 0.0_f64;
    for theta in [0.1_f64, -0.14] {
        let boundary = 0.05 / (theta + 0.02).abs();
        let lo = eval(0.2, theta, boundary.next_down());
        let hi = eval(0.2, theta, boundary.next_up());
        crossover = crossover.max(error(lo, hi));
        residual = residual.max(error(lo, oracle(0.2, theta, boundary.next_down())));
        residual = residual.max(error(hi, oracle(0.2, theta, boundary.next_up())));
    }
    assert!(crossover < 1e-14, "{crossover:e}");
    assert!(residual < 1e-14, "{residual:e}");
    println!("F07 maximum analytic jet residual={residual:.17e}; crossover jump={crossover:.17e}");
}

#[test]
fn vg_dimensionless_series_retains_small_nu_and_shifted_jets() {
    // Independent power-sum derivatives of -log(1+nu*c)/nu (40 terms).
    fn oracle(cr: f64, ci: f64, nu: f64) -> [[f64; 3]; 2] {
        let mut out = [[0.0; 3]; 2];
        let (mut pr, mut pi) = (1.0, 0.0);
        for n in 1_i32..=40 {
            (pr, pi) = (pr * cr - pi * ci, pr * ci + pi * cr);
            for order in 0..3 {
                if n > order as i32 {
                    let mut coefficient = if n % 2 == 0 { 1.0 } else { -1.0 } / n as f64;
                    for j in 0..order {
                        coefficient *= (n - 1 - j as i32) as f64;
                    }
                    coefficient *= nu.powi(n - 1 - order as i32);
                    out[0][order] += pr * coefficient;
                    out[1][order] += pi * coefficient;
                }
            }
        }
        out
    }
    let mut residual = 0.0_f64;
    for u in [1.0_f64, 100.0] {
        for beta in [0.0, 0.7, 1.0] {
            let cr = 0.02 * (u * u - beta * beta) + 0.1 * beta;
            let ci = u * (0.1 - 0.04 * beta);
            let boundary = 0.05 / cr.hypot(ci);
            for nu in [0.0, 1e-9, boundary * (1.0 - 1e-8), boundary * (1.0 + 1e-8)] {
                let model = VarianceGamma {
                    sigma: Dual2::<1>::from_value(0.2),
                    theta: Dual2::from_value(-0.1),
                    nu: Dual2::variable(nu, 0),
                };
                let got = if beta == 0.0 {
                    model.char_exponent(Dual2::from_value(u))
                } else {
                    model.char_exponent_shifted(Dual2::from_value(u), Dual2::from_value(beta))
                };
                let expected = oracle(cr, ci, nu);
                for (jet, expected) in [got.0, got.1].into_iter().zip(expected) {
                    for (actual, expected) in
                        [jet.val, jet.d1[0], jet.d2[0][0]].into_iter().zip(expected)
                    {
                        let error = (actual - expected).abs() / expected.abs().max(1.0);
                        residual = residual.max(error);
                        assert!(
                            error < 2e-11,
                            "u={u}, beta={beta}, nu={nu}, {actual} != {expected}"
                        );
                        if u == 1.0 && nu <= 1e-9 {
                            assert!((actual - expected).abs() < 1e-15);
                        }
                    }
                }
            }
        }
    }
    let nu = 1e-9;
    let model = VarianceGamma {
        sigma: Dual2::<1>::from_value(0.2),
        theta: Dual2::from_value(-0.1),
        nu: Dual2::variable(nu, 0),
    };
    let re = model.char_exponent(Dual2::one()).0;
    assert!((re.d2[0][0] - 0.00039466666678090675).abs() < 1e-15);
    let martingale =
        model.char_exponent_shifted(Dual2::zero(), Dual2::one()).0 + model.martingale_compensator();
    assert!(
        martingale.val.abs() < 1e-15
            && martingale.d1[0].abs() < 1e-15
            && martingale.d2[0][0].abs() < 1e-15
    );
    let first = VarianceGamma {
        sigma: Dual::<1>::from_value(0.2),
        theta: Dual::from_value(-0.1),
        nu: Dual::variable(nu, 0),
    }
    .char_exponent(Dual::one())
    .0;
    assert!((first.d[0] - re.d1[0]).abs() < 1e-15);
    ql_ad::TapeScope::start_recording();
    let n = ql_ad::TapeScope::with_active(|t| t.input(nu));
    let output = VarianceGamma {
        sigma: ql_ad::TapeVar::from_f64(0.2),
        theta: ql_ad::TapeVar::from_f64(-0.1),
        nu: n,
    }
    .char_exponent(ql_ad::TapeVar::one())
    .0;
    assert!((ql_ad::TapeScope::gradient_from(output).gradient(n) - re.d1[0]).abs() < 1e-15);
    ql_ad::TapeScope::stop_recording();
    println!(
        "VG switch maximum normalized jet residual={residual:e}; small-nu Hessian={:.17e}",
        re.d2[0][0]
    );
}

#[test]
fn bates_small_jump_moments_and_prices_preserve_scale() {
    use ql_levy::{
        ContTankovBatesSvjPideSpec, try_evaluate_cont_tankov_bates_svj_characteristic_and_pide,
    };
    let expected = black_scholes_price(1., 1., 0.02_f64.sqrt(), 1., 0., 0., true);
    for (mu, delta, lambda) in [(0., 1e-8, 1e14), (1e-15, 0., 1e28)] {
        for spot in [100., 1e-200, 1e200] {
            let report = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(
                &ContTankovBatesSvjPideSpec {
                    spot,
                    strike: spot,
                    maturity: 1.,
                    risk_free_rate: 0.,
                    dividend_yield: 0.,
                    v0: 0.01,
                    kappa: 1.5,
                    theta: 0.01,
                    sigma_v: 0.,
                    rho: 0.,
                    jump_intensity_lambda: lambda,
                    jump_mean_mu_j: mu,
                    jump_std_sigma_j: delta,
                },
            )
            .unwrap();
            assert!((report.cumulant_c1_mean + 0.01).abs() < 1e-14);
            assert!((report.cumulant_c2_variance - 0.02).abs() < 1e-14);
            let omega = lambda * (mu + delta * delta * 0.5).exp_m1();
            assert!((report.martingale_jump_compensator_omega / omega - 1.).abs() < 1e-14);
            assert!((report.bates_svj_call_price / spot - expected).abs() < 1e-12);
        }
    }
}

#[test]
fn bates_closed_cf_price_preserves_homogeneous_mixed_jet() {
    use ql_levy::{
        ContTankovBatesSvjPideSpec, try_evaluate_cont_tankov_bates_svj_characteristic_and_pide,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    let scale = D::variable(1.0, 0);
    let s = ContTankovBatesSvjPideSpec {
        spot: scale * 100.0,
        strike: scale * 120.0,
        maturity: c(2.0),
        risk_free_rate: c(0.02),
        dividend_yield: c(0.01),
        v0: c(0.04),
        kappa: c(0.5),
        theta: c(0.06),
        sigma_v: c(0.45),
        rho: c(0.6),
        jump_intensity_lambda: c(0.15),
        jump_mean_mu_j: c(-0.1),
        jump_std_sigma_j: c(0.2),
    };
    let r = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&s).unwrap();
    for p in [r.bates_svj_call_price, r.bates_svj_put_price] {
        assert!((p.d1[0] - p.val).abs() < 1e-10, "{p:?}");
        assert!(p.d2[0][0].abs() < 1e-9, "{p:?}");
    }
}

#[test]
fn bates_branch_cut_free_long_and_short_maturity_and_ad_regressions() {
    use ql_levy::{
        ContTankovBatesSvjPideSpec, try_evaluate_cont_tankov_bates_svj_characteristic_and_pide,
    };
    // 1) Long-maturity Little Heston Trap regime (kappa - rho * sigma_v = -0.3 < 0):
    for (maturity, expected) in [(10.0, 19.663_213), (15.0, 24.761_352)] {
        let s = ContTankovBatesSvjPideSpec {
            spot: 100.0,
            strike: 100.0,
            maturity,
            risk_free_rate: 0.02,
            dividend_yield: 0.01,
            v0: 0.04,
            kappa: 0.5,
            theta: 0.04,
            sigma_v: 1.0,
            rho: 0.8,
            jump_intensity_lambda: 0.0,
            jump_mean_mu_j: 0.0,
            jump_std_sigma_j: 0.0,
        };
        let r = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&s).unwrap();
        assert!(
            (r.bates_svj_call_price - expected).abs() < 1e-4,
            "T={maturity}: got {}, expected {expected}",
            r.bates_svj_call_price
        );
        assert!(
            (r.pure_heston_no_jump_call_price - expected).abs() < 1e-4,
            "T={maturity}: pure={}",
            r.pure_heston_no_jump_call_price
        );
        assert!(r.put_call_parity_abs_error < 1e-12);
    }

    // 2) Extreme negative Re(k_u) even on Lewis contour (kappa - 0.5 * rho * sigma_v = -0.25 < 0)
    //    with Dual AD verification against central finite differences:
    let eval_extreme = |v0: f64, rho: f64| {
        try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&ContTankovBatesSvjPideSpec {
            spot: 100.0,
            strike: 105.0,
            maturity: 10.0,
            risk_free_rate: 0.02,
            dividend_yield: 0.01,
            v0,
            kappa: 0.2,
            theta: 0.04,
            sigma_v: 1.0,
            rho,
            jump_intensity_lambda: 0.1,
            jump_mean_mu_j: -0.05,
            jump_std_sigma_j: 0.15,
        })
        .unwrap()
        .bates_svj_call_price
    };
    type D2 = Dual<2>;
    let c = D2::from_value;
    let r_ad =
        try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&ContTankovBatesSvjPideSpec {
            spot: c(100.0),
            strike: c(105.0),
            maturity: c(10.0),
            risk_free_rate: c(0.02),
            dividend_yield: c(0.01),
            v0: D2::variable(0.04, 0),
            kappa: c(0.2),
            theta: c(0.04),
            sigma_v: c(1.0),
            rho: D2::variable(0.9, 1),
            jump_intensity_lambda: c(0.1),
            jump_mean_mu_j: c(-0.05),
            jump_std_sigma_j: c(0.15),
        })
        .unwrap();
    let h = 1e-5;
    let dv0_fd = (eval_extreme(0.04 + h, 0.9) - eval_extreme(0.04 - h, 0.9)) / (2.0 * h);
    let drho_fd = (eval_extreme(0.04, 0.9 + h) - eval_extreme(0.04, 0.9 - h)) / (2.0 * h);
    assert!(
        (r_ad.bates_svj_call_price.d[0] - dv0_fd).abs() < 1e-6 * (1.0 + dv0_fd.abs()),
        "dV/dv0: ad={}, fd={dv0_fd}, val={}",
        r_ad.bates_svj_call_price.d[0],
        r_ad.bates_svj_call_price.val
    );
    assert!(
        (r_ad.bates_svj_call_price.d[1] - drho_fd).abs() < 1e-6 * (1.0 + drho_fd.abs()),
        "dV/drho: ad={}, fd={drho_fd}",
        r_ad.bates_svj_call_price.d[1]
    );

    // 3) Short-maturity low-variance regimes (no negative prices or cutoff artifacts):
    let short_atm =
        try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&ContTankovBatesSvjPideSpec {
            spot: 100.0,
            strike: 100.5,
            maturity: 1e-3,
            risk_free_rate: 0.02,
            dividend_yield: 0.0,
            v0: 0.0025,
            kappa: 1.0,
            theta: 0.0025,
            sigma_v: 1e-4,
            rho: 0.0,
            jump_intensity_lambda: 0.0,
            jump_mean_mu_j: 0.0,
            jump_std_sigma_j: 0.0,
        })
        .unwrap();
    let bs_ref = black_scholes_price(100.0, 100.5, 0.05, 1e-3, 0.02, 0.0, true);
    assert!(short_atm.bates_svj_call_price >= 0.0);
    assert!(
        (short_atm.bates_svj_call_price - bs_ref).abs() < 1e-6,
        "short ATM call: got {}, bs={bs_ref}",
        short_atm.bates_svj_call_price
    );

    let short_otm =
        try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&ContTankovBatesSvjPideSpec {
            spot: 100.0,
            strike: 105.0,
            maturity: 1e-3,
            risk_free_rate: 0.02,
            dividend_yield: 0.0,
            v0: 0.01,
            kappa: 1.0,
            theta: 0.01,
            sigma_v: 1e-4,
            rho: 0.0,
            jump_intensity_lambda: 0.0,
            jump_mean_mu_j: 0.0,
            jump_std_sigma_j: 0.0,
        })
        .unwrap();
    assert!(
        short_otm.bates_svj_call_price >= 0.0 && short_otm.bates_svj_call_price < 1e-6,
        "short OTM call: got {}",
        short_otm.bates_svj_call_price
    );

    // 4) Small |d*t| series branch (kappa = 0, small sigma_v, small T) matches BS + finite AD:
    let small_dt =
        try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&ContTankovBatesSvjPideSpec {
            spot: c(100.0),
            strike: c(100.0),
            maturity: c(0.01),
            risk_free_rate: c(0.02),
            dividend_yield: c(0.01),
            v0: D2::variable(0.04, 0),
            kappa: c(0.01),
            theta: c(0.04),
            sigma_v: D2::variable(1e-3, 1),
            rho: c(-0.3),
            jump_intensity_lambda: c(0.0),
            jump_mean_mu_j: c(0.0),
            jump_std_sigma_j: c(0.0),
        })
        .unwrap();
    let bs_small = black_scholes_price(100.0, 100.0, 0.2, 0.01, 0.02, 0.01, true);
    assert!((small_dt.bates_svj_call_price.val - bs_small).abs() < 1e-5);
    assert!(small_dt.bates_svj_call_price.all_lanes_finite());
}

#[test]
fn lewis_adaptive_tan_quadrature_low_vol_and_pure_jump_regressions() {
    use ql_levy::lewis_levy_price_strip;

    let low_vol = MertonJumpDiffusion {
        sigma: 0.01,
        lambda_j: 0.0,
        mu_j: 0.0,
        delta_j: 0.0,
    };
    let lv_px = lewis_levy_price_strip(
        &low_vol,
        100.0,
        &[100.0],
        0.0,
        0.0,
        0.01,
        OptionType::Call,
        4096,
    )[0];
    let bs_lv = black_scholes_price(100.0, 100.0, 0.01, 0.01, 0.0, 0.0, true);
    for scale in [1e-200, 1e200] {
        let price = lewis_levy_price_strip(
            &low_vol,
            scale,
            &[scale],
            0.,
            0.,
            0.01,
            OptionType::Call,
            4096,
        )[0];
        assert!((price / scale - lv_px / 100.).abs() < 1e-14);
    }
    assert!(
        (lv_px - bs_lv).abs() < 1e-6,
        "low-vol Lewis: got {lv_px}, exact {bs_lv}"
    );

    let pure_jump = MertonJumpDiffusion {
        sigma: 0.0,
        lambda_j: 0.5,
        mu_j: -0.05,
        delta_j: 0.2,
    };
    let pj_lewis = lewis_levy_price_strip(
        &pure_jump,
        100.0,
        &[100.0],
        0.03,
        0.01,
        0.5,
        OptionType::Call,
        4096,
    )[0];
    let pj_series =
        pure_jump.merton_series_price(100.0, 100.0, 0.03, 0.01, 0.5, OptionType::Call, 64);
    assert!(
        (pj_lewis - pj_series).abs() < 5e-3,
        "pure-jump Lewis: got {pj_lewis}, series {pj_series}"
    );
}

#[test]
fn cgmy_tape_rollback_and_kou_vg_lane_finiteness_regressions() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_levy::{
        CgmyFractionalFftAndPideSpec, try_evaluate_cgmy_fractional_fft_and_pide,
        try_evaluate_cgmy_fractional_fft_and_pide_with_jets,
    };

    // 1) CGMY late-error tape rollback + TapeVar impl for CgmyCheckedScalar:
    let _guard = TapeScope::guard();
    let rate = TapeScope::with_active(|t| t.input(0.02));
    let before = TapeScope::with_active(|t| t.len());
    let bad_spec = CgmyFractionalFftAndPideSpec {
        process: CgmyProcess {
            sigma: TapeVar::from_f64(0.1),
            c: TapeVar::from_f64(0.4),
            g: TapeVar::from_f64(5.0),
            m: TapeVar::from_f64(10.0),
            y: TapeVar::from_f64(0.5),
        },
        spot: TapeVar::from_f64(100.0),
        strikes: vec![TapeVar::from_f64(100.0)],
        risk_free_rate: rate,
        dividend_yield: TapeVar::from_f64(0.01),
        expiry: TapeVar::from_f64(1.0),
        damping_alpha: 1.5,
        fourier_step_eta: 0.25,
        log_strike_step_lambda: 0.05,
        small_jump_cutoff_eps: TapeVar::from_f64(1e-300),
    };
    assert!(try_evaluate_cgmy_fractional_fft_and_pide(&bad_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(try_evaluate_cgmy_fractional_fft_and_pide_with_jets(&bad_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Valid TapeVar call through _with_jets succeeds:
    let good_spec = CgmyFractionalFftAndPideSpec {
        small_jump_cutoff_eps: TapeVar::from_f64(0.05),
        ..bad_spec
    };
    let good = try_evaluate_cgmy_fractional_fft_and_pide_with_jets(&good_spec).unwrap();
    assert!(good.frft_call_prices[0].val() > 0.0);

    // 2) Kou & VG reject NaN AD derivative lanes and VG rolls back tape on error:
    let nan_dual = Dual::<1> {
        val: 0.2,
        d: [f64::NAN],
    };
    let bad_kou = KouJumpDiffusion {
        sigma: nan_dual,
        lambda_j: Dual::from_value(0.5),
        p_up: Dual::from_value(0.4),
        eta1: Dual::from_value(5.0),
        eta2: Dual::from_value(4.0),
    };
    assert!(bad_kou.validate_martingale_domain().is_err());

    let bad_vg = VarianceGamma {
        sigma: nan_dual,
        nu: Dual::from_value(0.2),
        theta: Dual::from_value(-0.1),
    };
    assert!(bad_vg.validate_martingale_domain().is_err());

    let before_vg = TapeScope::with_active(|t| t.len());
    let bad_vg_tape = VarianceGamma {
        sigma: TapeScope::with_active(|t| t.input(3.0)),
        nu: TapeVar::from_f64(0.5),
        theta: TapeVar::from_f64(0.0),
    };
    let after_input = TapeScope::with_active(|t| t.len());
    assert!(after_input > before_vg);
    assert!(bad_vg_tape.validate_martingale_domain().is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), after_input);
}

#[test]
fn bates_high_skew_otm_monotonicity_and_pure_jump_merton_parity() {
    use ql_levy::{
        ContTankovBatesSvjPideSpec, try_evaluate_cont_tankov_bates_svj_characteristic_and_pide,
    };

    // 1) High-skew OTM call strike monotonicity (sigma_v = 2.5, rho = -0.98, K in [140, 155]):
    for (v_lvl, lambda) in [(0.04, 0.0), (0.04, 0.25), (0.20, 0.0), (0.20, 0.25)] {
        let mut prev_call = f64::INFINITY;
        let mut prices = Vec::new();
        for k_int in 140..=155 {
            let strike = k_int as f64;
            let spec = ContTankovBatesSvjPideSpec {
                spot: 100.0,
                strike,
                maturity: 1.0,
                risk_free_rate: 0.02,
                dividend_yield: 0.01,
                v0: v_lvl,
                kappa: 1.5,
                theta: v_lvl,
                sigma_v: 2.5,
                rho: -0.98,
                jump_intensity_lambda: lambda,
                jump_mean_mu_j: -0.05,
                jump_std_sigma_j: 0.15,
            };
            let rep = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&spec).unwrap();
            assert!(rep.bates_svj_call_price.is_finite() && rep.bates_svj_call_price >= 0.0);
            assert!(rep.put_call_parity_abs_error < 1e-12);
            assert!(
                rep.bates_svj_call_price <= prev_call + 1e-12,
                "high-skew call monotonicity violated at K={strike} (v={v_lvl}, lambda={lambda}): prev={prev_call}, cur={}",
                rep.bates_svj_call_price
            );
            prev_call = rep.bates_svj_call_price;
            prices.push(rep.bates_svj_call_price);

            // Verify AD dC/dK <= 0 and matches central finite differences.
            type D1 = Dual<1>;
            let c = D1::from_value;
            let rep_ad = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(
                &ContTankovBatesSvjPideSpec {
                    spot: c(100.0),
                    strike: D1::variable(strike, 0),
                    maturity: c(1.0),
                    risk_free_rate: c(0.02),
                    dividend_yield: c(0.01),
                    v0: c(v_lvl),
                    kappa: c(1.5),
                    theta: c(v_lvl),
                    sigma_v: c(2.5),
                    rho: c(-0.98),
                    jump_intensity_lambda: c(lambda),
                    jump_mean_mu_j: c(-0.05),
                    jump_std_sigma_j: c(0.15),
                },
            )
            .unwrap();
            assert!(
                rep_ad.bates_svj_call_price.d[0] <= 1e-12,
                "dC/dK must be <= 0 at K={strike} (v={v_lvl}, lambda={lambda}): got {}",
                rep_ad.bates_svj_call_price.d[0]
            );
            if k_int == 145 || k_int == 150 {
                let h = 1e-3;
                let up = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(
                    &ContTankovBatesSvjPideSpec {
                        strike: strike + h,
                        ..spec
                    },
                )
                .unwrap()
                .bates_svj_call_price;
                let dn = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(
                    &ContTankovBatesSvjPideSpec {
                        strike: strike - h,
                        ..spec
                    },
                )
                .unwrap()
                .bates_svj_call_price;
                let fd = (up - dn) / (2.0 * h);
                assert!(
                    (rep_ad.bates_svj_call_price.d[0] - fd).abs() < 1e-6,
                    "high-skew dC/dK AD vs FD at K={strike} (v={v_lvl}): ad={}, fd={fd}",
                    rep_ad.bates_svj_call_price.d[0]
                );
            }
        }
        for w in prices.windows(3) {
            assert!(
                w[0] - 2.0 * w[1] + w[2] >= -1e-9,
                "high-skew call butterfly convexity violated (v={v_lvl}, lambda={lambda}): {w:?}"
            );
        }
    }

    // 2) Pure-jump Bates (v0 = 0, theta = 0) parity vs MertonJumpDiffusion::try_merton_series_price:
    for maturity in [0.25, 1.0] {
        for strike in [85.0, 100.0, 115.0] {
            let r = 0.03;
            let q = 0.01;
            let lam = 0.8;
            let mu_j = -0.08;
            let sig_j = 0.15;
            let bates = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(
                &ContTankovBatesSvjPideSpec {
                    spot: 100.0,
                    strike,
                    maturity,
                    risk_free_rate: r,
                    dividend_yield: q,
                    v0: 0.0,
                    kappa: 1.5,
                    theta: 0.0,
                    sigma_v: 0.4,
                    rho: -0.6,
                    jump_intensity_lambda: lam,
                    jump_mean_mu_j: mu_j,
                    jump_std_sigma_j: sig_j,
                },
            )
            .unwrap();
            let merton = MertonJumpDiffusion {
                sigma: 0.0,
                lambda_j: lam,
                mu_j,
                delta_j: sig_j,
            };
            let merton_call = merton
                .try_merton_series_price(100.0, strike, r, q, maturity, OptionType::Call, 16_384)
                .unwrap();
            let fwd_intrinsic =
                (100.0 * (-q * maturity).exp() - strike * (-r * maturity).exp()).max(0.0);
            assert!(
                (bates.bates_svj_call_price - merton_call).abs() < 1e-13,
                "pure-jump Bates vs Merton (T={maturity}, K={strike}): bates={}, merton={merton_call}",
                bates.bates_svj_call_price
            );
            assert!(
                (bates.pure_heston_no_jump_call_price - fwd_intrinsic).abs() < 1e-14,
                "pure-jump pure_heston_no_jump_call_price mismatch: got {}, expected {fwd_intrinsic}",
                bates.pure_heston_no_jump_call_price
            );
            assert!(bates.put_call_parity_abs_error < 1e-12);
        }
    }

    // Pure-jump Bates AD parity wrt spot and jump intensity lambda:
    type D2 = Dual<2>;
    let c = D2::from_value;
    let bates_ad =
        try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&ContTankovBatesSvjPideSpec {
            spot: D2::variable(100.0, 0),
            strike: c(100.0),
            maturity: c(0.5),
            risk_free_rate: c(0.03),
            dividend_yield: c(0.01),
            v0: c(0.0),
            kappa: c(1.5),
            theta: c(0.0),
            sigma_v: c(0.3),
            rho: c(-0.5),
            jump_intensity_lambda: D2::variable(0.6, 1),
            jump_mean_mu_j: c(-0.05),
            jump_std_sigma_j: c(0.2),
        })
        .unwrap();
    let merton_ad = MertonJumpDiffusion {
        sigma: c(0.0),
        lambda_j: D2::variable(0.6, 1),
        mu_j: c(-0.05),
        delta_j: c(0.2),
    }
    .try_merton_series_price(
        D2::variable(100.0, 0),
        c(100.0),
        c(0.03),
        c(0.01),
        c(0.5),
        OptionType::Call,
        16_384,
    )
    .unwrap();
    assert!((bates_ad.bates_svj_call_price.val - merton_ad.val).abs() < 1e-13);
    assert!((bates_ad.bates_svj_call_price.d[0] - merton_ad.d[0]).abs() < 1e-13);
    assert!((bates_ad.bates_svj_call_price.d[1] - merton_ad.d[1]).abs() < 1e-13);
}

#[test]
fn cgmy_validate_martingale_domain_rejects_nonfinite_ad_lanes() {
    use ql_levy::{CgmyFractionalFftAndPideSpec, try_evaluate_cgmy_fractional_fft_and_pide};

    let base = CgmyProcess {
        sigma: Dual::<1>::from_value(0.1),
        c: Dual::from_value(0.4),
        g: Dual::from_value(5.0),
        m: Dual::from_value(10.0),
        y: Dual::from_value(0.5),
    };
    assert!(base.validate_martingale_domain().is_ok());

    for bad_lane in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for field in 0..5 {
            let mut p = base;
            match field {
                0 => {
                    p.sigma = Dual {
                        val: 0.1,
                        d: [bad_lane],
                    }
                }
                1 => {
                    p.c = Dual {
                        val: 0.4,
                        d: [bad_lane],
                    }
                }
                2 => {
                    p.g = Dual {
                        val: 5.0,
                        d: [bad_lane],
                    }
                }
                3 => {
                    p.m = Dual {
                        val: 10.0,
                        d: [bad_lane],
                    }
                }
                _ => {
                    p.y = Dual {
                        val: 0.5,
                        d: [bad_lane],
                    }
                }
            }
            assert!(
                p.validate_martingale_domain().is_err(),
                "CGMY must reject non-finite tangent lane {bad_lane} on field {field}"
            );
            let spec = CgmyFractionalFftAndPideSpec {
                process: p,
                spot: Dual::from_value(100.0),
                strikes: vec![Dual::from_value(100.0)],
                risk_free_rate: Dual::from_value(0.02),
                dividend_yield: Dual::from_value(0.01),
                expiry: Dual::from_value(1.0),
                damping_alpha: 1.5,
                fourier_step_eta: 0.25,
                log_strike_step_lambda: 0.05,
                small_jump_cutoff_eps: Dual::from_value(0.05),
            };
            assert!(try_evaluate_cgmy_fractional_fft_and_pide(&spec).is_err());
        }
    }

    // Also reject non-finite tangent lane on small_jump_cutoff_eps and Dual2 curvature lane.
    let bad_eps_spec = CgmyFractionalFftAndPideSpec {
        process: base,
        spot: Dual::from_value(100.0),
        strikes: vec![Dual::from_value(100.0)],
        risk_free_rate: Dual::from_value(0.02),
        dividend_yield: Dual::from_value(0.01),
        expiry: Dual::from_value(1.0),
        damping_alpha: 1.5,
        fourier_step_eta: 0.25,
        log_strike_step_lambda: 0.05,
        small_jump_cutoff_eps: Dual {
            val: 0.05,
            d: [f64::NAN],
        },
    };
    assert!(try_evaluate_cgmy_fractional_fft_and_pide(&bad_eps_spec).is_err());

    let bad_d2 = CgmyProcess {
        sigma: Dual2::<1>::from_value(0.1),
        c: Dual2::from_value(0.4),
        g: Dual2::from_value(5.0),
        m: Dual2::from_value(10.0),
        y: Dual2 {
            val: 0.5,
            d1: [0.0],
            d2: [[f64::NAN]],
        },
    };
    assert!(bad_d2.validate_martingale_domain().is_err());
}

#[test]
fn levy_fallible_apis_reject_nonfinite_ad_lanes_and_rollback_tape() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_levy::{
        BlackScholesLevy, ContTankovBatesSvjPideSpec, CtmcSvHestonBatesParams,
        OccupationContractKind, ProjAsianSpec, ProjBarrierSide, ProjOccupationSpec,
        ProjSplineOrder, price_aproj_arithmetic_asian, price_ctmc_proj_sv_arithmetic_asian,
        price_proj_geometric_asian, price_proj_occupation, project_levy_transition_density,
        try_carr_madan_fft_levy_price_strip, try_cos_levy_price, try_cos_levy_price_strip,
        try_evaluate_cont_tankov_bates_svj_characteristic_and_pide,
    };

    let mut bad_spot = Dual::<1>::variable(100.0, 0);
    bad_spot.d[0] = f64::NAN;
    let bs_d = BlackScholesLevy {
        sigma: Dual::<1>::from_value(0.2),
    };
    let k_d = Dual::<1>::from_value(100.0);
    let r_d = Dual::<1>::from_value(0.02);
    let q_d = Dual::<1>::from_value(0.0);
    let t_d = Dual::<1>::from_value(1.0);
    assert!(try_cos_levy_price(&bs_d, bad_spot, k_d, r_d, q_d, t_d, OptionType::Call, 64).is_err());
    assert!(
        try_carr_madan_fft_levy_price_strip(
            &bs_d,
            bad_spot,
            &[k_d],
            r_d,
            q_d,
            t_d,
            OptionType::Call,
            8,
            1.5,
        )
        .is_err()
    );
    let merton_d = MertonJumpDiffusion {
        sigma: Dual::<1>::from_value(0.2),
        lambda_j: Dual::<1>::from_value(0.5),
        mu_j: Dual::<1>::from_value(-0.05),
        delta_j: Dual::<1>::from_value(0.1),
    };
    assert!(
        merton_d
            .try_merton_series_price(bad_spot, k_d, r_d, q_d, t_d, OptionType::Call, 64)
            .is_err()
    );
    let mut bad_sigma = Dual::<1>::from_value(0.2);
    bad_sigma.d[0] = f64::INFINITY;
    assert!(
        project_levy_transition_density(
            &BlackScholesLevy { sigma: bad_sigma },
            r_d,
            q_d,
            t_d,
            6,
            ProjSplineOrder::Cubic,
        )
        .is_err()
    );

    // TapeVar late-failure rollback checks across COS, FFT, Merton/Bates, and PROJ.
    let guard = TapeScope::guard_with_capacity(4096);
    let s_tv = TapeScope::with_active(|t| t.input(100.0));
    let k_tv = TapeScope::with_active(|t| t.input(100.0));
    let r_tv = TapeScope::with_active(|t| t.input(0.02));
    let q_tv = TapeScope::with_active(|t| t.input(0.0));
    let t_tv = TapeScope::with_active(|t| t.input(1.0));
    let sig_tv = TapeScope::with_active(|t| t.input(0.2));
    let bs_tv = BlackScholesLevy { sigma: sig_tv };

    let snap = TapeScope::with_active(|t| t.len());
    assert!(
        try_cos_levy_price_strip(
            &bs_tv,
            s_tv,
            &[TapeVar::from_f64(1e-100), TapeVar::from_f64(1e100)],
            r_tv,
            q_tv,
            t_tv,
            OptionType::Call,
            1024,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    assert!(
        try_carr_madan_fft_levy_price_strip(
            &bs_tv,
            s_tv,
            &[TapeVar::from_f64(1e200)],
            r_tv,
            q_tv,
            t_tv,
            OptionType::Call,
            8,
            1.5,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    let merton_tv = MertonJumpDiffusion {
        sigma: sig_tv,
        lambda_j: TapeVar::from_f64(2.0),
        mu_j: TapeVar::from_f64(-0.05),
        delta_j: TapeVar::from_f64(0.1),
    };
    assert!(
        merton_tv
            .try_merton_series_price(s_tv, k_tv, r_tv, q_tv, t_tv, OptionType::Call, 1)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    let bates_bad = ContTankovBatesSvjPideSpec {
        spot: s_tv,
        strike: k_tv,
        maturity: t_tv,
        risk_free_rate: r_tv,
        dividend_yield: q_tv,
        v0: TapeVar::from_f64(0.04),
        kappa: TapeVar::from_f64(1.5),
        theta: TapeVar::from_f64(0.04),
        sigma_v: TapeVar::from_f64(0.3),
        rho: TapeVar::from_f64(-0.5),
        jump_intensity_lambda: TapeVar::from_f64(0.5),
        jump_mean_mu_j: TapeVar::from_f64(1000.0),
        jump_std_sigma_j: sig_tv,
    };
    assert!(try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&bates_bad).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);

    let zero_bs = BlackScholesLevy {
        sigma: TapeScope::with_active(|t| t.input(0.0)),
    };
    let snap_proj = TapeScope::with_active(|t| t.len());
    assert!(
        project_levy_transition_density(&zero_bs, r_tv, q_tv, t_tv, 6, ProjSplineOrder::Cubic)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);
    let occ_spec = ProjOccupationSpec {
        spot: s_tv,
        strike: k_tv,
        barrier: TapeVar::from_f64(90.0),
        rate: r_tv,
        div_yield: q_tv,
        expiry: t_tv,
        option_type: OptionType::Call,
        barrier_side: ProjBarrierSide::Down,
        contract_kind: OccupationContractKind::FadeOut,
        knock_in: false,
        monitoring_dates: 4,
        grid_power: 6,
        spline_order: ProjSplineOrder::Cubic,
    };
    assert!(price_proj_occupation(&zero_bs, &occ_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);
    let asian_spec = ProjAsianSpec {
        spot: s_tv,
        strike: k_tv,
        rate: r_tv,
        div_yield: q_tv,
        expiry: t_tv,
        option_type: OptionType::Call,
        monitoring_dates: 4,
        grid_power: 6,
        include_spot_in_average: false,
    };
    assert!(price_aproj_arithmetic_asian(&zero_bs, &asian_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);
    assert!(price_proj_geometric_asian(&zero_bs, &asian_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);
    let sv_bad = CtmcSvHestonBatesParams::heston(
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.5),
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(0.3),
        TapeVar::from_f64(1.0),
        8,
    );
    assert!(price_ctmc_proj_sv_arithmetic_asian(&sv_bad, &asian_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap_proj);

    if let Some(mut tape) = guard.stop() {
        tape.clear();
    }
}

#[test]
fn short_time_and_tiny_kappa_richardson_converge_strictly_below_1e_minus_15() {
    use ql_levy::{
        ContTankovBatesSvjPideSpec, try_evaluate_cont_tankov_bates_svj_characteristic_and_pide,
    };

    let rk4_cumulants = |s: &ContTankovBatesSvjPideSpec<f64>, steps: usize| -> [f64; 4] {
        let rhs = |state: [f64; 8]| {
            let mut out = [0.0; 8];
            for n in 0..4 {
                out[n] = -s.kappa * state[n];
                if n == 0 {
                    out[n] -= 0.5;
                }
                if n == 1 {
                    out[n] += 0.5;
                }
                if n > 0 {
                    out[n] += s.rho * s.sigma_v * state[n - 1];
                    for j in 0..n {
                        out[n] += s.sigma_v * s.sigma_v * state[j] * state[n - 1 - j] * 0.5;
                    }
                }
                out[n + 4] = s.kappa * s.theta * state[n];
            }
            out
        };
        let dt = s.maturity / steps as f64;
        let mut state = [0.0; 8];
        let mut comp = [0.0; 8];
        for _ in 0..steps {
            let a = rhs(state);
            let b = rhs(std::array::from_fn(|i| state[i] + dt * a[i] * 0.5));
            let c = rhs(std::array::from_fn(|i| state[i] + dt * b[i] * 0.5));
            let d = rhs(std::array::from_fn(|i| state[i] + dt * c[i]));
            for i in 0..8 {
                let inc = dt * (a[i] + b[i] * 2.0 + c[i] * 2.0 + d[i]) / 6.0 - comp[i];
                let next = state[i] + inc;
                comp[i] = (next - state[i]) - inc;
                state[i] = next;
            }
        }
        std::array::from_fn(|i| (state[i + 4] + s.v0 * state[i]) * [1.0, 2.0, 6.0, 24.0][i])
    };

    for (maturity, kappa, sigma_v, rho) in [
        (0.005, 1.0, 0.3, -0.7),
        (0.25, 1e-14, 0.3, -0.7),
        (1.0, 0.0, 0.3, -0.7),
        (2.0, 0.0, 0.8, 0.0),
    ] {
        let s = ContTankovBatesSvjPideSpec {
            spot: 100.0,
            strike: 100.0,
            maturity,
            risk_free_rate: 0.02,
            dividend_yield: 0.0,
            v0: 0.04,
            kappa,
            theta: 0.06,
            sigma_v,
            rho,
            jump_intensity_lambda: 0.0,
            jump_mean_mu_j: 0.0,
            jump_std_sigma_j: 0.0,
        };
        let report = try_evaluate_cont_tankov_bates_svj_characteristic_and_pide(&s).unwrap();
        let actual = [
            report.cumulant_c1_mean - (s.risk_free_rate - s.dividend_yield) * s.maturity,
            report.cumulant_c2_variance,
            report.cumulant_c3_skewness_term,
            report.cumulant_c4_excess_kurtosis_term,
        ];
        let mut coarse = rk4_cumulants(&s, 16);
        let mut steps = 32;
        loop {
            let fine = rk4_cumulants(&s, steps);
            let extrapolated: [f64; 4] =
                std::array::from_fn(|i| fine[i] + (fine[i] - coarse[i]) / 15.0);
            if (0..4).all(|i| {
                let tolerance = 1e-15 * (1.0 + extrapolated[i].abs());
                (fine[i] - coarse[i]).abs() < tolerance
                    && ((fine[i] - coarse[i]) / 15.0).abs() < tolerance
            }) {
                for (a, e) in actual.iter().zip(extrapolated) {
                    assert!((a - e).abs() < 1e-15 * (1.0 + e.abs()));
                }
                break;
            }
            coarse = fine;
            steps *= 2;
            assert!(steps <= 32_768);
        }
        let reference = if kappa <= 1e-14 {
            let t = maturity;
            let v = s.sigma_v;
            let r = s.rho;
            [
                -0.5 * t,
                t - 0.5 * r * v * t.powi(2) + v.powi(2) * t.powi(3) / 12.0,
                1.5 * r * v * t.powi(2) - 0.5 * v.powi(2) * (1.0 + r * r) * t.powi(3)
                    + 0.25 * r * v.powi(3) * t.powi(4)
                    - v.powi(4) * t.powi(5) / 40.0,
                v.powi(2) * (1.0 + 2.0 * r * r) * t.powi(3)
                    - 0.5 * r * v.powi(3) * (r * r + 4.0) * t.powi(4)
                    + v.powi(4) * (11.0 * r * r + 6.0) * t.powi(5) / 20.0
                    - 17.0 * r * v.powi(5) * t.powi(6) / 120.0
                    + 17.0 * v.powi(6) * t.powi(7) / 1680.0,
            ]
            .map(|x| x * s.v0)
        } else {
            rk4_cumulants(&s, 2048)
        };
        for (a, r_val) in actual.iter().zip(reference) {
            assert!((a - r_val).abs() < 1e-15 * (1.0 + r_val.abs()));
        }
    }
}

#[test]
fn carr_madan_admission_is_invariant_to_cash_units() {
    use ql_levy::{BlackScholesLevy, try_carr_madan_fft_levy_price_strip};
    let model = BlackScholesLevy { sigma: 0.2 };
    for spot in [1., 1e-10, 1e-18] {
        let quote = |alpha| {
            try_carr_madan_fft_levy_price_strip(
                &model,
                spot,
                &[spot],
                0.,
                0.,
                1.,
                OptionType::Call,
                8,
                alpha,
            )
        };
        assert!(quote(1.5).is_ok());
        // Near-zero damping on this coarse grid exceeds the whole underlying.
        assert!(quote(0.01).is_err());
        assert!(quote(1e-5).is_err());
    }
}

#[test]
fn narrow_merton_components_preserve_time_value_and_dimensionless_kurtosis() {
    for sigma in [1e-8, 1e-17, 1e-200] {
        let base = MertonJumpDiffusion {
            sigma,
            lambda_j: 0.,
            mu_j: 0.,
            delta_j: 0.,
        };
        let jumps = MertonJumpDiffusion {
            sigma: 0.,
            lambda_j: 1.,
            mu_j: 0.,
            delta_j: sigma,
        };
        for kind in [OptionType::Call, OptionType::Put] {
            let price = |m: MertonJumpDiffusion<f64>| {
                m.merton_series_price(100., 100., 0., 0., 1., kind, 128)
            };
            assert!((price(base) / sigma - 100. / std::f64::consts::TAU.sqrt()).abs() < 2e-12);
            // 100 E[sqrt(N)] / sqrt(2π) for N~Poisson(1), plus ATM atom curvature.
            let expected = 30.84592415255937 + sigma * 25. / std::f64::consts::E;
            assert!(
                (price(jumps) / sigma - expected).abs() < 2e-12,
                "{sigma} {kind:?}: {}",
                price(jumps) / sigma
            );
        }
        let r = merton_report(jumps, 1.);
        assert!((r.jump_induced_excess_kurtosis - 3.).abs() < 1e-13, "{r:?}");
        if sigma >= 1e-17 {
            assert!((r.martingale_jump_compensator_k / (sigma * sigma * 0.5) - 1.).abs() < 1e-13);
        }
    }
    let report = merton_report(
        MertonJumpDiffusion {
            sigma: 0.2,
            lambda_j: 1.,
            mu_j: -50.,
            delta_j: 0.,
        },
        1.,
    );
    assert_eq!(report.risk_neutral_jump_intensity, (-50_f64).exp());
}

#[test]
fn unresolved_merton_strips_match_conditional_price_and_intensity_risk() {
    use ql_levy::{
        lewis_levy_price_strip, try_carr_madan_fft_levy_price_strip, try_cos_levy_price_strip,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    // 96-digit conditional jump-count sums and their first two λ derivatives.
    for [k, sigma, lambda, mu, delta, t, pv, d, d2] in [
        [
            125.,
            0.01,
            0.2,
            -0.3,
            0.1,
            1.,
            5.449285150938608e-7,
            9.222385424136058e-6,
            0.0001391505548621792,
        ],
        [125., 0., 0.2, -0.1, 0., 1., 0., 0., 0.],
        [
            125.,
            0.,
            40.,
            -0.1,
            0.,
            1.,
            16.20162440202583,
            0.10012668711014298,
            -0.5803705339872266,
        ],
        [
            105.,
            0.01,
            0.,
            -0.3,
            0.1,
            1.,
            1.0408063817443848e-7,
            0.0007230399144832754,
            0.014638654640485328,
        ],
        [
            180.,
            0.03,
            1e-8,
            0.,
            0.22,
            2.,
            1.156509785141654e-9,
            0.1156509903619151,
            2.3695499382359386,
        ],
        [
            180.,
            0.05,
            6.,
            0.12,
            0.3,
            1.,
            18.2427772445278,
            2.710214636158556,
            -0.16147429593763234,
        ],
        [
            95.,
            0.2,
            0.1,
            -0.1,
            0.2,
            0.125,
            6.025822317117233,
            0.8284855015776987,
            -0.048961757439659115,
        ],
    ] {
        let m = MertonJumpDiffusion {
            sigma: c(sigma),
            lambda_j: D::variable(lambda, 0),
            mu_j: c(mu),
            delta_j: c(delta),
        };
        let strikes = [c(k), c(100.), c(k)];
        for kind in [OptionType::Call, OptionType::Put] {
            let value = pv + if kind.is_call() { 0. } else { k - 100. };
            for prices in [
                try_cos_levy_price_strip(&m, c(100.), &strikes, c(0.), c(0.), c(t), kind, 256)
                    .unwrap(),
                lewis_levy_price_strip(&m, c(100.), &strikes, c(0.), c(0.), c(t), kind, 256),
                try_carr_madan_fft_levy_price_strip(
                    &m,
                    c(100.),
                    &strikes,
                    c(0.),
                    c(0.),
                    c(t),
                    kind,
                    10,
                    1.5,
                )
                .unwrap(),
            ] {
                assert_eq!(prices[0].into_parts(), prices[2].into_parts());
                let p = prices[0];
                assert!(
                    (p.val - value).abs() < 5e-12
                        && (p.d1[0] - d).abs() < 1e-11
                        && (p.d2[0][0] - d2).abs() < 1e-10,
                    "{k} {kind:?} {p:?} vs {value}, {d}, {d2}"
                );
            }
        }
    }
}
#[test]
fn narrow_gaussian_strips_need_only_finite_discounted_legs() {
    use ql_levy::{
        BlackScholesLevy, lewis_levy_price_strip, try_carr_madan_fft_levy_price_strip,
        try_cos_levy_price,
    };
    let m = BlackScholesLevy { sigma: 1e-14 };
    for (r, q, kind) in [(730., 0., OptionType::Call), (0., 730., OptionType::Put)] {
        let s = 1.;
        for pv in [
            try_carr_madan_fft_levy_price_strip(&m, s, &[s], r, q, 1., kind, 11, 1.5).unwrap()[0],
            lewis_levy_price_strip(&m, s, &[s], r, q, 1., kind, 128)[0],
            try_cos_levy_price(&m, s, s, r, q, 1., kind, 256).unwrap(),
        ] {
            assert_eq!(pv, 1.);
        }
    }
}

#[test]
fn fourier_prices_preserve_representable_prepaid_cashflows() {
    use ql_levy::{
        BlackScholesLevy, CirClockParams, MomentCertifiedCosConfig, NormalInverseGaussian,
        SatoProcess, TimeChangedLevy, lewis_levy_price_strip, try_carr_madan_fft_levy_price_strip,
        try_cos_levy_certified_price_strip, try_cos_sato_price_strip_simd,
        try_cos_tclp_price_strip,
    };

    fn check<M: LevyModel<f64> + Copy>(model: M) {
        let cfg = MomentCertifiedCosConfig::default();
        let kind = OptionType::Call;
        let sato = SatoProcess::new(model, 0.5);
        let cir = TimeChangedLevy::unleveraged(model, CirClockParams::new(1., 1., 1., 0.4));
        let prices = |s, r| {
            [
                cos_levy_price(&model, s, s, r, r, 1., kind, 1024),
                lewis_levy_price_strip(&model, s, &[s], r, r, 1., kind, 2048)[0],
                try_carr_madan_fft_levy_price_strip(&model, s, &[s], r, r, 1., kind, 13, 1.5)
                    .unwrap()[0],
                try_cos_levy_certified_price_strip(&model, s, &[s], r, r, 1., kind, &cfg)
                    .unwrap()
                    .prices[0],
                try_cos_sato_price_strip_simd(&sato, s, &[s], &[kind], r, r, 1., &cfg)
                    .unwrap()
                    .0[0],
                try_cos_tclp_price_strip(&cir, s, &[s], r, r, 1., kind, &cfg)
                    .unwrap()
                    .prices[0],
            ]
        };
        let expected = prices(1., 0.);
        for (s, r) in [(1e150_f64, 800.), (1e-150, -800.)] {
            let scale = (s.ln() - r).exp();
            for (p, reference) in prices(s, r).into_iter().zip(expected) {
                let ratio = p / scale / reference;
                assert!(
                    (ratio - 1.).abs() < 2e-10,
                    "{} r={r} ratio={ratio}",
                    std::any::type_name::<M>()
                );
            }
        }
    }

    check(BlackScholesLevy { sigma: 0.2 });
    check(BlackScholesLevy { sigma: 1e-6 });
    check(NormalInverseGaussian::pure_jump(14., -3.2, 0.42));
    check(VarianceGamma {
        theta: 0.,
        nu: 0.2,
        sigma: 1e-7,
    });
    check(KouJumpDiffusion {
        sigma: 0.01,
        p_up: 0.3,
        eta1: 10.,
        eta2: 15.,
        lambda_j: 0.5,
    });
    check(MertonJumpDiffusion {
        sigma: 0.,
        lambda_j: 0.5,
        mu_j: -0.1,
        delta_j: 0.1,
    });

    let model = BlackScholesLevy { sigma: 0.2 };
    for (s, k, r) in [(1e-300_f64, 1e300_f64, 1382.), (1e300, 1e-300, -1382.)] {
        let normalized_k = (k.ln() - s.ln() - r).exp();
        for kind in [OptionType::Call, OptionType::Put] {
            let expected = black_scholes_price(1., normalized_k, 0.2, 1., 0., 0., kind.is_call());
            for p in [
                cos_levy_price(&model, s, k, r, 0., 1., kind, 1024),
                lewis_levy_price_strip(&model, s, &[k], r, 0., 1., kind, 2048)[0],
            ] {
                assert!((p / s - expected).abs() < 2e-12);
            }
        }
    }
}

#[test]
fn fourier_common_rate_shift_preserves_discount_jets() {
    use ql_levy::{BlackScholesLevy, lewis_levy_price_strip, try_carr_madan_fft_levy_price_strip};
    let c = Dual2::<1>::from_value;
    let model = BlackScholesLevy { sigma: c(0.2) };
    for (spot, rate) in [(1e150, 800.), (1e-150, -800.)] {
        let s = c(spot);
        let r = Dual2::variable(rate, 0);
        let call = OptionType::Call;
        for price in [
            cos_levy_price(&model, s, s, r, r, c(1.), call, 512),
            lewis_levy_price_strip(&model, s, &[s], r, r, c(1.), call, 1024)[0],
            try_carr_madan_fft_levy_price_strip(&model, s, &[s], r, r, c(1.), call, 12, 1.5)
                .unwrap()[0],
        ] {
            assert!(price.val > 0.);
            assert!((price.d1[0] / price.val + 1.).abs() < 1e-12);
            assert!((price.d2[0][0] / price.val - 1.).abs() < 1e-12);
        }
    }
}
