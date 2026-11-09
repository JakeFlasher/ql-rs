use ql_ad::{Dual, Dual2, Real};
use ql_instruments::OptionType;
use ql_levy::{
    CgmyProcess, KouJumpDiffusion, LevyModel, MertonJumpDiffusion, VarianceGamma, cos_levy_price,
};
use ql_vol::black_scholes_price;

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
