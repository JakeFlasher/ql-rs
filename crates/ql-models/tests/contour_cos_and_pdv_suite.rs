use ql_ad::{Dual, Dual2, Real, TapeScope};
use ql_models::*;

/// High-order central finite differences for 2D `(x, y)` gradient `(fx, fy)` (4th-order at
/// `hx1, hy1`) and 6th-order Hessian `(fxx, fxy, fyy)` (7-point diagonal at `hx2, hy2` and
/// 3-level Richardson mixed partial at `mix_hx, mix_hy`).
#[allow(clippy::too_many_arguments)]
fn central_fd_4th_order_2d<F>(
    f: F,
    x: f64,
    y: f64,
    hx1: f64,
    hy1: f64,
    hx2: f64,
    hy2: f64,
    mix_hx: f64,
    mix_hy: f64,
) -> ([f64; 2], [[f64; 2]; 2])
where
    F: Fn(f64, f64) -> f64,
{
    let df_dx = (-f(x + 2.0 * hx1, y) + 8.0 * f(x + hx1, y) - 8.0 * f(x - hx1, y)
        + f(x - 2.0 * hx1, y))
        / (12.0 * hx1);
    let df_dy = (-f(x, y + 2.0 * hy1) + 8.0 * f(x, y + hy1) - 8.0 * f(x, y - hy1)
        + f(x, y - 2.0 * hy1))
        / (12.0 * hy1);

    let f00 = f(x, y);
    let d2_xx = (-9.0 * (f(x - 4.0 * hx2, y) + f(x + 4.0 * hx2, y))
        + 128.0 * (f(x - 3.0 * hx2, y) + f(x + 3.0 * hx2, y))
        - 1008.0 * (f(x - 2.0 * hx2, y) + f(x + 2.0 * hx2, y))
        + 8064.0 * (f(x - hx2, y) + f(x + hx2, y))
        - 14350.0 * f00)
        / (5040.0 * hx2 * hx2);
    let d2_yy = (-9.0 * (f(x, y - 4.0 * hy2) + f(x, y + 4.0 * hy2))
        + 128.0 * (f(x, y - 3.0 * hy2) + f(x, y + 3.0 * hy2))
        - 1008.0 * (f(x, y - 2.0 * hy2) + f(x, y + 2.0 * hy2))
        + 8064.0 * (f(x, y - hy2) + f(x, y + hy2))
        - 14350.0 * f00)
        / (5040.0 * hy2 * hy2);

    let mix_at = |hx: f64, hy: f64| -> f64 {
        (f(x + hx, y + hy) - f(x + hx, y - hy) - f(x - hx, y + hy) + f(x - hx, y - hy))
            / (4.0 * hx * hy)
    };
    let m1 = mix_at(mix_hx, mix_hy);
    let m2 = mix_at(2.0 * mix_hx, 2.0 * mix_hy);
    let m4 = mix_at(4.0 * mix_hx, 4.0 * mix_hy);
    let r1 = (4.0 * m1 - m2) / 3.0;
    let r2 = (4.0 * m2 - m4) / 3.0;
    let d2_xy = (16.0 * r1 - r2) / 15.0;

    ([df_dx, df_dy], [[d2_xx, d2_xy], [d2_xy, d2_yy]])
}

#[test]
fn unit_forward_cf_martingale_and_bell_even_moments_invariants() {
    let heston = HestonParams {
        v0: 0.0625,
        kappa: 1.8,
        theta: 0.04,
        sigma_v: 1.45,
        rho: -0.82,
    };
    let double_heston = DoubleHestonParams {
        factor1: heston,
        factor2: HestonParams {
            v0: 0.0225,
            kappa: 6.5,
            theta: 0.03,
            sigma_v: 1.9,
            rho: -0.65,
        },
    };
    let bates = BatesParams {
        heston,
        lambda: 0.65,
        mu_j: -0.09,
        sigma_j: 0.14,
    };

    for expiry in [0.004, 0.05, 1.25] {
        for (p0, pm_i) in [
            (
                heston.char_func_unit_forward(Complex::zero(), expiry),
                heston.char_func_unit_forward(Complex::new(0.0, -1.0), expiry),
            ),
            (
                double_heston.char_func_unit_forward(Complex::zero(), expiry),
                double_heston.char_func_unit_forward(Complex::new(0.0, -1.0), expiry),
            ),
            (
                bates.char_func_unit_forward(Complex::zero(), expiry),
                bates.char_func_unit_forward(Complex::new(0.0, -1.0), expiry),
            ),
        ] {
            assert!((p0.re - 1.0).abs() < 1e-14 && p0.im.abs() < 1e-14);
            assert!((pm_i.re - 1.0).abs() < 1e-13 && pm_i.im.abs() < 1e-13);
        }
    }

    // Zero vol-of-vol limit collapses to exact Gaussian moments (3*v^2, 15*v^3, 105*v^4).
    let bs_heston = HestonParams {
        v0: 0.04,
        kappa: 0.0,
        theta: 0.04,
        sigma_v: 0.0,
        rho: -0.7,
    };
    let t = 0.75;
    let var = 0.04 * t;
    let [m4, m6, m8] = bs_heston.central_even_moments(t);
    assert!((m4 - 3.0 * var * var).abs() < 1e-15);
    assert!((m6 - 15.0 * var.powi(3)).abs() < 1e-15);
    assert!((m8 - 105.0 * var.powi(4)).abs() < 1e-15);

    // Cross-check Bates central even moments against Fourier density integration
    // and cross-check Heston cumulants against ql_vol's independent Riccati cumulant solver.
    let h_cums = heston.log_return_cumulants_8(0.25);
    let ref_cums = ql_vol::normal_sabr::try_heston_log_return_cumulants(
        heston.v0,
        heston.kappa,
        heston.theta,
        heston.sigma_v,
        heston.rho,
        0.25,
    )
    .unwrap();
    for idx in 0..4 {
        assert!(
            (h_cums[idx] - ref_cums[idx]).abs() < 1e-14,
            "cumulant[{}]: {} vs {}",
            idx + 1,
            h_cums[idx],
            ref_cums[idx]
        );
    }

    let mild_bates = BatesParams {
        heston: HestonParams {
            v0: 0.04,
            kappa: 2.0,
            theta: 0.04,
            sigma_v: 0.35,
            rho: -0.65,
        },
        lambda: 0.65,
        mu_j: -0.04,
        sigma_j: 0.06,
    };
    let tau = 0.25;
    let c = mild_bates.log_return_cumulants_8(tau);
    let mu1 = c[0];
    let [b_m4, b_m6, b_m8] = mild_bates.central_even_moments(tau);
    let l = 2.4;
    let n_grid = 2048usize;
    let dy = 2.0 * l / n_grid as f64;
    let mut num_m4 = 0.0;
    let mut num_m6 = 0.0;
    let mut num_m8 = 0.0;
    let n_cos = 1024usize;
    let a = mu1 - l;
    let width = 2.0 * l;
    let mut ak = Vec::with_capacity(n_cos);
    for k in 0..n_cos {
        let eta = k as f64 * std::f64::consts::PI / width;
        let phi = mild_bates.char_func_unit_forward(Complex::new(eta, 0.0), tau);
        let phase = Complex::new((-eta * a).cos(), (-eta * a).sin());
        ak.push((phi * phase).re * (2.0 / width) * if k == 0 { 0.5 } else { 1.0 });
    }
    for j in 0..n_grid {
        let y = a + (j as f64 + 0.5) * dy;
        let mut fy = 0.0;
        for (k, &coeff) in ak.iter().enumerate() {
            fy += coeff * (k as f64 * std::f64::consts::PI * (y - a) / width).cos();
        }
        let yc = y - mu1;
        let yc2 = yc * yc;
        let yc4 = yc2 * yc2;
        num_m4 += fy * yc4 * dy;
        num_m6 += fy * yc4 * yc2 * dy;
        num_m8 += fy * yc4 * yc4 * dy;
    }
    assert!(
        (b_m4 - num_m4).abs() < 1e-9 * b_m4,
        "m4: {b_m4} vs {num_m4}"
    );
    assert!(
        (b_m6 - num_m6).abs() < 1e-8 * b_m6,
        "m6: {b_m6} vs {num_m6} (c={c:?})"
    );
    assert!(
        (b_m8 - num_m8).abs() < 1e-7 * b_m8,
        "m8: {b_m8} vs {num_m8}"
    );
}

#[test]
fn deterministic_variance_uses_the_actual_integral_even_on_tiny_windows() {
    type D = Dual2<1>;
    let c = D::from_value;
    let spot = D::variable(100., 0);
    let cos = CosHestonEngine::default();
    let strikes = [c(100.), c(110.), c(10_000.)];
    for (v0, theta, kappa, t, variance) in [
        (0.04, 0.04, 0., 1e-14, 4e-16),
        (1e-10, 1e-10, 1., 50., 5e-9),
        // v(0) = 0 and kappa*t = 1e-14. The average variance is
        // theta*(kappa*t/2 - (kappa*t)^2/6 + ...).
        (0., 0.04, 1e-10, 1e-4, 2e-20 * (1. - 1e-14 / 3.)),
    ] {
        let h = HestonParams {
            v0: c(v0),
            theta: c(theta),
            kappa: c(kappa),
            rho: c(-0.7),
            sigma_v: c(0.),
        };
        let jumps = BatesParams {
            heston: h,
            lambda: c(0.),
            mu_j: c(-0.1),
            sigma_j: c(0.25),
        };
        let two = DoubleHestonParams {
            factor1: h,
            factor2: HestonParams {
                v0: c(0.),
                theta: c(0.),
                ..h
            },
        };
        let t = c(t);
        for call in [true, false] {
            let strip = cos.price_strikes(&h, spot, c(0.), c(0.), t, &strikes, call);
            let contour = try_price_optimal_contour_strip(
                &h,
                spot,
                &strikes,
                c(0.),
                c(0.),
                t,
                call,
                &Default::default(),
            )
            .unwrap();
            for (i, k) in strikes.into_iter().enumerate() {
                let expected =
                    ql_vol::black76_undiscounted(spot, k, c(variance).sqrt(), c(1.), call);
                for actual in [
                    strip[i],
                    cos.price(&h, spot, k, c(0.), c(0.), t, call),
                    cos.price_bates(&jumps, spot, k, c(0.), c(0.), t, call),
                    double_heston_cos_price(spot, k, t, c(0.), c(0.), &two, 160, 12., call),
                    AnalyticHestonEngine::default()
                        .try_price(&h, spot, k, c(0.), c(0.), t, call)
                        .unwrap(),
                    contour[i],
                ] {
                    for (a, e) in [
                        (actual.val, expected.val),
                        (actual.d1[0], expected.d1[0]),
                        (actual.d2[0][0], expected.d2[0][0]),
                    ] {
                        assert!(
                            (a - e).abs() <= 1e-12 * e.abs().max(1e-8),
                            "{a} vs {e} at {t} and {k}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn short_stochastic_cos_window_resolves_the_atm_price_and_both_tails() {
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.5,
        rho: -0.8,
        sigma_v: 0.3,
    };
    let engine = CosHestonEngine::default();
    let ks = [1e4, 100., 90., 110.];
    for t in [1e-14, 1e-10, 1e-6] {
        for call in [true, false] {
            let strip = engine.price_strikes(&h, 100., 0., 0., t, &ks, call);
            for (i, k) in ks.into_iter().enumerate() {
                let expected = ql_vol::black_scholes_price(100., k, 0.2, t, 0., 0., call);
                for price in [strip[i], engine.price(&h, 100., k, 0., 0., t, call)] {
                    assert!(
                        (price - expected).abs() <= 2e-13 + expected.abs() * t,
                        "t={t} k={k}: {price} vs {expected}"
                    );
                }
            }
        }
    }
}

#[test]
fn angled_contour_preserves_the_perfect_correlation_support_bound() {
    // At rho=1 and sigma=2*kappa, log(S_T/F) = (V_T - V_0 - kappa*theta*T)/sigma.
    // The lower support 100*exp(-0.1) lies strictly above the strike.
    let c = Dual::<2>::from_value;
    let h = HestonParams {
        v0: c(0.),
        theta: c(0.04),
        kappa: c(0.5),
        sigma_v: c(1.),
        rho: c(1.),
    };
    let spot = Dual::variable(100., 0);
    let rate = Dual::variable(0., 1);
    for call in [true, false] {
        let pv = try_price_optimal_contour_strip(
            &h,
            spot,
            &[c(90.)],
            rate,
            c(0.),
            c(5.),
            call,
            &Default::default(),
        )
        .unwrap()[0];
        let expected = if call {
            spot - (-rate * 5.).exp() * 90.
        } else {
            c(0.)
        };
        assert!((pv.val - expected.val).abs() < 1e-9, "{pv:?}");
        for (v, w) in pv.d.into_iter().zip(expected.d) {
            assert!((v - w).abs() < 1e-8, "{v} vs {w}");
        }
    }
}

#[test]
fn contour_prices_strikes_on_both_sides_of_an_absorbing_cir_atom() {
    let c = Dual::<2>::from_value;
    let h = HestonParams {
        v0: c(0.04),
        theta: c(0.),
        kappa: c(0.5),
        sigma_v: c(1.),
        rho: c(1.),
    };
    let prices = try_price_optimal_contour_strip(
        &h,
        Dual::variable(100., 0),
        &[100., 90., 110., 100.].map(c),
        Dual::variable(0., 1),
        c(0.),
        c(5.),
        true,
        &Default::default(),
    )
    .unwrap();
    // log(S_T/F) = V_T - 0.04. Poisson mixture of gamma tails for V_T,
    // with an atom at zero and the share-measure tilt for the asset leg.
    for (p, (value, delta, rho)) in prices.iter().zip([
        (3.9073575720242517, 0.04249221579161573, 1.709320035686607),
        (10., 1., 450.),
        (3.8749099073709106, 0.042139354475139675, 1.6951277007152854),
    ]) {
        assert!((p.val - value).abs() < 1e-10, "{p:?}");
        assert!((p.d[0] - delta).abs() < 1e-10, "{p:?}");
        assert!((p.d[1] - rho).abs() < 1e-9, "{p:?}");
    }
    assert_eq!(prices[0].into_parts(), prices[3].into_parts());
}

#[test]
fn checked_fourier_strips_reject_invalid_variance_and_jump_inputs() {
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.5,
        rho: -0.7,
        sigma_v: 0.3,
    };
    let invalid = HestonParams { sigma_v: -0.3, ..h };
    fn check(model: &impl ComplexUnitLogCharFunc<f64>) {
        assert!(
            try_price_optimal_contour_strip(
                model,
                100.,
                &[100.],
                0.,
                0.,
                1.,
                true,
                &Default::default()
            )
            .is_err()
        );
        assert!(
            try_certified_cos_price_strip(
                model,
                100.,
                &[100.],
                0.,
                0.,
                1.,
                true,
                &Default::default()
            )
            .is_err()
        );
    }
    check(&invalid);
    check(&DoubleHestonParams {
        factor1: h,
        factor2: invalid,
    });
    check(&BatesParams {
        heston: h,
        lambda: -0.01,
        mu_j: 0.,
        sigma_j: 0.,
    });
}

#[test]
fn analytic_heston_respects_cash_scale_and_reports_nonfinite_results() {
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.5,
        rho: -0.7,
        sigma_v: 0.3,
    };
    let price = |scale, rate| {
        AnalyticHestonEngine::default().try_price(
            &h,
            100. * scale,
            110. * scale,
            rate,
            0.,
            1.,
            true,
        )
    };
    let base = price(1., 0.02).unwrap();
    for scale in [1e-220, 1e220] {
        assert!((price(scale, 0.02).unwrap() / scale - base).abs() < 1e-10);
    }
    assert!(price(1., -1000.).is_err());
}

#[test]
fn heston_family_cos_deterministic_limits_preserve_order_and_greeks() {
    type D = Dual2<3>;
    let c = D::from_value;
    let cos = CosHestonEngine::default();
    let s = D::variable(100.0, 0);
    let ks = [120., 80., 100., 120.].map(|k| D::variable(k, 1));
    for (expiry, v0, kappa, theta, lambda, rate, div) in [
        (0., 0.04, 1.5, 0.04, 0.8, 0.05, 0.01),
        (1., 0., 0., 0.04, 0., 0., 0.),
        (1., 0., 1.2, 0., 0., 0.05, 0.01),
    ] {
        let (t, r, q) = (c(expiry), D::variable(rate, 2), c(div));
        let h = HestonParams {
            v0: c(v0),
            kappa: c(kappa),
            theta: c(theta),
            sigma_v: c(0.5),
            rho: c(-0.65),
        };
        let b = BatesParams {
            heston: h,
            lambda: c(lambda),
            mu_j: c(-0.1),
            sigma_j: c(0.25),
        };
        let dh = DoubleHestonParams {
            factor1: h,
            factor2: h,
        };
        for call in [true, false] {
            let hp = cos.price_strikes(&h, s, r, q, t, &ks, call);
            let bp = cos.price_bates_strikes(&b, s, r, q, t, &ks, call);
            let dp = double_heston_cos_strip_prices(s, &ks, t, r, q, &dh, 160, 12., call);
            for (i, k) in ks.into_iter().enumerate() {
                let sign = if call { 1. } else { -1. };
                let gap = sign * (s.val * (-div * expiry).exp() - k.val * (-rate * expiry).exp());
                for value in [
                    hp[i],
                    bp[i],
                    dp[i],
                    cos.price(&h, s, k, r, q, t, call),
                    cos.price_bates(&b, s, k, r, q, t, call),
                    double_heston_cos_price(s, k, t, r, q, &dh, 160, 12., call),
                ] {
                    assert_eq!(value.val, gap.max(0.));
                    if gap != 0. {
                        let active = if gap > 0. { sign } else { 0. };
                        let dk = -active * (-rate * expiry).exp();
                        assert_eq!(
                            value.d1,
                            [active * (-div * expiry).exp(), dk, -expiry * dk * k.val]
                        );
                        assert_eq!(value.d2[1][2], -expiry * dk);
                        assert_eq!(value.d2[2][2], expiry * expiry * dk * k.val);
                    }
                }
            }
        }
    }
}

#[test]
fn absorbing_cir_ignores_dormant_inputs_but_keeps_live_initial_variance() {
    type D = Dual<1>;
    let c = D::from_value;
    let h = HestonParams {
        v0: c(0.),
        kappa: D::variable(1., 0),
        theta: c(0.),
        sigma_v: D::variable(0.3, 0),
        rho: D::variable(-0.5, 0),
    };
    let b = BatesParams {
        heston: h,
        lambda: c(0.),
        mu_j: D::variable(-0.1, 0),
        sigma_j: c(0.25),
    };
    let cos = CosHestonEngine::default();
    let (s, z, t) = (c(100.), c(0.), c(1.));
    assert!(
        cos.price(&h, s, s, c(f64::INFINITY), z, t, true)
            .val
            .is_nan()
    );
    let ks = [95., 100., 105.].map(c);
    for prices in [
        cos.price_strikes(&h, s, z, z, t, &ks, true),
        cos.price_bates_strikes(&b, s, z, z, t, &ks, true),
    ] {
        for (price, expected) in prices.iter().zip([5., 0., 0.]) {
            assert_eq!(price.val, expected);
            assert_eq!(price.d, [0.]);
        }
    }
    let variance = cos.price(
        &HestonParams {
            v0: D::variable(0., 0),
            ..h
        },
        s,
        s,
        z,
        z,
        t,
        true,
    );
    assert!(variance.all_lanes_finite() && variance.d[0] != 0.);
}

#[test]
fn bates_zero_intensity_uses_right_derivatives_at_the_atm_kink() {
    type D = Dual2<4>;
    let c = D::from_value;
    let cos = CosHestonEngine::default();
    let heston = HestonParams {
        v0: c(0.),
        kappa: c(1.),
        theta: c(0.),
        sigma_v: c(0.3),
        rho: c(-0.5),
    };
    let (s, r, q, t) = (D::variable(100., 1), D::variable(0., 3), c(0.), c(1.));
    let ks = [95., 100., 105.].map(|k| D::variable(k, 2));
    // Independent Black leg derivatives at T=1. For conditional prices C_n,
    // V' = C0' - C0 + C1 and V'' = C0'' - 2 C0' + C0 + 2 C1' - 2 C1 + C2.
    for (mu, sd, first, second) in [
        (-0.1, 0.25, 13.298502582322138, -13.016952704231976),
        (0.08, 0.12, 10.821191870491901, -16.723166314009532),
    ] {
        let b = BatesParams {
            heston,
            lambda: D::variable(0., 0),
            mu_j: c(mu),
            sigma_j: c(sd),
        };
        for call in [true, false] {
            let strip = cos.price_bates_strikes(&b, s, r, q, t, &ks, call);
            let scalar = cos.price_bates(&b, s, ks[1], r, q, t, call);
            let sign = if call { 1. } else { -1. };
            let delta = if sign * (mu + 0.5 * sd * sd) < 0. {
                sign
            } else {
                0.
            };
            for value in [scalar, strip[1]] {
                assert!(value.all_lanes_finite());
                assert_eq!(value.val, 0.);
                assert!((value.d1[0] - first).abs() < 1e-12);
                assert!((value.d2[0][0] - second).abs() < 1e-12);
                assert_eq!(value.d1[1..], [delta, -delta, 100. * delta]);
            }
            // Discounting these forwards separately moves the gap one ulp in either direction.
            let q = c(0.01);
            for r in [c(0.02), c(0.04)] {
                let f = s.val * (r.val - q.val).exp();
                let ks = [f.next_down(), f, f.next_up()].map(c);
                let strip = cos.price_bates_strikes(&b, s, r, q, t, &ks, call);
                let dq = (-q.val).exp();
                for value in [strip[1], cos.price_bates(&b, s, ks[1], r, q, t, call)] {
                    assert_eq!(value.val, 0.);
                    assert!((value.d1[0] - dq * first).abs() < 1e-12);
                    assert!((value.d2[0][0] - dq * second).abs() < 1e-12);
                    assert!((value.d1[1] - dq * delta).abs() < 1e-14);
                }
                assert!((strip[0].d1[1] - if call { dq } else { 0. }).abs() < 1e-14);
                assert!((strip[2].d1[1] - if call { 0. } else { -dq }).abs() < 1e-14);
            }
        }
    }
    let b = BatesParams {
        heston,
        lambda: D::variable(0., 0),
        mu_j: c(0.),
        sigma_j: D::variable(0., 1),
    };
    for call in [true, false] {
        let value = cos.price_bates(&b, c(100.), c(100.), q, q, t, call);
        assert!((value.d2[0][1] - 100. / std::f64::consts::TAU.sqrt()).abs() < 1e-13);
    }
}

#[test]
fn bates_zero_jump_volatility_matches_conditional_poisson_greeks() {
    type D = Dual2<2>;
    let c = D::from_value;
    let cos = CosHestonEngine::default();
    let heston = HestonParams {
        v0: c(0.),
        theta: c(0.),
        kappa: c(1.),
        sigma_v: c(0.3),
        rho: c(-0.5),
    };
    let (s, r, q, t) = (c(100.), c(0.04), c(0.01), c(1.));
    let f = s.val * (r.val - q.val).exp();
    let discounted = s.val * (-q.val).exp();
    for x in [0.01_f64, 0.3, 1., 10., 100.] {
        let b = BatesParams {
            heston,
            lambda: D::variable(x, 0),
            mu_j: c(0.),
            sigma_j: D::variable(0., 1),
        };
        let mut probability = (-x).exp();
        let (mut vega, mut mixed) = (0., 0.);
        for n in 0..300 {
            let root = (n as f64).sqrt();
            vega += probability * root;
            mixed += probability * (((n + 1) as f64).sqrt() - root);
            probability *= x / (n + 1) as f64;
        }
        let scale = discounted / std::f64::consts::TAU.sqrt();
        for call in [true, false] {
            let strip = cos.price_bates_strikes(&b, s, r, q, t, &[c(90.), c(f), c(110.)], call);
            for v in [strip[1], cos.price_bates(&b, s, c(f), r, q, t, call)] {
                assert_eq!(v.val, 0.);
                assert!((v.d1[1] - scale * vega).abs() < 1e-11);
                assert!((v.d2[0][1] - scale * mixed).abs() < 1e-12);
                assert!((v.d2[1][1] - discounted * x * (-x).exp() * 0.5).abs() < 1e-12);
            }
            for v in [strip[0], strip[2]] {
                assert_eq!(v.d1, [0.; 2]);
                assert_eq!(v.d2, [[0.; 2]; 2]);
            }
        }
    }
}

#[test]
fn zero_strikes_preserve_cos_strip_prices_and_right_derivatives() {
    type D = Dual2<4>;
    let c = D::from_value;
    let cos = CosHestonEngine::default();
    let h = HestonParams {
        v0: c(0.04),
        kappa: c(1.2),
        theta: c(0.04),
        sigma_v: c(0.3),
        rho: c(-0.5),
    };
    let b = BatesParams {
        heston: h,
        lambda: c(0.3),
        mu_j: c(-0.1),
        sigma_j: c(0.25),
    };
    let dh = DoubleHestonParams {
        factor1: h,
        factor2: h,
    };
    let s = D::variable(100., 0);
    let k = D::variable(0., 1);
    let (r, q, t) = (D::variable(0.05, 2), D::variable(0.01, 3), c(1.5));
    let check = |x: D, expected: D| {
        assert_eq!(x.val, expected.val);
        assert_eq!(x.d1, expected.d1);
        assert_eq!(x.d2, expected.d2);
    };
    for call in [true, false] {
        let expected = if call {
            s * (-q * t).exp() - k * (-r * t).exp()
        } else {
            c(0.)
        };
        check(cos.price(&h, s, k, r, q, t, call), expected);
        check(cos.price_bates(&b, s, k, r, q, t, call), expected);
        let boundary = BatesParams {
            heston: HestonParams {
                v0: c(0.),
                theta: c(0.),
                ..h
            },
            lambda: D::variable(0., 2),
            ..b
        };
        check(cos.price_bates(&boundary, s, k, r, q, t, call), expected);
        check(
            double_heston_cos_price(s, k, t, r, q, &dh, 160, 12., call),
            expected,
        );
        let prices = |ks: &[D]| {
            [
                cos.price_strikes(&h, s, r, q, t, ks, call),
                cos.price_bates_strikes(&b, s, r, q, t, ks, call),
                double_heston_cos_strip_prices(s, ks, t, r, q, &dh, 160, 12., call),
            ]
        };
        let plain = prices(&[c(105.), c(95.)]);
        let tiny = [1e-4, f64::from_bits(1)].map(|v| D::variable(v, 1));
        let mixed = prices(&[k, c(105.), k, c(95.), tiny[0], tiny[1]]);
        for (original, with_zeros) in plain.iter().zip(mixed) {
            check(with_zeros[0], expected);
            check(with_zeros[1], original[0]);
            check(with_zeros[2], expected);
            check(with_zeros[3], original[1]);
            for (&value, strike) in with_zeros[4..].iter().zip(tiny) {
                let parity = s * (-q * t).exp() - strike * (-r * t).exp();
                check(value, if call { parity } else { c(0.) });
            }
        }
        for strike in tiny {
            let parity = s * (-q * t).exp() - strike * (-r * t).exp();
            check(
                cos.price(&h, s, strike, r, q, t, call),
                if call { parity } else { c(0.) },
            );
        }
        for price in prices(&[k, k]).into_iter().flatten() {
            check(price, expected);
        }
        // A single remaining strike must use exactly the standalone term count.
        let (r, t, far) = (c(0.04), c(0.25), c(300.));
        let strip = cos.price_strikes(&h, s, r, q, t, &[tiny[0], far], call);
        check(strip[1], cos.price(&h, s, far, r, q, t, call));
    }
}

#[test]
fn checked_strips_handle_extreme_log_moneyness_and_unrepresentable_grids() {
    let p = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.5,
        sigma_v: 0.3,
        rho: -0.7,
    };
    let contour = |strike, rate, config| {
        try_price_optimal_contour_strip(&p, 103., &[strike], rate, 0., 1., true, &config)
    };
    let tiny = contour(f64::from_bits(1), 0.02, Default::default()).unwrap();
    assert!((tiny[0] - 103.).abs() < 1e-12);
    for config in [
        OptimalContourConfig {
            alpha_override: Some(f64::NAN),
            ..Default::default()
        },
        OptimalContourConfig {
            tan_gamma_override: Some(f64::INFINITY),
            ..Default::default()
        },
        OptimalContourConfig {
            t_max: f64::MAX,
            t_min: -f64::MAX,
            ..Default::default()
        },
    ] {
        assert!(contour(100., 0.02, config).is_err());
    }
    let certified = |rate, config| {
        try_certified_cos_price_strip(&p, 103., &[100.], rate, 0., 1., true, &config)
    };
    for rate in [-1000., 1000.] {
        assert!(contour(100., rate, Default::default()).is_err());
        assert!(certified(rate, Default::default()).is_err());
    }
    assert!(
        certified(
            0.02,
            CertifiedCosConfig {
                smoothness_order_s: usize::MAX,
                ..Default::default()
            }
        )
        .is_err()
    );
}

#[test]
fn rejected_strip_grids_leave_no_trial_operations_on_the_tape() {
    use ql_ad::TapeVar;
    let guard = TapeScope::guard_with_hessian();
    let spot = TapeScope::with_active(|t| t.input(103.));
    let c = TapeVar::from_f64;
    let p = HestonParams {
        v0: c(0.04),
        theta: c(0.04),
        kappa: c(1.5),
        sigma_v: c(0.3),
        rho: c(-0.7),
    };
    let before = TapeScope::with_active(|t| t.len());
    let config = CertifiedCosConfig {
        max_terms: 2,
        ..Default::default()
    };
    assert!(matches!(
        try_certified_cos_price_strip(&p, spot, &[c(100.)], c(0.02), c(0.), c(1.), true, &config),
        Err(ModelsError::CertifiedBoundExceeded { .. })
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        try_price_optimal_contour_strip(
            &p,
            spot,
            &[c(100.)],
            c(1000.),
            c(0.),
            c(1.),
            true,
            &Default::default(),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let _ = guard.stop();
}

#[test]
fn extreme_short_maturity_high_sigma_v_contour_and_certified_cos_parity() {
    let spot = 100.0;
    let rate = 0.035;
    let div = 0.012;
    // Extreme short maturity (~2 trading days) and severe Feller-violating high vol-of-vol.
    let expiry = 0.008;
    let strikes = [92.0, 96.0, 99.0, 100.0, 101.0, 104.0, 108.0];

    let heston = HestonParams {
        v0: 0.09,
        kappa: 1.5,
        theta: 0.09,
        sigma_v: 2.1,
        rho: -0.88,
    };
    let double_heston = DoubleHestonParams {
        factor1: HestonParams {
            v0: 0.05,
            kappa: 8.0,
            theta: 0.04,
            sigma_v: 2.2,
            rho: -0.85,
        },
        factor2: HestonParams {
            v0: 0.04,
            kappa: 1.2,
            theta: 0.05,
            sigma_v: 1.4,
            rho: -0.60,
        },
    };
    let bates = BatesParams {
        heston,
        lambda: 0.8,
        mu_j: -0.06,
        sigma_j: 0.10,
    };

    let contour_cfg = OptimalContourConfig::default();
    let cos_cfg = CertifiedCosConfig {
        eps_trunc: 5e-8,
        eps_series: 5e-8,
        moment_order: 8,
        smoothness_order_s: 12,
        max_terms: 8192,
    };
    let cert_eps = cos_cfg.eps_trunc + cos_cfg.eps_series;

    for is_call in [true, false] {
        // 1. Heston
        let c_h = price_optimal_contour_strip(
            &heston,
            spot,
            &strikes,
            rate,
            div,
            expiry,
            is_call,
            &contour_cfg,
        );
        let (cos_h, diag_h) = try_certified_cos_price_strip(
            &heston, spot, &strikes, rate, div, expiry, is_call, &cos_cfg,
        )
        .expect("certified COS Heston should succeed");
        assert!(diag_h.certified_trunc_error + diag_h.certified_series_error <= cert_eps * 1.001);
        for (j, &k) in strikes.iter().enumerate() {
            let diff = (c_h[j] - cos_h[j]).abs();
            assert!(
                diff <= cert_eps,
                "Heston is_call={is_call} K={k}: contour={} cos={} diff={diff:.3e}",
                c_h[j],
                cos_h[j]
            );
        }

        // 2. Double Heston
        let c_dh = price_optimal_contour_strip(
            &double_heston,
            spot,
            &strikes,
            rate,
            div,
            expiry,
            is_call,
            &contour_cfg,
        );
        let (cos_dh, diag_dh) = try_certified_cos_price_strip(
            &double_heston,
            spot,
            &strikes,
            rate,
            div,
            expiry,
            is_call,
            &cos_cfg,
        )
        .expect("certified COS Double-Heston should succeed");
        assert!(diag_dh.certified_trunc_error + diag_dh.certified_series_error <= cert_eps * 1.001);
        for (j, &k) in strikes.iter().enumerate() {
            let diff = (c_dh[j] - cos_dh[j]).abs();
            assert!(
                diff <= cert_eps,
                "DoubleHeston is_call={is_call} K={k}: contour={} cos={} diff={diff:.3e}",
                c_dh[j],
                cos_dh[j]
            );
        }

        // 3. Bates
        let c_b = price_optimal_contour_strip(
            &bates,
            spot,
            &strikes,
            rate,
            div,
            expiry,
            is_call,
            &contour_cfg,
        );
        let (cos_b, _) = try_certified_cos_price_strip(
            &bates, spot, &strikes, rate, div, expiry, is_call, &cos_cfg,
        )
        .expect("certified COS Bates should succeed");
        for (j, &k) in strikes.iter().enumerate() {
            let diff = (c_b[j] - cos_b[j]).abs();
            assert!(
                diff <= cert_eps,
                "Bates is_call={is_call} K={k}: contour={} cos={} diff={diff:.3e}",
                c_b[j],
                cos_b[j]
            );
        }
    }

    // Also test one-sided angled contour (`k_min > 0` and `k_max < 0`) and near-boundary `|z - a| < 1e-8`.
    let otm_calls = [102.0, 105.0, 109.0];
    let angled = price_optimal_contour_strip(
        &heston,
        spot,
        &otm_calls,
        rate,
        div,
        expiry,
        true,
        &contour_cfg,
    );
    let flat_contour = price_optimal_contour_strip(
        &heston,
        spot,
        &otm_calls,
        rate,
        div,
        expiry,
        true,
        &OptimalContourConfig {
            tan_gamma_override: Some(0.0),
            ..contour_cfg
        },
    );
    for (&a_p, &f_p) in angled.iter().zip(flat_contour.iter()) {
        assert!((a_p - f_p).abs() < 1e-12);
    }

    let (_, diag_ref) =
        try_certified_cos_price_strip(&heston, spot, &[100.0], rate, div, expiry, false, &cos_cfg)
            .unwrap();
    let fwd = spot * ((rate - div) * expiry).exp();
    let k_near_a = fwd * (diag_ref.a + 1e-9).exp();
    let (near_put, _) = try_certified_cos_price_strip(
        &heston,
        spot,
        &[k_near_a],
        rate,
        div,
        expiry,
        false,
        &cos_cfg,
    )
    .unwrap();
    assert!(near_put[0].is_finite() && near_put[0].abs() < 1e-10);

    // Exceeding `max_terms` must return `Err(ModelsError::CertifiedBoundExceeded { .. })`.
    let tight_cap = CertifiedCosConfig {
        max_terms: 8,
        ..cos_cfg
    };
    let err =
        try_certified_cos_price_strip(&heston, spot, &strikes, rate, div, expiry, true, &tight_cap)
            .unwrap_err();
    assert!(matches!(err, ModelsError::CertifiedBoundExceeded { .. }));
    assert!(!err.to_string().is_empty());
}

#[test]
fn double_heston_aes_counts_each_requested_path_once() {
    let factor = HestonParams {
        v0: 0.02,
        theta: 0.02,
        kappa: 1.0,
        sigma_v: 0.0,
        rho: 0.0,
    };
    let params = DoubleHestonParams {
        factor1: factor,
        factor2: factor,
    };
    let price = |model, steps, paths, call| {
        try_simulate_double_heston_aes(model, 100., &[100.], 0.03, 0.01, 1., call, steps, paths, 42)
    };
    let mut correlated = params;
    correlated.factor1.rho = -1.;
    correlated.factor2.rho = 1.;
    correlated.factor2.sigma_v = 1e-12;
    // At constant total variance 0.04, carry exactly offsets the log drift.
    let rng = ql_math::PhiloxRng::new(42);
    let spots = [0, 1, 2]
        .map(|i| 0.2 * rng.normal4(i, 0)[0])
        .map(|z| [100. * z.exp(), 100. * (-z).exp()]);
    for n in 2..=6 {
        let paths = &spots.as_flattened()[..n];
        for call in [true, false] {
            let result = price(&params, 1, n, call).unwrap();
            assert_eq!(price(&correlated, 1, n, call).unwrap(), result);
            assert!((result.forward - 100. * 0.02_f64.exp()).abs() < 1e-12);
            let sign = if call { 1. } else { -1. };
            let payoffs: Vec<_> = paths
                .iter()
                .map(|s| (-0.03_f64).exp() * (sign * (s - 100.)).max(0.))
                .collect();
            let mean = |v: &[f64]| v.iter().sum::<f64>() / n as f64;
            assert!((result.terminal_spot_mean - mean(paths)).abs() < 1e-12);
            assert!((result.prices[0] - mean(&payoffs)).abs() < 1e-12);
            assert!(result.std_errors[0].is_finite());
            if let [a, b, c, d, _] = payoffs[..] {
                let pair_variance = ((a + b) - (c + d)).powi(2) / 8.0;
                let half_diff_sq = ((a - b).powi(2) + (c - d).powi(2)) / 8.0;
                let se = (9.0 * pair_variance + half_diff_sq).sqrt() / 5.0;
                assert!((result.std_errors[0] - se).abs() < 1e-12);
            }
        }
    }
    for (steps, paths) in [(1, 1), (1, usize::MAX), (usize::MAX, 2)] {
        assert!(matches!(
            price(&params, steps, paths, true),
            Err(ModelsError::InvalidInput(_))
        ));
    }
}

#[test]
fn double_heston_aes_integrates_the_deterministic_factor_on_each_step() {
    let factor = HestonParams {
        v0: 0.25_f64,
        theta: 0.01,
        kappa: 4.,
        sigma_v: 0.,
        rho: 1.,
    };
    let model = DoubleHestonParams {
        factor1: factor,
        factor2: HestonParams {
            v0: 0.,
            theta: 0.,
            ..factor
        },
    };
    // Both signs of one Philox innovation under the exact time-dependent Black law.
    let iv = 0.01 * 2. + (0.25 - 0.01) * (1. - (-8_f64).exp()) / 4.;
    let z = ql_math::PhiloxRng::new(42).normal4(0, 0)[0];
    let spots = [z, -z].map(|u| 100. * (iv.sqrt() * u - 0.5 * iv).exp());
    let result = simulate_double_heston_aes(&model, 100., &[100.], 0., 0., 2., true, 1, 2, 42);
    assert!((result.terminal_spot_mean - 0.5 * (spots[0] + spots[1])).abs() < 1e-12);
    let call = spots.map(|s| (s - 100.).max(0.));
    assert!((result.prices[0] - 0.5 * (call[0] + call[1])).abs() < 1e-12);
}

#[test]
fn double_heston_aes_centered_correction_is_stable_at_small_vol_of_vol() {
    let zero = HestonParams {
        v0: 0.,
        kappa: 0.,
        theta: 0.,
        sigma_v: 0.,
        rho: 0.,
    };
    for (kappa, sigma_v) in [(1.5, 1e-10), (0., 1.1e-12)] {
        let model = DoubleHestonParams {
            factor1: HestonParams {
                v0: 0.04,
                theta: 0.04,
                kappa,
                sigma_v,
                rho: -0.6,
            },
            factor2: zero,
        };
        let result =
            try_simulate_double_heston_aes(&model, 100., &[100.], 0., 0., 1., true, 4, 12_000, 42)
                .unwrap();
        let black = ql_vol::black76_undiscounted(100., 100., 0.2, 1., true);
        assert!(
            (result.terminal_spot_mean - 100.).abs() < 0.65,
            "{result:?}"
        );
        assert!(
            (result.prices[0] - black).abs() < 4. * result.std_errors[0],
            "{result:?}"
        );
    }
}

#[test]
fn double_heston_aes_requires_a_finite_conditional_spot_moment() {
    let factor = HestonParams {
        v0: 0.04,
        theta: 0.,
        kappa: 2.,
        sigma_v: 1.3,
        rho: 1.,
    };
    let price = |sigma_v| {
        let model = DoubleHestonParams {
            factor1: HestonParams { sigma_v, ..factor },
            factor2: HestonParams {
                v0: 0.,
                sigma_v: 0.,
                ..factor
            },
        };
        try_simulate_double_heston_aes(&model, 100., &[100.], 0., 0., 3., true, 1, 2, 42)
    };
    // The chosen pair samples the atom at zero of the zero-degree chi-square.
    let initial = 0.04 * (-6_f64).exp();
    let c = 1.3_f64.powi(2) * (1. - (-6_f64).exp()) / 8.;
    let a = 4. / 1.3 - 0.75;
    assert!(ql_math::PhiloxRng::new(42).uniform4(0, 0)[0] < (-initial / (2. * c)).exp());
    let expected = 100. * (-a * initial / (1. - 2. * a * c)).exp();
    assert!((price(1.3).unwrap().terminal_spot_mean - expected).abs() < 1e-12);
    assert!(matches!(price(2.), Err(ModelsError::InvalidInput(_))));
}

#[test]
fn double_heston_aes_mc_matches_optimal_contour_strip_within_standard_error() {
    // Factor 1 violates Feller (df = 4*1.5*0.03 / 0.8^2 = 0.28125 <= 1 -> Poisson-Gamma branch);
    // Factor 2 satisfies df > 1 (df = 4*3.0*0.04 / 0.35^2 = 3.918 > 1 -> Normal-Gamma branch).
    let params = DoubleHestonParams {
        factor1: HestonParams {
            v0: 0.035,
            kappa: 1.5,
            theta: 0.03,
            sigma_v: 0.80,
            rho: -0.75,
        },
        factor2: HestonParams {
            v0: 0.025,
            kappa: 3.0,
            theta: 0.04,
            sigma_v: 0.35,
            rho: -0.45,
        },
    };
    let spot = 100.0;
    let rate = 0.03;
    let div = 0.01;
    let expiry = 0.5;
    let strikes = [85.0, 95.0, 100.0, 105.0, 115.0];

    let exact_calls = price_optimal_contour_strip(
        &params,
        spot,
        &strikes,
        rate,
        div,
        expiry,
        true,
        &OptimalContourConfig::default(),
    );
    let aes = simulate_double_heston_aes(
        &params, spot, &strikes, rate, div, expiry, true, 24, 24_000, 2026_1124,
    );

    assert!(
        (aes.terminal_spot_mean - aes.forward).abs() < 0.35,
        "terminal_spot_mean={} vs forward={}",
        aes.terminal_spot_mean,
        aes.forward
    );
    for (j, &k) in strikes.iter().enumerate() {
        let diff = (aes.prices[j] - exact_calls[j]).abs();
        let bound = (3.5 * aes.std_errors[j]).max(0.04);
        assert!(
            diff <= bound,
            "AES K={k}: mc={} exact={} se={} diff={diff}",
            aes.prices[j],
            exact_calls[j],
            aes.std_errors[j]
        );
    }
}

#[test]
fn dual2_and_tape_greeks_delta_gamma_vega_vanna_volga_match_central_fd_below_1e_9() {
    let spot0 = 100.0;
    let vol0 = 0.22; // v0 = vol0^2 so d/d(vol0) gives exact Vega, Vanna, Volga!
    let rate = 0.025;
    let div = 0.01;
    let expiry = 0.4;
    let strikes = [92.0, 100.0, 108.0];
    let contour_cfg = OptimalContourConfig::default();
    let cos_cfg = CertifiedCosConfig::default();

    // Pure `f64` Kahan-compensated fixed-window (`[-4.5, 4.5]`, `N = 1536`) forward-centered COS
    // oracle: drives both tail (`< 1e-18`) and series (`< 1e-21`) errors below machine epsilon
    // while preserving 1-ULP (`~4e-16`) summation accuracy for 2nd-order central FD (`< 1e-9`).
    let eval_heston_oracle = |s: f64, sig0: f64, idx: usize| -> f64 {
        let p = HestonParams {
            v0: sig0 * sig0,
            kappa: 2.1,
            theta: 0.045,
            sigma_v: 0.65,
            rho: -0.72,
        };
        let a = -4.5_f64;
        let b = 4.5_f64;
        let width = b - a;
        let n_terms = 1536usize;
        let fwd = s * ((rate - div) * expiry).exp();
        let df = (-rate * expiry).exp();
        let strike = strikes[idx];
        let z = (strike / fwd).ln();
        let d = z - a;
        let e_a = a.exp();
        let e_z = z.exp();
        let mut sum = 0.0_f64;
        let mut comp = 0.0_f64;
        for k in 0..n_terms {
            let eta = k as f64 * std::f64::consts::PI / width;
            let phi = p.char_func_unit_forward(Complex::new(eta, 0.0), expiry);
            let phase = Complex::new((-eta * a).cos(), (-eta * a).sin());
            let ak = (phi * phase).re * (2.0 / width) * if k == 0 { 0.5 } else { 1.0 };
            let vk = if k == 0 {
                e_z * d - (e_z - e_a)
            } else {
                let theta = eta * d;
                let psi = theta.sin() / eta;
                let chi = (e_z * (theta.cos() + eta * theta.sin()) - e_a) / (1.0 + eta * eta);
                e_z * psi - chi
            };
            let y_term = (ak * vk) - comp;
            let t_sum = sum + y_term;
            comp = (t_sum - sum) - y_term;
            sum = t_sum;
        }
        let put = df * fwd * sum;
        put + df * (fwd - strike)
    };

    type D2 = Dual2<2>;
    let s_d2 = D2::variable(spot0, 0);
    let vol_d2 = D2::variable(vol0, 1);
    let p_d2 = HestonParams {
        v0: vol_d2 * vol_d2,
        kappa: D2::from_value(2.1),
        theta: D2::from_value(0.045),
        sigma_v: D2::from_value(0.65),
        rho: D2::from_value(-0.72),
    };
    let strikes_d2 = strikes.map(D2::from_value);
    let prices_contour_d2 = price_optimal_contour_strip(
        &p_d2,
        s_d2,
        &strikes_d2,
        D2::from_value(rate),
        D2::from_value(div),
        D2::from_value(expiry),
        true,
        &contour_cfg,
    );
    let (prices_cos_d2, _) = try_certified_cos_price_strip(
        &p_d2,
        s_d2,
        &strikes_d2,
        D2::from_value(rate),
        D2::from_value(div),
        D2::from_value(expiry),
        true,
        &cos_cfg,
    )
    .unwrap();

    // Verify reverse-mode `TapeVar` Hessian matches `Dual2` identically.
    let guard = TapeScope::guard_with_hessian();
    let (s_tv, vol_tv) = TapeScope::with_active(|t| (t.input(spot0), t.input(vol0)));
    let p_tv = HestonParams {
        v0: vol_tv * vol_tv,
        kappa: ql_ad::TapeVar::from_f64(2.1),
        theta: ql_ad::TapeVar::from_f64(0.045),
        sigma_v: ql_ad::TapeVar::from_f64(0.65),
        rho: ql_ad::TapeVar::from_f64(-0.72),
    };
    let strikes_tv = strikes.map(ql_ad::TapeVar::from_f64);
    let prices_tv = price_optimal_contour_strip(
        &p_tv,
        s_tv,
        &strikes_tv,
        ql_ad::TapeVar::from_f64(rate),
        ql_ad::TapeVar::from_f64(div),
        ql_ad::TapeVar::from_f64(expiry),
        true,
        &contour_cfg,
    );
    let tape = guard.stop().unwrap();

    for idx in 0..strikes.len() {
        let (grad_fd, hess_fd) = central_fd_4th_order_2d(
            |s, v| eval_heston_oracle(s, v, idx),
            spot0,
            vol0,
            1e-2,
            3e-4,
            1e-1,
            5e-3,
            3e-2,
            6e-4,
        );
        let c_jet = prices_contour_d2[idx];
        let cos_jet = prices_cos_d2[idx];

        // Delta, Vega
        assert!(
            (c_jet.d1[0] - grad_fd[0]).abs() < 1e-10,
            "Delta idx={idx}: ad={} fd={}",
            c_jet.d1[0],
            grad_fd[0]
        );
        assert!(
            (c_jet.d1[1] - grad_fd[1]).abs() < 1e-9,
            "Vega idx={idx}: ad={} fd={}",
            c_jet.d1[1],
            grad_fd[1]
        );
        // Gamma, Vanna, Volga
        assert!(
            (c_jet.d2[0][0] - hess_fd[0][0]).abs() < 1e-10,
            "Gamma idx={idx}: ad={} fd={}",
            c_jet.d2[0][0],
            hess_fd[0][0]
        );
        assert!(
            (c_jet.d2[0][1] - hess_fd[0][1]).abs() < 1e-9,
            "Vanna idx={idx}: ad={} fd={}",
            c_jet.d2[0][1],
            hess_fd[0][1]
        );
        let (val_t, grad_t, hess_t) = tape.value_grad_and_hessian(&prices_tv[idx], &[s_tv, vol_tv]);
        assert!(
            (c_jet.d2[1][1] - hess_fd[1][1]).abs() < 1e-9,
            "Volga idx={idx}: c_ad={} cos_ad={} tape={} fd={}",
            c_jet.d2[1][1],
            cos_jet.d2[1][1],
            hess_t[1][1],
            hess_fd[1][1]
        );

        // Certified COS Dual2 Greeks agree with optimal contour Dual2 Greeks as well.
        assert!((cos_jet.d1[0] - grad_fd[0]).abs() < 1e-9);
        assert!((cos_jet.d1[1] - grad_fd[1]).abs() < 1e-9);
        assert!((cos_jet.d2[0][0] - hess_fd[0][0]).abs() < 1e-9);
        assert!((cos_jet.d2[0][1] - hess_fd[0][1]).abs() < 1e-9);
        assert!((cos_jet.d2[1][1] - hess_fd[1][1]).abs() < 1e-9);

        assert!((val_t - c_jet.val).abs() < 1e-13);
        assert!((grad_t[0] - c_jet.d1[0]).abs() < 1e-12);
        assert!((grad_t[1] - c_jet.d1[1]).abs() < 1e-12);
        assert!((hess_t[0][1] - c_jet.d2[0][1]).abs() < 1e-11);
        assert!((hess_t[1][1] - c_jet.d2[1][1]).abs() < 1e-11);
    }

    // Also verify Bates Dual2 vol-of-vol & jump-vol Greeks vs central FD (< 1e-9).
    let sig_v0 = 0.55;
    let sig_j0 = 0.12;
    let eval_bates = |sv: f64, sj: f64| -> f64 {
        let b = BatesParams {
            heston: HestonParams {
                v0: 0.04,
                kappa: 1.9,
                theta: 0.04,
                sigma_v: sv,
                rho: -0.68,
            },
            lambda: 0.5,
            mu_j: -0.05,
            sigma_j: sj,
        };
        price_optimal_contour_strip(&b, spot0, &[100.0], rate, div, expiry, true, &contour_cfg)[0]
    };
    let b_d2 = BatesParams {
        heston: HestonParams {
            v0: D2::from_value(0.04),
            kappa: D2::from_value(1.9),
            theta: D2::from_value(0.04),
            sigma_v: D2::variable(sig_v0, 0),
            rho: D2::from_value(-0.68),
        },
        lambda: D2::from_value(0.5),
        mu_j: D2::from_value(-0.05),
        sigma_j: D2::variable(sig_j0, 1),
    };
    let b_jet = price_optimal_contour_strip(
        &b_d2,
        D2::from_value(spot0),
        &[D2::from_value(100.0)],
        D2::from_value(rate),
        D2::from_value(div),
        D2::from_value(expiry),
        true,
        &contour_cfg,
    )[0];
    let (b_grad, b_hess) = central_fd_4th_order_2d(
        eval_bates, sig_v0, sig_j0, 3e-4, 3e-4, 4e-3, 4e-3, 1e-3, 1e-3,
    );
    assert!((b_jet.d1[0] - b_grad[0]).abs() < 1e-10);
    assert!((b_jet.d1[1] - b_grad[1]).abs() < 1e-10);
    assert!((b_jet.d2[0][0] - b_hess[0][0]).abs() < 1e-9);
    assert!((b_jet.d2[0][1] - b_hess[0][1]).abs() < 1e-9);
    assert!((b_jet.d2[1][1] - b_hess[1][1]).abs() < 1e-9);
}

#[test]
fn pdv_4f_martingale_jensen_concavity_ode_closure_and_hessian_continuity_across_r1_zero() {
    let params = FourFactorPdvParams {
        beta0: 0.04,
        beta1: -0.11,
        beta2: 0.55,
        beta12: 0.18,
        lambda10: 48.0,
        lambda11: 9.0,
        theta1: 0.35,
        lambda20: 32.0,
        lambda21: 4.5,
        theta2: 0.45,
    };

    // Constant squared-return history initializes R_{2,0} == R_{2,1} == r^2 / dt identically.
    let dt = 1.0 / 252.0;
    let daily_ret = (0.04_f64 * dt).sqrt();
    let hist = [
        daily_ret, -daily_ret, daily_ret, -daily_ret, daily_ret, -daily_ret,
    ];
    let st_init = init_pdv_state_from_returns(&params, &hist, dt);
    assert!((st_init.r20 - 0.04).abs() < 1e-14);
    assert!((st_init.r21 - 0.04).abs() < 1e-14);

    let cfg = PdvPricingConfig {
        n_steps: 24,
        vix_steps: 6,
        n_paths: 2048,
        mollifier_delta: 0.02,
        ..PdvPricingConfig::default()
    };
    let report = price_pdv_spx_vix_joint(
        &params,
        &st_init,
        100.0,
        0.04,
        0.015,
        0.25,
        &[(95.0, false), (100.0, true), (105.0, true)],
        &[(0.18, true), (0.22, true)],
        &cfg,
    );

    // 1. Martingale conservation (both controlled and raw MC forward).
    assert!((report.spx_controlled_spot_mean - report.spx_forward).abs() < 1e-12);
    assert!(
        (report.spx_raw_spot_mean - report.spx_forward).abs() / report.spx_forward < 0.01,
        "raw={} vs fwd={}",
        report.spx_raw_spot_mean,
        report.spx_forward
    );

    // 2. Strict Jensen concavity: E[VIX_T] < sqrt(E[VIX_T^2]) under stochastic volatility.
    assert!(
        report.vix_future < report.vix_variance_swap_strike - 1e-4,
        "Jensen concavity violated: vix_future={} var_swap={}",
        report.vix_future,
        report.vix_variance_swap_strike
    );

    // 3. Exact linear-ODE analytical closure when beta12 == 0: changing `vix_steps` does not
    // perturb VIX prices at all when `beta12 == 0` because `delta_Y == 0` identically.
    let mut p_zero_b12 = params;
    p_zero_b12.beta12 = 0.0;
    let rep_a = price_pdv_spx_vix_joint(
        &p_zero_b12,
        &st_init,
        100.0,
        0.04,
        0.015,
        0.25,
        &[(100.0, true)],
        &[(0.20, true)],
        &PdvPricingConfig {
            vix_steps: 2,
            ..cfg
        },
    );
    let rep_b = price_pdv_spx_vix_joint(
        &p_zero_b12,
        &st_init,
        100.0,
        0.04,
        0.015,
        0.25,
        &[(100.0, true)],
        &[(0.20, true)],
        &PdvPricingConfig {
            vix_steps: 12,
            ..cfg
        },
    );
    assert!((rep_a.vix_future - rep_b.vix_future).abs() < 1e-15);
    assert!((rep_a.vix_prices[0] - rep_b.vix_prices[0]).abs() < 1e-15);

    // 4. Dual2 Hessian continuity across R_1 = 0 (where unmollified (R_1)_+^2 jumps in 2nd deriv!).
    type D2 = Dual2<2>;
    let eval_at_r1 = |r1_shift: f64| -> PdvJointSpxVixReport<D2> {
        let p_d2 = FourFactorPdvParams {
            beta0: D2::from_value(params.beta0),
            beta1: D2::from_value(params.beta1),
            beta2: D2::from_value(params.beta2),
            beta12: D2::variable(params.beta12, 1),
            lambda10: D2::from_value(params.lambda10),
            lambda11: D2::from_value(params.lambda11),
            theta1: D2::from_value(params.theta1),
            lambda20: D2::from_value(params.lambda20),
            lambda21: D2::from_value(params.lambda21),
            theta2: D2::from_value(params.theta2),
        };
        let r_var = D2::variable(r1_shift, 0);
        let st_d2 = FourFactorPdvState {
            r10: r_var,
            r11: r_var,
            r20: D2::from_value(0.04),
            r21: D2::from_value(0.04),
        };
        price_pdv_spx_vix_joint(
            &p_d2,
            &st_d2,
            D2::from_value(100.0),
            D2::from_value(0.04),
            D2::from_value(0.015),
            D2::from_value(0.15),
            &[(D2::from_value(100.0), true)],
            &[(D2::from_value(0.20), true)],
            &PdvPricingConfig {
                n_steps: 12,
                vix_steps: 4,
                n_paths: 256,
                mollifier_delta: 0.05,
                payoff_eps: 2.5e-2,
                l2_ridge: 1e-2,
                ..cfg
            },
        )
    };

    let left = eval_at_r1(-1e-6);
    let zero = eval_at_r1(0.0);
    let right = eval_at_r1(1e-6);

    for (l_jet, z_jet, r_jet) in [
        (
            left.instantaneous_vol_t0,
            zero.instantaneous_vol_t0,
            right.instantaneous_vol_t0,
        ),
        (left.spx_prices[0], zero.spx_prices[0], right.spx_prices[0]),
        (left.vix_future, zero.vix_future, right.vix_future),
        (left.vix_prices[0], zero.vix_prices[0], right.vix_prices[0]),
    ] {
        assert!(z_jet.all_lanes_finite());
        for a in 0..2 {
            for b in 0..2 {
                let scale = z_jet.d2[a][b].abs().max(1.0);
                assert!((l_jet.d2[a][b] - z_jet.d2[a][b]).abs() < 1e-3 * scale);
                assert!((r_jet.d2[a][b] - z_jet.d2[a][b]).abs() < 1e-3 * scale);
            }
        }
    }

    // Also verify Dual2 at R_1 = 0 matches central FD.
    let eval_f64 = |r1_s: f64, b12: f64| -> f64 {
        let mut p = params;
        p.beta12 = b12;
        let st = FourFactorPdvState {
            r10: r1_s,
            r11: r1_s,
            r20: 0.04,
            r21: 0.04,
        };
        price_pdv_spx_vix_joint(
            &p,
            &st,
            100.0,
            0.04,
            0.015,
            0.15,
            &[(100.0, true)],
            &[(0.20, true)],
            &PdvPricingConfig {
                n_steps: 12,
                vix_steps: 4,
                n_paths: 256,
                mollifier_delta: 0.05,
                payoff_eps: 2.5e-2,
                l2_ridge: 1e-2,
                ..cfg
            },
        )
        .vix_prices[0]
    };
    // The skew coefficient has much higher curvature than initial trend.
    // Use a wider trend bump in the mixed stencil to limit roundoff, and
    // check the same entry by differencing adjacent skew sensitivities.
    let mixed = (right.vix_prices[0].d1[1] - left.vix_prices[0].d1[1]) / 2e-6;
    assert!((mixed - zero.vix_prices[0].d2[0][1]).abs() < 1e-8);
    let (g_fd, h_fd) = central_fd_4th_order_2d(
        eval_f64,
        0.,
        params.beta12,
        1e-5,
        1e-5,
        5e-4,
        5e-4,
        1.5e-3,
        2e-5,
    );
    assert!(
        (zero.vix_prices[0].d1[0] - g_fd[0]).abs() < 1e-9,
        "d1[0]: ad={} fd={}",
        zero.vix_prices[0].d1[0],
        g_fd[0]
    );
    assert!(
        (zero.vix_prices[0].d1[1] - g_fd[1]).abs() < 1e-9,
        "d1[1]: ad={} fd={}",
        zero.vix_prices[0].d1[1],
        g_fd[1]
    );
    assert!(
        (zero.vix_prices[0].d2[0][0] - h_fd[0][0]).abs() < 1e-8,
        "d2[0][0]: ad={} fd={}",
        zero.vix_prices[0].d2[0][0],
        h_fd[0][0]
    );
    assert!(
        (zero.vix_prices[0].d2[0][1] - h_fd[0][1]).abs() < 1e-8,
        "d2[0][1]: ad={} fd={}",
        zero.vix_prices[0].d2[0][1],
        h_fd[0][1]
    );
}

fn pdv_calibration_inputs() -> (FourFactorPdvParams, FourFactorPdvState) {
    let true_params = FourFactorPdvParams {
        beta0: 0.045,
        beta1: -0.09,
        beta2: 0.52,
        beta12: 0.16,
        lambda10: 42.0,
        lambda11: 8.5,
        theta1: 0.38,
        lambda20: 28.0,
        lambda21: 4.0,
        theta2: 0.42,
    };
    let st0 = FourFactorPdvState {
        r10: 0.02,
        r11: -0.01,
        r20: 0.038,
        r21: 0.042,
    };
    (true_params, st0)
}

#[test]
fn pdv_4f_joint_spx_vix_calibration_and_ift_sensitivity_match_bumped_fd() {
    let (true_params, st0) = pdv_calibration_inputs();
    let spot = 100.0;
    let rate = 0.03;
    let div = 0.01;
    let pricing = PdvPricingConfig {
        n_steps: 12,
        vix_steps: 4,
        n_paths: 256,
        mollifier_delta: 0.03,
        payoff_eps: 5e-4,
        ..PdvPricingConfig::default()
    };

    let rep_t1 = price_pdv_spx_vix_joint(
        &true_params,
        &st0,
        spot,
        rate,
        div,
        0.15,
        &[(94.0, false), (100.0, true), (106.0, true)],
        &[(0.18, true), (0.22, true)],
        &pricing,
    );
    let rep_t2 = price_pdv_spx_vix_joint(
        &true_params,
        &st0,
        spot,
        rate,
        div,
        0.35,
        &[(95.0, false), (105.0, true)],
        &[(0.20, true)],
        &pricing,
    );

    let base_quotes = vec![
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::SpxOption {
                strike: 94.0,
                is_call: false,
            },
            expiry: 0.15,
            market_price: rep_t1.spx_prices[0],
            weight: 1.0,
        },
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::SpxOption {
                strike: 100.0,
                is_call: true,
            },
            expiry: 0.15,
            market_price: rep_t1.spx_prices[1],
            weight: 1.0,
        },
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::SpxOption {
                strike: 106.0,
                is_call: true,
            },
            expiry: 0.15,
            market_price: rep_t1.spx_prices[2],
            weight: 1.0,
        },
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::VixFuture,
            expiry: 0.15,
            market_price: rep_t1.vix_future,
            weight: 10.0,
        },
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::VixOption {
                strike: 0.18,
                is_call: true,
            },
            expiry: 0.15,
            market_price: rep_t1.vix_prices[0],
            weight: 10.0,
        },
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::VixOption {
                strike: 0.22,
                is_call: true,
            },
            expiry: 0.15,
            market_price: rep_t1.vix_prices[1],
            weight: 10.0,
        },
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::SpxOption {
                strike: 95.0,
                is_call: false,
            },
            expiry: 0.35,
            market_price: rep_t2.spx_prices[0],
            weight: 1.0,
        },
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::SpxOption {
                strike: 105.0,
                is_call: true,
            },
            expiry: 0.35,
            market_price: rep_t2.spx_prices[1],
            weight: 1.0,
        },
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::VixFuture,
            expiry: 0.35,
            market_price: rep_t2.vix_future,
            weight: 10.0,
        },
        PdvJointMarketQuote {
            kind: PdvJointQuoteKind::VixOption {
                strike: 0.20,
                is_call: true,
            },
            expiry: 0.35,
            market_price: rep_t2.vix_prices[0],
            weight: 10.0,
        },
    ];

    // Calibrate the 4 volatility-map parameters `(beta0, beta1, beta2, beta12)` from a displaced guess.
    let mut guess = true_params;
    guess.beta0 = 0.032;
    guess.beta1 = -0.06;
    guess.beta2 = 0.44;
    guess.beta12 = 0.10;

    let cal_cfg = PdvCalibrationConfig {
        pricing,
        active_params: [
            true, true, true, true, false, false, false, false, false, false,
        ],
        tol: 1e-12,
        max_iter: 80,
    };

    let cal = calibrate_pdv_spx_vix_ift(spot, rate, div, guess, st0, &base_quotes, &cal_cfg)
        .expect("joint SPX/VIX 4FPDV calibration should converge");
    assert!(cal.rmse < 1e-9, "rmse={}", cal.rmse);
    assert!((cal.params.beta0 - true_params.beta0).abs() < 1e-7);
    assert!((cal.params.beta1 - true_params.beta1).abs() < 1e-7);
    assert!((cal.params.beta2 - true_params.beta2).abs() < 1e-7);
    assert!((cal.params.beta12 - true_params.beta12).abs() < 1e-7);

    // Fixed coordinates are physical inputs, including when a fit is reused as a warm start.
    assert_eq!(
        FourFactorPdvParams {
            beta0: cal.params.beta0,
            beta1: cal.params.beta1,
            beta2: cal.params.beta2,
            beta12: cal.params.beta12,
            ..guess
        },
        cal.params
    );

    // Verify `IftSystemSensitivity::jvp` against bumped re-calibration central FD!
    let mut dq = vec![0.0; base_quotes.len()];
    dq[1] = 1.0; // SPX ATM call quote
    dq[3] = 0.02; // VIX future quote
    dq[5] = 0.01; // VIX upside call quote
    let ift_tangent = cal.sensitivity.jvp(&dq);

    let eps = 1e-5;
    let mut q_plus = base_quotes.clone();
    let mut q_minus = base_quotes.clone();
    for ((qp, qm), &d) in q_plus.iter_mut().zip(q_minus.iter_mut()).zip(dq.iter()) {
        qp.market_price += eps * d;
        qm.market_price -= eps * d;
    }
    let cal_plus =
        calibrate_pdv_spx_vix_ift(spot, rate, div, cal.params, st0, &q_plus, &cal_cfg).unwrap();
    let cal_minus =
        calibrate_pdv_spx_vix_ift(spot, rate, div, cal.params, st0, &q_minus, &cal_cfg).unwrap();

    let fd_tangent = [
        (cal_plus.params.beta0 - cal_minus.params.beta0) / (2.0 * eps),
        (cal_plus.params.beta1 - cal_minus.params.beta1) / (2.0 * eps),
        (cal_plus.params.beta2 - cal_minus.params.beta2) / (2.0 * eps),
        (cal_plus.params.beta12 - cal_minus.params.beta12) / (2.0 * eps),
    ];

    for k in 0..4 {
        let scale = fd_tangent[k].abs().max(1.0);
        assert!(
            (ift_tangent[k] - fd_tangent[k]).abs() < 1e-4 * scale,
            "IFT tangent[{k}]={} vs bumped FD={}",
            ift_tangent[k],
            fd_tangent[k]
        );
    }
}

#[test]
fn pdv_calibration_keeps_fixed_zero_coefficients_and_propagates_checked_errors() {
    let (mut params, state) = pdv_calibration_inputs();
    params.beta2 = 0.;
    params.beta12 = 0.;
    let pricing = PdvPricingConfig {
        n_steps: 4,
        n_paths: 32,
        vix_steps: 2,
        ..PdvPricingConfig::default()
    };
    let price = price_pdv_spx_vix_joint(
        &params,
        &state,
        100.,
        0.03,
        0.01,
        0.25,
        &[(100., true)],
        &[],
        &pricing,
    )
    .spx_prices[0];
    let quote = PdvJointMarketQuote {
        kind: PdvJointQuoteKind::SpxOption {
            strike: 100.,
            is_call: true,
        },
        expiry: 0.25,
        market_price: price,
        weight: 1.,
    };
    let mut config = PdvCalibrationConfig {
        pricing,
        active_params: [false; 10],
        tol: 1e-12,
        max_iter: 40,
    };
    config.active_params[0] = true;
    let fit = |state, quote, config: &PdvCalibrationConfig| {
        calibrate_pdv_spx_vix_ift(100., 0.03, 0.01, params, state, &[quote], config)
    };
    let invalid = FourFactorPdvState {
        r10: f64::NAN,
        ..state
    };
    assert!(matches!(
        fit(invalid, quote, &config),
        Err(ModelsError::InvalidInput(_))
    ));
    for (payoff_eps, l2_ridge) in [
        (-0.01, 0.),
        (0., -0.01),
        (f64::INFINITY, 0.),
        (0., f64::NAN),
    ] {
        let invalid = PdvCalibrationConfig {
            pricing: PdvPricingConfig {
                payoff_eps,
                l2_ridge,
                ..pricing
            },
            ..config
        };
        assert!(matches!(
            fit(state, quote, &invalid),
            Err(ModelsError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        fit(
            state,
            PdvJointMarketQuote {
                market_price: -1.,
                ..quote
            },
            &config
        ),
        Err(ModelsError::InvalidInput(_))
    ));
    let calibrated = fit(state, quote, &config).unwrap();
    assert_eq!(calibrated.params.beta2, 0.);
    assert_eq!(calibrated.params.beta12, 0.);
    assert!((calibrated.params.beta0 - params.beta0).abs() < 1e-11);
    // With beta2 fixed at zero there is no exposure to activity decay.
    config.active_params[0] = false;
    config.active_params[7] = true;
    assert!(matches!(
        fit(state, quote, &config),
        Err(ModelsError::SolverFailed(ql_math::MathError::Singular))
    ));
}

#[test]
fn mfou_cross_covariance_symmetry_asymmetry_classical_ou_limit_and_spillover_invariants() {
    let params = MultivariateRoughOuParams {
        hurst: vec![0.09, 0.14, 0.21],
        mean_reversion: vec![0.8, 1.3, 0.55],
        vol_of_vol: vec![0.45, 0.38, 0.52],
        long_run_mean: vec![-1.6, -1.8, -1.4],
        rho: vec![
            vec![1.0, 0.65, 0.45],
            vec![0.65, 1.0, 0.55],
            vec![0.45, 0.55, 1.0],
        ],
        eta: vec![
            vec![0.0, 0.18, -0.10],
            vec![-0.18, 0.0, 0.14],
            vec![0.10, -0.14, 0.0],
        ],
    };
    let lags = [-1.5, -0.25, -0.05, 0.0, 0.05, 0.25, 1.5];
    let res = mfou_cross_covariance_and_spillover(&params, &lags);

    // 1. Exact stationarity symmetry \gamma_{i,j}(\tau) == \gamma_{j,i}(-\tau) for all pairs and lags.
    let n_lags = lags.len();
    for l_idx in 0..n_lags {
        let mirror_idx = n_lags - 1 - l_idx;
        assert!((lags[l_idx] + lags[mirror_idx]).abs() < 1e-15);
        for i in 0..3 {
            for j in 0..3 {
                let g_pos = res.gamma(l_idx, i, j);
                let g_neg = res.gamma(mirror_idx, j, i);
                assert!(
                    (g_pos - g_neg).abs() < 1e-14,
                    "stationarity symmetry violated at tau={} ({i},{j}): {g_pos} vs {g_neg}",
                    lags[l_idx]
                );
            }
        }
    }

    // 2. Exact univariate fOU variance \nu_i^2 \Gamma(2 H_i + 1) / (2 \alpha_i^{2 H_i}) on diagonal at \tau = 0.
    for i in 0..3 {
        let h = params.hurst[i];
        let alpha = params.mean_reversion[i];
        let nu = params.vol_of_vol[i];
        let expected_var = 0.5 * nu * nu * libm::tgamma(2.0 * h + 1.0) / alpha.powf(2.0 * h);
        assert!(
            (res.stationary_covariance[i][i] - expected_var).abs() < 1e-13,
            "diag var[{i}]={} vs expected={expected_var}",
            res.stationary_covariance[i][i]
        );
    }

    // 3. Lead-lag asymmetry when \eta_{i,j} != 0 (even with identical marginal H, \alpha, \nu).
    let equal_marginals_asym = MultivariateRoughOuParams {
        hurst: vec![0.12, 0.12],
        mean_reversion: vec![1.1, 1.1],
        vol_of_vol: vec![0.4, 0.4],
        long_run_mean: vec![0.0, 0.0],
        rho: vec![vec![1.0, 0.6], vec![0.6, 1.0]],
        eta: vec![vec![0.0, 0.22], vec![-0.22, 0.0]],
    };
    let asym_res = mfou_cross_covariance_and_spillover(&equal_marginals_asym, &[-0.2, 0.2]);
    assert!(
        (asym_res.gamma(1, 0, 1) - asym_res.gamma(0, 0, 1)).abs() > 1e-3,
        "expected lead-lag asymmetry when eta != 0"
    );
    assert!(asym_res.directional_spillover[0][1] > asym_res.directional_spillover[1][0]);

    // 4. Classical Brownian OU exact cross-covariance at H_i = 0.5, \eta = 0:
    // \gamma_{i,j}(\tau) = \rho_{i,j} \nu_i \nu_j / (\alpha_i + \alpha_j) * exp(-\alpha_i \tau) for \tau >= 0.
    let classic_ou = MultivariateRoughOuParams {
        hurst: vec![0.5, 0.5],
        mean_reversion: vec![0.9, 1.7],
        vol_of_vol: vec![0.3, 0.5],
        long_run_mean: vec![0.0, 0.0],
        rho: vec![vec![1.0, -0.4], vec![-0.4, 1.0]],
        eta: vec![vec![0.0, 0.0], vec![0.0, 0.0]],
    };
    let ou_res = mfou_cross_covariance_and_spillover(&classic_ou, &[-0.7, 0.0, 0.7, 3.5]);
    for &(idx, tau) in &[(1usize, 0.0), (2, 0.7), (3, 3.5)] {
        let exact_01 = (-0.4 * 0.3 * 0.5 / (0.9 + 1.7)) * (-0.9 * tau).exp();
        let exact_10 = (-0.4 * 0.3 * 0.5 / (0.9 + 1.7)) * (-1.7 * tau).exp();
        assert!((ou_res.gamma(idx, 0, 1) - exact_01).abs() < 1e-12);
        assert!((ou_res.gamma(idx, 1, 0) - exact_10).abs() < 1e-12);
    }
    assert!(
        (ou_res.gamma(0, 0, 1) - (-0.4 * 0.3 * 0.5 / 2.6) * (-1.7 * 0.7_f64).exp()).abs() < 1e-12
    );

    // 5. Diebold-Yilmaz spillover row-sum == 1, positivity, and antisymmetric net pairwise spillover.
    for i in 0..3 {
        let mut row_sum = 0.0;
        for j in 0..3 {
            let entry = res.directional_spillover[i][j];
            assert!((0.0..=1.0).contains(&entry));
            row_sum += entry;
            assert!(
                (res.net_pairwise_spillover[i][j] + res.net_pairwise_spillover[j][i]).abs() < 1e-15
            );
        }
        assert!(
            (row_sum - 1.0).abs() < 1e-15,
            "row {i} spillover sum = {row_sum}"
        );
    }
    assert!(res.total_spillover_index > 0.0 && res.total_spillover_index < 1.0);

    // 6. Dual / Dual2 smoothness wrt Hurst and eta.
    type D1 = Dual<2>;
    let p_dual = MultivariateRoughOuParams {
        hurst: vec![D1::variable(0.11, 0), D1::from_value(0.16)],
        mean_reversion: vec![D1::from_value(0.8), D1::from_value(1.2)],
        vol_of_vol: vec![D1::from_value(0.4), D1::from_value(0.5)],
        long_run_mean: vec![D1::zero(), D1::zero()],
        rho: vec![
            vec![D1::one(), D1::from_value(0.5)],
            vec![D1::from_value(0.5), D1::one()],
        ],
        eta: vec![
            vec![D1::zero(), D1::variable(0.15, 1)],
            vec![-D1::variable(0.15, 1), D1::zero()],
        ],
    };
    let ad_res = mfou_cross_covariance_and_spillover(&p_dual, &[0.25]);
    assert!(ad_res.gamma(0, 0, 1).all_lanes_finite());
    assert!(ad_res.directional_spillover[0][1].all_lanes_finite());
    let row0 = ad_res.directional_spillover[0][0] + ad_res.directional_spillover[0][1];
    assert!((row0.val - 1.0).abs() < 1e-15);
    assert!(row0.d[0].abs() < 1e-14 && row0.d[1].abs() < 1e-14);
}

#[test]
fn pdv_beta12_zero_ad_sensitivities_nonfinite_lanes_and_tape_rollback() {
    use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
    use ql_models::{
        FourFactorPdvParams, FourFactorPdvState, MultivariateRoughOuParams, PdvPricingConfig,
        try_mfou_cross_covariance_and_spillover, try_price_pdv_spx_vix_joint,
    };

    let cfg = PdvPricingConfig {
        n_steps: 12,
        vix_steps: 6,
        n_paths: 256,
        ..PdvPricingConfig::default()
    };
    let eval_f64 = |b12: f64| {
        let p = FourFactorPdvParams {
            beta0: 0.04,
            beta1: -0.08,
            beta2: 0.65,
            beta12: b12,
            lambda10: 55.0,
            lambda11: 10.0,
            theta1: 0.25,
            lambda20: 20.0,
            lambda21: 1.5,
            theta2: 0.30,
        };
        let st = FourFactorPdvState {
            r10: -0.02,
            r11: -0.01,
            r20: 0.04,
            r21: 0.04,
        };
        try_price_pdv_spx_vix_joint(&p, &st, 100.0, 0.03, 0.01, 0.25, &[], &[(0.20, true)], &cfg)
            .unwrap()
    };
    let h = 1e-5;
    let r0 = eval_f64(0.0);
    let rp = eval_f64(h);
    let rm = eval_f64(-h);
    let fd_vix_fut = (rp.vix_future - rm.vix_future) / (2.0 * h);
    let fd_vix_opt = (rp.vix_prices[0] - rm.vix_prices[0]) / (2.0 * h);

    // Dual<1> at beta12 = 0.0 must match central FD (previously dropped 65%!).
    let p_dual = FourFactorPdvParams {
        beta0: Dual::<1>::from_value(0.04),
        beta1: Dual::from_value(-0.08),
        beta2: Dual::from_value(0.65),
        beta12: Dual::variable(0.0, 0),
        lambda10: Dual::from_value(55.0),
        lambda11: Dual::from_value(10.0),
        theta1: Dual::from_value(0.25),
        lambda20: Dual::from_value(20.0),
        lambda21: Dual::from_value(1.5),
        theta2: Dual::from_value(0.30),
    };
    let st_dual = FourFactorPdvState {
        r10: Dual::from_value(-0.02),
        r11: Dual::from_value(-0.01),
        r20: Dual::from_value(0.04),
        r21: Dual::from_value(0.04),
    };
    let r_dual = try_price_pdv_spx_vix_joint(
        &p_dual,
        &st_dual,
        Dual::from_value(100.0),
        Dual::from_value(0.03),
        Dual::from_value(0.01),
        Dual::from_value(0.25),
        &[],
        &[(Dual::from_value(0.20), true)],
        &cfg,
    )
    .unwrap();
    assert!((r_dual.vix_future.val - r0.vix_future).abs() < 1e-14);
    assert!((r_dual.vix_prices[0].val - r0.vix_prices[0]).abs() < 1e-14);
    assert!(
        (r_dual.vix_future.d[0] - fd_vix_fut).abs() < 1e-7,
        "Dual d(vix_future)/d(beta12)={} vs fd={}",
        r_dual.vix_future.d[0],
        fd_vix_fut
    );
    assert!(
        (r_dual.vix_prices[0].d[0] - fd_vix_opt).abs() < 1e-7,
        "Dual d(vix_opt)/d(beta12)={} vs fd={}",
        r_dual.vix_prices[0].d[0],
        fd_vix_opt
    );

    // Dual2<1> at beta12 = 0.0
    let p_d2 = FourFactorPdvParams {
        beta0: Dual2::<1>::from_value(0.04),
        beta1: Dual2::from_value(-0.08),
        beta2: Dual2::from_value(0.65),
        beta12: Dual2::variable(0.0, 0),
        lambda10: Dual2::from_value(55.0),
        lambda11: Dual2::from_value(10.0),
        theta1: Dual2::from_value(0.25),
        lambda20: Dual2::from_value(20.0),
        lambda21: Dual2::from_value(1.5),
        theta2: Dual2::from_value(0.30),
    };
    let st_d2 = FourFactorPdvState {
        r10: Dual2::from_value(-0.02),
        r11: Dual2::from_value(-0.01),
        r20: Dual2::from_value(0.04),
        r21: Dual2::from_value(0.04),
    };
    let r_d2 = try_price_pdv_spx_vix_joint(
        &p_d2,
        &st_d2,
        Dual2::from_value(100.0),
        Dual2::from_value(0.03),
        Dual2::from_value(0.01),
        Dual2::from_value(0.25),
        &[],
        &[(Dual2::from_value(0.20), true)],
        &cfg,
    )
    .unwrap();
    assert!((r_d2.vix_future.d1[0] - fd_vix_fut).abs() < 1e-7);
    let fd_gamma = (rp.vix_future + rm.vix_future - 2.0 * r0.vix_future) / (h * h);
    assert!((r_d2.vix_future.d2[0][0] - fd_gamma).abs() < 2e-5);

    // The projected correction vanishes identically in the constant-volatility limit.
    for level in [0.005, 0.05, 0.20, 1.20] {
        let constant = FourFactorPdvParams {
            beta0: Dual2::from_value(level),
            beta1: Dual2::zero(),
            beta2: Dual2::zero(),
            ..p_d2
        };
        let r = try_price_pdv_spx_vix_joint(
            &constant,
            &st_d2,
            Dual2::from_value(100.0),
            Dual2::zero(),
            Dual2::zero(),
            Dual2::from_value(0.25),
            &[],
            &[],
            &PdvPricingConfig { n_paths: 16, ..cfg },
        )
        .unwrap();
        let v2 =
            ql_models::pdv_vix_var_analytical_ode_beta12_zero(&constant, &st_d2, cfg.vix_window);
        assert!((r.vix_future.val - v2.val.sqrt()).abs() < 1e-14);
    }

    // TapeVar at beta12 = 0.0
    let guard = TapeScope::guard();
    let b12_tv = TapeScope::with_active(|t| t.input(0.0));
    let p_tv = FourFactorPdvParams {
        beta0: TapeVar::from_f64(0.04),
        beta1: TapeVar::from_f64(-0.08),
        beta2: TapeVar::from_f64(0.65),
        beta12: b12_tv,
        lambda10: TapeVar::from_f64(55.0),
        lambda11: TapeVar::from_f64(10.0),
        theta1: TapeVar::from_f64(0.25),
        lambda20: TapeVar::from_f64(20.0),
        lambda21: TapeVar::from_f64(1.5),
        theta2: TapeVar::from_f64(0.30),
    };
    let st_tv = FourFactorPdvState {
        r10: TapeVar::from_f64(-0.02),
        r11: TapeVar::from_f64(-0.01),
        r20: TapeVar::from_f64(0.04),
        r21: TapeVar::from_f64(0.04),
    };
    let r_tv = try_price_pdv_spx_vix_joint(
        &p_tv,
        &st_tv,
        TapeVar::from_f64(100.0),
        TapeVar::from_f64(0.03),
        TapeVar::from_f64(0.01),
        TapeVar::from_f64(0.25),
        &[],
        &[(TapeVar::from_f64(0.20), true)],
        &cfg,
    )
    .unwrap();
    let tape = guard.stop().unwrap();
    let g_fut = tape.gradient_from(r_tv.vix_future).gradient(b12_tv);
    let g_opt = tape.gradient_from(r_tv.vix_prices[0]).gradient(b12_tv);
    assert!((r_tv.vix_future.val() - r0.vix_future).abs() < 1e-14);
    assert!((g_fut - fd_vix_fut).abs() < 1e-7);
    assert!((g_opt - fd_vix_opt).abs() < 1e-7);

    // Non-finite AD derivative lanes must return Err in both 4FPDV and mfOU.
    let mut bad_p = p_dual;
    bad_p.beta0 = Dual {
        val: 0.04,
        d: [f64::NAN],
    };
    assert!(
        try_price_pdv_spx_vix_joint(
            &bad_p,
            &st_dual,
            Dual::from_value(100.0),
            Dual::from_value(0.03),
            Dual::from_value(0.01),
            Dual::from_value(0.25),
            &[(Dual::from_value(100.0), true)],
            &[],
            &cfg,
        )
        .is_err()
    );
    let bad_mfou = MultivariateRoughOuParams {
        hurst: vec![Dual::<1> {
            val: 0.15,
            d: [f64::NAN],
        }],
        mean_reversion: vec![Dual::from_value(1.0)],
        vol_of_vol: vec![Dual::from_value(0.3)],
        long_run_mean: vec![Dual::zero()],
        rho: vec![vec![Dual::one()]],
        eta: vec![vec![Dual::zero()]],
    };
    assert!(try_mfou_cross_covariance_and_spillover(&bad_mfou, &[0.1]).is_err());

    // Tape rollback on invalid 4FPDV call.
    let guard_err = TapeScope::guard();
    let s_in = TapeScope::with_active(|t| t.input(-1.0));
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_price_pdv_spx_vix_joint(
            &p_tv,
            &st_tv,
            s_in,
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(0.25),
            &[],
            &[],
            &cfg,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard_err.stop());
}

#[test]
fn cos_phasor_heston_adjoint_and_bergomi_strip_hoisting_ad_parity() {
    use ql_ad::TapeVar;

    // 1. Single-strike Heston COS holomorphic adjoint (Dual & TapeVar) vs generic Dual2 & central FD
    //    across all 10 inputs (v0, kappa, theta, sigma_v, rho, spot, strike, rate, div, expiry),
    //    including multiple 32-term re-anchor windows (n_terms = 256) and small-ry regimes.
    for &(v0, kap, theta, sig, rho, spot, strike, rate, div, expiry, n_terms, is_call) in &[
        (
            0.04, 1.8, 0.045, 0.35, -0.65, 100.0, 95.0, 0.03, 0.01, 1.0, 256usize, true,
        ),
        (
            0.06, 2.5, 0.05, 0.02, -0.4, 100.0, 105.0, 0.02, 0.005, 0.25, 160usize, false,
        ),
    ] {
        let p_d1 = HestonParams {
            v0: Dual::<10>::variable(v0, 0),
            kappa: Dual::variable(kap, 1),
            theta: Dual::variable(theta, 2),
            sigma_v: Dual::variable(sig, 3),
            rho: Dual::variable(rho, 4),
        };
        let c_d1 = heston_cos_price(
            Dual::variable(spot, 5),
            Dual::variable(strike, 6),
            Dual::variable(expiry, 9),
            Dual::variable(rate, 7),
            Dual::variable(div, 8),
            &p_d1,
            n_terms,
            10.0,
            is_call,
        );
        let p_d2 = HestonParams {
            v0: Dual2::<10>::variable(v0, 0),
            kappa: Dual2::variable(kap, 1),
            theta: Dual2::variable(theta, 2),
            sigma_v: Dual2::variable(sig, 3),
            rho: Dual2::variable(rho, 4),
        };
        let c_d2 = heston_cos_price(
            Dual2::variable(spot, 5),
            Dual2::variable(strike, 6),
            Dual2::variable(expiry, 9),
            Dual2::variable(rate, 7),
            Dual2::variable(div, 8),
            &p_d2,
            n_terms,
            10.0,
            is_call,
        );
        assert!((c_d1.val - c_d2.val).abs() < 1e-13);
        for lane in 0..10 {
            assert!(
                (c_d1.d[lane] - c_d2.d1[lane]).abs() < 1e-11 * (1.0 + c_d2.d1[lane].abs()),
                "Heston COS Dual vs Dual2 lane {lane}: {} vs {}",
                c_d1.d[lane],
                c_d2.d1[lane]
            );
        }

        // TapeVar reverse-AD parity.
        let guard = TapeScope::guard_with_capacity(65_536);
        let tv = [v0, kap, theta, sig, rho, spot, strike, rate, div, expiry]
            .map(|x| TapeScope::with_active(|t| t.input(x)));
        let p_tv = HestonParams {
            v0: tv[0],
            kappa: tv[1],
            theta: tv[2],
            sigma_v: tv[3],
            rho: tv[4],
        };
        let c_tv = heston_cos_price(
            tv[5], tv[6], tv[9], tv[7], tv[8], &p_tv, n_terms, 10.0, is_call,
        );
        let g = TapeScope::gradient_from(c_tv);
        assert!((c_tv.val() - c_d1.val).abs() < 1e-13);
        for lane in 0..10 {
            assert!(
                (g.gradient(tv[lane]) - c_d1.d[lane]).abs() < 1e-11 * (1.0 + c_d1.d[lane].abs()),
                "Heston COS TapeVar vs Dual lane {lane}: {} vs {}",
                g.gradient(tv[lane]),
                c_d1.d[lane]
            );
        }
        drop(guard.stop());
    }

    // 2. Certified COS phasor recurrence + hoisted payoff loop across Dual, Dual2, TapeVar.
    let h_d1 = HestonParams {
        v0: Dual::<3>::variable(0.04, 0),
        kappa: Dual::from_value(1.8),
        theta: Dual::from_value(0.045),
        sigma_v: Dual::variable(0.4, 1),
        rho: Dual::from_value(-0.7),
    };
    let h_d2 = HestonParams {
        v0: Dual2::<3>::variable(0.04, 0),
        kappa: Dual2::from_value(1.8),
        theta: Dual2::from_value(0.045),
        sigma_v: Dual2::variable(0.4, 1),
        rho: Dual2::from_value(-0.7),
    };
    let strikes_f = [85.0, 95.0, 100.0, 105.0, 115.0];
    let strikes_d1 = strikes_f.map(Dual::<3>::from_value);
    let strikes_d2 = strikes_f.map(Dual2::<3>::from_value);
    let (cert_d1, diag1) = try_certified_cos_price_strip(
        &h_d1,
        Dual::variable(100.0, 2),
        &strikes_d1,
        Dual::from_value(0.03),
        Dual::from_value(0.01),
        Dual::from_value(0.5),
        true,
        &CertifiedCosConfig::default(),
    )
    .unwrap();
    let (cert_d2, diag2) = try_certified_cos_price_strip(
        &h_d2,
        Dual2::variable(100.0, 2),
        &strikes_d2,
        Dual2::from_value(0.03),
        Dual2::from_value(0.01),
        Dual2::from_value(0.5),
        true,
        &CertifiedCosConfig::default(),
    )
    .unwrap();
    assert_eq!(diag1, diag2);
    for (p1, p2) in cert_d1.iter().zip(&cert_d2) {
        assert!((p1.val - p2.val).abs() < 1e-13);
        for lane in 0..3 {
            assert!((p1.d[lane] - p2.d1[lane]).abs() < 1e-12);
        }
    }

    // 3. Bergomi 2F strip hoisting & GL8-symmetry kernel parity across f64, Dual, Dual2, TapeVar
    //    for both passive and active (k1, k2, expiry).
    let strikes_bg: Vec<f64> = (0..16).map(|i| 100.0 * (0.7 + 0.04 * i as f64)).collect();
    let p_bg_passive = Bergomi2FParams {
        xi0: Dual2::<4>::variable(0.04, 0),
        omega: Dual2::variable(0.45, 1),
        theta: Dual2::from_value(0.5),
        k1: Dual2::from_value(1.0),
        k2: Dual2::from_value(2.5),
        rho12: Dual2::from_value(0.25),
        rho_s1: Dual2::variable(-0.55, 2),
        rho_s2: Dual2::variable(-0.30, 3),
    };
    let strikes_bg_d2: Vec<Dual2<4>> = strikes_bg.iter().copied().map(Dual2::from_value).collect();
    let strip_p = bergomi_2f_implied_vol_strip_bg(
        &p_bg_passive,
        Dual2::from_value(100.0),
        &strikes_bg_d2,
        Dual2::from_value(1.0),
    );
    for (&k, &sv) in strikes_bg_d2.iter().zip(&strip_p) {
        let single = bergomi_2f_implied_vol_bg(
            &p_bg_passive,
            Dual2::from_value(100.0),
            k,
            Dual2::from_value(1.0),
        );
        assert_eq!(sv.val, single.val);
        assert_eq!(sv.d1, single.d1);
        assert_eq!(sv.d2, single.d2);
    }

    // Active (k1, k2, expiry, xi0) Dual2 + TapeVar vs central FD.
    let p_bg_act = Bergomi2FParams {
        xi0: Dual2::<4>::variable(0.04, 0),
        omega: Dual2::from_value(0.45),
        theta: Dual2::from_value(0.5),
        k1: Dual2::variable(1.2, 1),
        k2: Dual2::variable(3.1, 2),
        rho12: Dual2::from_value(0.25),
        rho_s1: Dual2::from_value(-0.55),
        rho_s2: Dual2::from_value(-0.30),
    };
    let t_act = Dual2::<4>::variable(1.25, 3);
    let strip_act = bergomi_2f_implied_vol_strip_bg(
        &p_bg_act,
        Dual2::from_value(100.0),
        &[Dual2::from_value(90.0), Dual2::from_value(110.0)],
        t_act,
    );
    let eval_bg_f64 = |x: [f64; 4], k: f64| {
        bergomi_2f_implied_vol_bg(
            &Bergomi2FParams {
                xi0: x[0],
                omega: 0.45,
                theta: 0.5,
                k1: x[1],
                k2: x[2],
                rho12: 0.25,
                rho_s1: -0.55,
                rho_s2: -0.30,
            },
            100.0,
            k,
            x[3],
        )
    };
    let x0 = [0.04, 1.2, 3.1, 1.25];
    let h = 1e-5;
    for (s_idx, &kf) in [90.0_f64, 110.0_f64].iter().enumerate() {
        for lane in 0..4 {
            let (mut xp, mut xm) = (x0, x0);
            xp[lane] += h;
            xm[lane] -= h;
            let fd = (eval_bg_f64(xp, kf) - eval_bg_f64(xm, kf)) / (2.0 * h);
            assert!(
                (strip_act[s_idx].d1[lane] - fd).abs() < 1e-8 * (1.0 + fd.abs()),
                "Bergomi active lane {lane}: ad={} fd={fd}",
                strip_act[s_idx].d1[lane]
            );
        }
    }

    let guard = TapeScope::guard_with_capacity(4096);
    let tv = x0.map(|x| TapeScope::with_active(|t| t.input(x)));
    let p_bg_tv = Bergomi2FParams {
        xi0: tv[0],
        omega: TapeVar::from_f64(0.45),
        theta: TapeVar::from_f64(0.5),
        k1: tv[1],
        k2: tv[2],
        rho12: TapeVar::from_f64(0.25),
        rho_s1: TapeVar::from_f64(-0.55),
        rho_s2: TapeVar::from_f64(-0.30),
    };
    let strip_tv = bergomi_2f_implied_vol_strip_bg(
        &p_bg_tv,
        TapeVar::from_f64(100.0),
        &[TapeVar::from_f64(90.0), TapeVar::from_f64(110.0)],
        tv[3],
    );
    for s_idx in 0..2 {
        let g = TapeScope::gradient_from(strip_tv[s_idx]);
        for lane in 0..4 {
            assert!((g.gradient(tv[lane]) - strip_act[s_idx].d1[lane]).abs() < 1e-13);
        }
    }
    drop(guard.stop());

    // Invalid strikes (<= 0 or NaN), invalid forwards (<= 0 or NaN), and NaN params must
    // preserve NaN instead of being masked into the 1e-8 volatility floor.
    let p_valid = Bergomi2FParams {
        xi0: 0.04,
        omega: 0.45,
        theta: 0.5,
        k1: 1.0,
        k2: 2.5,
        rho12: 0.25,
        rho_s1: -0.55,
        rho_s2: -0.30,
    };
    for bad_strike in [0.0_f64, -10.0, f64::NAN] {
        assert!(
            bergomi_2f_implied_vol_bg(&p_valid, 100.0, bad_strike, 1.0).is_nan(),
            "expected NaN for bad strike {bad_strike}"
        );
    }
    let mixed_strip =
        bergomi_2f_implied_vol_strip_bg(&p_valid, 100.0, &[0.0, -5.0, f64::NAN, 95.0, 105.0], 1.0);
    assert!(mixed_strip[0].is_nan());
    assert!(mixed_strip[1].is_nan());
    assert!(mixed_strip[2].is_nan());
    assert!(mixed_strip[3].is_finite() && mixed_strip[3] > 0.05);
    assert!(mixed_strip[4].is_finite() && mixed_strip[4] > 0.05);

    for bad_fwd in [0.0_f64, -100.0, f64::NAN] {
        assert!(bergomi_2f_implied_vol_bg(&p_valid, bad_fwd, 100.0, 1.0).is_nan());
        let strip_bad_fwd = bergomi_2f_implied_vol_strip_bg(&p_valid, bad_fwd, &[95.0, 105.0], 1.0);
        assert!(strip_bad_fwd.iter().all(|v| v.is_nan()));
    }

    let p_nan_d = Bergomi2FParams {
        xi0: Dual::<2>::variable(f64::NAN, 0),
        omega: Dual::variable(0.45, 1),
        theta: Dual::from_value(0.5),
        k1: Dual::from_value(1.0),
        k2: Dual::from_value(2.5),
        rho12: Dual::from_value(0.25),
        rho_s1: Dual::from_value(-0.55),
        rho_s2: Dual::from_value(-0.30),
    };
    let iv_nan_d = bergomi_2f_implied_vol_bg(
        &p_nan_d,
        Dual::from_value(100.0),
        Dual::from_value(100.0),
        Dual::from_value(1.0),
    );
    assert!(iv_nan_d.val.is_nan());
    let strip_nan_d = bergomi_2f_implied_vol_strip_bg(
        &p_nan_d,
        Dual::from_value(100.0),
        &[Dual::from_value(95.0), Dual::from_value(105.0)],
        Dual::from_value(1.0),
    );
    assert!(strip_nan_d.iter().all(|v| v.val.is_nan()));

    // Active invalid strike (<= 0 or NaN) must propagate NaN to active lanes without poisoning
    // sibling valid strikes in a strip.
    let p_d1 = Bergomi2FParams {
        xi0: Dual::<1>::from_value(0.04),
        omega: Dual::from_value(0.45),
        theta: Dual::from_value(0.5),
        k1: Dual::from_value(1.0),
        k2: Dual::from_value(2.5),
        rho12: Dual::from_value(0.25),
        rho_s1: Dual::from_value(-0.55),
        rho_s2: Dual::from_value(-0.30),
    };
    for bad_k in [-10.0_f64, f64::NAN] {
        let iv_bad = bergomi_2f_implied_vol_bg(
            &p_d1,
            Dual::from_value(100.0),
            Dual::variable(bad_k, 0),
            Dual::from_value(1.0),
        );
        assert!(iv_bad.val.is_nan() && iv_bad.d[0].is_nan());
    }
    let guard_nan = TapeScope::guard();
    let (k_bad_tv, k_ok_tv) = TapeScope::with_active(|t| (t.input(-10.0), t.input(105.0)));
    let p_tv_ok = Bergomi2FParams {
        xi0: ql_ad::TapeVar::from_f64(0.04),
        omega: ql_ad::TapeVar::from_f64(0.45),
        theta: ql_ad::TapeVar::from_f64(0.5),
        k1: ql_ad::TapeVar::from_f64(1.0),
        k2: ql_ad::TapeVar::from_f64(2.5),
        rho12: ql_ad::TapeVar::from_f64(0.25),
        rho_s1: ql_ad::TapeVar::from_f64(-0.55),
        rho_s2: ql_ad::TapeVar::from_f64(-0.30),
    };
    let strip_tv_mixed = bergomi_2f_implied_vol_strip_bg(
        &p_tv_ok,
        ql_ad::TapeVar::from_f64(100.0),
        &[k_bad_tv, k_ok_tv],
        ql_ad::TapeVar::from_f64(1.0),
    );
    assert!(strip_tv_mixed[0].val().is_nan());
    assert!(
        TapeScope::gradient_from(strip_tv_mixed[0])
            .gradient(k_bad_tv)
            .is_nan()
    );
    let g_ok = TapeScope::gradient_from(strip_tv_mixed[1]).gradient(k_ok_tv);
    assert!(g_ok.is_finite() && g_ok != 0.0);
    drop(guard_nan.stop());

    // Floored negative quadratic wing with an overflowing sibling lane must still clamp to 1e-8
    // and preserve zero derivative on clean lanes (matching f64 and TapeVar).
    let p_wing_d2 = Bergomi2FParams {
        xi0: Dual::<2>::variable(0.04, 0),
        omega: Dual {
            val: 2.5,
            d: [0.0, f64::NAN],
        },
        theta: Dual::from_value(0.5),
        k1: Dual::from_value(1.0),
        k2: Dual::from_value(2.5),
        rho12: Dual::from_value(0.25),
        rho_s1: Dual::from_value(-0.95),
        rho_s2: Dual::from_value(-0.95),
    };
    let iv_wing = bergomi_2f_implied_vol_bg(
        &p_wing_d2,
        Dual::from_value(100.0),
        Dual::from_value(300.0),
        Dual::from_value(1.0),
    );
    assert_eq!(iv_wing.val, 1e-8);
    assert_eq!(iv_wing.d[0], 0.0);
}

#[test]
fn pdv_stiff_memory_matches_the_single_rate_ode_and_its_sensitivity() {
    type D = Dual<1>;
    let c = D::from_value;
    let state = FourFactorPdvState {
        r10: c(0.),
        r11: c(0.),
        r20: c(0.04),
        r21: c(0.04),
    };
    let params = |lambda| FourFactorPdvParams {
        beta0: c(0.15),
        beta1: c(-0.05),
        beta2: c(0.),
        beta12: c(0.),
        lambda10: D::variable(lambda, 0),
        lambda11: D::variable(lambda, 0),
        theta1: c(0.25),
        lambda20: c(20.),
        lambda21: c(1.5),
        theta2: c(0.3),
    };
    let value =
        |lambda, window| pdv_vix_var_analytical_ode_beta12_zero(&params(lambda), &state, window);

    // With equal return rates and zero initial trends, the second moment q obeys
    // q' = lambda^2 beta0^2 - lambda (2 - lambda beta1^2) q.
    for (lambda, days) in [
        (100., 3.65e-5),
        (60., 90.),
        (80., 90.),
        (100., 60.),
        (100., 365.),
        (200., 30.),
    ] {
        let window = days / 365.;
        let got = value(lambda, window);
        let b = 0.05_f64.powi(2);
        let d = 2. - b * lambda;
        let z = lambda * d * window;
        let factor = 1. + (-z).exp_m1() / z;
        let slope = (1. - (1. + z) * (-z).exp()) / (z * z) * (2. - 2. * b * lambda) * window;
        let expected = 0.15_f64.powi(2) * (1. + b * lambda / d * factor);
        let expected_d = 0.15_f64.powi(2) * b * (2. * factor / (d * d) + lambda / d * slope);
        assert!(
            (got.val - expected).abs() < 1e-11,
            "{lambda}, {days}: {got:?} expected {expected}"
        );
        assert!((got.d[0] - expected_d).abs() < 1e-11);
    }
    // Exercise both ends of each refinement interval and its interior.
    let window = 0.15;
    for radius in [12_f64, 14., 16., 24., 28., 32.] {
        let lambda = (((radius / window).powi(2) - 400. - 2.25) / 8.).sqrt();
        let h = 1e-4;
        let fd = (value(lambda + h, window).val - value(lambda - h, window).val) / (2. * h);
        assert!((value(lambda, window).d[0] - fd).abs() < 1e-10);
    }

    let cfg = PdvPricingConfig {
        n_paths: 4,
        vix_window: 1e9,
        ..PdvPricingConfig::default()
    };
    assert!(value(100., cfg.vix_window).val.is_nan());
    assert!(matches!(
        try_price_pdv_spx_vix_joint(
            &params(100.),
            &state,
            c(100.),
            c(0.),
            c(0.),
            c(0.25),
            &[],
            &[],
            &cfg
        ),
        Err(ModelsError::SolverFailed(ql_math::MathError::MaxIterations))
    ));
}

#[test]
fn pdv_skew_mollifier_keeps_the_small_negative_tail_and_its_gradient() {
    use ql_ad::Dual;
    let x = -1e8_f64;
    let delta = 0.01;
    let got = ql_models::pdv_vix_skew_mollifier(Dual::<1>::variable(x, 0), delta);
    let radius = x.hypot(delta);
    let value = (0.5 * delta * delta / (radius - x)).powi(2);
    assert!((got.val / value - 1.).abs() < 1e-14, "{got:?} vs {value}");
    assert!((got.d[0] * radius / (2. * value) - 1.).abs() < 1e-14);
}

#[test]
fn pdv_martingale_control_preserves_cash_units_and_checks_buffer_sizes() {
    let p = FourFactorPdvParams {
        beta0: 0.04,
        beta1: -0.11,
        beta2: 0.55,
        beta12: 0.18,
        lambda10: 48.,
        lambda11: 9.,
        theta1: 0.35,
        lambda20: 32.,
        lambda21: 4.5,
        theta2: 0.45,
    };
    let initial = FourFactorPdvState {
        r10: 0.,
        r11: 0.,
        r20: 0.04,
        r21: 0.04,
    };
    let cfg = PdvPricingConfig {
        n_steps: 4,
        n_paths: 33,
        payoff_eps: 0.,
        ..Default::default()
    };
    let run = |s, cfg: &PdvPricingConfig| {
        try_price_pdv_spx_vix_joint(
            &p,
            &initial,
            s,
            0.02,
            0.,
            1.,
            &[(s, true), (s, false)],
            &[],
            cfg,
        )
    };
    let base = run(1., &cfg).unwrap();
    for s in [1e-180, 100., 1e180, 1e307] {
        let r = run(s, &cfg).unwrap();
        assert!((r.spx_raw_spot_mean / s - base.spx_raw_spot_mean).abs() < 2e-14);
        assert!((r.spx_controlled_spot_mean / s - base.spx_forward).abs() < 2e-14);
        for (&cash, &p) in r.spx_prices.iter().zip(&base.spx_prices) {
            assert!((cash / s - p).abs() < 2e-14);
        }
        assert!((r.vix_future - base.vix_future).abs() < 2e-14);
    }
    let spot = 1e-170;
    let mixed = try_price_pdv_spx_vix_joint(
        &p,
        &initial,
        spot,
        0.02,
        0.,
        1.,
        &[(spot, true), (1e307, true)],
        &[],
        &cfg,
    )
    .unwrap();
    assert_eq!(mixed.spx_prices[0], run(spot, &cfg).unwrap().spx_prices[0]);
    assert!(
        run(
            1.,
            &PdvPricingConfig {
                n_paths: usize::MAX,
                ..cfg
            }
        )
        .is_err()
    );
}

fn mfou_pair<T: Real>(hi: T, hj: T, ai: T, eta: T) -> MultivariateRoughOuParams<T> {
    let c = T::from_f64;
    MultivariateRoughOuParams {
        hurst: vec![hi, hj],
        mean_reversion: vec![ai, c(1.7)],
        vol_of_vol: vec![c(0.3), c(0.5)],
        long_run_mean: vec![T::zero(); 2],
        rho: vec![vec![T::one(), c(-0.4)], vec![c(-0.4), T::one()]],
        eta: vec![vec![T::zero(), eta], vec![-eta, T::zero()]],
    }
}

#[test]
fn mfou_log_covariance_matches_authors_r_and_conditional_derivatives() {
    type D = Dual2<3>;
    let p = mfou_pair(
        D::variable(0.4, 2),
        D::from_value(0.6),
        D::variable(0.9, 0),
        D::variable(0.22, 1),
    );
    let out = mfou_cross_covariance_and_spillover(&p, &[0., 0.7, 3.5, 30.]);
    // ranieridugo/mfou R/cov_mfou.R, cov_ijk_mfou and finite differences
    // of the mean reversion and skew with H_i + H_j fixed at one.
    for (m, (value, da, daa, deta)) in [
        (
            -0.019_040_840_518_892_33,
            0.000_272_118_148_29,
            0.007_625_436_175,
            0.018_345_829_809_230_67,
        ),
        (
            -0.018_554_996_535_586_21,
            0.010_723_647_492_29,
            -0.002_925_179_037,
            -0.028_474_620_510_682_35,
        ),
        (
            -0.004_906_446_190_597_401,
            0.008_757_813_048_24,
            -0.022_949_535_689,
            -0.017_807_049_796_382_57,
        ),
        (
            -0.000_366_562_643_951_793_5,
            0.000_424_034_237_15,
            -0.000_982_880_493,
            -0.001_666_193_835_947_362,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let g = out.gamma(m, 0, 1);
        assert!((g.val - value).abs() < 3e-15, "{g:?}");
        assert!((g.d1[0] - da).abs() < 3e-13 && (g.d1[1] - deta).abs() < 3e-14);
        assert!((g.d2[0][0] - daa).abs() < 2e-10);
        assert_eq!(g.d1[2], 0.);
        assert_eq!(g.d2[2], [0.; 3]);
    }
}

#[test]
fn mfou_large_lags_keep_power_tails_and_brownian_limit() {
    for (h1, h2, value, da, daa) in [
        (
            0.3,
            0.4,
            2.334_306_854_515_862e-7,
            -2.597_432_294_430_531e-7,
            5.780_444_358_181_175e-7,
        ),
        (
            0.55,
            0.73,
            -2.188_639_870_900_945e-5,
            2.433_772_292_719_046e-5,
            -5.412_725_002_692_724e-5,
        ),
        (
            0.4,
            0.6,
            -1.078_997_263_007_237e-5,
            1.200_221_617_544_895e-5,
            -2.670_134_156_747_491e-5,
        ),
    ] {
        // Independent high-precision confluent hypergeometric integrals.
        let c = Dual2::<1>::from_value;
        let p = mfou_pair(c(h1), c(h2), Dual2::variable(0.9, 0), c(0.22));
        let g = mfou_cross_covariance_and_spillover(&p, &[1000.]).gamma(0, 0, 1);
        for (z, want) in [(g.val, value), (g.d1[0], da), (g.d2[0][0], daa)] {
            assert!((z / want - 1.).abs() < 1e-12, "{z} vs {want}");
        }
    }
    let ou = mfou_cross_covariance_and_spillover(&mfou_pair(0.5, 0.5, 0.9, 0.), &[1000.]);
    assert_eq!(ou.gamma(0, 0, 1), 0.);
}

#[test]
fn mfou_increment_spillovers_use_converged_weights_and_common_cutoff() {
    // Direct second-difference sum through m=50, then binomial expansion
    // and high-precision Hurwitz zeta sums for the remaining powers.
    let c = Dual2::<1>::from_value;
    let p = mfou_pair(c(0.7), Dual2::variable(0.79, 0), c(0.9), c(0.22));
    let out = mfou_cross_covariance_and_spillover(&p, &[]);
    let row = &out.directional_spillover[0];
    let w = (row[1] / row[0] * (1. + 0.464_314_919_091_897_9) - 0.16) / 0.18_f64.powi(2);
    assert!((w.val - 6.774_119_630_632_99).abs() < 5e-13, "{w:?}");
    assert!((w.d1[0] - 702.927_894_287_071_7).abs() < 1e-9);
    assert!((w.d2[0][0] - 140_625.133_301_717_17).abs() < 1e-7);
    assert_eq!(
        out.directional_spillover[1]
            .iter()
            .map(|z| z.val)
            .collect::<Vec<_>>(),
        [0., 1.]
    );
    // Equal H=3/4 gives two logarithmically divergent sums with the same coefficient.
    let p = mfou_pair(0.75, 0.75, 0.9, -0.1);
    let r = mfou_cross_covariance_and_spillover(&p, &[]);
    assert_eq!(r.directional_spillover[0], vec![0.8, 0.2]);
    // A zero lead loading removes that column from the divergent part.
    let z = mfou_pair(0.70, 0.85, 0.9, 0.4);
    let out = mfou_cross_covariance_and_spillover(&z, &[]);
    assert!(
        (out.directional_spillover[0][1] - 0.16 / (1.16 + 0.464_314_919_091_897_9)).abs() < 2e-14
    );
    let mixed = MultivariateRoughOuParams {
        hurst: vec![0.79, 0.88, 0.88],
        mean_reversion: vec![1.; 3],
        vol_of_vol: vec![0.3; 3],
        long_run_mean: vec![0.; 3],
        rho: vec![vec![1., 0.3, 0.4], vec![0.3, 1., 0.2], vec![0.4, 0.2, 1.]],
        eta: vec![vec![0., 0.1, 0.1], vec![-0.1, 0., 0.], vec![-0.1, 0., 0.]],
    };
    let out = mfou_cross_covariance_and_spillover(&mixed, &[]);
    for (z, want) in out.directional_spillover[0]
        .iter()
        .zip([0., 16. / 41., 25. / 41.])
    {
        assert!((z - want).abs() < 2e-15);
    }
}

#[test]
fn mfou_failed_nonfinite_covariance_restores_tape() {
    let _guard = TapeScope::guard_with_hessian();
    let mut p = mfou_pair(0.3, 0.4, 0.9, 0.22);
    p.vol_of_vol[0] = 1e200;
    assert!(try_mfou_cross_covariance_and_spillover(&p, &[0.]).is_err());
    let c = ql_ad::TapeVar::from_f64;
    let mut p = mfou_pair(c(0.3), c(0.4), c(0.9), c(0.22));
    p.vol_of_vol[0] = TapeScope::with_active(|t| t.input(1e200));
    let n = TapeScope::with_active(|t| t.len());
    assert!(try_mfou_cross_covariance_and_spillover(&p, &[0.]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), n);
}

#[test]
fn pdv_normalized_history_retains_small_rate_values_and_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let rate = D::variable(1e-24, 0);
    let params = FourFactorPdvParams {
        beta0: c(0.1),
        beta1: c(-0.2),
        beta2: c(0.3),
        beta12: c(0.),
        lambda10: rate,
        lambda11: rate,
        theta1: c(0.2),
        lambda20: rate,
        lambda21: rate,
        theta2: c(0.3),
    };
    let st = init_pdv_state_from_returns(&params, &[c(0.1), c(-0.05), c(0.2)], c(0.5));
    // Three equally spaced observations at zero decay. Centered ages
    // (1,0,-1) give d/dlambda=(r3-r1)/3 and d2=dt*(r1-2r2+r3)/9.
    for (x, v, d, dd) in [
        (st.r10, 1. / 6., 1. / 30., 1. / 45.),
        (st.r11, 1. / 6., 1. / 30., 1. / 45.),
        (st.r20, 0.035, 0.01, 0.0025),
        (st.r21, 0.035, 0.01, 0.0025),
    ] {
        assert!(
            (x.val - v).abs() < 2e-15
                && (x.d1[0] - d).abs() < 2e-15
                && (x.d2[0][0] - dd).abs() < 2e-15,
            "{x:?}"
        );
    }
    let st = init_pdv_state_from_returns(&params, &[c(1e-200)], c(1e-190));
    assert!((st.r20.val / 1e-210 - 1.).abs() < 1e-14);
}

#[test]
fn pdv_one_step_brownian_scale_and_coincident_memory_rates() {
    let (mut p, mut st) = pdv_calibration_inputs();
    p.beta12 = 0.;
    let config = PdvPricingConfig {
        n_steps: 1,
        n_paths: 4,
        payoff_eps: 0.,
        ..PdvPricingConfig::default()
    };
    let t = 1e-36;
    let rng = ql_math::PhiloxRng::new(config.seed);
    let z = (rng.normal4(0, 0)[0].abs() + rng.normal4(1, 0)[0].abs()) * 0.25;
    let report = try_price_pdv_spx_vix_joint(
        &p,
        &st,
        1.,
        0.,
        0.,
        t,
        &[(1., true), (1., false)],
        &[],
        &config,
    )
    .unwrap();
    for x in report.spx_prices {
        assert!(
            (x / (report.instantaneous_vol_t0 * t.sqrt() * z) - 1.).abs() < 1e-13,
            "{x}"
        );
    }

    p.lambda11 = p.lambda10;
    st.r11 = st.r10;
    let cfg = PdvPricingConfig {
        n_steps: 6,
        n_paths: 16,
        ..config
    };
    let price = |theta1| {
        try_price_pdv_spx_vix_joint(
            &FourFactorPdvParams { theta1, ..p },
            &st,
            1.,
            0.,
            0.,
            0.25,
            &[(1., true)],
            &[],
            &cfg,
        )
        .unwrap()
    };
    let a = price(0.);
    let b = price(1.);
    assert!(
        (a.spx_prices[0] - b.spx_prices[0]).abs() < 2e-15,
        "{a:?} {b:?}"
    );
    assert!((a.vix_future - b.vix_future).abs() < 2e-14);
}

#[test]
fn mfou_scales_before_squaring_exposures() {
    let mut tiny = mfou_pair(0.7, 0.85, 0.9, 0.);
    tiny.rho[0][1] = 1e-200;
    tiny.rho[1][0] = 1e-200;
    let out = try_mfou_cross_covariance_and_spillover(&tiny, &[]).unwrap();
    assert_eq!(out.directional_spillover[0], vec![0., 1.]);
    for (a, v, h) in [(1e308_f64, 1_f64, 0.4_f64), (1e200, 1e155, 0.3)] {
        let mut p = mfou_pair(h, h, a, 0.);
        p.mean_reversion.fill(a);
        p.vol_of_vol.fill(v);
        let out = try_mfou_cross_covariance_and_spillover(&p, &[]).unwrap();
        let sigma = v / a.powf(h);
        let expected = 0.5 * libm::tgamma(2. * h + 1.) * sigma * sigma;
        assert!((out.stationary_covariance[0][0] / expected - 1.).abs() < 1e-13);
    }
}
