use ql_ad::{Dual2, Real, TapeScope};
use ql_models::{
    AnalyticBsmHullWhiteEngine, CosHestonHullWhiteEngine, HestonHullWhiteParams,
    h1_hw_char_func_unit_spot,
};

fn hybrid<T: Real>(rho: T) -> HestonHullWhiteParams<T> {
    let c = T::from_f64;
    HestonHullWhiteParams {
        v0: c(0.04),
        kappa_v: c(0.5),
        theta_v: c(0.04),
        xi_v: c(0.5),
        kappa_r: c(0.2),
        eta_r: c(0.06),
        rho_sv: c(0.6),
        rho_sr: rho,
    }
}

#[test]
fn h1hw_rejects_an_exploding_fourier_factor_and_keeps_stable_negative_correlation() {
    let e = CosHestonHullWhiteEngine {
        n_terms: 1024,
        l_trunc: 22.,
    };
    // Both correlations are admissible for the full HHW model. The first
    // produces a negative Gaussian variance in the affine approximation.
    let p = hybrid(-0.6);
    let price = e.price(&p, 100., 90., -0.01, 0., 1., true);
    assert!(price.is_nan(), "divergent H1–HW call {price}");
    let (a, b) = h1_hw_char_func_unit_spot(500., 1., -0.01, 0., &p);
    assert!(a.is_nan() && b.is_nan());

    let p = hybrid(-0.01);
    let call = e.price(&p, 100., 90., -0.01, 0., 1., true);
    let put = e.price(&p, 100., 90., -0.01, 0., 1., false);
    assert!(call > 0. && put > 0.);
    assert!((call - put - (100. - 90. * 0.01f64.exp())).abs() < 1e-12);
    let (a, b) = h1_hw_char_func_unit_spot(500., 1., -0.01, 0., &p);
    assert!(a.hypot(b) <= 1.);
}

#[test]
fn matched_hull_white_and_equity_volatilities_leave_the_initial_transient() {
    let c = Dual2::<1>::from_value;
    // rho=-1 and eta/kappa=s makes the residual volatility s exp(-kappa t).
    for k in [1e6, 1e16, 1e100, 1e200] {
        let s = Dual2::variable(0.25, 0);
        let v = AnalyticBsmHullWhiteEngine::effective_variance(s, c(k), s * k, c(-1.), c(1.));
        for (z, expected) in [(v.val, 0.03125), (v.d1[0], 0.25), (v.d2[0][0], 1.)] {
            assert!((z * k - expected).abs() < 2e-14, "{k:e}: {v:?}");
        }
    }
}

#[test]
fn both_hybrid_engines_keep_the_transient_in_a_matched_gaussian_hedge() {
    use ql_curves::FlatForwardCurve;
    use ql_models::{DatedAnalyticHestonHullWhite, HestonParams};
    use ql_time::{Date, DayCounter};

    for k in [1e6, 1e16, 1e100, 1e200] {
        let p = HestonHullWhiteParams {
            v0: 0.0625,
            theta_v: 0.0625,
            xi_v: 0.,
            kappa_v: 1.,
            kappa_r: k,
            eta_r: 0.25 * k,
            rho_sr: -1.,
            rho_sv: 0.,
        };
        let h = HestonParams {
            v0: p.v0,
            theta: p.theta_v,
            kappa: p.kappa_v,
            sigma_v: 0.,
            rho: 0.,
        };
        let c = FlatForwardCurve::new(Date(0), 0.);
        let d = DatedAnalyticHestonHullWhite::new_h1hw(
            Date(0),
            DayCounter::Act365Fixed,
            h,
            k,
            p.eta_r,
            p.rho_sr,
        );
        let e = CosHestonHullWhiteEngine::default();
        let vol = (0.03125 / k).sqrt();
        let reference = ql_vol::black_scholes_price(1., 1., vol, 1., 0., 0., true);
        for value in [
            d.try_price_at_time(1., 1., 1., &c, &c, true).unwrap(),
            d.try_price_strip_dated(1., &[1.], Date(365), &c, &c, true)
                .unwrap()[0],
            e.price(&p, 1., 1., 0., 0., 1., true),
        ] {
            assert!(
                (value / reference - 1.).abs() < 1e-12,
                "{k:e}: {value} vs {reference}"
            );
        }
        // The log-forward drift contributes -vol/2 at frequency 1/vol.
        let (re, im) = h1_hw_char_func_unit_spot(1. / vol, 1., 0., 0., &p);
        let modulus = (-0.5_f64).exp();
        assert!((re - modulus * (vol * 0.5).cos()).abs() < 1e-12);
        assert!((im / vol + modulus * (vol * 0.5).sin() / vol).abs() < 1e-12);
    }
}

#[test]
fn h1hw_checked_failures_do_not_keep_an_invalid_tape() {
    use ql_ad::TapeVar;
    let e = CosHestonHullWhiteEngine::default();
    let scope = TapeScope::guard_with_hessian();
    let rho = TapeScope::with_active(|t| t.input(-0.6));
    let p = hybrid(rho);
    let len = || TapeScope::with_active(|t| t.len());
    let prefix = len();
    let c = TapeVar::from_f64;
    assert!(
        e.try_price(&p, c(100.), c(90.), c(-0.01), c(0.), c(1.), true)
            .is_err()
    );
    assert!(
        e.try_price_strip(&p, c(100.), &[c(90.), c(80.)], c(-0.01), c(0.), c(1.), true)
            .is_err()
    );
    assert!(ql_models::try_h1_hw_char_func_unit_spot(2., c(1.), c(0.), c(0.), &p).is_err());
    assert_eq!(prefix, len());
    let z = rho * rho;
    assert_eq!(scope.stop().unwrap().gradient_from(z).gradient(rho), -1.2);
}

#[test]
fn heston_cos_resolves_adjacent_forward_strikes_and_tiny_carry() {
    use ql_models::{CosHestonEngine, HestonParams};
    type D = Dual2<1>;
    let c = D::from_value;
    let e = CosHestonEngine::default();
    let vol = 1e-16;
    // At rho=0 the volatility-of-variance correction is quadratic in xi.
    // These two cases exercise the Gaussian and Fourier paths independently.
    for xi in [0., vol * 1e-14] {
        let p = HestonParams {
            v0: c(vol * vol),
            theta: c(vol * vol),
            kappa: c(1.),
            rho: c(0.),
            sigma_v: c(xi),
        };
        for (s, r, q) in [(1., 1e-17, 0.), (100., 0., 0.), (100., 0.035, 0.015)] {
            let f = s * f64::exp(r - q);
            let spot = D::variable(1., 0) * s;
            let ks = [f.next_up(), f.next_down(), f, f.next_up()].map(c);
            for call in [true, false] {
                let prices = e.price_strikes(&p, spot, c(r), c(q), c(1.), &ks, call);
                for (i, k) in ks.into_iter().enumerate() {
                    let reference =
                        ql_vol::black_scholes_price(spot, k, c(vol), c(1.), c(r), c(q), call);
                    for y in [e.price(&p, spot, k, c(r), c(q), c(1.), call), prices[i]] {
                        let error = y - reference;
                        assert!(
                            error.val.abs() <= 1e-10 * s * vol
                                && error.d1[0].abs() <= 1e-10 * s
                                && error.d2[0][0].abs() <= 1e-10 * s / vol,
                            "xi={xi:e}, {s}, {r}, {k:?}, {y:?} vs {reference:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cos_cash_homogeneity_survives_unrepresentable_discounts() {
    use ql_models::{CosHestonEngine, HestonParams};
    let e = CosHestonEngine {
        n_terms: 512,
        l_trunc: 16.,
    };
    for xi in [0., 0.3] {
        let p = HestonParams {
            v0: 0.04,
            theta: 0.04,
            kappa: 1.,
            rho: -0.35,
            sigma_v: xi,
        };
        for (s, r) in [(1e150, 800.), (1e-150, -800.)] {
            let scale = (f64::ln(s) - r).exp();
            let ks = [s * 1.1, s, s * 0.9];
            for call in [true, false] {
                let strip = e.price_strikes(&p, s, r, r, 1., &ks, call);
                for (i, k) in ks.into_iter().enumerate() {
                    let reference = e.price(&p, 1., k / s, 0., 0., 1., call);
                    for mark in [strip[i], e.price(&p, s, k, r, r, 1., call)] {
                        assert!(
                            (mark / scale - reference).abs() < 2e-10,
                            "{s} {r} {xi} {mark} vs {reference} * {scale}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn heston_transform_and_narrow_cos_integrals_use_the_variance_scale() {
    use ql_models::{Complex, ComplexUnitLogCharFunc, CosHestonEngine, HestonParams};
    type D = Dual2<1>;
    let c = D::from_value;
    for sd in [1e-80, 1e-100, 1e-140, 1e-155] {
        let p = HestonParams {
            v0: c(sd * sd),
            theta: c(sd * sd),
            kappa: c(1.),
            rho: c(0.),
            sigma_v: c(sd * 1e-14),
        };
        let u = D::variable(1., 0) / sd;
        let phi = p.char_func_unit_forward(Complex::from_real(u), c(1.));
        let target = (-0.5_f64).exp();
        assert!(
            (phi.re.val - target).abs() < 2e-13
                && (phi.re.d1[0] + target).abs() < 2e-13
                && phi.re.d2[0][0].abs() < 2e-13,
            "{sd:e} {phi:?}"
        );
        let y = CosHestonEngine::default().price(
            &p,
            D::variable(1., 0),
            c(1.),
            c(0.),
            c(0.),
            c(1.),
            true,
        );
        let density = 1. / std::f64::consts::TAU.sqrt();
        assert!(
            (y.val / sd - density).abs() < 1e-11
                && (y.d1[0] - 0.5).abs() < 1e-11
                && (y.d2[0][0] * sd - density).abs() < 1e-11,
            "{sd:e} {y:?}"
        );
    }
}

#[test]
fn heston_siblings_retain_sub_tick_carry_in_prices_and_black_inversion() {
    use ql_curves::FlatForwardCurve;
    use ql_models::{
        AnalyticHestonEngine, BatesParams, CosHestonEngine, DatedAnalyticHestonHullWhite,
        HestonParams,
    };
    use ql_time::{Date, DayCounter};
    let (r, q, t) = (1e-17, 0., 1.);
    let (rc, qc) = (
        FlatForwardCurve::new(Date(0), r),
        FlatForwardCurve::new(Date(0), q),
    );
    let cos = CosHestonEngine::default();
    for vol in [0., 1e-16] {
        for xi in [0., vol * 1e-14] {
            let p = HestonParams {
                v0: vol * vol,
                theta: vol * vol,
                kappa: 1.,
                rho: 0.,
                sigma_v: xi,
            };
            let b = BatesParams {
                heston: p,
                lambda: 0.,
                mu_j: 0.01,
                sigma_j: 0.1,
            };
            let h = HestonHullWhiteParams {
                v0: p.v0,
                theta_v: p.theta,
                kappa_v: p.kappa,
                xi_v: xi,
                rho_sv: 0.,
                kappa_r: 0.1,
                eta_r: 0.,
                rho_sr: 0.,
            };
            let d = DatedAnalyticHestonHullWhite::new_uncorrelated(
                Date(0),
                DayCounter::Act365Fixed,
                p,
                0.1,
                0.,
            );
            for call in [true, false] {
                let reference = ql_vol::black_scholes_price(1., 1., vol, t, r, q, call);
                for (name, y) in [
                    ("Bates", cos.price_bates(&b, 1., 1., r, q, t, call)),
                    (
                        "H1-HW",
                        CosHestonHullWhiteEngine::default().price(&h, 1., 1., r, q, t, call),
                    ),
                    (
                        "dated",
                        d.try_price_at_time(1., 1., t, &rc, &qc, call).unwrap(),
                    ),
                    (
                        "strip",
                        d.try_price_strip_dated(1., &[1., 2.], Date(365), &rc, &qc, call)
                            .unwrap()[0],
                    ),
                    (
                        "Lewis",
                        AnalyticHestonEngine::default()
                            .try_price(&p, 1., 1., r, q, t, call)
                            .unwrap(),
                    ),
                ] {
                    assert!(
                        (y - reference).abs() < 1e-26,
                        "{name} vol={vol:e} xi={xi:e}: {y:e} vs {reference:e}"
                    );
                }
                if vol > 0. {
                    let iv = d
                        .try_implied_vol_dated(1., 1., Date(365), &rc, &qc, call)
                        .unwrap();
                    assert!((iv / vol - 1.).abs() < 1e-10, "{iv:e} vs {vol:e}");
                }
            }
        }
    }
}

#[test]
fn active_zero_vol_of_vol_keeps_the_riccati_slope_and_cross_derivatives() {
    use ql_models::{AnalyticHestonEngine, BatesParams, CosHestonEngine, HestonParams};
    type D = Dual2<2>;
    let c = D::from_value;
    let cos = CosHestonEngine::default();
    for sd in [1e-2, 1e-40, 1e-100, 1e-155] {
        let v = c(sd * sd);
        let rho = -0.4;
        let xi = D::variable(0., 0) * sd;
        let r = D::variable(0., 1);
        let h = HestonParams {
            v0: v,
            theta: v,
            kappa: c(1.),
            sigma_v: xi,
            rho: c(rho),
        };
        let hw = HestonHullWhiteParams {
            v0: v,
            theta_v: v,
            kappa_v: c(1.),
            xi_v: xi,
            rho_sv: h.rho,
            kappa_r: c(0.1),
            eta_r: c(0.),
            rho_sr: c(0.),
        };
        let b = BatesParams {
            heston: h,
            lambda: c(0.),
            mu_j: c(0.),
            sigma_j: c(0.),
        };
        // With flat variance, κ=T=1 and ξ=0 the first Riccati
        // coefficient is ρ s²/e. Differentiate D(D−1)Black in log F.
        let z = sd * 0.5;
        let coeff = rho * (-1. - 0.5 * z * z).exp() / std::f64::consts::TAU.sqrt();
        let slope = coeff * 0.25 * sd * sd;
        let mixed = -coeff * 0.5 * (1. + z * z);
        for y in [
            cos.price(&h, c(1.), c(1.), r, c(0.), c(1.), true),
            cos.price_bates(&b, c(1.), c(1.), r, c(0.), c(1.), true),
            CosHestonHullWhiteEngine::default().price(&hw, c(1.), c(1.), r, c(0.), c(1.), true),
            AnalyticHestonEngine::default().price(&h, c(1.), c(1.), r, c(0.), c(1.), true),
        ] {
            assert!(
                y.all_lanes_finite()
                    && (y.d1[0] / slope - 1.).abs() < 1e-10
                    && (y.d2[0][1] - mixed).abs() < 2e-12,
                "{sd:e}: {y:?} vs {slope:e} and {mixed:e}"
            );
        }
    }
}

#[test]
fn almost_matching_hull_white_loadings_preserve_the_division_residual() {
    use ql_models::{Complex, DatedAnalyticHestonHullWhite, HestonParams, HullWhiteShortRateVol};
    use ql_time::{Date, DayCounter};
    type D = Dual2<1>;
    let c = D::from_value;
    let s = D::variable(0.25, 0);
    // 200-digit evaluation on the binary inputs of the integral of
    // (s - eta * (1-exp(-ku))/k)^2, and its derivative in s.
    for (k, v, dv) in [
        (1e40_f64, 9.134385264568142e-34, -6.044629098073145e-17),
        (1e200, 1.8054884314459147e-33, -8.498207885068273e-17),
    ] {
        let eta = c((0.25 * k).next_up());
        let mark = AnalyticBsmHullWhiteEngine::effective_variance(s, c(k), eta, c(-1.), c(1.));
        assert!(
            (mark.val / v - 1.).abs() < 1e-13
                && (mark.d1[0] / dv - 1.).abs() < 1e-13
                && (mark.d2[0][0] - 2.).abs() < 1e-13,
            "{k:e}: {mark:?}"
        );
        let h = HestonParams {
            v0: s * s,
            theta: s * s,
            kappa: c(1.),
            sigma_v: c(0.),
            rho: c(0.),
        };
        let piecewise =
            HullWhiteShortRateVol::try_piecewise(vec![0.25, 0.875], vec![eta; 3]).unwrap();
        let d = DatedAnalyticHestonHullWhite::with_hw_vol(
            Date(0),
            DayCounter::Act365Fixed,
            h,
            c(k),
            piecewise,
            c(-1.),
        );
        let z = d.try_char_func_unit_forward(Complex::one(), 1.).unwrap();
        assert!(
            (-2. * z.im.val / v - 1.).abs() < 2e-13 && (-2. * z.im.d1[0] / dv - 1.).abs() < 2e-13,
            "{k:e} {z:?}"
        );
    }
}

#[test]
fn cos_right_of_the_window_preserves_the_stock_moment_and_cash_greeks() {
    use ql_models::{BatesParams, CosHestonEngine, HestonParams, try_certified_cos_price_strip};
    type D = Dual2<4>;
    let c = D::from_value;
    let model = BatesParams {
        heston: HestonParams {
            v0: c(1.),
            kappa: c(1.5),
            theta: c(1.),
            rho: c(-0.5),
            sigma_v: c(0.1),
        },
        lambda: c(0.1),
        mu_j: c(8.),
        sigma_j: c(0.),
    };
    let spot = D::variable(100., 0);
    let strikes = [80., 100., 120., 80.].map(|k| D::variable(k, 1));
    let rate = D::variable(-0.02, 2);
    let div = D::variable(0.04, 3);
    let engine = CosHestonEngine {
        n_terms: 2048,
        l_trunc: 12.,
    };
    for call in [true, false] {
        let (cert, bounds) = try_certified_cos_price_strip(
            &model,
            spot,
            &strikes,
            rate,
            div,
            c(1.),
            call,
            &Default::default(),
        )
        .unwrap();
        assert!(bounds.b < -80.);
        let error = bounds.certified_series_error + bounds.certified_trunc_error;
        let strip = engine.price_bates_strikes(&model, spot, rate, div, c(1.), &strikes, call);
        for (i, &k) in strikes.iter().enumerate() {
            // E[min(S_T,K)] <= S_0 exp(r-q-.1*(exp(8)-1)+160) + K P(N>20).
            // Both terms are < 1e-35. Almost all the stock moment lies above b.
            let expected = if call {
                spot * (-div).exp()
            } else {
                k * (-rate).exp()
            };
            let single = engine.price_bates(&model, spot, k, rate, div, c(1.), call);
            for price in [cert[i], strip[i], single] {
                let diff = price - expected;
                assert!(diff.val.abs() <= error, "{price:?} vs {expected:?}");
                assert!(diff.d1.iter().all(|d| d.abs() < 1e-10));
                assert!(diff.d2.iter().flatten().all(|d| d.abs() < 1e-10));
            }
        }
        assert_eq!(strip[0], strip[3]);
        assert_eq!(cert[0], cert[3]);
    }
}

#[test]
fn extended_bates_cos_keeps_fourth_jump_cumulants() {
    use ql_models::{
        BatesDetJumpModel, BatesDoubleExpModel, BatesParams, CosHestonEngine, HestonParams,
    };
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.5,
        rho: -0.5,
        sigma_v: 0.,
    };
    let engine = CosHestonEngine {
        n_terms: 2048,
        l_trunc: 12.,
    };
    for (eta, lambda) in [(1.01, 0.5), (1.1, 0.01), (1.1, 0.5)] {
        let kou = BatesDoubleExpModel::new(h, lambda, 0.5, eta, 8.);
        let reference = kou.price_fourier(100., 100., 0., 0., 1., 256, true);
        let price = kou
            .try_price_cos(100., 100., 0., 0., 1., engine, true)
            .unwrap();
        assert!(
            (price - reference).abs() < 2e-6,
            "eta={eta}, {price} vs {reference}"
        );
        let default = kou.price_cos(100., 100., 0., 0., 1., true);
        assert!(
            (default - reference).abs() < 2e-6,
            "eta={eta}, {default} vs {reference}"
        );
    }
    let c = Dual2::<1>::from_value;
    let h_ad = HestonParams {
        v0: c(h.v0),
        theta: c(h.theta),
        kappa: c(h.kappa),
        rho: c(h.rho),
        sigma_v: c(0.),
    };
    let ad = BatesDoubleExpModel::new(h_ad, c(0.5), c(0.5), Dual2::variable(1.1, 0), c(8.))
        .price_cos(c(100.), c(100.), c(0.), c(0.), c(1.), true);
    let reference = |eta| {
        BatesDoubleExpModel::new(h, 0.5, 0.5, eta, 8.)
            .price_fourier(100., 100., 0., 0., 1., 256, true)
    };
    let step = 1e-5;
    let slope = (reference(1.1 + step) - reference(1.1 - step)) / (2. * step);
    assert!((ad.d1[0] - slope).abs() < 1e-4, "{ad:?} vs {slope}");
    let jumps = BatesParams {
        heston: HestonParams { sigma_v: 0.2, ..h },
        lambda: 0.01,
        mu_j: -1.5,
        sigma_j: 0.25,
    };
    let constant = BatesDetJumpModel::new(jumps, 1., jumps.lambda);
    for call in [true, false] {
        let expected = engine.price_bates(&jumps, 100., 90., 0.01, 0.02, 1., call);
        let got = constant
            .try_price_cos(100., 90., 0.01, 0.02, 1., engine, call)
            .unwrap();
        assert!((got - expected).abs() < 1e-11, "{got} vs {expected}");
    }
}

#[test]
fn remote_cos_calls_respect_payoff_bounds() {
    use ql_models::{
        CertifiedCosConfig, CosHestonEngine, HestonParams, ModelsError,
        try_certified_cos_price_strip,
    };
    let h = HestonParams {
        v0: 0.16,
        theta: 0.16,
        kappa: 1.5,
        rho: -0.6,
        sigma_v: 1.4,
    };
    let engine = CosHestonEngine::default();
    let far = 7e19;
    let strip = engine.price_strikes(&h, 1., 0., 0., 20., &[1., far], true);
    for pv in [strip[1], engine.price(&h, 1., far, 0., 0., 20., true)] {
        assert!((0. ..=1.).contains(&pv), "{pv}");
    }

    // At a tolerance below one ulp of the strike, a rounded put can
    // produce a negative call. Never report a tighter error than that.
    let h = HestonParams {
        v0: 0.01,
        theta: 0.01,
        sigma_v: 0.1,
        ..h
    };
    let config = CertifiedCosConfig {
        eps_series: 1e-15,
        eps_trunc: 1e-15,
        max_terms: 32_768,
        ..Default::default()
    };
    match try_certified_cos_price_strip(&h, 100., &[1000., 5000.], 0., 0., 1., true, &config) {
        Ok((prices, d)) => {
            let error = d.certified_series_error + d.certified_trunc_error;
            assert!(prices.into_iter().all(|v| v >= -error && v <= 100. + error));
        }
        Err(ModelsError::InvalidInput("certified COS price violates payoff bounds")) => {}
        other => panic!("unexpected COS result {other:?}"),
    }
}
