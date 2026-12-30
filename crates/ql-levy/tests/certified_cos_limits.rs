use ql_ad::{Real, TapeScope, TapeVar};
use ql_instruments::OptionType::{Call, Put};
use ql_levy::{
    BlackScholesLevy, CirClockParams, KouJumpDiffusion, LevyModel, MertonJumpDiffusion,
    MomentCertifiedCosConfig, SatoProcess, TimeChangedLevy, try_cos_levy_certified_price_strip,
    try_cos_sato_price_strip, try_cos_sato_price_strip_simd, try_cos_tclp_price_strip,
    try_cos_tclp_price_strip_simd,
};

fn limits<M: LevyModel<f64> + Copy>(base: M, want: f64) {
    let cfg = MomentCertifiedCosConfig::default();
    let ks = [125., 125.];
    let sides = [Call, Put];
    let sato = SatoProcess::new(base, 0.65);
    let cir = TimeChangedLevy::unleveraged(base, CirClockParams::new(1., 1., 1., 0.));
    let vanilla =
        try_cos_levy_certified_price_strip(&base, 100., &ks, 0., 0., 1., Call, &cfg).unwrap();
    let s = try_cos_sato_price_strip(&sato, 100., &ks, 0., 0., 1., Call, &cfg).unwrap();
    let c = try_cos_tclp_price_strip(&cir, 100., &ks, 0., 0., 1., Call, &cfg).unwrap();
    let (sv, _) =
        try_cos_sato_price_strip_simd(&sato, 100., &ks, &sides, 0., 0., 1., &cfg).unwrap();
    let (cv, _) = try_cos_tclp_price_strip_simd(&cir, 100., &ks, &sides, 0., 0., 1., &cfg).unwrap();
    for x in [
        vanilla.prices[0],
        s.prices[0],
        c.prices[0],
        sv[0],
        cv[0],
        sv[1] - 25.,
        cv[1] - 25.,
    ] {
        assert!((x - want).abs() < 2e-12, "{x} vs {want}");
    }
}

#[test]
fn certified_cos_resolves_a_one_sided_kou_atom_in_unit_clocks() {
    limits(
        KouJumpDiffusion {
            sigma: 0.,
            lambda_j: 0.2,
            p_up: 0.,
            eta1: 5.,
            eta2: 4.,
        },
        0.,
    );
}

#[test]
fn certified_cos_resolves_a_sparse_merton_mixture_in_unit_clocks() {
    limits(
        MertonJumpDiffusion {
            sigma: 0.01,
            lambda_j: 0.2,
            mu_j: -0.3,
            delta_j: 0.1,
        },
        5.4492851509386e-7,
    );
}

#[test]
fn narrow_gaussian_across_a_wide_strike_union_is_black() {
    let spot = 100.;
    let ks = [70., spot, 125.];
    let prices = try_cos_levy_certified_price_strip(
        &BlackScholesLevy { sigma: 1e-7 },
        spot,
        &ks,
        0.,
        0.,
        1.,
        Call,
        &Default::default(),
    )
    .unwrap()
    .prices;
    let want = [30., spot * 1e-7 / std::f64::consts::TAU.sqrt(), 0.];
    for (x, y) in prices.into_iter().zip(want) {
        assert!((x - y).abs() < 1e-14, "{x} vs {y}");
    }
}

#[test]
fn adaptive_frequency_trials_leave_the_same_tape_as_the_selected_grid() {
    fn run(fixed_terms: Option<usize>) -> (usize, usize, f64) {
        let _scope = TapeScope::guard();
        let sigma = TapeScope::with_active(|t| t.input(0.2));
        let cfg = MomentCertifiedCosConfig {
            fixed_terms,
            min_terms: 8,
            ..Default::default()
        };
        let c = TapeVar::from_f64;
        let rep = try_cos_levy_certified_price_strip(
            &BlackScholesLevy { sigma },
            c(100.),
            &[c(102.)],
            c(0.),
            c(0.),
            c(1.),
            Call,
            &cfg,
        )
        .unwrap();
        let nodes = TapeScope::with_active(|t| t.len());
        (
            rep.bounds.n_terms,
            nodes,
            TapeScope::gradient_from(rep.prices[0]).gradient(sigma),
        )
    }
    let a = run(None);
    assert!(a.0 > 8);
    assert_eq!(a, run(Some(a.0)));
}

#[test]
fn positive_leverage_satisfies_the_exact_moment_horizon_close_to_stock() {
    // At eta=1+one ULP, T*=2 log((d-κ*)/sqrt(eta (eta-1))) / d.
    let m = TimeChangedLevy::heston(0.04, 0.2, 0.04, 1., 0.8);
    for (eta, horizon) in [
        (1_f64.next_up(), 60.6804941711751),
        (1.00000000000001, 54.336056688224595),
    ] {
        let (re, im) = m
            .log_char_function_shifted(0., eta, 0., 0., horizon - 1.)
            .unwrap();
        assert!(re > 0. && im.abs() < 1e-13, "{re}, {im}");
        assert!(matches!(
            m.log_char_function_shifted(0., eta, 0., 0., horizon + 1.),
            Err(ql_levy::TimeChangedSatoError::MomentStripViolated(_))
        ));
    }
    assert_eq!(
        m.log_char_function_shifted(0., 1., 0., 0., 100.).unwrap(),
        (0., 0.)
    );
}

#[test]
fn independent_stochastic_clock_right_vega_uses_the_expected_square_root() {
    // E sqrt(I) = integral (1 - Laplace_I(y²)) / (sqrt(pi) y²) dy.
    type D = ql_ad::Dual2<1>;
    let (z, o) = (D::zero(), D::one());
    let atm = D::from_value(100.);
    for (xi, want) in [
        (0.1, 39.88584805627203),
        (1., 39.083701860854006),
        (2., 37.03762535647552),
        (4., 32.20587467886699),
    ] {
        for s in [0., 1e-10, 1e-8] {
            let model = TimeChangedLevy::unleveraged(
                BlackScholesLevy {
                    sigma: D::variable(s, 0),
                },
                CirClockParams::new(o, o, o, D::from_value(xi)),
            );
            let v =
                try_cos_tclp_price_strip(&model, atm, &[atm], z, z, o, Call, &Default::default())
                    .unwrap()
                    .prices[0];
            assert!(
                (v.val - s * want).abs() < 2e-18 && (v.d1[0] - want).abs() < 2e-9,
                "{v:?} vs {want}"
            );
        }
    }
}

#[test]
fn sub_ulp_carry_is_off_the_clock_vega_kink() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_f64;
    let m = TimeChangedLevy::unleveraged(
        BlackScholesLevy {
            sigma: D::variable(0., 0),
        },
        CirClockParams::new(c(1.), c(1.), c(1.), c(2.)),
    );
    for r in [-1e-18, 1e-18] {
        let v = try_cos_tclp_price_strip(
            &m,
            c(100.),
            &[c(100.)],
            c(r),
            c(0.),
            c(1.),
            Call,
            &Default::default(),
        )
        .unwrap()
        .prices[0];
        assert_eq!((v.d1[0], v.d2[0][0]), (0., 0.));
        assert!((v.val - 100. * r.max(0.)).abs() < 1e-31);
    }
}

#[test]
fn leveraged_clock_atm_price_has_the_correct_right_curvature() {
    // At zero, for integrated return U and clock I, the first two right
    // derivatives are E[U+] and E[(U²-I) 1{U>0}]. Independently evaluated
    // from the joint Fourier-Laplace transform by Gil-Pelaez inversion.
    type D = ql_ad::Dual2<1>;
    let (z, o) = (D::zero(), D::one());
    let atm = D::from_value(100.);
    let (slope, gamma) = (36.63698456657908, 8.434109587405523);
    for s in [0., 1e-10, 1e-8] {
        let model = TimeChangedLevy::new(
            BlackScholesLevy { sigma: z },
            CirClockParams::new(o, o, o, D::from_value(2.)),
            D::variable(s, 0),
            D::from_value(0.65),
        );
        let v = try_cos_tclp_price_strip(&model, atm, &[atm], z, z, o, Call, &Default::default())
            .unwrap()
            .prices[0];
        assert!((v.d1[0] - slope - s * gamma).abs() < 2e-9, "{v:?}");
        assert!((v.d2[0][0] - gamma).abs() < 2e-7, "{v:?}");
    }
}

#[test]
fn quote_tangents_and_pullbacks_are_invariant_to_equation_units() {
    use ql_levy::{SurfaceCalibrationIftSensitivity, TimeChangedSatoError};
    for (a, b) in [(1e-290, 1e-290), (1e-160, 1e160), (1e290, 1e290)] {
        let mut op = SurfaceCalibrationIftSensitivity {
            params: vec![0.1, 0.2],
            param_names: vec!["x", "y"],
            hessian_g_theta: vec![2. * a, a, b, 3. * b],
            jac_f_sigma: vec![-5. * a, 4. * a, -a, -10. * b, 2. * b, 2. * b],
            dtheta_dsigma: Vec::new(),
        };
        let adj = op.vjp(&[1., -2.]).unwrap();
        let tangent = op.jvp(&[1., 2., -1.]).unwrap();
        for (x, y) in adj.iter().chain(&tangent).zip([-5., -2., 3., -4., 4.]) {
            assert!((x - y).abs() < 1e-12, "{x} vs {y}");
        }
        op.hessian_g_theta = vec![2. * a, a, 2. * b, b];
        assert!(matches!(
            op.vjp(&[1., -2.]),
            Err(TimeChangedSatoError::CalibrationFailed(_))
        ));
        assert!(matches!(
            op.jvp(&[1., 2., -1.]),
            Err(TimeChangedSatoError::CalibrationFailed(_))
        ));
    }
}

#[test]
fn narrow_variance_gamma_prices_retain_the_gamma_clock_half_moment() {
    use ql_levy::{VarianceGamma, try_cos_levy_price_strip};
    type D = ql_ad::Dual2<1>;
    // E sqrt(G) for G ~ Gamma(5, 0.2) is sqrt(0.2) Gamma(5.5) / Gamma(5).
    let slope = 100. * 945. / (32. * 24.) * 0.1_f64.sqrt();
    let cfg = MomentCertifiedCosConfig {
        fixed_terms: Some(1024),
        ..Default::default()
    };
    for s in [0., 1e-16, 1e-10, 1e-8, 1e-6] {
        let c = D::from_f64;
        let m = VarianceGamma {
            sigma: D::variable(s, 0),
            nu: c(0.2),
            theta: c(0.),
        };
        let cert = try_cos_levy_certified_price_strip(
            &m,
            c(100.),
            &[c(100.)],
            c(0.),
            c(0.),
            c(1.),
            Call,
            &cfg,
        )
        .unwrap();
        let std =
            try_cos_levy_price_strip(&m, c(100.), &[c(100.)], c(0.), c(0.), c(1.), Call, 1024)
                .unwrap();
        let lewis = ql_levy::lewis_levy_price_strip(
            &m,
            c(100.),
            &[c(100.)],
            c(0.),
            c(0.),
            c(1.),
            Call,
            256,
        );
        let fft = ql_levy::try_carr_madan_fft_levy_price_strip(
            &ql_levy::LevyComponent::VarianceGamma(m),
            c(100.),
            &[c(100.)],
            c(0.),
            c(0.),
            c(1.),
            Call,
            10,
            1.5,
        )
        .unwrap();
        for v in [cert.prices[0], std[0], lewis[0], fft[0]] {
            assert!(
                (v.val - s * slope).abs() <= 2e-9 * s && (v.d1[0] - slope).abs() < 2e-9,
                "{v:?} vs {slope}"
            );
            // Integrating the conditional Gaussian price gives a cubic
            // coefficient of slope/180 for a Gamma(5,0.2) clock.
            assert!((v.d2[0][0] - s * slope / 30.).abs() <= 2e-9 * s, "{v:?}");
        }
        let m = SatoProcess::new(
            VarianceGamma {
                sigma: s,
                nu: 0.2,
                theta: 0.,
            },
            0.5,
        );
        let (p, _) =
            try_cos_sato_price_strip_simd(&m, 100., &[100.], &[Put], 0., 0., 1., &cfg).unwrap();
        assert!((p[0] - s * slope).abs() <= 2e-9 * s);
    }
}

#[test]
fn narrow_vg_spot_and_volatility_greeks_share_the_gamma_clock_density() {
    type D = ql_ad::Dual2<2>;
    let c = D::from_f64;
    let slope = 945. / (32. * 24.) * 0.1_f64.sqrt();
    let density = slope / 0.9;
    for s in [1e-16, 1e-10, 1e-6] {
        let m = ql_levy::VarianceGamma {
            sigma: D::variable(s, 1),
            nu: c(0.2),
            theta: c(0.),
        };
        for side in [Call, Put] {
            let v = try_cos_levy_certified_price_strip(
                &m,
                D::variable(100., 0),
                &[c(100.)],
                c(0.),
                c(0.),
                c(1.),
                side,
                &Default::default(),
            )
            .unwrap()
            .prices[0];
            let delta = if side.is_call() { 0.5 } else { -0.5 };
            let vanna = slope - 0.5 * density;
            assert!((v.d1[0] - delta - s * vanna).abs() < 1e-13, "{v:?}");
            assert!((100. * s * v.d2[0][0] - density).abs() < 1e-12, "{v:?}");
            assert!((v.d2[0][1] - vanna).abs() < 1e-12, "{v:?}");
            assert!(
                (v.d2[1][1] - s * 100. * slope / 30.).abs() < 1e-9 * s,
                "{v:?}"
            );
        }
    }
}

#[test]
fn vg_zero_vol_right_vega_tracks_business_time_and_the_gamma_shape() {
    type D = ql_ad::Dual2<2>;
    let c = D::from_f64;
    for (nu, want, sensitivity) in [
        (0., 100. / std::f64::consts::TAU.sqrt(), -0.125),
        (1., 100. / 8_f64.sqrt(), 2. * 2_f64.ln() - 1.5),
        (2., 100. / std::f64::consts::PI, 0.25 - 0.5 * 2_f64.ln()),
    ] {
        let model = ql_levy::VarianceGamma {
            sigma: D::variable(0., 0),
            nu: D::variable(nu, 1),
            theta: c(0.),
        };
        let cir = TimeChangedLevy::unleveraged(
            model,
            CirClockParams::new(c(0.25), c(1.), c(0.25), c(0.)),
        );
        let cfg = Default::default();
        let p = try_cos_tclp_price_strip(&cir, c(100.), &[c(100.)], c(0.), c(0.), c(4.), Put, &cfg)
            .unwrap()
            .prices[0];
        let q = try_cos_sato_price_strip(
            &SatoProcess::new(model, c(0.5)),
            c(100.),
            &[c(100.)],
            c(0.),
            c(0.),
            c(4.),
            Call,
            &cfg,
        )
        .unwrap()
        .prices[0];
        for v in [p, q / 2.] {
            assert!((v.d1[0] - want).abs() < 2e-11, "{v:?}");
            assert!((v.d2[0][1] - want * sensitivity).abs() < 2e-10, "{v:?}");
        }
    }
    let _scope = TapeScope::guard();
    let sigma = TapeScope::with_active(|t| t.input(0.));
    let c = TapeVar::from_f64;
    let m = ql_levy::VarianceGamma {
        sigma,
        nu: c(2.),
        theta: c(0.),
    };
    let p = try_cos_levy_certified_price_strip(
        &m,
        c(100.),
        &[c(98.), c(100.), c(102.)],
        c(0.),
        c(0.),
        c(1.),
        Call,
        &Default::default(),
    )
    .unwrap();
    for (x, want) in p
        .prices
        .into_iter()
        .zip([0., 100. / std::f64::consts::PI, 0.])
    {
        assert!((TapeScope::gradient_from(x).gradient(sigma) - want).abs() < 1e-11);
    }
}

#[test]
fn narrow_cos_strikes_keep_one_ulp_of_moneyness() {
    let m = ql_levy::VarianceGamma {
        sigma: 1e-16,
        nu: 0.2,
        theta: 0.,
    };
    let cfg = MomentCertifiedCosConfig {
        fixed_terms: Some(1024),
        ..Default::default()
    };
    // Independent Gamma(5,0.2) quadrature of
    // E[(100-K exp(-r)+100*s*sqrt(G)*Z)+] in the small-s limit.
    for (strikes, rate, want) in [
        (
            [100_f64.next_down(), 100_f64.next_up()],
            0.,
            [145.95375021913443, 3.84520306711441],
        ),
        ([100.; 2], -m.sigma, [8.362992549786425; 2]),
        ([100.; 2], m.sigma, [108.36299254978643; 2]),
        ([200.; 2], 2_f64.ln(), [38.9108383966031; 2]),
    ] {
        let certified =
            try_cos_levy_certified_price_strip(&m, 100., &strikes, rate, 0., 1., Call, &cfg)
                .unwrap();
        let std = ql_levy::try_cos_levy_price_strip(&m, 100., &strikes, rate, 0., 1., Call, 1024)
            .unwrap();
        let (simd, _) = try_cos_sato_price_strip_simd(
            &SatoProcess::new(m, 0.5),
            100.,
            &strikes,
            &[Call, Call],
            rate,
            0.,
            1.,
            &cfg,
        )
        .unwrap();
        for prices in [certified.prices, std, simd] {
            for (price, expected) in prices.into_iter().zip(want) {
                assert!(
                    (price / m.sigma - expected).abs() < 1e-8,
                    "{price} vs {expected} * sigma"
                );
            }
        }
    }
}

#[test]
fn narrow_high_count_kou_uses_the_cumulant_grid_beyond_the_conditional_budget() {
    let cfg = MomentCertifiedCosConfig {
        fixed_terms: Some(1024),
        tail_tolerance: 0.1,
        ..Default::default()
    };
    // Conditional on n symmetric Laplace jumps, eta * sum is normal with
    // variance 2 G, G ~ Gamma(n,1). Sum E[sqrt(G)] over N ~ Poisson(100).
    let mut prob = (-100_f64).exp();
    let mut half_moment = std::f64::consts::PI.sqrt() / 2.;
    let mut mean = 0.;
    for n in 1..300 {
        prob *= 100. / n as f64;
        mean += prob * half_moment;
        half_moment *= 1. + 0.5 / n as f64;
    }
    let slope = 100. * mean / std::f64::consts::PI.sqrt();
    for eta in [1e8, 1e11] {
        let m = KouJumpDiffusion {
            sigma: 0.,
            lambda_j: 100.,
            p_up: 0.5,
            eta1: eta,
            eta2: eta,
        };
        let r =
            try_cos_levy_certified_price_strip(&m, 100., &[100.], 0., 0., 1., Call, &cfg).unwrap();
        let width = 12. * (200. + 2400_f64.sqrt()).sqrt();
        assert!((r.prices[0] * eta - slope).abs() < 1e-8, "{r:?}");
        assert!((r.bounds.certified_half_width * eta - width).abs() < 1e-10);
    }
}
