fn markovian_rough_spec<T: ql_ad::Real>(
    hurst: T,
    expiry: T,
    factors: usize,
) -> ql_models::BayerFrizGatheralMarkovianRoughSpec<T> {
    ql_models::BayerFrizGatheralMarkovianRoughSpec {
        spot: T::from_f64(100.0),
        strike: T::from_f64(100.0),
        expiry,
        rate: T::from_f64(0.03),
        div_yield: T::zero(),
        xi0: T::from_f64(0.04),
        eta: T::from_f64(0.5),
        rho: T::from_f64(-0.7),
        hurst,
        num_markov_factors: factors,
        is_call: true,
    }
}

#[test]
fn markov_gammas_match_exact_exponents_and_dual_sensitivities() {
    use ql_ad::{Dual, Real};
    use ql_models::evaluate_bayer_friz_gatheral_markovian_rough;

    let h = 0.12;
    let t = 1.7;
    for m in 2..=16 {
        let report = evaluate_bayer_friz_gatheral_markovian_rough(&markovian_rough_spec(h, t, m));
        let ad = evaluate_bayer_friz_gatheral_markovian_rough(&markovian_rough_spec(
            Dual::<2>::variable(h, 0),
            Dual::variable(t, 1),
            m,
        ));
        let rm = (1.0 + 3.2 / m as f64).min(2.5);
        let gammas: Vec<_> = (1..=m)
            .map(|k| rm.powf(k as f64 - 0.5 * (m as f64 + 1.0)))
            .collect();
        assert_eq!(report.markov_gammas.len(), m);
        assert_eq!(ad.markov_gammas.len(), m);
        for (i, &expected) in gammas.iter().enumerate() {
            let got = report.markov_gammas[i];
            assert!(
                got.to_bits().abs_diff(expected.to_bits()) <= 2,
                "m={m}, k={}: {got:.17} vs {expected:.17}",
                i + 1
            );
            assert_eq!(ad.markov_gammas[i].val, got);
            assert_eq!(ad.markov_gammas[i].d, [0.0; 2]);
        }
        if m == 2 {
            assert_eq!(
                report.markov_gammas,
                [0.6324555320336759, 1.5811388300841898]
            );
        }

        // The common prefactor cancels when normalizing weights b_i = gamma_i^(1/2-H).
        let raw: Vec<_> = gammas.iter().map(|g| g.powf(0.5 - h)).collect();
        let mut variance = 0.0;
        let mut variance_h = 0.0;
        let mut variance_t = 0.0;
        for i in 0..m {
            for j in 0..m {
                let sum = gammas[i] + gammas[j];
                let decay = (-sum * t).exp();
                let term = raw[i] * raw[j] * (1.0 - decay) / sum;
                variance += term;
                variance_h -= term * (gammas[i].ln() + gammas[j].ln());
                variance_t += raw[i] * raw[j] * decay;
            }
        }
        let scale = t.powf(h) / variance.sqrt();
        for i in 0..m {
            let weight = raw[i] * scale;
            let dh = weight * (t.ln() - gammas[i].ln() - 0.5 * variance_h / variance);
            let dt = weight * (h / t - 0.5 * variance_t / variance);
            assert!((report.markov_weights[i] - weight).abs() < 1e-13);
            assert!((ad.markov_weights[i].val - weight).abs() < 1e-13);
            assert!((ad.markov_weights[i].d[0] - dh).abs() < 1e-12);
            assert!((ad.markov_weights[i].d[1] - dt).abs() < 1e-12);
        }
        let exact = t.powf(2.0 * h);
        for got in [ad.kernel_variance_exact, ad.kernel_variance_markov] {
            assert!((got.val - exact).abs() < 1e-13);
            assert!((got.d[0] - 2.0 * t.ln() * exact).abs() < 1e-12);
            assert!((got.d[1] - 2.0 * h / t * exact).abs() < 1e-12);
        }
        assert!((ad.option_price.val - report.option_price).abs() < 1e-11);
        assert!(ad.option_price.all_lanes_finite());
    }
}

#[test]
fn markovian_rough_smile_uses_the_quoted_exponential_kernel() {
    use ql_ad::{Dual2, Jet1};
    use ql_models::evaluate_bayer_friz_gatheral_markovian_rough as evaluate;
    // Independent integration of the normalized exponential sum on [0,T].
    // The two-factor values also follow from the common-driver Bergomi model.
    for (m, t, iv, skew, ssr) in [
        (
            2,
            0.4,
            0.18797976690573037,
            -0.13152544051552396,
            1.849460983866915,
        ),
        (
            2,
            1.7,
            0.19121963776782788,
            -0.08061958048916218,
            1.5510857393384014,
        ),
        (
            16,
            1.7,
            0.19131591528651913,
            -0.08016210081282381,
            1.546065289529015,
        ),
    ] {
        let mut s = markovian_rough_spec(0.12, t, m);
        s.strike = 108.;
        let r = evaluate(&s);
        let p = ql_vol::black_scholes_price(s.spot, s.strike, iv, t, s.rate, 0., true);
        assert!((r.implied_vol - iv).abs() < 2e-14);
        assert!((r.atm_skew - skew).abs() < 2e-14);
        assert!((r.skew_stickiness_ratio_ssr - ssr).abs() < 2e-14);
        assert!((r.option_price - p).abs() < 1e-12);
    }

    let mut s = markovian_rough_spec(0.5, 1e-14, 4);
    s.rate = 0.;
    s.rho = 0.;
    let r = evaluate(&s);
    assert!((r.kernel_variance_markov / s.expiry - 1.).abs() < 1e-14);
    assert!((r.skew_stickiness_ratio_ssr - 2.).abs() < 1e-13);
    s.expiry = 1.;
    let r = evaluate(&s);
    assert_eq!(r.atm_skew, 0.);
    assert!(r.implied_vol < s.xi0.sqrt());
    s.eta = 0.;
    assert_eq!(evaluate(&s).implied_vol, s.xi0.sqrt());

    // Differentiate the two-factor flat-curve formulas with the weight
    // normalization active in both expiry and H.
    let h = Jet1::<Dual2<2>>::constant(Dual2::variable(0.12, 1));
    let t = Jet1::variable(Dual2::variable(0.4, 0));
    let mut s = markovian_rough_spec(h, t, 2);
    s.rate = Jet1::default();
    let r = evaluate(&s);
    assert!((r.implied_vol.dv.d2[0][0] + 0.014098423760640163).abs() < 1e-13);
    assert!((r.atm_skew.dv.d2[0][1] - 1.7136455761771848).abs() < 1e-13);
    assert!((r.skew_stickiness_ratio_ssr.dv.d2[0][0] + 0.1698319434075738).abs() < 1e-12);
}

#[test]
fn markovian_rough_quote_reprices_even_below_the_nonpositive_guard() {
    use ql_models::evaluate_bayer_friz_gatheral_markovian_rough as evaluate;
    let mut s = markovian_rough_spec(0.12, 1., 4);
    s.rate = 0.;
    s.rho = 0.;
    for (eta, xi0, expected) in [(0., 1e-20, 1e-10), (100., 0.04, 1e-8)] {
        s.eta = eta;
        s.xi0 = xi0;
        let r = evaluate(&s);
        assert_eq!(r.implied_vol, expected);
        let p =
            ql_vol::black_scholes_price(s.spot, s.strike, r.implied_vol, s.expiry, 0., 0., true);
        assert_eq!(r.option_price, p);
    }
    s.eta = f64::NAN;
    let r = evaluate(&s);
    assert!(r.implied_vol.is_nan() && r.option_price.is_nan());
}

#[test]
fn bergomi_diffusion_limit_matches_one_exponential_factor() {
    use ql_models::{Bergomi2FParams, bergomi_2f_smile_moments_bg};
    use ql_vol::{
        BourgeyGatheralBergomiGuyonSmileSpec, evaluate_bourgey_gatheral_bergomi_guyon_expansion,
    };
    for x in [0., 1e-12, 0.1, 1., 1.00001, 4., 128.] {
        let t = 0.35;
        let p = Bergomi2FParams {
            xi0: 0.04,
            omega: 0.5,
            theta: 0.,
            k1: x / t,
            k2: 1.,
            rho12: 0.,
            rho_s1: -0.7,
            rho_s2: 0.,
        };
        let (atm, skew, curv) = bergomi_2f_smile_moments_bg(&p, t);
        let r = evaluate_bourgey_gatheral_bergomi_guyon_expansion(
            &BourgeyGatheralBergomiGuyonSmileSpec {
                forward_price: 100.,
                strike_price: 100.,
                maturity: t,
                initial_instantaneous_vol: p.xi0.sqrt(),
                vol_of_vol_eta: p.omega,
                spot_vol_corr_rho: p.rho_s1,
                hurst_exponent: 0.5,
                mean_reversion_lambda: p.k1,
            },
        );
        for (lhs, rhs) in [
            (r.strike_implied_vol, atm),
            (r.atm_skew_st, skew),
            (r.atm_curvature_kt, curv),
        ] {
            assert!((lhs - rhs).abs() < 2e-14, "x={x} got {lhs}, expected {rhs}");
        }
    }
}

mod hybrid_suite {
    use ql_models::{AnalyticBsmHullWhiteEngine, CosHestonHullWhiteEngine, HestonHullWhiteParams};

    #[test]
    fn hybrid_zero_rate_factor_reduces_to_heston() {
        let p = HestonHullWhiteParams {
            v0: 0.04,
            kappa_v: 1.5,
            theta_v: 0.04,
            xi_v: 0.3,
            kappa_r: 0.1,
            eta_r: 0.0,
            rho_sv: -0.7,
            rho_sr: 0.0,
        };
        let e = CosHestonHullWhiteEngine::default();
        let x = e.price(&p, 100.0, 100.0, 0.03, 0.0, 1.0, true);
        assert!(x.is_finite() && x > 0.0);
        assert!(AnalyticBsmHullWhiteEngine::effective_variance(0.2, 0.1, 0.0, 0.0, 1.0) > 0.0);
    }
}

mod models_suite {
    use ql_ad::*;
    use ql_curves::DiscountCurve;
    use ql_models::*;
    use ql_time::Date;

    fn complex_fn<T: Real>(re: T, im: T) -> Complex<T> {
        let z = Complex::new(re, im);
        (z.exp() + z.ln()) * z.sqrt() / (z + Complex::from_f64(0.5, -0.2))
    }

    #[test]
    fn complex_functions_keep_finite_results_outside_the_squaring_range() {
        for scale in [1e-200, 1e200] {
            let z = Complex::<f64>::from_f64(3. * scale, 4. * scale);
            assert!((z.abs() / scale - 5.).abs() < 1e-14);
            let root = z.sqrt();
            assert!((root.re / scale.sqrt() - 2.).abs() < 1e-14);
            assert!((root.im / scale.sqrt() - 1.).abs() < 1e-14);
            let ratio = z / z.conj();
            assert!((ratio.re + 0.28).abs() < 1e-14 && (ratio.im - 0.96).abs() < 1e-14);
            assert!((z.ln().re - (5. * scale).ln()).abs() < 1e-13);
        }
        let axis = Complex::new(Dual2::<1>::variable(1e-200, 0), Dual2::one()).arg();
        assert_eq!(axis.d1[0], -1.);
        assert!(axis.all_lanes_finite());
        let large = Complex::new(1e308, 1e308) / Complex::new(10., 10.);
        assert!((large.re / 1e307 - 1.).abs() < 1e-15 && large.im == 0.);
        let large = Complex::new(1., 1.) / Complex::new(1e-308, 1e-308);
        assert!((large.re / 1e308 - 1.).abs() < 1e-15 && large.im == 0.);
    }

    #[test]
    fn complex_ad_first_and_second_derivatives_match_fd() {
        let x0 = 1.2;
        let y0 = 0.4;
        let w = complex_fn(Dual2::<2>::variable(x0, 0), Dual2::<2>::variable(y0, 1));
        let h = 1e-5;

        let fx_re = (complex_fn(x0 + h, y0).re - complex_fn(x0 - h, y0).re) / (2.0 * h);
        let fy_re = (complex_fn(x0, y0 + h).re - complex_fn(x0, y0 - h).re) / (2.0 * h);
        let fxx_re = (complex_fn(x0 + h, y0).re - 2.0 * complex_fn(x0, y0).re
            + complex_fn(x0 - h, y0).re)
            / (h * h);
        let fxy_re = (complex_fn(x0 + h, y0 + h).re
            - complex_fn(x0 + h, y0 - h).re
            - complex_fn(x0 - h, y0 + h).re
            + complex_fn(x0 - h, y0 - h).re)
            / (4.0 * h * h);

        assert!((w.re.d1[0] - fx_re).abs() < 1e-8);
        assert!((w.re.d1[1] - fy_re).abs() < 1e-8);
        assert!((w.re.d2[0][0] - fxx_re).abs() < 1e-5);
        assert!((w.re.d2[0][1] - fxy_re).abs() < 1e-5);
    }

    #[test]
    fn cos_heston_parity_and_dual5_sensitivities_match_fd() {
        let base = [0.04, 1.5, 0.04, 0.3, -0.7];
        let p_f64 = HestonParams {
            v0: base[0],
            kappa: base[1],
            theta: base[2],
            sigma_v: base[3],
            rho: base[4],
        };
        let e = CosHestonEngine::default();
        let c = e.price(&p_f64, 100.0, 100.0, 0.02, 0.01, 1.0, true);
        let put = e.price(&p_f64, 100.0, 100.0, 0.02, 0.01, 1.0, false);
        let parity = 100.0 * (-0.01f64).exp() - 100.0 * (-0.02f64).exp();
        assert!((c - put - parity).abs() < 1e-12);

        let p_dual = HestonParams {
            v0: Dual::<5>::variable(base[0], 0),
            kappa: Dual::<5>::variable(base[1], 1),
            theta: Dual::<5>::variable(base[2], 2),
            sigma_v: Dual::<5>::variable(base[3], 3),
            rho: Dual::<5>::variable(base[4], 4),
        };
        let c_ad = e.price(
            &p_dual,
            Dual::from_value(100.0),
            Dual::from_value(100.0),
            Dual::from_value(0.02),
            Dual::from_value(0.01),
            Dual::from_value(1.0),
            true,
        );
        assert!((c_ad.val - c).abs() < 1e-12);

        let h = 1e-6;
        for idx in 0..5 {
            let mut p_plus = base;
            let mut p_minus = base;
            p_plus[idx] += h;
            p_minus[idx] -= h;
            let c_p = e.price(
                &HestonParams {
                    v0: p_plus[0],
                    kappa: p_plus[1],
                    theta: p_plus[2],
                    sigma_v: p_plus[3],
                    rho: p_plus[4],
                },
                100.0,
                100.0,
                0.02,
                0.01,
                1.0,
                true,
            );
            let c_m = e.price(
                &HestonParams {
                    v0: p_minus[0],
                    kappa: p_minus[1],
                    theta: p_minus[2],
                    sigma_v: p_minus[3],
                    rho: p_minus[4],
                },
                100.0,
                100.0,
                0.02,
                0.01,
                1.0,
                true,
            );
            let fd = (c_p - c_m) / (2.0 * h);
            assert!(
                (c_ad.d[idx] - fd).abs() < 1e-5,
                "idx {idx}: ad={} fd={}",
                c_ad.d[idx],
                fd
            );
        }
    }

    #[test]
    fn heston_stock_moment_and_frequency_sensitivity_survive_negative_share_measure_speed() {
        type D = Dual2<2>;
        let c = D::from_value;
        let p = HestonParams {
            v0: D::variable(0.04, 0),
            kappa: c(0.25),
            theta: c(0.04),
            sigma_v: c(2.),
            rho: c(0.75),
        };
        let z = Complex::from_f64(0., -1.);
        let t = 32.;
        let stock = p.char_func_unit_spot(z, c(0.03), c(0.01), c(t));
        assert!((stock.re.val - (0.02 * t).exp()).abs() < 1e-14, "{stock:?}");
        assert_eq!(stock.re.d1, [0.; 2]);
        assert_eq!(stock.im.val, 0.);

        // d phi(u-i)/du at zero is i times the share-measure mean log return.
        let u = Complex::new(D::variable(0., 1), c(-1.));
        let ptd = PiecewiseTimeDependentHestonModel::from_constant(&p, vec![0., t]);
        let growth = p.rho.val * p.sigma_v.val - p.kappa.val;
        let duration = (growth * t).exp_m1() / growth;
        let integrated_v =
            p.v0.val * duration + p.kappa.val * p.theta.val * (duration - t) / growth;
        for stock in [
            p.char_func_unit_forward(u, c(t)),
            ptd.char_func_zero_rate(u, c(t)),
        ] {
            assert!(
                stock.re.all_lanes_finite() && stock.im.all_lanes_finite(),
                "{stock:?}"
            );
            assert!((stock.im.d1[1] / integrated_v - 0.5).abs() < 1e-13);
            assert!((stock.im.d2[0][1] / duration - 0.5).abs() < 1e-13);
        }
        assert_eq!(ptd.char_func_zero_rate(z, c(1000.)).re.val, 1.);
    }

    #[test]
    fn calibrate_heston_recovers_synthetic_surface() {
        let true_params = HestonParams {
            v0: 0.04,
            kappa: 1.8,
            theta: 0.045,
            sigma_v: 0.35,
            rho: -0.65,
        };
        let engine = CosHestonEngine::default();
        let mut quotes = Vec::new();
        for &expiry in &[0.5, 1.0] {
            for &strike in &[85.0, 95.0, 100.0, 105.0, 115.0] {
                let price = engine.price(&true_params, 100.0, strike, 0.03, 0.0, expiry, true);
                quotes.push(HestonMarketQuote {
                    strike,
                    expiry,
                    market_price: price,
                    is_call: true,
                });
            }
        }
        let guess = HestonParams {
            v0: 0.035,
            kappa: 1.4,
            theta: 0.04,
            sigma_v: 0.30,
            rho: -0.55,
        };
        let cal = calibrate_heston(100.0, 0.03, 0.0, guess, &quotes).unwrap();
        assert!(cal.rmse < 1e-4, "rmse={}", cal.rmse);
        for start in [
            HestonParams { v0: 0., ..guess },
            HestonParams { rho: -1., ..guess },
        ] {
            let fit = calibrate_heston(100., 0.03, 0., start, &quotes).unwrap();
            assert!(fit.rmse < 1e-8, "{fit:?}");
        }

        // Moving all quotes along the same model parameter should recover it.
        let h = 1e-5;
        let direction: Vec<_> = quotes
            .iter()
            .map(|q| {
                let price = |kappa| {
                    engine.price(
                        &HestonParams {
                            kappa,
                            ..cal.params
                        },
                        100.,
                        q.strike,
                        0.03,
                        0.,
                        q.expiry,
                        q.is_call,
                    )
                };
                (price(cal.params.kappa + h) - price(cal.params.kappa - h)) / (2. * h)
            })
            .collect();
        let risk = cal.sensitivity.jvp(&direction);
        for (&value, expected) in risk.iter().zip([0., 1., 0., 0., 0.]) {
            assert!((value - expected).abs() < 1e-5, "{risk:?}");
        }

        for scale in [1e-8, 1e6] {
            let scaled: Vec<_> = quotes
                .iter()
                .map(|q| HestonMarketQuote {
                    strike: q.strike * scale,
                    market_price: q.market_price * scale,
                    ..*q
                })
                .collect();
            let start = HestonParams {
                kappa: 1.79,
                ..true_params
            };
            let fit = calibrate_heston(100. * scale, 0.03, 0., start, &scaled).unwrap();
            assert!((fit.params.kappa - 1.8).abs() < 1e-7, "{fit:?}");
            assert!(fit.rmse / scale < 1e-8);
            let bump: Vec<_> = direction.iter().map(|d| d * scale).collect();
            assert!((fit.sensitivity.jvp(&bump)[1] - 1.).abs() < 1e-5);
        }

        // An exact fit to one repeated quote does not determine five parameters.
        assert!(matches!(
            calibrate_heston(100., 0.03, 0., true_params, &[quotes[0]; 5]),
            Err(ql_math::MathError::Singular)
        ));
    }

    fn mixed_heston_quotes(noise: f64, unit: f64) -> Vec<HestonMarketQuote> {
        // Lewis integral of the Heston characteristic function on the half line,
        // v0=.04, kappa=1.8, theta=.045, sigma=.35, rho=-.65. Puts below 100.
        let prices = [
            0.3799682008903176,
            1.9130458162322697,
            4.183351521931073,
            1.9611291832945597,
            0.2031257995351865,
            1.1102613075562147,
            3.1952212409177037,
            6.02166952737241,
            3.615913425017524,
            0.916193636497141,
            2.3620870232362705,
            4.918664169597378,
            8.76371863494721,
            6.269569832530706,
            2.7650318731253236,
            4.169666520936957,
            7.128350884261181,
            12.896141467523691,
            10.429949566861396,
            6.46588003410092,
        ];
        prices
            .into_iter()
            .enumerate()
            .map(|(i, p)| {
                let strike = [85., 95., 100., 105., 115.][i % 5];
                HestonMarketQuote {
                    strike: strike * unit,
                    expiry: [0.25, 0.5, 1., 2.][i / 5],
                    market_price: (p + ((i * 13 % 7) as f64 - 3.) * noise) * unit,
                    is_call: strike >= 100.,
                }
            })
            .collect()
    }

    #[test]
    fn heston_calibration_recovers_a_clipped_trial_and_mixed_quote_risk() {
        let start = HestonParams {
            v0: 0.04,
            kappa: 1.8,
            theta: 0.,
            sigma_v: 0.35,
            rho: -0.65,
        };
        let exact = calibrate_heston(
            100.,
            0.03,
            0.01,
            HestonParams {
                theta: 0.045,
                rho: 1.,
                ..start
            },
            &mixed_heston_quotes(0., 1.),
        )
        .unwrap();
        assert!(exact.rmse < 1e-8);
        assert!((exact.params.kappa - 1.8).abs() < 2e-8);
        for unit in [1., 1e-120, 1e120] {
            let q = mixed_heston_quotes(0.002, unit);
            let seed = if unit == 1. {
                start
            } else {
                HestonParams {
                    theta: 0.045,
                    ..start
                }
            };
            let fit = calibrate_heston(100. * unit, 0.03, 0.01, seed, &q).unwrap();
            // Nonzero residual. Independent Lewis prices and finite differences
            // of the normal equations include the residual-weighted curvature.
            assert!((fit.rmse / unit - 0.003340960368000895).abs() < 1e-8);
            let mut direction = [0.; 20];
            direction[7] = unit;
            let risk = fit.sensitivity.jvp(&direction);
            let expected = [
                0.002125865313360337,
                -0.08567726085693289,
                -0.0035511081688324913,
                -0.16968814073902522,
                -0.2656097164177395,
            ];
            for (&v, w) in risk.iter().zip(expected) {
                assert!((v - w).abs() < 1e-6, "{v} vs {w}");
            }
            let adjoint = fit.sensitivity.vjp(&[0., 1., 0., 0., 0.]);
            assert!((adjoint[7] * unit - risk[1]).abs() < 1e-12);
            if unit == 1. {
                // Strike ordering and each single-strike COS window are unchanged.
                let p = fit.params;
                let model = HestonParams {
                    v0: Dual2::<5>::variable(p.v0, 0),
                    kappa: Dual2::variable(p.kappa, 1),
                    theta: Dual2::variable(p.theta, 2),
                    sigma_v: Dual2::variable(p.sigma_v, 3),
                    rho: Dual2::variable(p.rho, 4),
                };
                let c = Dual2::from_value;
                for (i, quote) in q.iter().enumerate() {
                    let single = CosHestonEngine::default().price(
                        &model,
                        c(100.),
                        c(quote.strike),
                        c(0.03),
                        c(0.01),
                        c(quote.expiry),
                        quote.is_call,
                    );
                    for (j, delta) in single.d1.into_iter().enumerate() {
                        assert_eq!(fit.sensitivity.j_q[(j, i)], -delta);
                    }
                }
            }
        }
    }

    #[test]
    fn heston_fit_on_a_bound_does_not_quote_an_unconstrained_risk() {
        let p = HestonParams {
            v0: 0.04,
            kappa: 1.8,
            theta: 0.045,
            sigma_v: 0.35,
            rho: -0.995,
        };
        let mut quotes = mixed_heston_quotes(0., 1.);
        for q in &mut quotes {
            q.market_price = CosHestonEngine::default()
                .price(&p, 100., q.strike, 0.03, 0.01, q.expiry, q.is_call);
        }
        let seed = HestonParams {
            v0: 0.035,
            kappa: 1.4,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.55,
        };
        let _guard = TapeScope::guard_with_capacity(64);
        let anchor = TapeScope::with_active(|t| t.input(2.));
        let before = TapeScope::with_active(|t| t.len());
        for x in [p, seed] {
            assert!(matches!(
                calibrate_heston(100., 0.03, 0.01, x, &quotes),
                Err(ql_math::MathError::Singular)
            ));
            assert_eq!(TapeScope::with_active(|t| t.len()), before);
        }
        assert_eq!(TapeScope::gradient_from(anchor * 3.).gradient(anchor), 3.);
    }

    #[test]
    fn hull_white_swaption_jamshidian_ad_matches_fd() {
        let ref_date = Date::from_ymd(2024, 1, 1).unwrap();
        let curve_f64 = DiscountCurve::new(
            ref_date,
            vec![1.0, 2.0, 3.0, 4.0],
            vec![
                (-0.03f64).exp(),
                (-0.06f64).exp(),
                (-0.09f64).exp(),
                (-0.12f64).exp(),
            ],
        );
        let curve_ad = DiscountCurve::new(
            ref_date,
            vec![1.0, 2.0, 3.0, 4.0],
            vec![
                Dual::<2>::from_value((-0.03f64).exp()),
                Dual::<2>::from_value((-0.06f64).exp()),
                Dual::<2>::from_value((-0.09f64).exp()),
                Dual::<2>::from_value((-0.12f64).exp()),
            ],
        );

        let a0 = 0.08;
        let sig0 = 0.012;
        let hw_ad = HullWhite1F {
            a: Dual::<2>::variable(a0, 0),
            sigma: Dual::<2>::variable(sig0, 1),
        };
        let pay_times = [2.0, 3.0, 4.0];
        let accruals = [1.0, 1.0, 1.0];
        let swaption_ad = hw_ad
            .swaption_jamshidian(
                &curve_ad,
                1.0,
                &pay_times,
                &accruals,
                Dual::from_value(0.03),
                true,
            )
            .unwrap();

        let h = 1e-6;
        let price_fn = |a: f64, sigma: f64| {
            HullWhite1F { a, sigma }
                .swaption_jamshidian(&curve_f64, 1.0, &pay_times, &accruals, 0.03, true)
                .unwrap()
        };
        let da_fd = (price_fn(a0 + h, sig0) - price_fn(a0 - h, sig0)) / (2.0 * h);
        let dsig_fd = (price_fn(a0, sig0 + h) - price_fn(a0, sig0 - h)) / (2.0 * h);

        assert!((swaption_ad.d[0] - da_fd).abs() < 1e-6);
        assert!((swaption_ad.d[1] - dsig_fd).abs() < 1e-6);
    }

    #[test]
    fn lifted_heston_n1_matches_classical() {
        let p = HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.7,
        };
        let l = LiftedHestonParams {
            v0: p.v0,
            lambda: p.kappa,
            theta: p.theta,
            nu: p.sigma_v,
            rho: p.rho,
            hurst: 0.1,
            n_factors: 1,
            r_n: 2.5,
        };
        let a = CosHestonEngine::default().price(&p, 100., 100., 0.02, 0., 1., true);
        let b = lifted_heston_cos_price(100., 100., 1., 0.02, 0., &l, 160, 12., 128, true);
        assert_eq!(a, b);
    }

    #[test]
    fn lifted_heston_stiff_and_classical_limits() {
        let p = LiftedHestonParams {
            v0: 0.04,
            lambda: 30.,
            theta: 0.04,
            nu: 0.,
            rho: -0.7,
            hurst: 0.05,
            n_factors: 1,
            r_n: 2.,
        };
        // With flat deterministic variance all kernels have the same transform.
        let expected = Complex::from_f64(-0.4, -0.4).exp();
        let bs = ql_vol::black_scholes_price(100., 100., 0.2, 20., 0., 0., true);
        for n_factors in [1, 20] {
            let p = LiftedHestonParams { n_factors, ..p };
            let cf = lifted_heston_char_func_unit_spot(1., 20., 0., 0., &p, 64);
            assert!((cf - expected).abs() < 1e-12, "{cf:?}");
            let call = lifted_heston_cos_price(100., 100., 20., 0., 0., &p, 160, 12., 64, true);
            let strip =
                lifted_heston_cos_price_strip(100., &[100.], 20., 0., 0., &p, 160, 12., 64, true);
            for price in [call, strip[0]] {
                assert!((price - bs).abs() < 1e-9, "{price} vs {bs}");
            }
        }
        let p = LiftedHestonParams {
            n_factors: 20,
            lambda: 1.5,
            nu: 0.4,
            ..p
        };
        // DOP853 applied to the factor ODE and original g0 convolution
        // (Abi Jaber, Lifting the Heston model, equations 2.10–2.12).
        for (u, re, im, tol) in [
            (1., 0.9783643571462877, -0.017272790314191704, 5e-8),
            (10., 0.261915400304146, 0.17946465135375225, 1e-5),
            (40., 0.0014337633684452843, -0.0009328101822765545, 2e-6),
            (80., 7.750835930721551e-7, 5.414964356098889e-7, 4e-9),
        ] {
            let reference = Complex::from_f64(re, im);
            for (steps, target) in [(64, tol), (256, tol * 0.2)] {
                let cf = lifted_heston_char_func_unit_spot(u, 1., 0., 0., &p, steps);
                assert!((cf - reference).abs() < target, "{u} {steps} {cf:?}");
            }
        }
        let price =
            |steps| lifted_heston_cos_price(100., 100., 1., 0., 0., &p, 160, 12., steps, true);
        assert!((price(64) - price(256)).abs() < 1e-3);
    }

    #[test]
    fn lifted_heston_vol_of_vol_jets_match_tangent_ode() {
        type D = ql_ad::Dual2<1>;
        let c = D::from_value;
        // First and second variations of the factor ODE, integrated with DOP853.
        for (nu, d_re, d_im, dd_re, dd_im) in [
            (
                0.,
                0.06742337776365993,
                0.6697506913812397,
                1.629078646182428,
                -0.31708521085737407,
            ),
            (
                0.4,
                0.46415621507791294,
                0.29545546110902143,
                0.060069521469025666,
                -1.0957830330881437,
            ),
        ] {
            let p = LiftedHestonParams {
                v0: c(0.04),
                theta: c(0.04),
                lambda: c(1.5),
                rho: c(-0.7),
                nu: D::variable(nu, 0),
                hurst: 0.05,
                n_factors: 20,
                r_n: 2.,
            };
            let cf = lifted_heston_char_func_unit_spot(c(10.), c(1.), c(0.), c(0.), &p, 1024);
            for (jet, d, dd) in [(cf.re, d_re, dd_re), (cf.im, d_im, dd_im)] {
                assert!((jet.d1[0] - d).abs() < 3e-7, "{jet:?}");
                assert!((jet.d2[0][0] - dd).abs() < 1e-6, "{jet:?}");
            }
        }
    }

    #[test]
    fn lifted_heston_kernel_narrow_geometric_intervals() {
        let ratio = 1_f64.next_up();
        let (c, g) = lifted_heston_kernel(0.05, 20, ratio);
        // As the geometric interval shrinks each barycentre tends to 1.
        assert!(c.iter().all(|w| *w > 0.));
        assert!(g.iter().all(|x| (x - 1.).abs() < 1e-14));
    }

    #[test]
    fn rough_heston_dual5_sensitivities_match_fd_and_short_dated_skew() {
        let base = [0.04, 1.5, 0.04, 0.3, -0.7];
        let make = |x: [f64; 5]| LiftedHestonParams {
            v0: x[0],
            lambda: x[1],
            theta: x[2],
            nu: x[3],
            rho: x[4],
            hurst: 0.1,
            n_factors: 8,
            r_n: 2.5,
        };
        let p = make(base);
        let call = lifted_heston_cos_price(100.0, 100.0, 1.0, 0.02, 0.0, &p, 128, 10.0, 64, true);
        let put = lifted_heston_cos_price(100.0, 100.0, 1.0, 0.02, 0.0, &p, 128, 10.0, 64, false);
        assert!(call > 0.0 && put > 0.0);
        assert!((call - put - (100.0 * (-0.0f64).exp() - 100.0 * (-0.02f64).exp())).abs() < 1e-10);
        let p1 = LiftedHestonParams { n_factors: 1, ..p };
        let classical =
            lifted_heston_cos_price(100.0, 100.0, 1.0, 0.02, 0.0, &p1, 128, 10.0, 64, true);
        assert!((call - classical).abs() > 1e-3);
        let pd = LiftedHestonParams {
            v0: Dual::<5>::variable(base[0], 0),
            lambda: Dual::<5>::variable(base[1], 1),
            theta: Dual::<5>::variable(base[2], 2),
            nu: Dual::<5>::variable(base[3], 3),
            rho: Dual::<5>::variable(base[4], 4),
            hurst: 0.1,
            n_factors: 8,
            r_n: 2.5,
        };
        let ad = lifted_heston_cos_price(
            Dual::from_value(100.0),
            Dual::from_value(100.0),
            Dual::from_value(1.0),
            Dual::from_value(0.02),
            Dual::from_value(0.0),
            &pd,
            128,
            10.0,
            64,
            true,
        );
        let h = 1e-6;
        for j in 0..5 {
            let mut xp = base;
            let mut xm = base;
            xp[j] += h;
            xm[j] -= h;
            let fp = lifted_heston_cos_price(
                100.0,
                100.0,
                1.0,
                0.02,
                0.0,
                &make(xp),
                128,
                10.0,
                64,
                true,
            );
            let fm = lifted_heston_cos_price(
                100.0,
                100.0,
                1.0,
                0.02,
                0.0,
                &make(xm),
                128,
                10.0,
                64,
                true,
            );
            assert!((ad.d[j] - (fp - fm) / (2.0 * h)).abs() < 1e-4, "j={j}");
        }
    }

    #[test]
    fn rbergomi_and_slv_particle_invariants() {
        let p = ql_models::RoughBergomiParams {
            xi0: 0.04,
            eta: 1.2,
            rho: -0.7,
            hurst: 0.1,
        };
        let call = ql_models::rbergomi_hybrid_mc_price(
            100.0, 100.0, 1.0, 0.02, 0.0, &p, 16, 128, true, 42,
        );
        let put = ql_models::rbergomi_hybrid_mc_price(
            100.0, 100.0, 1.0, 0.02, 0.0, &p, 16, 128, false, 42,
        );
        let parity = call - put - (100.0 - 100.0 * (-0.02_f64).exp());
        assert!(call > 0.0 && put > 0.0 && parity.abs() < 1e-10);

        let heston = ql_models::HestonParams {
            v0: 0.04,
            kappa: 2.0,
            theta: 0.04,
            sigma_v: 0.3,
            rho: -0.5,
        };
        let slv = ql_models::calibrate_slv_particle_leverage(
            100.0,
            0.02,
            0.0,
            1.0,
            &heston,
            0.5,
            |_, _| 0.2,
            16,
            64,
            3,
            7,
        );
        let slv_px =
            ql_models::price_slv_european_mc(&slv, 100.0, 100.0, 0.02, 0.0, 1.0, 128, true, 11);
        assert!(
            slv.slices
                .iter()
                .flat_map(|slice| slice.leverage.iter())
                .all(|&l| l > 0.2 && l < 5.0)
        );
        assert!(slv_px > 5.0 && slv_px < 20.0);
    }
}

mod cheyette_regressions {
    use ql_ad::{Dual, Real};
    use ql_models::{
        GairatPolalaCheyetteCapletSpec,
        evaluate_gairat_polala_cheyette_local_vol_caplet as evaluate,
    };

    fn spec<T: Real>(
        k: T,
        fixing: f64,
        accrual: f64,
        offset: f64,
    ) -> GairatPolalaCheyetteCapletSpec<T> {
        GairatPolalaCheyetteCapletSpec {
            forward_rate: T::from_f64(0.03),
            strike_rate: T::from_f64(0.03 + offset),
            fixing_time_t1: T::from_f64(fixing),
            payment_time_t2: T::from_f64(fixing + accrual),
            mean_reversion_kappa: k,
            initial_sigma0: T::from_f64(0.01),
            initial_skew_b: T::from_f64(0.2),
            target_atm_normal_vol: T::from_f64(0.012),
            target_otm_normal_vol: T::from_f64(if offset == 0.0 { 0.012 } else { 0.014 }),
            discount_factor_t2: T::from_f64(0.95),
        }
    }

    #[test]
    fn fixing_clock_signed_skew_and_zero_expiry() {
        for (t, tau) in [(2.0_f64, 0.5_f64), (0.25, 1.0), (4.0, 0.25)] {
            let report = evaluate(&spec(0.0, t, tau, 0.0));
            let expected = 0.95 * tau * 0.012 * t.sqrt() / (2.0 * std::f64::consts::PI).sqrt();
            assert!((report.bachelier_caplet_pv - expected).abs() < 1e-14);
            let mut dual = spec(Dual::<1>::zero(), t, tau, 0.0);
            dual.fixing_time_t1 = Dual::variable(t, 0);
            dual.payment_time_t2 = dual.fixing_time_t1 + tau;
            let pv = evaluate(&dual).bachelier_caplet_pv;
            assert!((pv.d[0] - expected / (2.0 * t)).abs() < 1e-14);
        }
        for offset in [-0.04, -0.005, -1e-9, 1e-9, 0.005] {
            let s = spec(0.0, 2.0, 0.5, offset);
            let report = evaluate(&s);
            let relative_offset = (s.strike_rate - s.forward_rate) / s.forward_rate;
            let expected = 0.012 + 0.002 * (relative_offset.abs() / 1e-6).min(1.0);
            assert!((report.calibrated_normal_vol - expected).abs() < 1e-14);
            assert_eq!(report.calibrated_skew_b.signum(), offset.signum());
        }
        for offset in [-0.005_f64, 0.0, 0.005] {
            let report = evaluate(&spec(0.0, 0.0, 0.5, offset));
            assert!((report.bachelier_caplet_pv - 0.95 * 0.5 * (-offset).max(0.0)).abs() < 1e-15);
            assert!(report.calibrated_sigma0.is_finite());
        }
    }

    #[test]
    fn zero_mean_reversion_value_and_ad_limits() {
        let (t, tau) = (2.0_f64, 0.5_f64);
        let zero = evaluate(&spec(Dual::<1>::variable(0.0, 0), t, tau, 0.005));
        assert!((zero.bond_vol_factor_b.val - tau).abs() < 1e-15);
        assert!((zero.bond_vol_factor_b.d[0] + tau * tau / 2.0).abs() < 1e-15);
        let sigma2 = 0.01_f64.powi(2);
        let expected_y = sigma2 * t * (1.0 + 1.5 * 0.2_f64.powi(2) * sigma2 * t);
        let expected_dy = -sigma2 * t * t * (1.0 + 3.0 * 0.2_f64.powi(2) * sigma2 * t);
        assert!((zero.deterministic_auxiliary_y_bar.val - expected_y).abs() < 1e-15);
        assert!((zero.deterministic_auxiliary_y_bar.d[0] - expected_dy).abs() < 1e-15);
        for k in [
            1e-10,
            0.9999e-4 / (2.0 * t),
            1.0001e-4 / (2.0 * t),
            0.9999e-4 / tau,
            1.0001e-4 / tau,
            0.1,
        ] {
            let ad = evaluate(&spec(Dual::<1>::variable(k, 0), t, tau, 0.005));
            let expected_b = -(-k * tau).exp_m1() / k;
            let expected_q = -(-2.0 * k * t).exp_m1() / (2.0 * k);
            let expected_y =
                sigma2 * expected_q * (1.0 + 1.5 * 0.2_f64.powi(2) * sigma2 * expected_q);
            assert!((ad.bond_vol_factor_b.val - expected_b).abs() < 1e-12);
            assert!((ad.deterministic_auxiliary_y_bar.val - expected_y).abs() < 1e-15);
            let h = if k < 1e-8 { 1e-11 } else { 1e-7 };
            let up = evaluate(&spec(k + h, t, tau, 0.005));
            let down = evaluate(&spec(k - h, t, tau, 0.005));
            let fd = (up.calibrated_sigma0 - down.calibrated_sigma0) / (2.0 * h);
            assert!(
                (ad.calibrated_sigma0.d[0] - fd).abs() < 2e-7,
                "{k}: {ad:?} FD {fd}"
            );
            assert!((ad.bachelier_caplet_pv.val - zero.bachelier_caplet_pv.val).abs() < 1e-14);
            if k < 1e-8 {
                assert!((ad.calibrated_sigma0.val - zero.calibrated_sigma0.val).abs() < 1e-10);
                assert!((ad.calibrated_sigma0.d[0] - zero.calibrated_sigma0.d[0]).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn rejects_invalid_caplet_domain() {
        let mutations: &[fn(&mut GairatPolalaCheyetteCapletSpec)] = &[
            |s| s.forward_rate = 0.0,
            |s| s.forward_rate = -0.01,
            |s| s.strike_rate = f64::NAN,
            |s| s.fixing_time_t1 = -1.0,
            |s| s.payment_time_t2 = s.fixing_time_t1,
            |s| s.mean_reversion_kappa = -0.01,
            |s| s.initial_sigma0 = -0.01,
            |s| s.target_atm_normal_vol = 0.0,
            |s| s.target_otm_normal_vol = 0.0,
            |s| s.discount_factor_t2 = f64::INFINITY,
        ];
        for mutate in mutations {
            let mut s = spec(0.1, 2.0, 0.5, 0.005);
            mutate(&mut s);
            assert!(std::panic::catch_unwind(|| evaluate(&s)).is_err());
        }
    }
}

#[test]
fn andreasen_huge_validates_prior_and_preserves_zero_time_identity() {
    use ql_ad::{Dual, Real};
    use ql_models::{AndreasenHugeGridSpec, solve_andreasen_huge_step};
    let spec = AndreasenHugeGridSpec {
        forward: 100.0,
        rate: 0.03,
        dt: 0.0,
        strike_min: 80.0,
        strike_max: 120.0,
        n_grid: 3,
        local_vol_atm: 0.2,
        local_vol_skew: 0.0,
        local_vol_smile: 0.0,
    };
    let prior = [20.0, 11.0, 5.0, 2.0, 1.0];
    let result = solve_andreasen_huge_step(&spec, Some(&prior));
    assert_eq!(result.undiscounted_calls, prior);
    assert_eq!(result.call_prices, prior);
    let initial = solve_andreasen_huge_step(&spec, None);
    assert_eq!(initial.call_prices, initial.undiscounted_calls);
    for dt in [-1e-10, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(
            std::panic::catch_unwind(|| solve_andreasen_huge_step(
                &AndreasenHugeGridSpec { dt, ..spec },
                Some(&prior)
            ))
            .is_err()
        );
    }
    for len in [0, 3, 4, 6] {
        let invalid = vec![0.0; len];
        assert!(
            std::panic::catch_unwind(|| solve_andreasen_huge_step(&spec, Some(&invalid))).is_err()
        );
    }
    // At zero dt the values are unchanged, but the forward PDE time jet is not zero.
    type D = Dual<1>;
    let ad_spec = AndreasenHugeGridSpec {
        forward: D::from_value(100.0),
        rate: D::from_value(0.03),
        dt: D::variable(0.0, 0),
        strike_min: D::from_value(80.0),
        strike_max: D::from_value(120.0),
        n_grid: 5,
        local_vol_atm: D::from_value(0.2),
        local_vol_skew: D::zero(),
        local_vol_smile: D::zero(),
    };
    let ad_prior = prior.map(D::from_value);
    let ad = solve_andreasen_huge_step(&ad_spec, Some(&ad_prior));
    for i in 0..5 {
        let diffusion = if i == 0 || i == 4 {
            0.0
        } else {
            0.5 * 0.04
                * (80.0 + i as f64 * 10.0).powi(2)
                * (prior[i + 1] - 2.0 * prior[i] + prior[i - 1])
                / 100.0
        };
        assert_eq!(ad.call_prices[i].val, prior[i]);
        assert!((ad.call_prices[i].d[0] - (diffusion - 0.03 * prior[i])).abs() < 1e-12);
    }
}

#[test]
fn fomc_bernoulli_standard_deviation_has_exact_deterministic_endpoints() {
    use ql_ad::{Dual2, Real};
    use ql_models::{
        PiazzesiSwansonFomcFuturesHikeSpec,
        evaluate_piazzesi_swanson_fomc_futures_hike_tree as evaluate,
    };
    for (futures, probability, std) in [(0.0, 0.0, 0.0), (0.00125, 1.0, 0.0), (0.000625, 0.5, 12.5)]
    {
        let s = PiazzesiSwansonFomcFuturesHikeSpec {
            current_target_fed_funds_r0: 0.0,
            futures_implied_month_avg_rate_f0: futures,
            meeting_day_of_month_d: 15.0,
            total_days_in_month_n: 30.0,
            standard_hike_step_delta: 0.0025,
            piazzesi_swanson_term_premium_bps: 0.0,
            next_meeting_futures_rate_f1: 0.0025,
        };
        let r = evaluate(&s);
        assert_eq!(r.physical_hike_probability_p, probability);
        assert_eq!(r.policy_rate_bernoulli_std_bps, std);
        if probability != 0.5 {
            let ad = evaluate(&PiazzesiSwansonFomcFuturesHikeSpec {
                current_target_fed_funds_r0: Dual2::zero(),
                futures_implied_month_avg_rate_f0: Dual2::<1>::variable(futures, 0),
                meeting_day_of_month_d: Dual2::from_value(15.0),
                total_days_in_month_n: Dual2::from_value(30.0),
                standard_hike_step_delta: Dual2::from_value(0.0025),
                piazzesi_swanson_term_premium_bps: Dual2::zero(),
                next_meeting_futures_rate_f1: Dual2::from_value(0.0025),
            })
            .policy_rate_bernoulli_std_bps;
            assert_eq!(ad.val, 0.0);
            assert_eq!(ad.d1, [0.0]);
            assert_eq!(ad.d2, [[0.0]]);
        }
    }
}

#[test]
fn heston_family_cos_shifted_windows_match_black_across_wide_strips() {
    use ql_models::*;
    let h = HestonParams {
        v0: 0.04,
        kappa: 1.0,
        theta: 0.04,
        sigma_v: 0.0,
        rho: 0.0,
    };
    let b = BatesParams {
        heston: h,
        lambda: 0.0,
        mu_j: -0.1,
        sigma_j: 0.2,
    };
    let double = DoubleHestonParams {
        factor1: HestonParams {
            v0: 0.015,
            theta: 0.015,
            ..h
        },
        factor2: HestonParams {
            v0: 0.025,
            theta: 0.025,
            ..h
        },
    };
    let hybrid = HestonHullWhiteParams {
        v0: h.v0,
        kappa_v: h.kappa,
        theta_v: h.theta,
        xi_v: 0.0,
        kappa_r: 0.1,
        eta_r: 0.0,
        rho_sv: 0.0,
        rho_sr: 0.0,
    };
    let rough = LiftedHestonParams {
        v0: h.v0,
        lambda: 0.0,
        theta: h.theta,
        nu: 0.0,
        rho: 0.0,
        hurst: 0.15,
        n_factors: 4,
        r_n: 2.5,
    };
    // Unsorted, on both sides of the payoff boundary and beyond the return window.
    let strikes = [100.0, 10000.0, 1.0, 100000.0, 10.0, 1000.0, 80.0, 120.0];
    for n in [64, 256] {
        let e = CosHestonEngine {
            n_terms: n,
            l_trunc: 12.0,
        };
        let hw = CosHestonHullWhiteEngine {
            n_terms: n,
            l_trunc: 12.0,
        };
        for r in [-0.02, 0.03] {
            for is_call in [true, false] {
                let strips = [
                    e.price_strikes(&h, 100.0, r, 0.01, 1.0, &strikes, is_call),
                    e.price_bates_strikes(&b, 100.0, r, 0.01, 1.0, &strikes, is_call),
                    double_heston_cos_strip_prices(
                        100.0, &strikes, 1.0, r, 0.01, &double, n, 12.0, is_call,
                    ),
                    hw.price_strip(&hybrid, 100.0, &strikes, r, 0.01, 1.0, is_call),
                    lifted_heston_cos_price_strip(
                        100.0, &strikes, 1.0, r, 0.01, &rough, n, 12.0, 64, is_call,
                    ),
                ];
                for (i, &k) in strikes.iter().enumerate() {
                    let exact = ql_vol::black_scholes_price(100.0, k, 0.2, 1.0, r, 0.01, is_call);
                    let singles = [
                        e.price(&h, 100.0, k, r, 0.01, 1.0, is_call),
                        e.price_bates(&b, 100.0, k, r, 0.01, 1.0, is_call),
                        double_heston_cos_price(100.0, k, 1.0, r, 0.01, &double, n, 12.0, is_call),
                        hw.price(&hybrid, 100.0, k, r, 0.01, 1.0, is_call),
                        lifted_heston_cos_price(
                            100.0, k, 1.0, r, 0.01, &rough, n, 12.0, 64, is_call,
                        ),
                    ];
                    for (family, (&single, strip)) in singles.iter().zip(&strips).enumerate() {
                        assert!(
                            (single - exact).abs() < 1e-8,
                            "single {family}, N={n}, K={k}: {single} vs {exact}"
                        );
                        assert!(
                            (strip[i] - exact).abs() < 1e-8,
                            "strip {family}, N={n}, K={k}: {} vs {exact}",
                            strip[i]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn cos_moving_single_and_union_bounds_preserve_spot_strike_and_variance_jets() {
    use ql_ad::{Dual2, Real};
    use ql_models::{CosHestonEngine, HestonParams};
    type D = Dual2<3>;
    let sigma = D::variable(0.2, 2);
    let p = HestonParams {
        v0: sigma * sigma,
        theta: sigma * sigma,
        kappa: D::one(),
        sigma_v: D::zero(),
        rho: D::zero(),
    };
    let e = CosHestonEngine {
        n_terms: 256,
        l_trunc: 12.0,
    };
    for strike in [60.0, 120.0, 180.0] {
        for is_call in [true, false] {
            let (s, k, r, q, t) = (
                D::variable(100.0, 0),
                D::variable(strike, 1),
                D::from_value(-0.02),
                D::from_value(0.01),
                D::one(),
            );
            let single = e.price(&p, s, k, r, q, t, is_call);
            let strip = e.price_strikes(
                &p,
                s,
                r,
                q,
                t,
                &[k, D::from_value(80.0), D::from_value(140.0)],
                is_call,
            );
            let exact = ql_vol::black_scholes_price(s, k, sigma, t, r, q, is_call);
            for got in [single, strip[0]] {
                assert!((got.val - exact.val).abs() < 1e-11);
                for i in 0..3 {
                    assert!((got.d1[i] - exact.d1[i]).abs() < 1e-10);
                    for j in 0..3 {
                        assert!((got.d2[i][j] - exact.d2[i][j]).abs() < 1e-9);
                    }
                }
            }
        }
    }
    assert!(
        e.price_strikes(
            &p,
            D::from_value(100.0),
            D::zero(),
            D::zero(),
            D::one(),
            &[],
            true
        )
        .is_empty()
    );
}

#[test]
fn heston_zero_kappa_cf_matches_independent_riccati_and_martingale() {
    use ql_models::{Complex, CosHestonEngine, HestonParams};
    fn riccati(p: &HestonParams<f64>, u: f64, t: f64) -> Complex<f64> {
        let u = Complex::from_real(u);
        let xi = Complex::from_real(p.kappa) - Complex::i() * u * (p.rho * p.sigma_v);
        let q = u * u + Complex::i() * u;
        let rhs = |b: Complex<f64>| b * b * (0.5 * p.sigma_v * p.sigma_v) - xi * b - q * 0.5;
        let dt = t / 2048.0;
        let (mut a, mut b) = (Complex::zero(), Complex::zero());
        for _ in 0..2048 {
            let k1 = rhs(b);
            let b2 = b + k1 * (0.5 * dt);
            let k2 = rhs(b2);
            let b3 = b + k2 * (0.5 * dt);
            let k3 = rhs(b3);
            let b4 = b + k3 * dt;
            a = a + (b + b2 * 2.0 + b3 * 2.0 + b4) * (p.kappa * p.theta * dt / 6.0);
            b = b + (k1 + k2 * 2.0 + k3 * 2.0 + rhs(b4)) * (dt / 6.0);
        }
        (Complex::i() * u * (0.02 * t) + a + b * p.v0).exp()
    }
    for kappa in [0.0, 1e-10, 1e-5] {
        let p = HestonParams {
            v0: 0.04,
            kappa,
            theta: 0.06,
            sigma_v: 0.3,
            rho: -0.5,
        };
        for t in [0.25, 2.0] {
            for u in [0.0, 1e-12, 1e-9, 1e-6, 0.1, 1.0, 10.0] {
                let got = p.char_func_unit_spot(Complex::from_real(u), 0.02, 0.0, t);
                let exact = riccati(&p, u, t);
                assert!(
                    (got.re - exact.re).abs() < 2e-11,
                    "{kappa}, {u}: {got:?} vs {exact:?}"
                );
                assert!((got.im - exact.im).abs() < 2e-11);
            }
            let stock = p.char_func_unit_spot(Complex::from_f64(0.0, -1.0), 0.02, 0.0, t);
            assert!((stock.re - (0.02 * t).exp()).abs() < 1e-14);
            assert_eq!(stock.im, 0.0);
            assert!(
                CosHestonEngine::default()
                    .price(&p, 100.0, 100.0, 0.02, 0.0, t, true)
                    .is_finite()
            );
        }
    }
}

mod smooth_boundary_regressions {
    use ql_ad::{Dual, Dual2, Real};
    use ql_models::*;

    // Independent time-domain ODE: B'=1-kB, I0'=B, Ic'=B-cIc, I2'=B².
    fn hw_integrals<T: Real>(k: T, c: T, t: T) -> [T; 4] {
        let rhs = |v: [T; 4]| [T::one() - k * v[0], v[0], v[0] - c * v[2], v[0] * v[0]];
        // The production formulas are closed form; this independent RK4
        // oracle only guards their boundary branches.  A calibrated debug
        // mesh keeps the test below the per-test latency budget while release
        // retains the original high-resolution oracle.
        let steps = if cfg!(debug_assertions) { 1024 } else { 2048 };
        let dt = t / steps as f64;
        let mut v = [T::zero(); 4];
        for _ in 0..steps {
            let a = rhs(v);
            let b = rhs(std::array::from_fn(|i| v[i] + a[i] * dt * 0.5));
            let c = rhs(std::array::from_fn(|i| v[i] + b[i] * dt * 0.5));
            let d = rhs(std::array::from_fn(|i| v[i] + c[i] * dt));
            v = std::array::from_fn(|i| v[i] + (a[i] + b[i] * 2.0 + c[i] * 2.0 + d[i]) * dt / 6.0);
        }
        v
    }

    fn close<const N: usize>(a: Dual2<N>, b: Dual2<N>, tol: f64) {
        assert!((a.val - b.val).abs() < tol, "{a:?} vs {b:?}");
        for i in 0..N {
            assert!((a.d1[i] - b.d1[i]).abs() < tol, "{a:?} vs {b:?}");
            for j in 0..N {
                assert!((a.d2[i][j] - b.d2[i][j]).abs() < tol, "{a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn hull_white_variance_zero_and_dimensionless_switch_jets_match_ode() {
        type D = Dual2<3>;
        for t in [0.0, 1e-8, 5.0] {
            for k in [
                -0.2000001, -0.1999999, -1e-6, 0.0, 0.999e-6, 1e-6, 1.001e-6, 0.0019999, 0.0020001,
                0.1999999, 0.2000001,
            ] {
                let (k, t, rho) = (D::variable(k, 0), D::variable(t, 1), D::variable(0.5, 2));
                let got = AnalyticBsmHullWhiteEngine::effective_variance(
                    D::from_value(0.2),
                    k,
                    D::from_value(0.03),
                    rho,
                    t,
                );
                let ints = hw_integrals(k, D::zero(), t);
                let expected = t * 0.04 + ints[3] * 0.0009 + ints[1] * rho * 0.012;
                close(got, expected, 2e-11);
            }
        }
        let got = AnalyticBsmHullWhiteEngine::effective_variance(
            D::from_value(0.2),
            D::variable(0.0, 0),
            D::from_value(0.03),
            D::from_value(0.5),
            D::from_value(5.0),
        );
        assert!((got.val - 0.3125).abs() < 1e-15);
        assert!((got.d1[0] + 0.265625).abs() < 1e-15);
        assert!((got.d2[0][0] - 0.96875).abs() < 1e-15);
        let first = AnalyticBsmHullWhiteEngine::effective_variance(
            Dual::from_value(0.2),
            Dual::<1>::variable(0.0, 0),
            Dual::from_value(0.03),
            Dual::from_value(0.5),
            Dual::from_value(5.0),
        );
        assert!((first.d[0] - got.d1[0]).abs() < 1e-15);
        let at_old_jump = AnalyticBsmHullWhiteEngine::effective_variance(0.2, 1e-6, 0.03, 0.5, 5.0);
        assert!((at_old_jump - 0.31249973437548534).abs() < 1e-14);
    }

    #[test]
    fn hybrid_cross_covariance_small_and_coincident_rates_match_ode() {
        type D = Dual2<3>;
        for (kr, c) in [
            (0.0, 1e-6),
            (1e-6, 1e-6),
            (0.0019999, 0.0020001),
            (0.0, 0.3),
            (0.3, 0.3),
            (0.3, 0.30000001),
            (0.1999999, 0.1999999),
            (0.2000001, 0.2000001),
            (0.3, 0.1999999),
            (0.3, 0.2000001),
        ] {
            let t = D::variable(5.0, 2);
            let p = HestonHullWhiteParams {
                v0: D::from_value(0.06),
                theta_v: D::from_value(0.04),
                kappa_v: D::variable(c, 1),
                xi_v: D::zero(),
                kappa_r: D::variable(kr, 0),
                eta_r: D::from_value(0.03),
                rho_sv: D::from_value(-0.7),
                rho_sr: D::from_value(0.5),
            };
            let h = HestonParams {
                v0: p.v0,
                theta: p.theta_v,
                kappa: p.kappa_v,
                sigma_v: p.xi_v,
                rho: p.rho_sv,
            };
            let base = h.char_func_unit_spot(Complex::from_real(D::one()), D::zero(), D::zero(), t);
            let (re, im) = h1_hw_char_func_unit_spot(1.0, t, D::zero(), D::zero(), &p);
            let extra = (Complex::new(re, im) / base).ln().re * -2.0;
            let a = ((p.theta_v + (p.theta_v * p.theta_v + 1e-12).sqrt()) * 0.5).sqrt();
            let b = p.v0.sqrt() - a;
            let ints = hw_integrals(p.kappa_r, p.kappa_v, t);
            close(
                extra,
                ints[3] * 0.0009 + (a * ints[1] + b * ints[2]) * 0.03,
                3e-10,
            );
        }
    }

    fn qrh<T: Real>(lambda: T, nu: T, t: T) -> GatheralRosenbaumJointSpxVixQrhReport<T> {
        evaluate_gatheral_rosenbaum_joint_spx_vix_qrh(&GatheralRosenbaumJointSpxVixQrhSpec {
            params: QuadraticRoughHestonParams {
                hurst: 0.1,
                nu,
                lambda,
                a: T::from_f64(0.8),
                b: T::from_f64(0.1),
                c: T::from_f64(0.04),
                z0: T::from_f64(0.2),
            },
            spot: T::from_f64(100.0),
            spx_strike: T::from_f64(100.0),
            vix_strike: T::from_f64(0.25),
            expiry: t,
            rate: T::from_f64(0.02),
        })
    }

    #[test]
    fn qrh_zero_lambda_is_continuous_with_mixed_jets_and_zero_time() {
        type D = Dual2<2>;
        let select = |r: GatheralRosenbaumJointSpxVixQrhReport<_>| {
            [
                r.vix_futures_fair_value,
                r.vix_variance_swap_strike,
                r.vix_call_option_price,
            ]
        };
        let got = qrh(D::variable(0.0, 0), D::variable(0.6, 1), D::one());
        let jets = [
            got.vix_futures_fair_value,
            got.vix_variance_swap_strike,
            got.vix_call_option_price,
        ];
        let zero = select(qrh(0.0, 0.6, 1.0));
        assert!((zero[0] - 0.3046961623).abs() < 2e-9);
        for lambda in [1e-8, 1e-6] {
            for (a, b) in select(qrh(lambda, 0.6, 1.0)).into_iter().zip(zero) {
                assert!((a - b).abs() < lambda * 0.2);
            }
        }
        let h = 1e-4;
        let up = select(qrh(h, 0.6, 1.0));
        let down = select(qrh(-h, 0.6, 1.0));
        let pp = select(qrh(h, 0.6 + h, 1.0));
        let pm = select(qrh(h, 0.6 - h, 1.0));
        let mp = select(qrh(-h, 0.6 + h, 1.0));
        let mm = select(qrh(-h, 0.6 - h, 1.0));
        for i in 0..3 {
            assert!((jets[i].d1[0] - (up[i] - down[i]) / (2.0 * h)).abs() < 2e-8);
            assert!((jets[i].d2[0][0] - (up[i] - 2.0 * zero[i] + down[i]) / (h * h)).abs() < 2e-7);
            assert!(
                (jets[i].d2[0][1] - (pp[i] - pm[i] - mp[i] + mm[i]) / (4.0 * h * h)).abs() < 2e-7
            );
        }
        let first = qrh(
            Dual::<1>::variable(0.0, 0),
            Dual::from_value(0.6),
            Dual::one(),
        )
        .vix_futures_fair_value;
        assert!((first.d[0] - jets[0].d1[0]).abs() < 1e-14);
        let expired = qrh(D::variable(0.0, 0), D::variable(0.6, 1), D::zero());
        for x in [
            expired.vix_futures_fair_value,
            expired.vix_call_option_price,
            expired.zumbach_time_reversal_asymmetry,
        ] {
            assert!(x.val.is_finite());
            assert!(
                x.d1.iter()
                    .chain(x.d2.iter().flatten())
                    .all(|x| x.is_finite())
            );
        }
    }

    #[test]
    fn cheyette_zero_initial_sigma_preserves_right_and_mixed_derivatives() {
        type D = Dual2<3>;
        let s = GairatPolalaCheyetteCapletSpec {
            forward_rate: D::from_value(0.03),
            strike_rate: D::from_value(0.04),
            fixing_time_t1: D::one(),
            payment_time_t2: D::from_value(1.5),
            mean_reversion_kappa: D::variable(0.2, 1),
            initial_sigma0: D::variable(0.0, 0),
            initial_skew_b: D::variable(0.3, 2),
            target_atm_normal_vol: D::from_value(0.01),
            target_otm_normal_vol: D::from_value(0.011),
            discount_factor_t2: D::from_value(0.95),
        };
        let r = evaluate_gairat_polala_cheyette_local_vol_caplet(&s);
        let k = s.mean_reversion_kappa;
        let b = (D::one() - (-k * 0.5).exp()) / k;
        let right = b
            * 2.03
            * ((D::one() - (-k * 2.0).exp()) / (k * 2.0)).sqrt()
            * (D::one() + s.initial_skew_b * b / 6.0);
        close(
            r.pre_calibration_normal_vol,
            s.initial_sigma0 * right,
            2e-14,
        );
        assert!((r.pre_calibration_normal_vol.d1[0] - 0.8977588414577461).abs() < 1e-15);
        assert_eq!(r.deterministic_auxiliary_y_bar.d1[0], 0.0);
        assert_eq!(r.calibrated_normal_vol.d1[0], 0.0);
        for sigma in [1e-8, 1e-6] {
            let bumped =
                evaluate_gairat_polala_cheyette_local_vol_caplet(&GairatPolalaCheyetteCapletSpec {
                    initial_sigma0: D::from_value(sigma),
                    ..s
                });
            assert!((bumped.pre_calibration_normal_vol.val / sigma - right.val).abs() < 1e-12);
            assert_eq!(
                bumped.calibrated_normal_vol.into_parts(),
                r.calibrated_normal_vol.into_parts()
            );
        }
        let first =
            evaluate_gairat_polala_cheyette_local_vol_caplet(&GairatPolalaCheyetteCapletSpec {
                forward_rate: Dual::from_value(0.03),
                strike_rate: Dual::from_value(0.04),
                fixing_time_t1: Dual::one(),
                payment_time_t2: Dual::from_value(1.5),
                mean_reversion_kappa: Dual::from_value(0.2),
                initial_sigma0: Dual::<1>::variable(0.0, 0),
                initial_skew_b: Dual::from_value(0.3),
                target_atm_normal_vol: Dual::from_value(0.01),
                target_otm_normal_vol: Dual::from_value(0.011),
                discount_factor_t2: Dual::from_value(0.95),
            });
        assert!((first.pre_calibration_normal_vol.d[0] - right.val).abs() < 1e-15);
    }

    #[test]
    fn hull_white1f_decay_and_affine_jets_match_ode_and_series() {
        use ql_curves::DiscountCurve;
        use ql_time::Date;
        type D = Dual2<2>;
        let curve = DiscountCurve::new(Date(0), vec![1.0, 5.0], vec![D::one(); 2]);
        for a0 in [0.0, 0.999e-6, 1e-6, 1.001e-6, 1e-5, 1e-4] {
            let a = D::variable(a0, 0);
            let sigma = D::variable(0.03, 1);
            let hw = HullWhite1F { a, sigma };
            for (t, maturity) in [(0.0, 1.0), (1.0, 3.0), (2.0, 2.5), (1.0, 1.0)] {
                let dt = maturity - t;
                let b = hw.b_factor(t, maturity);
                let ode_b = hw_integrals(a, D::zero(), D::from_value(dt))[0];
                close(b, ode_b, 2e-13);
                // Integrals of (-u)^j exp(-a*u), j=0,1,2, independently
                // differentiated before summing (not an AD quotient oracle).
                for (j, got) in [b.val, b.d1[0], b.d2[0][0]].into_iter().enumerate() {
                    let mut term = 1.0;
                    let mut exact = 0.0;
                    for n in 0..16 {
                        exact += term * dt.powi(j as i32 + 1) / (n + j + 1) as f64;
                        term *= -a0 * dt / (n + 1) as f64;
                    }
                    exact *= if j % 2 == 0 { 1.0 } else { -1.0 };
                    assert!(
                        (got - exact).abs() < 2e-14,
                        "a={a0}, j={j}: {got} vs {exact}"
                    );
                }
                let unit_variance = hw_integrals(a * 2.0, D::zero(), D::from_value(t))[0];
                let expected_a = (-sigma * sigma * ode_b * ode_b * unit_variance * 0.5).exp();
                let (affine_a, affine_b) = hw.zcb_affine_coeffs(&curve, t, maturity);
                close(affine_b, ode_b, 2e-13);
                close(affine_a, expected_a, 2e-13);
                close(
                    hw.zcb_price(&curve, t, maturity, D::from_value(0.02)),
                    expected_a * (-ode_b * 0.02).exp(),
                    2e-13,
                );
            }
        }
    }
}

mod bond_option_boundary {
    use ql_ad::{Dual, Dual2, Real};
    use ql_curves::DiscountCurve;
    use ql_models::HullWhite1F;
    use ql_time::Date;

    fn price<T: Real>(a: T, sigma: T, strike: T, expiry: f64, maturity: f64, call: bool) -> T {
        let curve = DiscountCurve::new(Date(0), vec![1.0, 2.0], vec![T::one(); 2]);
        HullWhite1F { a, sigma }.zcb_call_put(&curve, expiry, maturity, strike, call)
    }

    #[test]
    fn hw_fixed_atm_right_volatility_and_mixed_jets() {
        type D = Dual2<2>;
        let c = D::from_value;
        let inv_tau = 1.0 / std::f64::consts::TAU.sqrt();
        let mut residual = 0.0_f64;
        for call in [true, false] {
            let zero = price(c(0.0), D::variable(0.0, 0), c(1.0), 1.0, 2.0, call);
            assert_eq!(zero.val, 0.0);
            assert_eq!(zero.d1, [inv_tau, 0.0]);
            assert_eq!(zero.d2, [[0.0; 2]; 2]);
            for a in [0.0_f64, 0.2] {
                let (q, dq) = if a == 0.0 {
                    (1.0, -1.0)
                } else {
                    let b = -(-a).exp_m1() / a;
                    let db = ((a + 1.0) * (-a).exp() - 1.0) / (a * a);
                    let v = -(-2.0 * a).exp_m1() / (2.0 * a);
                    let dv = ((2.0 * a + 1.0) * (-2.0 * a).exp() - 1.0) / (2.0 * a * a);
                    (b * v.sqrt(), db * v.sqrt() + b * dv / (2.0 * v.sqrt()))
                };
                let got = price(
                    D::variable(a, 1),
                    D::variable(0.0, 0),
                    c(1.0),
                    1.0,
                    2.0,
                    call,
                );
                residual = residual.max((got.d1[0] - q * inv_tau).abs());
                residual = residual.max((got.d2[0][1] - dq * inv_tau).abs());
                assert_eq!(got.d1[1], 0.0);
                assert_eq!(got.d2[0][0], 0.0);
                assert_eq!(got.d2[1][1], 0.0);
                assert_eq!(got.d2[0][1], got.d2[1][0]);
                let d = Dual::<1>::from_value;
                let first = price(d(a), Dual::variable(0.0, 0), d(1.0), 1.0, 2.0, call);
                residual = residual.max((first.d[0] - q * inv_tau).abs());
                for sigma in [1e-20, 1e-16, 1e-15, 1e-14, 1e-8] {
                    let positive = price(c(a), D::variable(sigma, 0), c(1.0), 1.0, 2.0, call);
                    assert!(positive.d1[0] > 0.3, "{positive:?}");
                    assert!(
                        positive
                            .d1
                            .iter()
                            .chain(positive.d2.iter().flatten())
                            .all(|v| v.is_finite())
                    );
                    let curvature = -sigma * q.powi(3) * inv_tau / 4.0;
                    assert!(
                        (positive.d2[0][0] - curvature).abs() < 2e-15,
                        "{positive:?} vs {curvature:e}"
                    );
                    residual = residual.max((positive.d1[0] - q * inv_tau).abs());
                    let primal = price(a, sigma, 1.0, 1.0, 2.0, call);
                    let leading = sigma * q * inv_tau;
                    assert!((primal - leading).abs() < 1e-14 * leading);
                    assert_eq!(positive.val, primal);
                }
            }
        }
        assert!(residual < 2e-15, "{residual:e}");
        println!("fixed-ATM first/mixed jet residual={residual:.17e}");
    }

    #[test]
    fn hw_moneyness_kinks_and_deterministic_controls() {
        type D = Dual2<2>;
        let c = D::from_value;
        for call in [true, false] {
            let strike = price(
                c(0.2),
                D::variable(0.0, 1),
                D::variable(1.0, 0),
                1.0,
                2.0,
                call,
            );
            assert_eq!(strike.val, 0.0);
            assert!(strike.d1[0].is_nan() && strike.d2[0][0].is_nan());
            let curve =
                DiscountCurve::new(Date(0), vec![1.0, 2.0], vec![D::variable(1.0, 0), c(1.0)]);
            let curve_kink = HullWhite1F {
                a: c(0.2),
                sigma: c(0.0),
            }
            .zcb_call_put(&curve, 1.0, 2.0, c(1.0), call);
            assert!(curve_kink.d1[0].is_nan());
            for k in [0.8_f64, 1.2] {
                let got = price(c(0.2), D::variable(0.0, 0), c(k), 1.0, 2.0, call);
                let intrinsic = if call { 1.0 - k } else { k - 1.0 };
                assert_eq!(got.val, intrinsic.max(0.0));
                assert_eq!(got.d1, [0.0; 2]);
                assert_eq!(got.d2, [[0.0; 2]; 2]);
            }
            for (expiry, maturity) in [(0.0, 2.0), (1.0, 1.0)] {
                let got = price(c(0.2), D::variable(0.0, 0), c(1.0), expiry, maturity, call);
                assert_eq!(got.val, 0.0);
                assert_eq!(got.d1, [0.0; 2]);
                assert_eq!(got.d2, [[0.0; 2]; 2]);
            }
        }
    }
}

#[test]
fn bergomi_joint_ou_spot_covariance_matches_addressed_paths() {
    use ql_models::{Bergomi2FParams, bergomi_2f_mc_price};
    let p = Bergomi2FParams {
        xi0: 0.04,
        omega: 1.1,
        theta: 0.35,
        k1: 0.0,
        k2: 3.0,
        rho12: 0.3,
        rho_s1: -0.5,
        rho_s2: -0.2,
    };
    let dt: f64 = 0.4;
    let b = |k: f64| {
        if k == 0.0 {
            dt
        } else {
            -(-k * dt).exp_m1() / k
        }
    };
    let covariance = [
        [b(2.0 * p.k1), p.rho12 * b(p.k1 + p.k2), p.rho_s1 * b(p.k1)],
        [p.rho12 * b(p.k1 + p.k2), b(2.0 * p.k2), p.rho_s2 * b(p.k2)],
        [p.rho_s1 * b(p.k1), p.rho_s2 * b(p.k2), dt],
    ];
    let mut l = [[0.0_f64; 3]; 3];
    for i in 0..3 {
        for j in 0..=i {
            let residual = covariance[i][j] - (0..j).map(|k| l[i][k] * l[j][k]).sum::<f64>();
            l[i][j] = if i == j {
                residual.sqrt()
            } else {
                residual / l[j][j]
            };
        }
    }
    let norm =
        ((1.0 - p.theta).powi(2) + p.theta.powi(2) + 2.0 * p.rho12 * p.theta * (1.0 - p.theta))
            .sqrt();
    let (w1, w2) = ((1.0 - p.theta) / norm, p.theta / norm);
    let rng = ql_math::PhiloxRng::new(19);
    let mut expected = 0.0;
    for path in 0..3 {
        let sign = if path % 2 == 0 { 1.0 } else { -1.0 };
        let mut x = [0.0; 2];
        let mut log_s = 100.0_f64.ln();
        for step in 0..2 {
            let t = step as f64 * dt;
            let bt = |k: f64| if k == 0.0 { t } else { -(-k * t).exp_m1() / k };
            let variance = w1 * w1 * bt(2.0 * p.k1)
                + w2 * w2 * bt(2.0 * p.k2)
                + 2.0 * w1 * w2 * p.rho12 * bt(p.k1 + p.k2);
            let xi = p.xi0
                * (p.omega * (w1 * x[0] + w2 * x[1]) - p.omega * p.omega * variance * 0.5).exp();
            let z = rng.normal4((path / 2) as u64, step as u32);
            let shocks: [f64; 3] =
                std::array::from_fn(|i| (0..=i).map(|j| l[i][j] * z[j] * sign).sum());
            log_s += (0.02 - xi * 0.5) * dt + xi.sqrt() * shocks[2];
            x[0] = x[0] * (-p.k1 * dt).exp() + shocks[0];
            x[1] = x[1] * (-p.k2 * dt).exp() + shocks[1];
        }
        let payoff = log_s.exp() - 100.0;
        expected += (payoff + (payoff * payoff + 1e-8).sqrt()) * 0.5 * (-0.02 * 0.8_f64).exp();
    }
    let got = bergomi_2f_mc_price(&p, 100.0, 100.0, 0.02, 0.0, 0.8, 2, 3, true, 19);
    assert!((got - expected / 3.0).abs() < 3e-13);
}

#[test]
fn rough_calibration_full_vector_implicit_hessian() {
    use ql_ad::{Dual2, Real};
    use ql_models::{
        JacquierDeepRoughVolSurrogateSpec, try_evaluate_jacquier_chebyshev_rough_vol_surrogate,
    };
    type D = Dual2<3>;
    let c = D::from_value;
    // At H=.1,T=1 the level is exactly sqrt(xi); recover three independent quotes.
    let s = JacquierDeepRoughVolSurrogateSpec {
        forward: c(100.0),
        maturity: c(1.0),
        initial_var_xi0: c(0.04),
        hurst_h: c(0.15),
        vol_of_vol_eta: c(0.8),
        spot_vol_corr_rho: c(-0.2),
        target_market_vols_3_strikes: [
            D::variable(0.22, 0),
            D::variable(0.20, 1),
            D::variable(0.21, 2),
        ],
        log_moneyness_strikes: [c(-0.1), c(0.0), c(0.1)],
    };
    let r = try_evaluate_jacquier_chebyshev_rough_vol_surrogate(&s).unwrap();
    assert!((r.calibrated_hurst_h.val - 0.1).abs() < 1e-12);
    for (i, vol) in r.surrogate_smile_vols.into_iter().enumerate() {
        let residual = vol - s.target_market_vols_3_strikes[i];
        assert!(residual.val.abs() < 1e-13);
        for j in 0..3 {
            assert!(residual.d1[j].abs() < 1e-12, "{residual:?}");
            for k in 0..3 {
                assert!(residual.d2[j][k].abs() < 2e-10, "{residual:?}");
            }
        }
    }
    let mut bad = s;
    bad.log_moneyness_strikes = [c(0.0); 3];
    assert!(try_evaluate_jacquier_chebyshev_rough_vol_surrogate(&bad).is_err());
    assert!(r.calibrated_eta.all_lanes_finite());
}

#[test]
fn jamshidian_dual_and_tape_hessians_match_exact_bond_option_identity() {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    use ql_curves::FlatForwardCurve;
    use ql_models::HullWhite1F;
    use ql_time::Date;

    fn single_payment_prices<T: Real>([a, sigma, rate, fixed]: [T; 4], payer: bool) -> (T, T) {
        let model = HullWhite1F { a, sigma };
        let curve = FlatForwardCurve::new(Date(0), rate);
        let cashflow = fixed * 2.0 + T::one();
        let actual = model
            .swaption_jamshidian(&curve, 1.0, &[3.0], &[2.0], fixed, payer)
            .unwrap();
        // A one-payment swaption is exactly a bond option with strike 1/c.
        let reference =
            cashflow * model.zcb_call_put(&curve, 1.0, 3.0, T::one() / cashflow, !payer);
        (actual, reference)
    }

    fn close(actual: f64, expected: f64) {
        assert!((actual - expected).abs() < 1e-11, "{actual} != {expected}");
    }

    for values in [[0.08, 0.012, 0.03, 0.04], [0.0, 0.03, -0.01, 0.02]] {
        for payer in [false, true] {
            let (dual2, reference) = single_payment_prices(
                std::array::from_fn(|i| Dual2::<4>::variable(values[i], i)),
                payer,
            );
            let (dual, _) = single_payment_prices(
                std::array::from_fn(|i| Dual::<4>::variable(values[i], i)),
                payer,
            );
            let guard = TapeScope::guard_with_hessian();
            let vars = TapeScope::with_active(|t| values.map(|v| t.input(v)));
            let (out, _) = single_payment_prices(vars, payer);
            let (value, gradient, hessian) =
                guard.stop().unwrap().value_grad_and_hessian(&out, &vars);
            close(value, reference.val);
            close(dual.val, reference.val);
            close(dual2.val, reference.val);
            for (i, row) in hessian.iter().enumerate() {
                close(gradient[i], reference.d1[i]);
                close(dual.d[i], reference.d1[i]);
                close(dual2.d1[i], reference.d1[i]);
                for (j, &entry) in row.iter().enumerate() {
                    close(entry, reference.d2[i][j]);
                    close(dual2.d2[i][j], reference.d2[i][j]);
                }
            }
        }
    }
}

#[test]
fn public_rough_surrogate_has_finite_damped_fallback_for_duplicate_strikes() {
    use ql_ad::Real;
    use ql_models::{
        JacquierDeepRoughVolSurrogateSpec, evaluate_jacquier_chebyshev_rough_vol_surrogate,
        try_evaluate_jacquier_chebyshev_rough_vol_surrogate,
    };

    let spec = JacquierDeepRoughVolSurrogateSpec {
        forward: 100.0,
        maturity: 1.0,
        initial_var_xi0: 0.04,
        hurst_h: 0.1,
        vol_of_vol_eta: 0.4,
        spot_vol_corr_rho: -0.5,
        target_market_vols_3_strikes: [0.20, 0.21, 0.22],
        log_moneyness_strikes: [0.0, 0.0, 0.0],
    };
    assert_eq!(
        try_evaluate_jacquier_chebyshev_rough_vol_surrogate(&spec),
        Err("singular rough calibration Jacobian")
    );
    let report = evaluate_jacquier_chebyshev_rough_vol_surrogate(&spec);
    assert!(report.surrogate_smile_vols.iter().all(|x| x.is_finite()));
    assert!(report.post_calibration_rmse.is_finite());

    type D = ql_ad::Dual<2>;
    let dual = JacquierDeepRoughVolSurrogateSpec {
        forward: D::variable(100.0, 0),
        maturity: D::variable(1.0, 1),
        initial_var_xi0: D::from_value(0.04),
        hurst_h: D::from_value(0.1),
        vol_of_vol_eta: D::from_value(0.4),
        spot_vol_corr_rho: D::from_value(-0.5),
        target_market_vols_3_strikes: [
            D::from_value(0.20),
            D::from_value(0.21),
            D::from_value(0.22),
        ],
        log_moneyness_strikes: [D::from_value(0.0), D::from_value(0.0), D::from_value(0.0)],
    };
    let dual_report = evaluate_jacquier_chebyshev_rough_vol_surrogate(&dual);
    assert!(dual_report.post_calibration_rmse.val().is_finite());
    assert!(
        (dual_report.surrogate_smile_vols[0].val() - report.surrogate_smile_vols[0]).abs() < 1e-14
    );

    type D2 = ql_ad::Dual2<1>;
    let dual2 = JacquierDeepRoughVolSurrogateSpec {
        forward: D2::from_value(100.0),
        maturity: D2::from_value(1.0),
        initial_var_xi0: D2::from_value(0.04),
        hurst_h: D2::variable(0.1, 0),
        vol_of_vol_eta: D2::from_value(0.4),
        spot_vol_corr_rho: D2::from_value(-0.5),
        target_market_vols_3_strikes: [
            D2::from_value(0.20),
            D2::from_value(0.21),
            D2::from_value(0.22),
        ],
        log_moneyness_strikes: [
            D2::from_value(0.0),
            D2::from_value(0.0),
            D2::from_value(0.0),
        ],
    };
    let dual2_report = evaluate_jacquier_chebyshev_rough_vol_surrogate(&dual2);
    assert!(dual2_report.post_calibration_rmse.val().is_finite());
    assert!((dual2_report.calibrated_hurst_h.val() - report.calibrated_hurst_h).abs() < 1e-14);

    let guard = ql_ad::TapeScope::guard_with_hessian();
    let tape_spec = ql_ad::TapeScope::with_active(|tape| JacquierDeepRoughVolSurrogateSpec {
        forward: tape.input(100.0),
        maturity: ql_ad::TapeVar::from_f64(1.0),
        initial_var_xi0: ql_ad::TapeVar::from_f64(0.04),
        hurst_h: ql_ad::TapeVar::from_f64(0.1),
        vol_of_vol_eta: ql_ad::TapeVar::from_f64(0.4),
        spot_vol_corr_rho: ql_ad::TapeVar::from_f64(-0.5),
        target_market_vols_3_strikes: [
            ql_ad::TapeVar::from_f64(0.20),
            ql_ad::TapeVar::from_f64(0.21),
            ql_ad::TapeVar::from_f64(0.22),
        ],
        log_moneyness_strikes: [
            ql_ad::TapeVar::from_f64(0.0),
            ql_ad::TapeVar::from_f64(0.0),
            ql_ad::TapeVar::from_f64(0.0),
        ],
    });
    let tape_report = evaluate_jacquier_chebyshev_rough_vol_surrogate(&tape_spec);
    assert!(tape_report.post_calibration_rmse.val().is_finite());
    drop(guard);
}

#[test]
fn heston_and_double_heston_cos_price_c2_switch_points() {
    use ql_ad::{Dual, Dual2, Real};
    use ql_models::{
        CosHestonEngine, DoubleHestonParams, HestonParams, double_heston_cos_price,
        heston_cos_price,
    };

    type D = Dual2<4>;
    let eng = CosHestonEngine::default();
    let t = 5.0_f64;

    let eval_single = |x: f64| {
        let p = HestonParams {
            v0: D::from_value(0.04),
            theta: D::variable(0.06, 3),
            sigma_v: D::variable(0.9, 1),
            kappa: D::variable(x / t, 0),
            rho: D::variable(-0.8, 2),
        };
        heston_cos_price(
            D::from_value(100.0),
            D::from_value(100.0),
            D::from_value(t),
            D::from_value(0.02),
            D::from_value(0.0),
            &p,
            eng.n_terms,
            eng.l_trunc,
            true,
        )
    };
    let eval_double = |x: f64| {
        let f = HestonParams {
            v0: D::from_value(0.04),
            theta: D::variable(0.06, 3),
            sigma_v: D::variable(0.9, 1),
            kappa: D::variable(x / t, 0),
            rho: D::variable(-0.8, 2),
        };
        let p = DoubleHestonParams {
            factor1: f,
            factor2: f,
        };
        double_heston_cos_price(
            D::from_value(100.0),
            D::from_value(100.0),
            D::from_value(t),
            D::from_value(0.02),
            D::from_value(0.0),
            &p,
            eng.n_terms,
            eng.l_trunc,
            true,
        )
    };

    // Zero kappa: finite jets, zero theta sensitivity, and Dual<1> parity.
    for (got, label) in [(eval_single(0.0), "single"), (eval_double(0.0), "double")] {
        assert!(got.all_lanes_finite(), "{label} x=0 not finite");
        assert!(got.val > 0.0);
        assert_eq!(got.d1[3], 0.0, "{label} x=0 d/dtheta");
    }
    let single_d1 = heston_cos_price(
        Dual::from_value(100.0),
        Dual::from_value(100.0),
        Dual::from_value(t),
        Dual::from_value(0.02),
        Dual::from_value(0.0),
        &HestonParams {
            v0: Dual::from_value(0.04),
            theta: Dual::from_value(0.06),
            sigma_v: Dual::from_value(0.9),
            kappa: Dual::<1>::variable(0.0, 0),
            rho: Dual::from_value(-0.8),
        },
        eng.n_terms,
        eng.l_trunc,
        true,
    );
    let single_d2 = eval_single(0.0);
    assert!((single_d1.val - single_d2.val).abs() < 1e-13);
    assert!((single_d1.d[0] - single_d2.d1[0]).abs() < 1e-12);

    // C2 continuity across every cumulant switch point x in {1e-4, 0.01, 1.0}.
    for center in [1e-4_f64, 0.01, 1.0] {
        for (eval, label) in [
            (&eval_single as &dyn Fn(f64) -> D, "single"),
            (&eval_double as &dyn Fn(f64) -> D, "double"),
        ] {
            let lo = eval(center.next_down());
            let at = eval(center);
            let hi = eval(center.next_up());
            for jet in [lo, at, hi] {
                assert!(jet.all_lanes_finite(), "{label} center={center}");
            }
            for other in [lo, hi] {
                assert!(
                    (other.val - at.val).abs() < 1e-11 * at.val.abs().max(1.0),
                    "{label} center={center} val jump"
                );
                for i in 0..4 {
                    assert!(
                        (other.d1[i] - at.d1[i]).abs() < 1e-10 * at.d1[i].abs().max(1.0),
                        "{label} center={center} d1[{i}] jump: {} vs {}",
                        other.d1[i],
                        at.d1[i]
                    );
                    for j in 0..4 {
                        assert!(
                            (other.d2[i][j] - at.d2[i][j]).abs()
                                < 1e-9 * at.d2[i][j].abs().max(1.0),
                            "{label} center={center} d2[{i}][{j}] jump: {} vs {}",
                            other.d2[i][j],
                            at.d2[i][j]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn hull_white_swaption_jamshidian_extreme_rstar_and_tape_rollback() {
    use ql_ad::{Dual, Real, TapeScope, TapeVar};
    use ql_curves::{FlatForwardCurve, YieldTermStructure};
    use ql_models::{HullWhite1F, HwBondCashflow};
    use ql_time::Date;

    // High mean reversion & steep curve push r* < -0.5.
    let curve = FlatForwardCurve::new(Date(0), 0.12);
    let hw = HullWhite1F {
        a: 1.5,
        sigma: 0.01,
    };
    let pay_times = [2.0, 3.0, 4.0, 5.0, 6.0];
    let accruals = [1.0; 5];
    let got = hw
        .swaption_jamshidian(&curve, 1.0, &pay_times, &accruals, 0.02, true)
        .unwrap();
    let pe = curve.discount_factor(1.0);
    let cfs: Vec<HwBondCashflow<f64>> = pay_times
        .iter()
        .enumerate()
        .map(|(i, &tm)| HwBondCashflow {
            payment_time: tm,
            discount: curve.discount_factor(tm),
            amount: if i + 1 == pay_times.len() { 1.02 } else { 0.02 },
        })
        .collect();
    let expected = hw
        .forward_coupon_bond_option(1.0, 1.0, pe, &cfs, 1.0, false)
        .unwrap();
    assert!(
        (got - expected).abs() < 1e-13,
        "got={got} expected={expected}"
    );
    assert!((got - 0.337_395_15).abs() < 1e-7);

    // Dual sensitivity w.r.t. mean reversion `a` matches central FD.
    let ad = HullWhite1F {
        a: Dual::<1>::variable(1.5, 0),
        sigma: Dual::from_value(0.01),
    }
    .swaption_jamshidian(
        &FlatForwardCurve::new(Date(0), Dual::from_value(0.12)),
        1.0,
        &pay_times,
        &accruals,
        Dual::from_value(0.02),
        true,
    )
    .unwrap();
    let h = 1e-6;
    let fd = (HullWhite1F {
        a: 1.5 + h,
        sigma: 0.01,
    }
    .swaption_jamshidian(&curve, 1.0, &pay_times, &accruals, 0.02, true)
    .unwrap()
        - HullWhite1F {
            a: 1.5 - h,
            sigma: 0.01,
        }
        .swaption_jamshidian(&curve, 1.0, &pay_times, &accruals, 0.02, true)
        .unwrap())
        / (2.0 * h);
    assert!((ad.d[0] - fd).abs() < 1e-7, "ad={} fd={fd}", ad.d[0]);

    // TapeScope::rollback_on_err on both swaption_jamshidian and forward_coupon_bond_option.
    let guard = TapeScope::guard();
    let (a_tv, s_tv, r_tv) =
        TapeScope::with_active(|t| (t.input(1.5), t.input(0.01), t.input(0.12)));
    let before = TapeScope::with_active(|t| t.len());
    let bad_curve = FlatForwardCurve::new(Date(0), r_tv);
    assert!(
        HullWhite1F {
            a: a_tv,
            sigma: s_tv
        }
        .swaption_jamshidian(
            &bad_curve,
            1.0,
            &pay_times,
            &accruals,
            TapeVar::from_f64(f64::NAN),
            true,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        HullWhite1F {
            a: a_tv,
            sigma: s_tv
        }
        .forward_coupon_bond_option(
            1.0,
            1.0,
            TapeVar::from_f64(0.9),
            &[HwBondCashflow {
                payment_time: 2.0,
                discount: TapeVar::from_f64(0.85),
                amount: TapeVar::from_f64(-1.0),
            }],
            TapeVar::one(),
            false,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn bergomi_zero_decay_retains_variance_and_convexity() {
    use ql_ad::Dual2 as D;
    use ql_models::{
        Bergomi2FParams, BergomiForwardStartAndVarStripSpec,
        evaluate_bergomi_forward_start_and_var_strip,
    };
    let c = D::<1>::from_value;
    let report =
        evaluate_bergomi_forward_start_and_var_strip(&BergomiForwardStartAndVarStripSpec {
            params: Bergomi2FParams {
                xi0: c(0.04),
                omega: c(0.6),
                theta: c(0.35),
                k1: c(0.),
                k2: c(0.),
                rho12: c(0.3),
                rho_s1: c(0.),
                rho_s2: c(0.),
            },
            xi_long_run: c(0.09),
            xi_curve_decay: D::variable(0., 0),
            forward_start_t1: c(0.5),
            expiry_t2: c(1.5),
            log_moneyness_k: c(0.),
        });
    let var = report.forward_variance_swap_fair_vol * report.forward_variance_swap_fair_vol;
    // At k1 = k2 = 0 the normalized factors give a single Brownian shock.
    let vol = 0.2 * (-0.6_f64.powi(2) * 0.5 / 8.).exp();
    assert!((report.volatility_swap_fair_strike.val - vol).abs() < 1e-14);
    assert!((var.val - 0.04).abs() < 1e-15);
    assert!((var.d1[0] - 0.05).abs() < 1e-15);
    assert!((var.d2[0][0] + 0.05 * (1.5_f64.powi(3) - 0.5_f64.powi(3)) / 3.).abs() < 1e-15);
}

#[test]
fn bergomi_zero_correlation_ssr_is_finite_and_mc_rolls_back_tape() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_models::{
        Bergomi2FParams, BergomiForwardStartAndVarStripSpec,
        evaluate_bergomi_forward_start_and_var_strip, try_bergomi_2f_mc_price,
    };

    // rho_s1 == 0 && rho_s2 == 0 previously produced 0.0 / 0.0 = NaN in SSR.
    let spec_zero_corr = BergomiForwardStartAndVarStripSpec {
        params: Bergomi2FParams {
            xi0: 0.04,
            omega: 1.4,
            theta: 0.35,
            k1: 4.0,
            k2: 0.3,
            rho12: 0.5,
            rho_s1: 0.0,
            rho_s2: 0.0,
        },
        xi_long_run: 0.045,
        xi_curve_decay: 1.0,
        forward_start_t1: 0.5,
        expiry_t2: 1.5,
        log_moneyness_k: 0.0,
    };
    let rep = evaluate_bergomi_forward_start_and_var_strip(&spec_zero_corr);
    // Coarse OU steps can conceal an indefinite instantaneous Brownian correlation.
    let invalid = Bergomi2FParams {
        k1: 10.,
        k2: 20.,
        rho12: 0.,
        rho_s1: 0.8,
        rho_s2: 0.8,
        ..spec_zero_corr.params
    };
    assert!(try_bergomi_2f_mc_price(&invalid, (100., 100., 0., 0., 1.), 1, 4, true, 42).is_err());
    assert!(
        rep.bergomi_skew_stickiness_ratio_ssr.is_finite()
            && (1.0..=2.0).contains(&rep.bergomi_skew_stickiness_ratio_ssr),
        "expected finite SSR in [1, 2], got {}",
        rep.bergomi_skew_stickiness_ratio_ssr
    );
    // Matches symmetric rho_s1 = rho_s2 = -1e-7 limit closely.
    let mut spec_eps = spec_zero_corr;
    spec_eps.params.rho_s1 = -1e-7;
    spec_eps.params.rho_s2 = -1e-7;
    let rep_eps = evaluate_bergomi_forward_start_and_var_strip(&spec_eps);
    assert!(
        (rep.bergomi_skew_stickiness_ratio_ssr - rep_eps.bergomi_skew_stickiness_ratio_ssr).abs()
            < 1e-12
    );

    // Dual2 lanes remain finite at rho_s1 = rho_s2 = 0.
    let spec_d2 = BergomiForwardStartAndVarStripSpec {
        params: Bergomi2FParams {
            xi0: Dual2::<1>::from_value(0.04),
            omega: Dual2::from_value(1.4),
            theta: Dual2::from_value(0.35),
            k1: Dual2::variable(4.0, 0),
            k2: Dual2::from_value(0.3),
            rho12: Dual2::from_value(0.5),
            rho_s1: Dual2::from_value(0.0),
            rho_s2: Dual2::from_value(0.0),
        },
        xi_long_run: Dual2::from_value(0.045),
        xi_curve_decay: Dual2::from_value(1.0),
        forward_start_t1: Dual2::from_value(0.5),
        expiry_t2: Dual2::from_value(1.5),
        log_moneyness_k: Dual2::from_value(0.0),
    };
    let rep_d2 = evaluate_bergomi_forward_start_and_var_strip(&spec_d2);
    assert!(rep_d2.bergomi_skew_stickiness_ratio_ssr.all_lanes_finite());

    // try_bergomi_2f_mc_price rolls back TapeVar nodes when MC overflows to non-finite output.
    let guard = TapeScope::guard_with_capacity(8192);
    let spot = TapeScope::with_active(|t| t.input(100.0));
    let rate_bad = TapeScope::with_active(|t| t.input(-1000.0));
    let before = TapeScope::with_active(|t| t.len());
    let p_ok = Bergomi2FParams {
        xi0: TapeVar::from_f64(0.04),
        omega: TapeVar::from_f64(1.4),
        theta: TapeVar::from_f64(0.35),
        k1: TapeVar::from_f64(4.0),
        k2: TapeVar::from_f64(0.3),
        rho12: TapeVar::from_f64(0.5),
        rho_s1: TapeVar::from_f64(-0.6),
        rho_s2: TapeVar::from_f64(-0.4),
    };
    assert!(
        try_bergomi_2f_mc_price(
            &p_ok,
            (
                spot,
                TapeVar::from_f64(100.0),
                rate_bad,
                TapeVar::from_f64(0.0),
                TapeVar::from_f64(1.0),
            ),
            4,
            8,
            true,
            42,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn damodaran_rd_capitalization_validation_and_tape_rollback() {
    use ql_ad::{Real, TapeScope, TapeVar};
    use ql_models::{
        DamodaranRdCapitalizationRealOptionSpec,
        try_evaluate_damodaran_rd_capitalization_and_patent_real_option,
    };

    let valid = DamodaranRdCapitalizationRealOptionSpec {
        reported_ebit: 120.0,
        reported_invested_capital: 800.0,
        effective_tax_rate: 0.25,
        current_rd_expense: 50.0,
        historical_rd_expenses: vec![45.0, 40.0, 35.0],
        patent_project_pv: 200.0,
        patent_development_cost: 180.0,
        patent_life_years: 5.0,
        project_volatility: 0.35,
        risk_free_rate: 0.04,
        abandonment_salvage_value: 60.0,
    };
    assert!(try_evaluate_damodaran_rd_capitalization_and_patent_real_option(&valid).is_ok());

    // Invalid domain fields must be rejected cleanly.
    for mut bad in [
        valid.clone(),
        valid.clone(),
        valid.clone(),
        valid.clone(),
        valid.clone(),
        valid.clone(),
    ]
    .into_iter()
    .enumerate()
    .map(|(idx, mut s)| {
        match idx {
            0 => s.patent_life_years = 0.0,
            1 => s.patent_project_pv = -10.0,
            2 => s.patent_development_cost = 0.0,
            3 => s.project_volatility = 0.0,
            4 => s.reported_invested_capital = 0.0,
            5 => s.risk_free_rate = f64::NAN,
            _ => unreachable!(),
        }
        s
    }) {
        assert!(try_evaluate_damodaran_rd_capitalization_and_patent_real_option(&bad).is_err());
        bad.reported_ebit = f64::INFINITY;
        assert!(try_evaluate_damodaran_rd_capitalization_and_patent_real_option(&bad).is_err());
    }

    // Zero adjusted_invested_capital causes output division by zero -> Err + TapeScope rollback!
    let guard = TapeScope::guard_with_capacity(4096);
    let ebit_tv = TapeScope::with_active(|t| t.input(120.0));
    let ic_tv = TapeScope::with_active(|t| t.input(-50.0));
    let rd_tv = TapeScope::with_active(|t| t.input(50.0));
    let before = TapeScope::with_active(|t| t.len());
    let spec_zero_adj_ic = DamodaranRdCapitalizationRealOptionSpec {
        reported_ebit: ebit_tv,
        reported_invested_capital: ic_tv,
        effective_tax_rate: TapeVar::from_f64(0.25),
        current_rd_expense: rd_tv,
        historical_rd_expenses: vec![TapeVar::from_f64(0.0)],
        patent_project_pv: TapeVar::from_f64(200.0),
        patent_development_cost: TapeVar::from_f64(180.0),
        patent_life_years: TapeVar::from_f64(5.0),
        project_volatility: TapeVar::from_f64(0.35),
        risk_free_rate: TapeVar::from_f64(0.04),
        abandonment_salvage_value: TapeVar::from_f64(60.0),
    };
    assert!(
        try_evaluate_damodaran_rd_capitalization_and_patent_real_option(&spec_zero_adj_ic).is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn rbergomi_hybrid_preserves_units_total_variance_and_the_projected_drift() {
    use ql_models::{RoughBergomiParams, rbergomi_hybrid_mc_price};
    let p = RoughBergomiParams {
        xi0: 0.04,
        eta: 1.9,
        rho: -0.8,
        hurst: 0.1,
    };
    let price = |s, call| rbergomi_hybrid_mc_price(s, s, 1., 0., 0., &p, 32, 256, call, 42) / s;
    let base = price(1., true);
    for s in [1e-15, 1e-170, 1e170] {
        assert!((price(s, true) - base).abs() < 1e-13);
        assert!((price(s, false) - base).abs() < 1e-13);
    }
    let p = RoughBergomiParams { rho: 0., ..p };
    // Seed 42, one antithetic pair. The two conditional ATM prices
    // are erf(sqrt(I/8)), with the third-step variance dt^(2H)*(1+w2²).
    let got = rbergomi_hybrid_mc_price(1., 1., 1., 0., 0., &p, 3, 2, true, 42);
    assert!((got - 0.12322857658075367).abs() < 1e-14);
    let p = RoughBergomiParams { eta: 0., ..p };
    for t in [0., 1e-20, 1e-14, 1.] {
        let v = rbergomi_hybrid_mc_price(1., 1., t, 0., 0., &p, 32, 8, true, 42);
        let bs = ql_vol::black_scholes_price(1., 1., 0.2, t, 0., 0., true);
        assert!((v - bs).abs() <= 1e-13 * bs);
    }
}

fn rough_mc_prices<T: ql_ad::Real>(
    spot: T,
    strike: T,
    expiry: T,
    sigma: T,
    rate: T,
    paths: usize,
) -> [T; 3] {
    use ql_models::{GuyonPdvParams, QuadraticRoughHestonParams, pdv_mc_price, qrh_mc_price};
    let zero = T::zero();
    let qrh = QuadraticRoughHestonParams {
        hurst: 0.1,
        nu: zero,
        lambda: zero,
        a: zero,
        b: zero,
        c: sigma * sigma,
        z0: zero,
    };
    let pdv = GuyonPdvParams {
        beta0: sigma,
        beta1: zero,
        beta2: zero,
        theta1: zero,
        theta2: zero,
        r10: zero,
        r11: zero,
        r20: zero,
        r21: zero,
    };
    let q = |call| {
        qrh_mc_price(
            &qrh,
            spot,
            strike,
            rate,
            zero,
            expiry,
            8,
            paths,
            call,
            0x5044_5634,
        )
    };
    [
        q(true),
        pdv_mc_price(&pdv, spot, strike, expiry, rate, sigma, paths),
        q(false),
    ]
}

#[test]
fn legacy_rough_mc_has_exact_expiry_and_zero_variance_payoffs() {
    for (t, sigma) in [(0., 0.2), (1., 0.)] {
        assert_eq!(rough_mc_prices(100., 100., t, sigma, 0., 3), [0.; 3]);
        assert_eq!(rough_mc_prices(101., 100., t, sigma, 0., 3), [1., 1., 0.]);
        assert_eq!(rough_mc_prices(99., 100., t, sigma, 0., 3), [0., 0., 1.]);
    }
    let memory = ql_models::GuyonPdvParams {
        beta0: 0.,
        beta1: 0.,
        beta2: 0.4,
        theta1: 0.4,
        theta2: 0.2,
        r10: 0.,
        r11: 0.,
        r20: 0.,
        r21: 0.,
    };
    assert_eq!(
        ql_models::pdv_mc_price(&memory, 100., 100., 1., 0., 0., 32),
        0.
    );
    // One antithetic pair with moment matching has growth 1 ± tanh(shock).
    let t = 1e-36;
    let rng = ql_math::PhiloxRng::new(0x5044_5634);
    let z: f64 = (0..8).map(|i| rng.normal4(0, i)[0]).sum();
    let expected = 0.5 * (0.2 * (t / 8_f64).sqrt() * z).tanh().abs();
    for price in rough_mc_prices(1., 1., t, 0.2, 0., 2) {
        assert!(
            (price - expected).abs() < 1e-13 * expected,
            "{price} vs {expected}"
        );
    }
}

#[test]
fn legacy_rough_mc_matches_seeded_black_paths_across_units_and_smooth_greeks() {
    use ql_ad::{Dual, Real};
    let rng = ql_math::PhiloxRng::new(0x5044_5634);
    let growth = [0, 1, 2].map(|i| {
        let z: f64 = (0..8).map(|j| rng.normal4(i / 2, j)[0]).sum();
        (0.2 * z / 8_f64.sqrt() * if i % 2 == 0 { 1. } else { -1. }).exp()
    });
    let mean = growth.iter().sum::<f64>() / 3.;
    let df = (-0.03_f64).exp();
    let expected = |sign: f64| {
        let mut price = 0.;
        let mut delta = 0.;
        for g in growth {
            let gap = sign * (g / mean - 1.02 * df);
            if gap > 0. {
                price += gap / 3.;
                delta += sign * g / mean / 3.;
            }
        }
        (price, delta)
    };
    let big = rough_mc_prices(1e307, 1e307, 1., 0.2, 0., 512);
    for (x, y) in big
        .into_iter()
        .zip(rough_mc_prices(1., 1., 1., 0.2, 0., 512))
    {
        assert!((x / 1e307 - y).abs() < 1e-14);
    }
    for unit in [1e-170, 1., 1e170] {
        let prices = rough_mc_prices(
            Dual::<1>::variable(unit, 0),
            Dual::from_f64(1.02 * unit),
            Dual::from_f64(1.),
            Dual::from_f64(0.2),
            Dual::from_f64(0.03),
            3,
        );
        for (price, sign) in prices.into_iter().zip([1., 1., -1.]) {
            let (value, delta) = expected(sign);
            assert!(
                (price.val / unit - value).abs() < 1e-13,
                "{price:?} vs {value}"
            );
            assert!((price.d[0] - delta).abs() < 1e-13, "{price:?} vs {delta}");
        }
    }
}

#[test]
fn qrh_factor_uses_the_equity_shock_in_the_antithetic_pair() {
    use ql_ad::{Dual, Real};
    use ql_models::{QuadraticRoughHestonParams, qrh_mc_price};
    type D = Dual<1>;
    let p = QuadraticRoughHestonParams {
        hurst: 0.1,
        nu: D::variable(0., 0),
        lambda: D::zero(),
        a: D::from_value(0.45),
        b: D::from_value(0.2),
        c: D::from_value(0.04),
        z0: D::zero(),
    };
    let t = 0.25;
    let call = qrh_mc_price(
        &p,
        D::one(),
        D::one(),
        D::zero(),
        D::zero(),
        D::from_value(t),
        4,
        2,
        true,
        42,
    );

    // Normalizing two antithetic paths gives returns 1 ± tanh(G), where
    // G is half the log-return difference. At zero nu the common shock
    // gives a telescoping fractional integral in the derivative of G.
    let dt = t / 4.;
    let rng = ql_math::PhiloxRng::new(42);
    let dw = [0, 1, 2, 3].map(|i| dt.sqrt() * rng.normal4(0, i)[0]);
    let vol = f64::sqrt(0.45 * 0.2 * 0.2 + 0.04);
    let r = (vol * dw.iter().sum::<f64>()).tanh();
    let integral = dw
        .iter()
        .enumerate()
        .map(|(i, z)| z * ((3 - i) as f64 * dt).powf(0.6))
        .sum::<f64>()
        / libm::tgamma(1.6);
    let expected = 0.5 * r.signum() * (1. - r * r) * 0.45 * 0.2 * vol * integral;
    assert!(
        (call.d[0] - expected).abs() < 1e-14,
        "{call:?} vs {expected}"
    );
}

#[test]
fn qrh_smiles_match_signed_log_strike_derivatives_and_vix_parity() {
    use ql_models::{
        GatheralRosenbaumJointSpxVixQrhSpec, QuadraticRoughHestonParams,
        evaluate_gatheral_rosenbaum_joint_spx_vix_qrh, qrh_implied_vol_expansion,
    };
    let t = 0.25;
    let df = f64::exp(-0.02 * t);
    let gh = ql_math::gauss_hermite(9, 0.).unwrap();
    for z0 in [0., 0.2, 0.3] {
        let p = QuadraticRoughHestonParams {
            hurst: 0.1,
            nu: 0.35,
            lambda: 0.,
            a: 0.45,
            b: 0.2,
            c: 0.04,
            z0,
        };
        let report = |vix_strike| {
            evaluate_gatheral_rosenbaum_joint_spx_vix_qrh(&GatheralRosenbaumJointSpxVixQrhSpec {
                params: p,
                spot: 100.,
                spx_strike: 107.,
                vix_strike,
                expiry: t,
                rate: 0.02,
            })
        };
        let r = report(0.25);
        let f = r.vix_futures_fair_value;
        let h = 1e-6;
        let spx = |k: f64| qrh_implied_vol_expansion(&p, 100. / df, 100. / df * k.exp(), t);
        let vix = |k: f64| report(f * k.exp()).vix_implied_vol;
        assert!(
            (r.spx_atm_skew - (spx(h) - spx(-h)) / (2. * h)).abs() < 1e-8,
            "{r:?}"
        );
        assert!(
            (r.vix_atm_upside_skew - (vix(h) - vix(-h)) / (2. * h)).abs() < 1e-7,
            "{r:?}"
        );

        // Price the put independently with a physicists' Hermite rule.
        let v0 = p.a * (z0 - p.b).powi(2) + p.c;
        let variance = |u: f64| p.nu.powi(2) * v0 * u.powf(0.2) / (0.2 * libm::tgamma(0.6).powi(2));
        for k in [0.18, f, 0.25, 0.32] {
            let r = report(k);
            let black = ql_vol::black76_undiscounted(f, k, r.vix_implied_vol, t, true);
            assert!(
                (r.vix_call_option_price - df * black).abs() < 2e-14,
                "{r:?}"
            );
            let put = gh
                .nodes()
                .iter()
                .zip(gh.weights())
                .map(|(&x, &w)| {
                    let z = z0 + x * (2. * variance(t)).sqrt();
                    let level = (p.a * ((z - p.b).powi(2) + variance(30. / 365.)) + p.c).sqrt();
                    let d = k - level;
                    let image = -k - level;
                    w * 0.5 * ((d + d.hypot(1e-6)) - (image + image.hypot(1e-6)))
                })
                .sum::<f64>()
                / std::f64::consts::PI.sqrt();
            assert!((r.vix_call_option_price / df - put - (f - k)).abs() < 2e-14);
        }
    }
}

#[test]
fn qrh_vix_has_no_time_value_on_deterministic_paths_and_respects_small_units() {
    use ql_models::{
        GatheralRosenbaumJointSpxVixQrhSpec, QuadraticRoughHestonParams,
        evaluate_gatheral_rosenbaum_joint_spx_vix_qrh,
    };
    for (a, nu, t) in [
        (0., 0.35, 1.),
        (0.45, 0., 1.),
        (0.45, 0.35, 0.),
        (0.45, 0.35, 1.),
    ] {
        for unit in [1., 1e-9] {
            let p = QuadraticRoughHestonParams {
                hurst: 0.1,
                nu,
                lambda: 1.2,
                a,
                b: 0.2 * unit,
                c: 0.04 * unit * unit,
                z0: 0.,
            };
            let report = |vix_strike| {
                evaluate_gatheral_rosenbaum_joint_spx_vix_qrh(
                    &GatheralRosenbaumJointSpxVixQrhSpec {
                        params: p,
                        spot: 100.,
                        spx_strike: 100.,
                        vix_strike,
                        expiry: t,
                        rate: 0.,
                    },
                )
            };
            let f = report(0.25 * unit).vix_futures_fair_value;
            assert!(f < 0.5 * unit && f > 0.1 * unit);
            for k in [0., 1e-14 * unit, f, 0.3 * unit] {
                let r = report(k);
                if a * nu * t == 0. {
                    assert_eq!(r.vix_call_option_price, (f - k).max(0.));
                    assert_eq!(r.vix_implied_vol, 0.);
                    assert_eq!(r.vix_atm_upside_skew, 0.);
                }
                assert!(
                    r.vix_implied_vol.is_finite() && r.vix_implied_vol >= 0.,
                    "{r:?}"
                );
                assert!(
                    ((f - k).max(0.)..=f).contains(&r.vix_call_option_price),
                    "{r:?}"
                );
            }
        }
    }
}

#[test]
fn signature_asian_uses_elapsed_path_time() {
    use ql_models::{
        BayerHorvathOberhauserPathSignatureSpec, evaluate_bayer_oberhauser_signature_option_pricing,
    };
    for t in [
        vec![0., 2.],
        vec![5., 7.],
        vec![5., 7., 8.],
        vec![0., 1e-18],
    ] {
        let report = evaluate_bayer_oberhauser_signature_option_pricing(
            &BayerHorvathOberhauserPathSignatureSpec {
                time_grid: t,
                sample_paths: vec![vec![100., 120.]],
                strike: 100.,
                discount_factor: 1.,
                ridge_lambda: 0.1,
            },
        );
        let expected = (10. + 10_f64.hypot(1e-4)) * 0.5;
        assert!(
            (report.exact_asian_call_price - expected).abs() < 1e-12,
            "{report:?}"
        );
    }
}

#[test]
fn qrh_constant_and_absorbing_variances_have_no_artificial_floor() {
    use ql_models::{QuadraticRoughHestonParams, qrh_implied_vol_expansion};
    for (a, c) in [(0., 0.), (0., 1e-20), (0.45, 0.)] {
        let p = QuadraticRoughHestonParams {
            hurst: 0.1,
            nu: 0.35,
            lambda: 1.2,
            a,
            b: 0.,
            c,
            z0: 0.,
        };
        for k in [0.8, 1., 1.2] {
            let got = qrh_implied_vol_expansion(&p, 1., k, 0.25);
            assert_eq!(got, c.sqrt());
        }
    }
}

#[test]
fn bergomi_smile_matches_flat_variance_covariance_integrals() {
    use ql_models::{Bergomi2FParams, bergomi_2f_smile_moments_bg};
    let params = Bergomi2FParams {
        xi0: 0.04,
        omega: 0.6,
        theta: 0.,
        k1: 0.,
        k2: 0.,
        rho12: 0.,
        rho_s1: -0.5,
        rho_s2: 0.,
    };
    for rho in [-0.5, 0., 0.5] {
        let p = Bergomi2FParams {
            rho_s1: rho,
            ..params
        };
        for t in [1., 1e-14] {
            let (_, s, c) = bergomi_2f_smile_moments_bg(&p, t);
            // Zero decay gives J(s)=s. C_mu = rho² omega² xi0² T³/4.
            let skew = rho * p.omega / 4. + 0.2 * rho * rho * p.omega * p.omega * t / 32.;
            let curvature = p.omega * p.omega * (2. - 3. * rho * rho) / (24. * 0.2);
            assert!((s - skew).abs() < 2e-15, "{t} {s} {skew}");
            assert!((c - curvature).abs() < 2e-15, "{t} {c} {curvature}");
        }
    }
    // Independent time integration of all three covariance functionals
    // in Bayer, Friz and Gatheral (7.3) and Appendix A.
    for (t, k1, k2, expected) in [
        (
            1.,
            0.7,
            3.2,
            [
                0.19705335898179602,
                -0.058726448726921336,
                0.03589015277067529,
            ],
        ),
        (
            1.2,
            1.3,
            1.3,
            [
                0.19714387086655855,
                -0.050852030225862044,
                0.028526242604832178,
            ],
        ),
    ] {
        let p = Bergomi2FParams {
            theta: 0.35,
            k1,
            k2,
            rho12: 0.3,
            rho_s1: -0.55,
            rho_s2: -0.25,
            ..params
        };
        let (a, s, c) = bergomi_2f_smile_moments_bg(&p, t);
        for (u, v) in [a, s, c].into_iter().zip(expected) {
            assert!((u - v).abs() < 2e-14);
        }
    }
}

#[test]
fn bergomi_convexity_and_mc_payoffs_preserve_units() {
    use ql_models::{
        Bergomi2FParams, BergomiForwardStartAndVarStripSpec,
        evaluate_bergomi_forward_start_and_var_strip, try_bergomi_2f_mc_price,
    };
    let p = Bergomi2FParams {
        xi0: 0.04,
        omega: 0.6,
        theta: 0.5,
        k1: 0.,
        k2: 0.,
        rho12: 0.,
        rho_s1: -0.5,
        rho_s2: 0.,
    };
    for xi in [1e-100_f64, 1e-12, 0.04, 1e10] {
        for omega in [0., 1e-8, 0.6] {
            let r =
                evaluate_bergomi_forward_start_and_var_strip(&BergomiForwardStartAndVarStripSpec {
                    params: Bergomi2FParams {
                        xi0: xi,
                        omega,
                        ..p
                    },
                    xi_long_run: xi,
                    xi_curve_decay: 0.,
                    forward_start_t1: 0.5,
                    expiry_t2: 1.5,
                    log_moneyness_k: 0.,
                });
            let e = -omega * omega * 0.5 / 8.;
            assert!((r.volatility_swap_fair_strike / xi.sqrt() - e.exp()).abs() < 1e-14);
            let spread = -e.exp_m1() * 10000.;
            assert!((r.vol_swap_convexity_spread_bps / xi.sqrt() - spread).abs() <= 1e-13 * spread);
        }
    }
    let b = Bergomi2FParams {
        k1: 0.7,
        k2: 2.1,
        ..p
    };
    let price = |s| try_bergomi_2f_mc_price(&b, (s, s, 0.02, 0., 1.), 4, 33, true, 42).unwrap() / s;
    let base = price(100.);
    for s in [1e-180, 1., 1e180, 1e307] {
        assert!((price(s) - base).abs() < 2e-14);
    }
}

#[test]
fn rough_pricers_resolve_tiny_deterministic_carry() {
    let prices = rough_mc_prices(1e16, 1e16, 1., 0., 1e-18, 5);
    for p in &prices[..2] {
        assert!((*p - 0.01_f64).abs() < 1e-16);
    }
    assert_eq!(prices[2], 0.);
    let p = ql_models::RoughBergomiParams {
        xi0: 0.,
        eta: 0.,
        rho: 0.,
        hurst: 0.1,
    };
    let rb = ql_models::rbergomi_hybrid_mc_price(1e16, 1e16, 1., 1e-18, 0., &p, 4, 5, true, 42);
    assert!((rb - 0.01_f64).abs() < 1e-16);
}

#[test]
fn bergomi_offsetting_loadings_keep_the_limit_and_the_rate_sensitivities() {
    use ql_ad::Dual2;
    use ql_models::{
        Bergomi2FParams, BergomiForwardStartAndVarStripSpec, bergomi_2f_smile_moments_bg,
        evaluate_bergomi_forward_start_and_var_strip, try_bergomi_2f_mc_price,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    let bump = D::variable(0., 0);
    let theta = 0.49999;
    let p = Bergomi2FParams {
        xi0: c(0.04),
        omega: c(0.5),
        theta: c(theta),
        k1: c(1.2),
        k2: c(1.2) + bump * (1. - 2. * theta),
        rho12: c(-1.),
        rho_s1: c(-0.6),
        rho_s2: c(0.6),
    };
    let strip = |params| {
        evaluate_bergomi_forward_start_and_var_strip(&BergomiForwardStartAndVarStripSpec {
            params,
            xi_long_run: c(0.04),
            xi_curve_decay: c(0.),
            forward_start_t1: c(0.5),
            expiry_t2: c(1.5),
            log_moneyness_k: c(0.),
        })
    };
    let (a, s, k) = bergomi_2f_smile_moments_bg(&p, c(1.));
    // Integrate the signed exposure ((1-theta) B1 - theta B2)/(1-2 theta)
    // at 48 decimal digits, holding the first rate fixed.
    for (z, v, d, dd) in [
        (
            a,
            0.197_749_587_409_516_04,
            -4.930_765_271_030_858e-4,
            -5.530_209_003_420_694e-5,
        ),
        (
            s,
            -0.051_929_458_590_513_56,
            -7.038_069_963_135_551e-3,
            1.057_689_906_742_467e-5,
        ),
        (
            k,
            0.019_511_350_711_998_35,
            6.415_434_714_599_945e-3,
            1.246_679_349_373_172e-3,
        ),
        (
            strip(p).volatility_swap_fair_strike,
            0.199_381_929_968_670_56,
            -3.719_230_406_707_335e-4,
            -1.172_717_924_784_606e-4,
        ),
    ] {
        for (x, want) in [(z.val, v), (z.d1[0], d), (z.d2[0][0], dd)] {
            assert!((x - want).abs() < 2e-14, "{x} vs {want}");
        }
    }
    let near = Bergomi2FParams {
        theta: c(0.499_999_999_99),
        ..p
    };
    let (a1, s1, k1) = bergomi_2f_smile_moments_bg(&near, c(1.));
    for (x, want) in [(a1.val, a.val), (s1.val, s.val), (k1.val, k.val)] {
        assert!((x - want).abs() < 2e-14);
    }
    // Same 16 addressed Philox paths and a 55-digit Cholesky decomposition.
    let p_mc = Bergomi2FParams {
        k2: c(1.2 + 1e-9) + bump * 1e-5,
        ..p
    };
    let price = try_bergomi_2f_mc_price(
        &p_mc,
        (c(1.), c(1.), c(0.02), c(0.), c(1.)),
        8,
        16,
        true,
        42,
    )
    .unwrap();
    assert!(
        (price.val - 0.159_819_178_265_567_45).abs() < 3e-14,
        "{price:?}"
    );
    assert!(
        (price.d1[0] + 0.001_905_275_355_263_246).abs() < 3e-13,
        "{price:?}"
    );
    assert!(
        (price.d2[0][0] - 2.019_319_401_165_233e-5).abs() < 2e-11,
        "{price:?}"
    );
}

#[test]
fn bergomi_zero_loading_requires_zero_vol_of_vol() {
    use ql_models::{Bergomi2FParams, bergomi_2f_smile_moments_bg, try_bergomi_2f_mc_price};
    let p = Bergomi2FParams {
        xi0: 0.04,
        omega: 0.5,
        theta: 0.5,
        k1: 1.2,
        k2: 1.41,
        rho12: -1.,
        rho_s1: -0.6,
        rho_s2: 0.6,
    };
    let price = |p| try_bergomi_2f_mc_price(p, (1., 1., 0.02, 0., 1.), 8, 16, true, 42);
    assert!(price(&p).is_err());
    assert!(bergomi_2f_smile_moments_bg(&p, 1.).0.is_nan());
    let p = Bergomi2FParams { omega: 0., ..p };
    assert_eq!(bergomi_2f_smile_moments_bg(&p, 1.), (0.2, 0., 0.));
    assert_eq!(
        price(&p).unwrap(),
        ql_vol::black_scholes_price(1., 1., 0.2, 1., 0.02, 0., true)
    );
}

#[test]
fn bergomi_ssr_and_fast_factor_spread_match_the_one_factor_integrals() {
    use ql_ad::Dual2;
    use ql_models::{
        Bergomi2FParams, BergomiForwardStartAndVarStripSpec,
        evaluate_bergomi_forward_start_and_var_strip,
    };
    type D = Dual2<1>;
    let c = D::from_value;
    let value = |k, theta| {
        let speed = D::variable(k, 0);
        evaluate_bergomi_forward_start_and_var_strip(&BergomiForwardStartAndVarStripSpec {
            params: Bergomi2FParams {
                xi0: c(0.04),
                omega: c(0.5),
                theta: c(theta),
                k1: if theta == 0. { speed } else { c(0.) },
                k2: speed,
                rho12: c(0.),
                rho_s1: c(-0.6),
                rho_s2: c(-0.6),
            },
            xi_long_run: c(0.04),
            xi_curve_decay: c(0.),
            forward_start_t1: c(0.5),
            expiry_t2: c(1.5),
            log_moneyness_k: c(0.),
        })
    };
    // Bergomi (Smile Dynamics IV, sec. 3). The ratio is the integral
    // of exp(-k t) divided by the integral of (1-t) exp(-k t).
    let s = value(1.2, 0.).bergomi_skew_stickiness_ratio_ssr;
    assert!((s.val - 1.673_137_729_396_315_3).abs() < 2e-14, "{s:?}");
    assert!((s.d1[0] + 0.217_399_731_677_004_4).abs() < 2e-14);
    assert!((s.d2[0][0] - 0.081_518_003_164_956_93).abs() < 2e-14);
    // Expand exp(c exp(-k(u+v))) and integrate each power exactly.
    // Relative variance is sum c^n/n! [(1-exp(-nk))/(nk)]², n>=1,
    // where c=(1-exp(-k))/(8k). Swapping the sole active factor is immaterial.
    for theta in [0., 1.] {
        for (k, v, d, dd) in [
            (
                100.,
                3.125_488_151_893_125e-5,
                -9.376_952_258_367_658e-7,
                3.750_975_910_598_093e-8,
            ),
            (
                1e3,
                3.125_048_828_809_507e-8,
                -9.375_195_315_702_81e-11,
                3.750_097_658_039_85e-13,
            ),
            (
                1e6,
                3.125_000_048_828_126e-17,
                -9.375_000_195_312_504e-23,
                3.750_000_097_656_253e-28,
            ),
        ] {
            let z = value(k, theta).vol_swap_convexity_spread_bps;
            for (x, w) in [(z.val, v), (z.d1[0], d), (z.d2[0][0], dd)] {
                assert!((x / w - 1.).abs() < 2e-11, "{k} {theta} {x} vs {w}");
            }
        }
        let skew = value(1e18, theta).forward_start_atm_skew;
        assert!((skew.val / (-1.5e-19) - 1.).abs() < 1e-14, "{skew:?}");
    }
}
