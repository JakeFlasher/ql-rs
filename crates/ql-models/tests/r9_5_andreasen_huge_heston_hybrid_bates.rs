use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{DiscountCurve, FlatForwardCurve, YieldTermStructure};
use ql_models::*;
use ql_time::{Date, DayCounter};
use std::sync::Arc;

fn add_months_quantlib_borovkova(d: Date, months: i32) -> Date {
    // Base date is 2018-01-04 (day = 4 <= 28, so QuantLib Period(m, Months) lands on day 4)
    let total_m = d.year() * 12 + (d.month() as i32 - 1) + months;
    let y = total_m.div_euclid(12);
    let m = (total_m.rem_euclid(12) + 1) as u8;
    Date::from_ymd(y, m, d.day()).unwrap()
}

#[test]
fn dated_heston_and_bates_retain_small_mean_reversion() {
    let heston = HestonParams {
        v0: 0.,
        theta: 0.5,
        kappa: 1e-18,
        sigma_v: 0.,
        rho: 0.,
    };
    let hh = DatedAnalyticHestonHullWhite::new_uncorrelated(
        Date(0),
        DayCounter::Act365Fixed,
        heston,
        0.03,
        0.,
    );
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let price = hh
        .try_price_at_time(100., 100., 1., &curve, &curve, true)
        .unwrap();
    let expected = 100. * 5e-10 / std::f64::consts::TAU.sqrt();
    assert!((price - expected).abs() < 1e-16, "{price} vs {expected}");
    let law = DeterministicJumpIntensity::MeanReverting {
        lambda0: 0.,
        kappa_lambda: 1e-18,
        theta_lambda: 0.5,
    };
    assert!((law.integrated_intensity(1.) / 2.5e-19 - 1.).abs() < 1e-14);
}

#[test]
fn analytic_heston_density_distinguishes_atoms_and_narrow_gaussians() {
    let engine = AnalyticPdfHestonEngine::default();
    let p = HestonParams {
        v0: 0.,
        theta: 0.,
        kappa: 1.5,
        sigma_v: 0.3,
        rho: -0.5,
    };
    for (strike, expected) in [(99., 0.), (100., 1.), (101., 1.)] {
        assert_eq!(
            engine.try_cdf(&p, 100., 0., 0., 1., strike).unwrap(),
            expected
        );
    }
    assert!(
        engine
            .try_log_spot_pdf(&p, 100., 0., 0., 1., 100_f64.ln())
            .is_err()
    );
    let p = HestonParams {
        v0: 1e-18,
        theta: 1e-18,
        sigma_v: 0.,
        ..p
    };
    let pdf = engine.try_log_spot_pdf(&p, 1., 0., 0., 1., 0.).unwrap();
    assert!((pdf * 1e-9 * std::f64::consts::TAU.sqrt() - 1.).abs() < 1e-14);
}

#[test]
fn small_sigma_routing_uses_duration_and_preserves_a_bounded_characteristic_function() {
    let p = HestonParams {
        v0: 1e-10,
        kappa: 0.,
        theta: 0.,
        sigma_v: 1e-6,
        rho: 0.,
    };
    let ptd = PiecewiseTimeDependentHestonModel::from_constant(&p, vec![0., 500.]);
    let u = Complex::from_real(1e4);
    let forcing = u * u + Complex::i() * u;
    let d = forcing.sqrt() * p.sigma_v;
    for t in [50., 500.] {
        // With kappa = rho = 0 the Riccati solution reduces to tanh(d T/2) / d.
        let decay = (-d * t).exp();
        let expected =
            (-forcing * p.v0 * (Complex::one() - decay) / (Complex::one() + decay) / d).exp();
        for value in [
            p.char_func_unit_forward(u, t),
            ptd.char_func_zero_rate(u, t),
        ] {
            assert!(
                (value - expected).abs() < 1e-12,
                "{t} {value:?} vs {expected:?}"
            );
        }
    }
    let (b, a) =
        try_heston_small_sigma_step(1e104, 0.04, 0., 0., 1., Complex::one(), Complex::zero())
            .unwrap();
    assert!((a.re + 0.02).abs() < 1e-16 && (b.re / 1e-104 + 0.5).abs() < 1e-15);
    assert!(
        try_heston_small_sigma_step(1e104, 0.04, 0.1, 0., 1., Complex::one(), Complex::zero())
            .is_err()
    );
}

#[test]
fn heston_tiny_variance_pricing_and_cdf_keep_their_scale_with_active_vol_of_vol() {
    let p = HestonParams {
        v0: 1e-18,
        kappa: 1.5,
        theta: 1e-18,
        sigma_v: 0.,
        rho: -0.6,
    };
    let c = Dual::<1>::from_value;
    let ad = HestonParams {
        v0: c(p.v0),
        kappa: c(p.kappa),
        theta: c(p.theta),
        sigma_v: Dual::variable(0., 0),
        rho: c(p.rho),
    };
    let engine = AnalyticHestonEngine::default();
    let pdf = AnalyticPdfHestonEngine::default();
    let strike = 1e-9_f64.exp();
    let ref_cdf = pdf.try_cdf(&p, 1., 0., 0., 1., strike).unwrap();
    let ad_cdf = pdf
        .try_cdf(&ad, c(1.), c(0.), c(0.), c(1.), c(strike))
        .unwrap();
    assert!((ad_cdf.val - ref_cdf).abs() < 1e-11, "{ad_cdf:?}");
    let price = engine
        .try_price(&ad, c(100.), c(100.), c(0.), c(0.), c(1.), true)
        .unwrap();
    assert!(
        (price.val * std::f64::consts::TAU.sqrt() / 1e-7 - 1.).abs() < 1e-7,
        "{price:?}"
    );
    let stochastic = HestonParams {
        v0: 0.04,
        theta: 0.04,
        sigma_v: 0.4,
        ..p
    };
    let bates = BatesDetJumpModel::new(
        BatesParams {
            heston: stochastic,
            lambda: 0.5,
            mu_j: -0.03,
            sigma_j: 0.1,
        },
        1.,
        0.5,
    );
    let t = 1e-14;
    let expected = 100. * (0.04 * t / std::f64::consts::TAU).sqrt();
    for value in [
        engine
            .try_price(&stochastic, 100., 100., 0., 0., t, true)
            .unwrap(),
        bates
            .try_price_fourier(100., 100., 0., 0., t, 144, true)
            .unwrap(),
    ] {
        assert!((value - expected).abs() < 1e-12, "{value} vs {expected}");
    }
}

#[test]
fn sparse_gaussian_jumps_match_the_conditional_poisson_series() {
    // Independent high-precision Poisson sums, conditional on the number of jumps.
    for (v, mu, sigma, expected) in [
        (0.0001, -0.3, 0.1, 5.449_285_150_938_6e-7),
        (0., -0.3, 0.1, 4.824_712_579_594e-7),
        (0., -0.1, 0., 0.),
    ] {
        let p = BatesParams {
            heston: HestonParams {
                v0: v,
                theta: v,
                kappa: 1.5,
                sigma_v: 0.,
                rho: 0.,
            },
            lambda: 0.2,
            mu_j: mu,
            sigma_j: sigma,
        };
        let det = BatesDetJumpModel::new(p, 1., 0.2);
        let engine = CosHestonEngine::default();
        for price in [
            engine.price_bates(&p, 100., 125., 0., 0., 1., true),
            engine.price_bates_strikes(&p, 100., 0., 0., 1., &[95., 125.], true)[1],
            det.price_cos(100., 125., 0., 0., 1., true),
            det.price_fourier(100., 125., 0., 0., 1., 144, true),
        ] {
            assert!(
                (price - expected).abs() < 1e-14,
                "{v} {price} vs {expected}"
            );
        }
    }
}

#[test]
fn bates_intensity_risk_matches_conditional_poisson_derivatives() {
    let c = Dual2::<1>::from_value;
    // Independent 75-digit Poisson sums and derivatives at K=105 and K=125.
    let sparse = [
        1.040_806_381_744_384_2e-7,
        7.230_399_144_832_745e-4,
        0.014_638_654_640_485_313,
    ];
    let lattice = [
        16.201_624_402_025_826,
        0.100_126_687_110_142_99,
        -0.580_370_533_987_226_6,
    ];
    // A downward-only jump leaves just the zero-count ATM call in the money.
    let slope = -100. * (-0.1_f64).exp_m1();
    let atom = [slope * 1e-60, slope, 100. * (-0.2_f64).exp_m1()];
    for (v, lambda, mu, sigma, k, [pv, d1, d2]) in [
        (0.0001, 0., -0.3, 0.1, 105., sparse),
        (0.0001, 1e-100, -0.3, 0.1, 105., sparse),
        (0., 1e-60, -0.1, 0., 100., atom),
        (0., 40., -0.1, 0., 125., lattice),
    ] {
        let p = BatesParams {
            heston: HestonParams {
                v0: c(v),
                theta: c(v),
                kappa: c(1.5),
                sigma_v: c(0.),
                rho: c(0.),
            },
            lambda: Dual2::variable(lambda, 0),
            mu_j: c(mu),
            sigma_j: c(sigma),
        };
        let det = BatesDetJumpModel::new(p, c(1.), p.lambda);
        for price in [
            CosHestonEngine::default().price_bates(&p, c(100.), c(k), c(0.), c(0.), c(1.), true),
            det.try_price_fourier(c(100.), c(k), c(0.), c(0.), c(1.), 144, true)
                .unwrap(),
        ] {
            assert!((price.val / pv - 1.).abs() < 1e-11, "{price:?}");
            assert!((price.d1[0] - d1).abs() < 1e-12, "{price:?}");
            assert!((price.d2[0][0] - d2).abs() < 1e-12, "{price:?}");
        }
    }
}

#[test]
fn sparse_jump_risk_at_zero_vol_of_vol_matches_fourier_derivatives() {
    let c = Dual2::<1>::from_value;
    let p = BatesParams {
        heston: HestonParams {
            v0: c(0.0001),
            kappa: c(1.5),
            theta: c(0.0001),
            sigma_v: Dual2::variable(0., 0),
            rho: c(-0.4),
        },
        lambda: c(0.2),
        mu_j: c(-0.3),
        sigma_j: c(0.1),
    };
    let det = BatesDetJumpModel::new(p, c(1.), p.lambda);
    for price in [
        CosHestonEngine::default().price_bates(&p, c(100.), c(125.), c(0.), c(0.), c(1.), true),
        det.price_fourier(c(100.), c(125.), c(0.), c(0.), c(1.), 144, true),
    ] {
        // Independent 50-digit integration of the first two Riccati derivatives.
        assert!(
            (price.val - 5.449_285_150_938_6e-7).abs() < 1e-14,
            "{price:?}"
        );
        assert!(
            (price.d1[0] + 3.947_781_484_379_862e-7).abs() < 1e-14,
            "{price:?}"
        );
        assert!(
            (price.d2[0][0] - 1.219_581_860_417_982e-5).abs() < 1e-13,
            "{price:?}"
        );
    }
}

#[test]
fn zero_jump_extended_bates_has_the_same_deterministic_payoff_as_heston() {
    let h = HestonParams {
        v0: 0.,
        theta: 0.,
        kappa: 1.,
        sigma_v: 0.3,
        rho: -0.5,
    };
    let kou = BatesDoubleExpModel::new(h, 0., 0.5, 10., 8.);
    let det = BatesDetJumpModel::new(
        BatesParams {
            heston: h,
            lambda: 0.,
            mu_j: 0.1,
            sigma_j: 0.2,
        },
        1.,
        0.,
    );
    for price in [
        kou.price_cos(100., 100., 0., 0., 1., true),
        kou.price_fourier(100., 100., 0., 0., 1., 96, false),
        det.price_cos(100., 100., 0., 0., 1., false),
        det.price_fourier(100., 100., 0., 0., 1., 96, true),
    ] {
        assert_eq!(price, 0.);
    }
}

#[test]
fn bates_small_jumps_retain_diffusion_limit() {
    let heston = HestonParams {
        v0: 0.01,
        theta: 0.01,
        kappa: 1.5,
        sigma_v: 0.,
        rho: 0.,
    };
    let m = BatesParams {
        heston,
        lambda: 1e14,
        mu_j: 0.,
        sigma_j: 1e-8,
    };
    let one_sided = BatesParams {
        lambda: 1e28,
        mu_j: 1e-15,
        sigma_j: 0.,
        ..m
    };
    let det = BatesDetJumpModel::new(m, 1., m.lambda);
    let kou = BatesDoubleExpModel::new(heston, 5e13, 0.5, 1e8, 1e8);
    let u = Complex::from_real(1.);
    let expected = Complex::new(-0.01, -0.01).exp();
    for phi in [
        one_sided.char_func_unit_forward(u, 1.),
        m.char_func_unit_spot(u, 0., 0., 1.),
        m.char_func_unit_forward(u, 1.),
        det.char_func_unit_spot(u, 0., 0., 1.),
        kou.char_func_unit_spot(u, 0., 0., 1.),
    ] {
        assert!((phi - expected).abs() < 1e-15, "{phi:?} vs {expected:?}");
    }
    assert!((m.log_return_cumulants_8(1.)[0] + 0.01).abs() < 1e-15);
    assert!((one_sided.log_return_cumulants_8(1.)[0] + 0.01).abs() < 1e-15);
    let bs = ql_vol::black_scholes_price(100., 100., 0.02_f64.sqrt(), 1., 0., 0., true);
    for price in [
        CosHestonEngine::default().price_bates(&m, 100., 100., 0., 0., 1., true),
        det.price_cos(100., 100., 0., 0., 1., true),
        kou.price_cos(100., 100., 0., 0., 1., true),
        det.price_fourier(100., 100., 0., 0., 1., 144, true),
        kou.price_fourier(100., 100., 0., 0., 1., 144, true),
    ] {
        assert!((price - bs).abs() < 1e-10, "{price} vs {bs}");
    }
}

#[test]
fn heston_lewis_prices_scale_without_squaring_cash() {
    let p = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.5,
        sigma_v: 0.3,
        rho: -0.7,
    };
    let kou = BatesDoubleExpModel::new(p, 0.8, 0.5, 10., 8.);
    let ptd = PiecewiseTimeDependentHestonModel::from_constant(&p, vec![0., 1.]);
    let curve = FlatForwardCurve::new(Date(0), 0.01);
    let hybrid = DatedAnalyticHestonHullWhite::new_uncorrelated(
        Date(0),
        DayCounter::Act365Fixed,
        p,
        0.03,
        0.01,
    );
    let prices = |s| {
        [
            kou.try_price_fourier(s, s, 0.01, 0.01, 1., 128, false)
                .unwrap(),
            price_ptd_heston_lewis(&ptd, s, s, 1., 0.01, 0.01, 128, false),
            hybrid
                .try_price_at_time(s, s, 1., &curve, &curve, false)
                .unwrap(),
        ]
    };
    let base = prices(1.);
    for scale in [1e-200, 1e200] {
        for (price, expected) in prices(scale).into_iter().zip(base) {
            assert!(
                (price / scale - expected).abs() < 1e-13,
                "{price} vs {expected}"
            );
        }
    }
}

#[test]
fn bates_checked_prices_reject_bad_expiry_inputs_and_nonfinite_results() {
    let p = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.5,
        sigma_v: 0.3,
        rho: -0.7,
    };
    let kou = BatesDoubleExpModel::new(p, 0.8, 0.5, 10., 8.);
    let today = Date(0);
    let curve = FlatForwardCurve::new(today, 0.01);
    let hybrid = DatedAnalyticHestonHullWhite::new_uncorrelated(
        today,
        DayCounter::Act365Fixed,
        p,
        0.03,
        1e200,
    );
    assert!(hybrid.try_hybrid_variance_addon(1.).is_err());
    assert!(
        kou.try_price_dated(
            -1.,
            100.,
            today,
            today,
            DayCounter::Act365Fixed,
            &curve,
            &curve,
            true
        )
        .is_err()
    );
    assert!(
        kou.try_price_fourier(100., 100., -1e3, 0., 1., 64, true)
            .is_err()
    );
    assert!(
        kou.try_price_cos(100., 100., -1e3, 0., 1., CosHestonEngine::default(), true)
            .is_err()
    );
    assert!(
        kou.try_price_fourier(100., 100., 0., 0., 1., usize::MAX, true)
            .is_err()
    );
}

fn flat_ah_surface(
    quotes: &[AndreasenHugeQuote],
    spot: f64,
    rate: f64,
    dividend: f64,
    calibration_type: AndreasenHugeCalibrationType,
) -> Result<AndreasenHugeCalibration, ModelsError> {
    AndreasenHugeCalibration::calibrate_with_curves(
        quotes,
        spot,
        &FlatForwardCurve::new(Date(0), rate),
        &FlatForwardCurve::new(Date(0), dividend),
        DayCounter::Act365Fixed,
        AndreasenHugeConfig {
            n_grid_points: 100,
            calibration_type,
            ..Default::default()
        },
    )
}

#[test]
fn andreasen_huge_both_wings_have_positive_convex_prices_and_parity() {
    use AndreasenHugeCalibrationType::{Call, CallPut, Put};
    let quotes = [80., 100., 120.].map(|k| AndreasenHugeQuote::from_timed_vol(1., k, 0.2));
    for mode in [Call, Put, CallPut] {
        let surface = flat_ah_surface(&quotes, 100., 0., 0., mode).unwrap();
        let mut previous = (100., 0.);
        for k in [
            1., 10., 12., 15., 20., 30., 40., 80., 100., 120., 200., 300., 500., 700., 900., 960.,
            2000.,
        ] {
            let strike = Dual2::<1>::variable(k, 0);
            let c = surface.try_option_price_ad(1., strike, true).unwrap();
            let p = surface.try_option_price_ad(1., strike, false).unwrap();
            assert!(
                (0. ..=100.).contains(&c.val) && (0. ..=k).contains(&p.val),
                "{mode:?} K={k} C={} P={}",
                c.val,
                p.val
            );
            assert!(c.val <= previous.0 && p.val >= previous.1);
            previous = (c.val, p.val);
            assert!((c.val - p.val - (100. - k)).abs() < 1e-12);
            assert!((c.d1[0] - p.d1[0] + 1.).abs() < 1e-12);
            assert!((-1. ..=0.).contains(&c.d1[0]) && (0. ..=1.).contains(&p.d1[0]));
            assert!(c.d2[0][0] >= -1e-14 && p.d2[0][0] >= -1e-14);
            let iv = surface.implied_vol(1., k).unwrap();
            let otm = ql_vol::black76_price(100., k, iv, 1., 1., k >= 100.);
            assert!((otm - c.val.min(p.val)).abs() < 2e-10, "{mode:?} K={k}");
        }
    }
}

#[test]
fn andreasen_huge_calendar_and_boundaries_at_fixed_forward_moneyness() {
    use AndreasenHugeCalibrationType::{Call, CallPut, Put};
    let quotes = [80., 100., 120.].map(|k| AndreasenHugeQuote::from_timed_vol(1., k, 0.2));
    for mode in [Call, Put, CallPut] {
        let surface = flat_ah_surface(&quotes, 100., 0.04, 0.02, mode).unwrap();
        for m in [0.09, 0.11, 0.4, 0.8, 1., 1.2, 3.78, 5., 9., 10.] {
            let mut last = 0.;
            for t in [0.01, 0.1, 0.5, 1., 1.35, 1.46, 2., 5.] {
                let fwd = surface.forward(t);
                let price = surface.option_price(t, m * fwd, m >= 1.).unwrap();
                let premium = price / (surface.discount_factor(t) * fwd);
                assert!(
                    premium >= last - 1e-14,
                    "{mode:?} m={m} t={t}: {premium} < {last}"
                );
                if m < 0.1 || m > 9.6 {
                    assert_eq!(price, 0.);
                }
                last = premium;
            }
        }
        // The extrapolated discount factors have both underflowed at this expiry.
        assert!(surface.option_price(1e5, 100., true).is_err());
        assert!(surface.local_vol(1e5, 100.).is_err());
    }
}

#[test]
fn andreasen_huge_rejects_unrepresentable_grid_storage() {
    let curve = FlatForwardCurve::new(Date(0), 0.);
    let fit = AndreasenHugeCalibration::calibrate_with_curves(
        &[AndreasenHugeQuote::from_timed_vol(1., 100., 0.2)],
        100.,
        &curve,
        &curve,
        DayCounter::Act365Fixed,
        AndreasenHugeConfig {
            n_grid_points: usize::MAX,
            ..Default::default()
        },
    );
    assert!(matches!(fit, Err(ModelsError::InvalidInput(_))));
}

#[test]
fn andreasen_huge_rejects_impossible_prices_before_parity_conversion() {
    use AndreasenHugeCalibrationType::{Call, Put};
    for mode in [Call, Put] {
        for (k, price, call) in [
            (100., 101., true),
            (100., 99., false),
            (80., 2., true),
            (120., 2., false),
        ] {
            let quote = AndreasenHugeQuote::from_timed_price(1., k, price, call);
            let fit = flat_ah_surface(&[quote], 100., 0.04, 0.02, mode);
            assert!(
                matches!(fit, Err(ModelsError::InvalidInput(_))),
                "{mode:?} K={k} call={call} price={price}"
            );
        }
    }
}

#[test]
fn andreasen_huge_currency_units_preserve_quotes_and_volatility_jets() {
    let fwd = 100. * 0.02_f64.exp();
    for as_price in [true, false] {
        let query = |unit: f64| {
            let quotes = [80., 100., 120.].map(|k| {
                if as_price {
                    let price = ql_vol::black76_price(fwd, k, 0.2, 1., (-0.04_f64).exp(), k >= fwd);
                    AndreasenHugeQuote::from_timed_price(1., k * unit, price * unit, k >= fwd)
                } else {
                    AndreasenHugeQuote::from_timed_vol(1., k * unit, 0.2)
                }
            });
            let surface = flat_ah_surface(
                &quotes,
                100. * unit,
                0.04,
                0.02,
                AndreasenHugeCalibrationType::CallPut,
            )
            .unwrap();
            assert_eq!(surface.strikes().len(), 3);
            let k = Dual2::<1>::variable(102., 0) * unit;
            let iv = surface.try_implied_vol_ad(1., k, 1e-12).unwrap();
            [
                surface.option_price(1., k.val, true).unwrap() / unit,
                surface.local_vol(1., k.val).unwrap(),
                iv.val,
                iv.d1[0],
                iv.d2[0][0],
            ]
        };
        let base = query(1.);
        for unit in [1e-15, 1e-20, 1e-100, 1e100] {
            for (i, (a, b)) in query(unit).into_iter().zip(base).enumerate() {
                assert!(
                    (a - b).abs() < 1e-7 * b.abs(),
                    "unit={unit} entry={i} actual={a} expected={b}"
                );
            }
        }
    }
}

#[test]
fn andreasen_huge_borovkova_matches_cpp_quantlib_156c70ecb_all_modes() {
    let dc = DayCounter::Act365Fixed;
    let today = Date::from_ymd(2018, 1, 4).unwrap();
    let r_curve = Arc::new(FlatForwardCurve::with_day_counter(today, 0.025, dc.clone()));
    let q_curve = Arc::new(FlatForwardCurve::with_day_counter(today, 0.085, dc.clone()));
    let spot = 100.0;

    let (b1, b2, b3, b4, b5) = (0.35, 0.03, 0.005, -0.02, -0.005);
    let strikes = [35.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 300.0];
    let maturity_months = [1, 3, 6, 9, 12, 18, 24];

    let mut quotes = Vec::new();
    for &k in &strikes {
        for &m in &maturity_months {
            let mat = add_months_quantlib_borovkova(today, m);
            let t = dc.year_fraction(today, mat, None, None);
            let fwd = spot * q_curve.discount_factor(t) / r_curve.discount_factor(t);
            let mn = (fwd / k).ln() / t.sqrt();
            let vol = b1 + b2 * mn + b3 * mn * mn + b4 * t + b5 * mn * t;
            if mn.abs() < 3.71 * vol {
                quotes.push(AndreasenHugeQuote::from_dated_vol(mat, k, vol));
            }
        }
    }

    // Exact C++ QuantLib 156c70ecb holdouts at (tq, kq) -> (call, put, iv, lv)
    // Case 1: CubicSpline + Call
    let cfg_cubic_call = AndreasenHugeConfig {
        interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
        calibration_type: AndreasenHugeCalibrationType::Call,
        ..AndreasenHugeConfig::default()
    };
    let cal_cc = AndreasenHugeCalibration::calibrate(
        &quotes,
        spot,
        r_curve.clone(),
        q_curve.clone(),
        dc.clone(),
        cfg_cubic_call,
    )
    .unwrap();
    let (_, max_err_cc, avg_err_cc) = cal_cc.calibration_error();
    assert!(
        max_err_cc < 1e-7 && avg_err_cc < 1e-8,
        "max={max_err_cc}, avg={avg_err_cc}"
    );
    let (iv_surf_cc, lv_surf_cc) = cal_cc.into_surfaces();

    let cubic_call_cases = [
        (
            0.2,
            80.0,
            19.380_698_831_343_12,
            0.667_328_703_266_761_2,
            0.365_337_147_381_268_2,
            0.350_127_933_474_248_5,
        ),
        (
            0.5,
            100.0,
            7.893_325_710_475_546,
            10.812_059_207_769,
            0.338_926_567_428_696,
            0.337_418_456_182_049_7,
        ),
        (
            1.15,
            125.0,
            3.931_958_343_139_9,
            34.701_817_529_392_02,
            0.320_506_459_513_948_5,
            0.294_539_405_314_621_6,
        ),
    ];
    for (tq, kq, exp_call, exp_put, exp_iv, exp_lv) in cubic_call_cases {
        let c = iv_surf_cc.option_price(tq, kq, true).unwrap();
        let p = iv_surf_cc.option_price(tq, kq, false).unwrap();
        let iv = iv_surf_cc.black_vol(tq, kq).unwrap();
        let lv = lv_surf_cc.local_vol(tq, kq).unwrap();
        assert!((c - exp_call).abs() < 2e-5, "c={c} vs {exp_call}");
        assert!((p - exp_put).abs() < 2e-5, "p={p} vs {exp_put}");
        assert!((iv - exp_iv).abs() < 2e-5, "iv={iv} vs {exp_iv}");
        assert!((lv - exp_lv).abs() < 5e-5, "lv={lv} vs {exp_lv}");
    }

    // Case 2: Linear + Put
    let cfg_lin_put = AndreasenHugeConfig {
        interpolation_type: AndreasenHugeInterpolationType::Linear,
        calibration_type: AndreasenHugeCalibrationType::Put,
        ..AndreasenHugeConfig::default()
    };
    let (iv_lp, lv_lp) = AndreasenHugeCalibration::calibrate(
        &quotes,
        spot,
        r_curve.clone(),
        q_curve.clone(),
        dc.clone(),
        cfg_lin_put,
    )
    .unwrap()
    .into_surfaces();
    assert!((iv_lp.option_price(0.5, 100.0, false).unwrap() - 10.811_414_378_281_03).abs() < 2e-5);
    assert!((iv_lp.black_vol(0.5, 100.0).unwrap() - 0.338_902_716_045_347_3).abs() < 2e-5);
    assert!((lv_lp.local_vol(0.5, 100.0).unwrap() - 0.340_000_213_752_649).abs() < 5e-5);

    // Case 3: PiecewiseConstant + CallPut
    let cfg_pwc_cp = AndreasenHugeConfig {
        interpolation_type: AndreasenHugeInterpolationType::PiecewiseConstant,
        calibration_type: AndreasenHugeCalibrationType::CallPut,
        ..AndreasenHugeConfig::default()
    };
    let cal_pwc = AndreasenHugeCalibration::calibrate(
        &quotes,
        spot,
        r_curve.clone(),
        q_curve.clone(),
        dc.clone(),
        cfg_pwc_cp,
    )
    .unwrap();
    let (_, max_err_pwc, avg_err_pwc) = cal_pwc.calibration_error();
    // Matches C++ maxErr = 0.00058447, avgErr = 0.00004352
    assert!(max_err_pwc < 1e-3 && avg_err_pwc < 1e-4);
    let (iv_pwc, lv_pwc) = cal_pwc.into_surfaces();
    assert!((iv_pwc.option_price(1.15, 100.0, true).unwrap() - 10.024_567_043_705_96).abs() < 5e-4);
    assert!((lv_pwc.local_vol(1.15, 100.0).unwrap() - 0.301_177_769_478_308).abs() < 5e-4);
}

#[test]
fn andreasen_huge_price_quotes_arbitrage_projection_and_ad_sensitivities() {
    let dc = DayCounter::Act365Fixed;
    let today = Date::from_ymd(2018, 1, 4).unwrap();
    let r_curve = FlatForwardCurve::with_day_counter(today, 0.13, dc.clone());
    let q_curve = FlatForwardCurve::with_day_counter(today, 0.03, dc.clone());
    let spot = 100.0;

    // 1. Arbitrage-contaminated input surface from QuantLib arbitrageData()
    let arb_quotes = vec![
        AndreasenHugeQuote::from_dated_vol(add_months_quantlib_borovkova(today, 1), 100.0, 0.25),
        AndreasenHugeQuote::from_dated_vol(add_months_quantlib_borovkova(today, 3), 100.0, 0.35),
        AndreasenHugeQuote::from_dated_vol(add_months_quantlib_borovkova(today, 6), 100.0, 0.05),
        AndreasenHugeQuote::from_dated_vol(add_months_quantlib_borovkova(today, 6), 150.0, 0.35),
    ];
    let cal_arb = AndreasenHugeCalibration::calibrate_with_curves(
        &arb_quotes,
        spot,
        &r_curve,
        &q_curve,
        dc.clone(),
        AndreasenHugeConfig::default(),
    )
    .unwrap();
    // Verify projected surface satisfies butterfly convexity and calendar monotonicity
    for &t in &[0.10, 0.25, 0.45] {
        let c_m = cal_arb.option_price(t, 95.0, true).unwrap();
        let c_0 = cal_arb.option_price(t, 100.0, true).unwrap();
        let c_p = cal_arb.option_price(t, 105.0, true).unwrap();
        assert!(
            c_m - 2.0 * c_0 + c_p >= -1e-10,
            "butterfly violated at t={t}"
        );
    }
    let norm_call = |t: f64| {
        let f = cal_arb.forward(t);
        let df = cal_arb.discount_factor(t);
        cal_arb.option_price(t, f, true).unwrap() / (df * f)
    };
    assert!(norm_call(0.25) <= norm_call(0.50) + 1e-12);

    // 2. Price-based quotes match implied-vol quotes & AD strike sensitivities
    let price_quotes: Vec<AndreasenHugeQuote> = [0.25_f64, 0.50]
        .into_iter()
        .flat_map(|t| {
            let df = r_curve.discount_factor(t);
            let fwd = spot * q_curve.discount_factor(t) / df;
            [85.0, 100.0, 120.0].into_iter().map(move |k| {
                let vol = 0.22 + 0.0008 * (k - 100.0).abs();
                let is_call = k >= fwd;
                let px = ql_vol::black76_price(fwd, k, vol, t, df, is_call);
                AndreasenHugeQuote::from_timed_price(t, k, px, is_call)
            })
        })
        .collect();

    let (iv_surf, lv_surf) = AndreasenHugeCalibration::calibrate_with_curves(
        &price_quotes,
        spot,
        &r_curve,
        &q_curve,
        dc,
        AndreasenHugeConfig::default(),
    )
    .unwrap()
    .into_surfaces();

    let k0 = 102.0;
    let eps = 1e-5;
    let p_dual2 = iv_surf
        .try_option_price_ad(0.35, Dual2::<1>::variable(k0, 0), true)
        .unwrap();
    let p_up = iv_surf.option_price(0.35, k0 + eps, true).unwrap();
    let p_dn = iv_surf.option_price(0.35, k0 - eps, true).unwrap();
    assert!((p_dual2.d1[0] - (p_up - p_dn) / (2.0 * eps)).abs() < 1e-6);
    assert!(p_dual2.d2[0][0] > 0.0); // positive Breeden-Litzenberger density

    let iv_dual = iv_surf.black_vol(0.35, Dual::<1>::variable(k0, 0)).unwrap();
    let iv_up = iv_surf.implied_vol(0.35, k0 + eps).unwrap();
    let iv_dn = iv_surf.implied_vol(0.35, k0 - eps).unwrap();
    assert!((iv_dual.d[0] - (iv_up - iv_dn) / (2.0 * eps)).abs() < 1e-6);

    // TapeVar + rollback_on_err + tape.clear()
    let guard = TapeScope::guard_with_hessian();
    let k_tv = TapeScope::with_active(|t| t.input(k0));
    let len_before = TapeScope::with_active(|t| t.len());
    assert!(lv_surf.try_local_vol_ad(-0.1, k_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
    let p_tv = iv_surf.try_option_price_ad(0.35, k_tv, true).unwrap();
    let mut tape = guard.stop().unwrap();
    let (_, grad_t, hess_t) = tape.value_grad_and_hessian(&p_tv, &[k_tv]);
    assert!((grad_t[0] - p_dual2.d1[0]).abs() < 1e-9);
    assert!((hess_t[0][0] - p_dual2.d2[0][0]).abs() < 1e-8);
    tape.clear();
}

#[test]
fn small_sigma_heston_step_and_engines_match_cpp_quantlib_3021() {
    // 1. Direct C++ 156c70ecb #3021 hestonSmallSigmaStep holdouts with nonzero Dprev
    let z = Complex::new(0.3, -0.5);
    let d_prev = Complex::new(0.4, -0.3);
    let step_cases = [
        (
            0.0,
            (-0.072_543_501_941_767, -0.032_910_194_554_653_42),
            (0.016_518_915_174_759_03, -0.024_038_082_490_081_19),
        ),
        (
            1e-12,
            (-0.072_543_501_941_779_89, -0.032_910_194_554_638_34),
            (0.016_518_915_174_753_05, -0.024_038_082_490_079_29),
        ),
        (
            1e-8,
            (-0.072_543_502_070_753_19, -0.032_910_194_403_780_03),
            (0.016_518_915_114_963_72, -0.024_038_082_471_059_64),
        ),
        (
            1e-5,
            (-0.072_543_630_927_240_06, -0.032_910_043_681_631_61),
            (0.016_518_855_379_574_46, -0.024_038_063_468_763_03),
        ),
        (
            1e-2,
            (-0.072_671_767_342_933_64, -0.032_759_692_466_795_86),
            (0.016_459_250_152_100_09, -0.024_019_291_373_556_78),
        ),
    ];
    for (sig, (dr, di), (cr, ci)) in step_cases {
        let (d, c) = heston_small_sigma_step(1.3, 0.09, sig, -0.6, 1.7, z, d_prev);
        assert!(
            (d.re - dr).abs() < 1e-14 && (d.im - di).abs() < 1e-14,
            "sig={sig}: d={d:?}"
        );
        assert!(
            (c.re - cr).abs() < 1e-14 && (c.im - ci).abs() < 1e-14,
            "sig={sig}: c={c:?}"
        );
    }

    // 2. Large kappa*tau = 400 overflow safety holdout (exp(+2*kappa*tau) would overflow!)
    let (d_ovf, c_ovf) = heston_small_sigma_step(
        10.0,
        0.07,
        1e-7,
        -0.4,
        40.0,
        Complex::new(0.55, -0.5),
        Complex::new(0.2, -0.1),
    );
    assert!((d_ovf.re - (-0.027_624_999_944_75)).abs() < 1e-13);
    assert!((d_ovf.im - 6.077_499_975_69e-11).abs() < 1e-15);
    assert!((c_ovf.re - (-0.757_566_248_504_135_2)).abs() < 1e-13);
    assert!((c_ovf.im - (-0.006_999_998_323_608_482)).abs() < 1e-13);

    // 3. Seamless C^2 continuity across |kappa * tau| = 0.5 and down to kappa = 0, sigma_v = 0
    let (d_lo, c_lo) = heston_small_sigma_step(0.499_999, 0.08, 1e-4, -0.5, 1.0, z, d_prev);
    let (d_hi, c_hi) = heston_small_sigma_step(0.500_001, 0.08, 1e-4, -0.5, 1.0, z, d_prev);
    assert!((d_lo.re - d_hi.re).abs() < 1e-6 && (c_lo.re - c_hi.re).abs() < 1e-6);
    let (d_k0, c_k0) = heston_small_sigma_step(0.0, 0.08, 1e-6, -0.5, 1.7, z, d_prev);
    assert!(d_k0.re.is_finite() && d_k0.im.is_finite() && c_k0.re == 0.0 && c_k0.im == 0.0);

    // 4. Option prices & CDF across AnalyticHestonEngine, CosHestonEngine, AnalyticPdfHestonEngine,
    //    and 2-segment PiecewiseTimeDependentHestonModel
    let t = 2.0;
    let r = 0.03;
    let q = 0.01;
    let price_cases = [
        (0.0, 3.580_662_868_861_229, 0.735_251_829_155_607_2),
        (1e-12, 3.580_662_868_855_669, 0.735_251_829_155_290_6),
        (1e-8, 3.580_662_813_190_229, 0.735_251_825_987_516_8),
        (1e-5, 3.580_607_196_685_782, 0.735_248_661_479_735_6),
    ];
    let an_eng = AnalyticHestonEngine::default();
    let cos_eng = CosHestonEngine::default();
    let pdf_eng = AnalyticPdfHestonEngine::default();

    for (sig, exp_price, exp_cdf) in price_cases {
        let hp = HestonParams {
            v0: 0.03,
            kappa: 1.25,
            theta: 0.01,
            sigma_v: sig,
            rho: -0.9,
        };
        let p_an = an_eng.price(&hp, 100.0, 115.0, r, q, t, true);
        let p_cos = cos_eng.price(&hp, 100.0, 115.0, r, q, t, true);
        let p_pdf = pdf_eng
            .try_price_vanilla(&hp, 100.0, 115.0, r, q, t, true)
            .unwrap();
        let cdf = pdf_eng.try_cdf(&hp, 100.0, r, q, t, 115.0).unwrap();
        assert!((p_an - exp_price).abs() < 1e-9, "sig={sig}: an={p_an}");
        assert!((p_cos - exp_price).abs() < 1e-6, "sig={sig}: cos={p_cos}");
        assert!((p_pdf - exp_price).abs() < 1e-9, "sig={sig}: pdf={p_pdf}");
        assert!((cdf - exp_cdf).abs() < 1e-8, "sig={sig}: cdf={cdf}");
    }

    // Two-segment PTD Heston with sigma_1 = 1e-9, sigma_2 = 5e-9
    let ptd = PiecewiseTimeDependentHestonModel::new(
        0.03,
        vec![0.0, 1.0, 2.0],
        vec![
            PtdHestonPiece {
                theta: 0.01,
                kappa: 1.25,
                sigma_v: 1e-9,
                rho: -0.9,
            },
            PtdHestonPiece {
                theta: 0.03,
                kappa: 0.75,
                sigma_v: 5e-9,
                rho: -0.5,
            },
        ],
    );
    let ptd_lewis = price_ptd_heston_lewis(&ptd, 100.0, 115.0, 2.0, r, q, 144, true);
    let ptd_cos = price_ptd_heston_european(&ptd, 100.0, 115.0, 2.0, r, q, true);
    assert!((ptd_lewis - 4.196_617_065_127_787).abs() < 1e-9);
    assert!((ptd_cos - 4.196_617_065_127_787).abs() < 1e-7);

    // 5. Smooth Dual2 & TapeVar derivatives wrt sigma_v evaluated AT sigma_v = 0.0!
    let hp_d2 = HestonParams {
        v0: Dual2::<1>::from_value(0.03),
        kappa: Dual2::<1>::from_value(1.25),
        theta: Dual2::<1>::from_value(0.01),
        sigma_v: Dual2::<1>::variable(0.0, 0),
        rho: Dual2::<1>::from_value(-0.9),
    };
    let val_d2 = an_eng
        .try_price(
            &hp_d2,
            Dual2::from_value(100.0),
            Dual2::from_value(115.0),
            Dual2::from_value(r),
            Dual2::from_value(q),
            Dual2::from_value(t),
            true,
        )
        .unwrap();
    let h = 1e-5;
    let p_plus = an_eng.price(
        &HestonParams {
            v0: 0.03,
            kappa: 1.25,
            theta: 0.01,
            sigma_v: h,
            rho: -0.9,
        },
        100.0,
        115.0,
        r,
        q,
        t,
        true,
    );
    let p_zero = val_d2.val;
    // Construct negative sigma_v only via heston_small_sigma_step to check symmetric jet at 0
    let cf_d2 = hp_d2.char_func_unit_spot(
        Complex::from_f64(0.8, -0.5),
        Dual2::zero(),
        Dual2::zero(),
        Dual2::from_value(t),
    );
    assert!(cf_d2.re.d1[0].is_finite() && cf_d2.re.d2[0][0].is_finite());
    let pred_plus = p_zero + val_d2.d1[0] * h + 0.5 * val_d2.d2[0][0] * h * h;
    assert!((p_plus - pred_plus).abs() < 1e-12);

    // Also verify Dual & TapeVar at sigma_v = 0.0
    let hp_d1 = HestonParams {
        v0: Dual::<1>::from_value(0.03),
        kappa: Dual::<1>::from_value(1.25),
        theta: Dual::<1>::from_value(0.01),
        sigma_v: Dual::<1>::variable(0.0, 0),
        rho: Dual::<1>::from_value(-0.9),
    };
    let val_d1 = an_eng
        .try_price(
            &hp_d1,
            Dual::from_value(100.0),
            Dual::from_value(115.0),
            Dual::from_value(r),
            Dual::from_value(q),
            Dual::from_value(t),
            true,
        )
        .unwrap();
    assert!((val_d1.d[0] - val_d2.d1[0]).abs() < 1e-13);

    let guard_ss = TapeScope::guard_with_hessian();
    let sig_tv = TapeScope::with_active(|tp| tp.input(0.0));
    let hp_tv = HestonParams {
        v0: TapeVar::from_f64(0.03),
        kappa: TapeVar::from_f64(1.25),
        theta: TapeVar::from_f64(0.01),
        sigma_v: sig_tv,
        rho: TapeVar::from_f64(-0.9),
    };
    let val_tv = an_eng
        .try_price(
            &hp_tv,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(115.0),
            TapeVar::from_f64(r),
            TapeVar::from_f64(q),
            TapeVar::from_f64(t),
            true,
        )
        .unwrap();
    let mut tape_ss = guard_ss.stop().unwrap();
    let (v_ss, g_ss, h_ss) = tape_ss.value_grad_and_hessian(&val_tv, &[sig_tv]);
    assert!((v_ss - val_d2.val).abs() < 1e-13);
    assert!((g_ss[0] - val_d2.d1[0]).abs() < 1e-12);
    assert!((h_ss[0][0] - val_d2.d2[0][0]).abs() < 1e-11);
    tape_ss.clear();
}

#[test]
fn dated_analytic_heston_hull_white_and_bates_extensions_match_cpp_quantlib_156c70ecb() {
    let dc = DayCounter::Act365Fixed;
    let today = Date::from_ymd(2012, 7, 15).unwrap();
    let mat_10y = Date::from_ymd(2022, 7, 13).unwrap();

    // 1. Flat-curve Heston-Hull-White (uncorrelated & H1-HW for both 8*k*theta/sig^2 > 1 and <= 1)
    let r_flat = FlatForwardCurve::with_day_counter(today, 0.02, dc.clone());
    let q_flat = FlatForwardCurve::with_day_counter(today, 0.005, dc.clone());

    let hhw_cases = [
        (0.3, 80.0, 39.221_717_623_203_4, 40.699_147_511_793_82),
        (0.3, 100.0, 29.760_924_847_619_78, 31.927_600_737_603_04),
        (0.3, 120.0, 22.392_133_037_268_01, 25.042_388_037_467_03),
        (0.6, 80.0, 37.390_033_601_613_65, 38.650_255_333_451_15),
        (0.6, 100.0, 26.769_717_374_846_89, 28.959_932_832_661_59),
        (0.6, 120.0, 18.734_199_072_450_43, 21.561_702_600_226_19),
    ];
    for (sig_v, k, exp_unc, exp_h1hw) in hhw_cases {
        let hp = HestonParams {
            v0: 0.05,
            kappa: 0.3,
            theta: 0.05,
            sigma_v: sig_v,
            rho: -0.30,
        };
        let eng_unc =
            DatedAnalyticHestonHullWhite::new_uncorrelated(today, dc.clone(), hp, 0.01, 0.01);
        let eng_h1hw =
            DatedAnalyticHestonHullWhite::new_h1hw(today, dc.clone(), hp, 0.01, 0.01, 0.6);
        let p_unc = eng_unc.price_dated(100.0, k, mat_10y, &r_flat, &q_flat, true);
        let p_h1 = eng_h1hw.price_dated(100.0, k, mat_10y, &r_flat, &q_flat, true);
        assert!(
            (p_unc - exp_unc).abs() < 1e-7,
            "sig_v={sig_v}, K={k}: {p_unc} vs {exp_unc}"
        );
        assert!(
            (p_h1 - exp_h1hw).abs() < 2e-6,
            "sig_v={sig_v}, K={k}: {p_h1} vs {exp_h1hw}"
        );
    }

    // 2. Non-flat dated DiscountCurve holdouts from C++ QuantLib 156c70ecb
    let mat_5y = Date::from_ymd(2017, 7, 15).unwrap();
    let r_dates = [
        Date::from_ymd(2013, 7, 15).unwrap(),
        Date::from_ymd(2015, 7, 15).unwrap(),
        mat_5y,
        Date::from_ymd(2022, 7, 15).unwrap(),
    ];
    let r_times: Vec<f64> = r_dates
        .iter()
        .map(|&d| dc.year_fraction(today, d, None, None))
        .collect();
    let r_disc = DiscountCurve::new(today, r_times, vec![0.985, 0.942, 0.891, 0.765]);

    let q_dates = [
        Date::from_ymd(2014, 7, 15).unwrap(),
        mat_5y,
        Date::from_ymd(2022, 7, 15).unwrap(),
    ];
    let q_times: Vec<f64> = q_dates
        .iter()
        .map(|&d| dc.year_fraction(today, d, None, None))
        .collect();
    let q_disc = DiscountCurve::new(today, q_times, vec![0.975, 0.935, 0.865]);

    let hp_dated = HestonParams {
        v0: 0.06,
        kappa: 1.4,
        theta: 0.05,
        sigma_v: 0.35,
        rho: -0.65,
    };
    let eng_d0 =
        DatedAnalyticHestonHullWhite::new_uncorrelated(today, dc.clone(), hp_dated, 0.03, 0.008);
    let eng_d1 =
        DatedAnalyticHestonHullWhite::new_h1hw(today, dc.clone(), hp_dated, 0.03, 0.008, 0.45);

    let dated_cases = [
        (85.0, true, 27.179_246_361_751_64, 27.646_027_980_371_61),
        (85.0, false, 9.414_246_361_751_644, 9.881_027_980_371_62),
        (100.0, true, 19.778_089_488_726_64, 20.399_552_460_886_33),
        (100.0, false, 15.378_089_488_726_64, 15.999_552_460_886_32),
        (120.0, true, 12.362_735_506_754_7, 13.118_129_860_725_59),
        (120.0, false, 25.782_735_506_754_7, 26.538_129_860_725_59),
    ];
    for (k, is_call, exp_0, exp_1) in dated_cases {
        let p0 = eng_d0.price_dated(100.0, k, mat_5y, &r_disc, &q_disc, is_call);
        let p1 = eng_d1.price_dated(100.0, k, mat_5y, &r_disc, &q_disc, is_call);
        assert!(
            (p0 - exp_0).abs() < 1e-7,
            "K={k} call={is_call}: {p0} vs {exp_0}"
        );
        assert!(
            (p1 - exp_1).abs() < 1e-6,
            "K={k} call={is_call}: {p1} vs {exp_1}"
        );
    }

    // Piecewise-constant HW volatility equal on all slabs reproduces constant-vol H1HW identically
    let pw_same =
        HullWhiteShortRateVol::try_piecewise(vec![1.0, 2.5, 4.0], vec![0.008; 4]).unwrap();
    let eng_pw =
        DatedAnalyticHestonHullWhite::with_hw_vol(today, dc.clone(), hp_dated, 0.03, pw_same, 0.45);
    let p_const_atm = eng_d1.price_dated(100.0, 100.0, mat_5y, &r_disc, &q_disc, true);
    let p_pw = eng_pw.price_dated(100.0, 100.0, mat_5y, &r_disc, &q_disc, true);
    assert!((p_pw - p_const_atm).abs() < 1e-13);
    assert!((p_pw - 20.399_552_460_886_33).abs() < 1e-6);

    // 3. Extended Bates (BatesDetJumpModel, BatesDoubleExpModel, BatesDoubleExpDetJumpModel)
    let hp_b = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 0.3,
        rho: -0.7,
    };
    let m_det = BatesDetJumpModel::new(
        BatesParams {
            heston: hp_b,
            lambda: 0.8,
            mu_j: -0.12,
            sigma_j: 0.18,
        },
        1.2,
        1.5,
    );
    let m_kou = BatesDoubleExpModel::try_from_quantlib_nu(hp_b, 0.8, 0.08, 0.14, 0.4).unwrap();
    let m_kou_det = BatesDoubleExpDetJumpModel::new(m_kou, 1.2, 1.5);

    let bates_cases = [
        (
            85.0,
            21.605_882_625_312_33,
            20.299_484_835_454_23,
            20.668_646_277_009_76,
        ),
        (
            100.0,
            12.506_033_083_606_44,
            10.625_644_866_356_52,
            11.162_416_101_387_58,
        ),
        (
            115.0,
            6.159_769_679_920_721,
            4.339_847_067_305_023,
            4.876_183_758_786_937,
        ),
    ];
    for (k, exp_det, exp_kou, exp_kou_det) in bates_cases {
        let p_det_f = m_det.price_fourier(100.0, k, 0.05, 0.02, 1.0, 144, true);
        let p_det_c = m_det.price_cos(100.0, k, 0.05, 0.02, 1.0, true);
        let p_kou_f = m_kou.price_fourier(100.0, k, 0.05, 0.02, 1.0, 144, true);
        let p_kou_c = m_kou.price_cos(100.0, k, 0.05, 0.02, 1.0, true);
        let p_kd_f = m_kou_det
            .try_price_fourier(100.0, k, 0.05, 0.02, 1.0, 144, true)
            .unwrap();
        let p_kd_c = m_kou_det
            .try_price_cos(100.0, k, 0.05, 0.02, 1.0, CosHestonEngine::default(), true)
            .unwrap();

        assert!((p_det_f - exp_det).abs() < 1e-8 && (p_det_c - exp_det).abs() < 5e-5);
        assert!((p_kou_f - exp_kou).abs() < 1e-8 && (p_kou_c - exp_kou).abs() < 2e-4);
        assert!((p_kd_f - exp_kou_det).abs() < 1e-8 && (p_kd_c - exp_kou_det).abs() < 2e-4);
    }

    // TapeVar + rollback_on_err + tape.clear() on DatedAnalyticHestonHullWhite & BatesDoubleExpModel
    let guard = TapeScope::guard_with_hessian();
    let (s_tv, lam_tv) = TapeScope::with_active(|t| (t.input(100.0), t.input(0.8)));
    let kou_tv = BatesDoubleExpModel::new(
        HestonParams {
            v0: TapeVar::from_f64(0.04),
            kappa: TapeVar::from_f64(1.5),
            theta: TapeVar::from_f64(0.04),
            sigma_v: TapeVar::from_f64(0.3),
            rho: TapeVar::from_f64(-0.7),
        },
        lam_tv,
        TapeVar::from_f64(0.4),
        TapeVar::from_f64(12.5),
        TapeVar::from_f64(1.0 / 0.14),
    );
    let mark_len = TapeScope::with_active(|t| t.len());
    assert!(
        kou_tv
            .try_price_fourier(
                s_tv,
                TapeVar::from_f64(-5.0),
                TapeVar::from_f64(0.05),
                TapeVar::from_f64(0.02),
                TapeVar::from_f64(1.0),
                128,
                true
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_len);
    assert!(
        kou_tv
            .try_price_cos(
                s_tv,
                s_tv,
                TapeVar::from_f64(-1e3),
                TapeVar::zero(),
                TapeVar::one(),
                CosHestonEngine::default(),
                true
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), mark_len);
    let out_tv = kou_tv
        .try_price_fourier(
            s_tv,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.05),
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(1.0),
            128,
            true,
        )
        .unwrap();
    let mut tape = guard.stop().unwrap();
    let (_, grad_k, _) = tape.value_grad_and_hessian(&out_tv, &[s_tv, lam_tv]);
    assert!(grad_k[0] > 0.4 && grad_k[1] > 0.0);
    tape.clear();

    // Edge-case regressions:
    // 1) theta == 0.0 with rho_xr != 0.0 is finite (no 0/0 in noncentral chi-square series)
    let hp_theta0 = HestonParams {
        v0: 0.05,
        kappa: 0.5,
        theta: 0.0,
        sigma_v: 0.3,
        rho: -0.3,
    };
    let eng_theta0 =
        DatedAnalyticHestonHullWhite::new_h1hw(today, dc.clone(), hp_theta0, 0.02, 0.01, 0.4);
    let p_theta0 = eng_theta0
        .try_price_dated(100.0, 100.0, mat_5y, &r_disc, &q_disc, true)
        .unwrap();
    assert!(p_theta0.is_finite() && p_theta0 > 0.0);

    // 2) Small-gamma stationary AD wrt theta at v0 == theta preserves exact nonzero derivative
    let hp_stat_ad = HestonParams {
        v0: Dual::<1>::from_value(0.04),
        kappa: Dual::<1>::from_value(1.0),
        theta: Dual::<1>::variable(0.04, 0),
        sigma_v: Dual::<1>::from_value(0.0),
        rho: Dual::<1>::from_value(-0.3),
    };
    let eng_stat_ad = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        hp_stat_ad,
        Dual::from_value(0.02),
        Dual::from_value(0.01),
        Dual::from_value(0.4),
    );
    let hyb_ad = eng_stat_ad.try_hybrid_variance_addon(2.0).unwrap();
    let eps_th = 1e-6;
    let hyb_hi = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04 + eps_th,
            sigma_v: 0.0,
            rho: -0.3,
        },
        0.02,
        0.01,
        0.4,
    )
    .try_hybrid_variance_addon(2.0)
    .unwrap();
    let hyb_lo = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04 - eps_th,
            sigma_v: 0.0,
            rho: -0.3,
        },
        0.02,
        0.01,
        0.4,
    )
    .try_hybrid_variance_addon(2.0)
    .unwrap();
    assert!((hyb_ad.d[0] - (hyb_hi - hyb_lo) / (2.0 * eps_th)).abs() < 1e-9);

    // 3) Negative rho_xr with sigma_v > 0 and hyb_var < 0 returns Err (not Ok(NaN)),
    //    while sigma_v == 0 (exact BSM-Hull-White) prices cleanly!
    let eng_neg_h1 = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04,
            sigma_v: 0.4,
            rho: -0.5,
        },
        0.03,
        0.01,
        -0.4,
    );
    assert!(
        eng_neg_h1
            .try_price_at_time(100.0, 100.0, 1.0, &r_flat, &q_flat, true)
            .is_err()
    );
    let eng_neg_bsm = DatedAnalyticHestonHullWhite::new_h1hw(
        today,
        dc.clone(),
        HestonParams {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.04,
            sigma_v: 0.0,
            rho: -0.5,
        },
        0.03,
        0.01,
        -0.4,
    );
    let p_neg_bsm = eng_neg_bsm
        .try_price_at_time(100.0, 100.0, 1.0, &r_flat, &q_flat, true)
        .unwrap();
    assert!(p_neg_bsm.is_finite() && p_neg_bsm > 0.0);

    // 4) AnalyticPdfHestonEngine::try_cdf rejects NaN inputs instead of returning Ok(0.0)
    let pdf_eng = AnalyticPdfHestonEngine::default();
    assert!(
        pdf_eng
            .try_cdf(&hp_b, f64::NAN, 0.02, 0.0, 1.0, 100.0)
            .is_err()
    );

    // 5) AndreasenHugeCalibration::calibrate rejects n_grid_points == 3
    let ah_quotes = vec![AndreasenHugeQuote::from_timed_vol(0.5, 100.0, 0.25)];
    let ah_cfg = AndreasenHugeConfig {
        n_grid_points: 3,
        ..Default::default()
    };
    assert!(
        AndreasenHugeCalibration::calibrate(
            &ah_quotes,
            100.0,
            Arc::new(r_flat.clone()),
            Arc::new(q_flat.clone()),
            dc,
            ah_cfg
        )
        .is_err()
    );
}

#[test]
fn h1hw_gaussian_limit_preserves_variance_and_rate_risk_under_negative_correlation() {
    type D = Dual2<1>;
    let c = D::from_value;
    let cos = CosHestonHullWhiteEngine::default();
    let curve = FlatForwardCurve::new(Date(0), c(0.));
    // Integrate (σ + ρ η B)^2 + (1−ρ²)η² B², price the Gaussian and
    // differentiate in η. Some offsets alone are negative.
    for (vol, kr, eta, rho, t, pv, slope, gamma) in [
        (
            0.1,
            0.2,
            0.02,
            -0.95,
            30.,
            8.903155776463632,
            -109.64713338127457,
            98456.17887704034,
        ),
        (
            0.01,
            2.,
            0.02,
            -1.,
            8.,
            0.19947093241847217,
            -9.973523597974103,
            13962.933512030007,
        ),
        (
            0.0001,
            0.05,
            0.00001,
            -0.5,
            10.,
            0.011331998461898436,
            27.96513826092205,
            32651403.87753732,
        ),
    ] {
        let p = HestonHullWhiteParams {
            v0: c(vol * vol),
            theta_v: c(vol * vol),
            kappa_v: c(1.5),
            xi_v: c(0.),
            kappa_r: c(kr),
            eta_r: D::variable(eta, 0),
            rho_sv: c(0.),
            rho_sr: c(rho),
        };
        let dated = DatedAnalyticHestonHullWhite::new_h1hw(
            Date(0),
            DayCounter::Act365Fixed,
            HestonParams {
                v0: p.v0,
                theta: p.theta_v,
                kappa: p.kappa_v,
                sigma_v: p.xi_v,
                rho: p.rho_sv,
            },
            p.kappa_r,
            p.eta_r,
            p.rho_sr,
        );
        let strikes = [c(110.), c(100.), c(90.)];
        for is_call in [true, false] {
            for price in [
                cos.price(&p, c(100.), c(100.), c(0.), c(0.), c(t), is_call),
                cos.price_strip(&p, c(100.), &strikes, c(0.), c(0.), c(t), is_call)[1],
                dated
                    .try_price_at_time(c(100.), c(100.), t, &curve, &curve, is_call)
                    .unwrap(),
                AnalyticBsmHullWhiteEngine::price(
                    c(100.),
                    c(100.),
                    c(0.),
                    c(0.),
                    c(vol),
                    p.kappa_r,
                    p.eta_r,
                    p.rho_sr,
                    c(t),
                    is_call,
                ),
            ] {
                assert!((price.val - pv).abs() < 5e-13, "{price:?} vs {pv}");
                assert!((price.d1[0] - slope).abs() < 5e-9, "{price:?} vs {slope}");
                assert!(
                    (price.d2[0][0] / gamma - 1.).abs() < 5e-10,
                    "{price:?} vs {gamma}"
                );
            }
        }
        let (re, im) = h1_hw_char_func_unit_spot(100., c(t), c(0.), c(0.), &p);
        let reference = dated
            .try_char_func_unit_forward(Complex::from_real(c(100.)), t)
            .unwrap();
        assert!(
            (re.val - reference.re.val).abs() < 1e-12 && (im.val - reference.im.val).abs() < 1e-12
        );
    }
}

#[test]
fn h1hw_short_expiry_absorbing_variance_and_put_tails() {
    for t in [1e-14, 1e-20, 1e-220] {
        let pv = AnalyticBsmHullWhiteEngine::price(100., 100., 0., 0., 0.2, 0.1, 0., 0., t, true);
        assert!((pv / t.sqrt() - 20. / std::f64::consts::TAU.sqrt()).abs() < 1e-13);
    }
    let p = HestonHullWhiteParams {
        v0: 0.,
        theta_v: 0.,
        kappa_v: 1.5,
        xi_v: 0.3,
        kappa_r: 0.1,
        eta_r: 0.,
        rho_sv: -0.6,
        rho_sr: 0.,
    };
    assert_eq!(
        CosHestonHullWhiteEngine::default().price(&p, 100., 100., 0., 0., 1., true),
        0.
    );
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.,
        sigma_v: 0.,
        rho: -0.3,
    };
    let d = DatedAnalyticHestonHullWhite::new_uncorrelated(
        Date(0),
        DayCounter::Act365Fixed,
        h,
        0.03,
        0.,
    );
    let curve = FlatForwardCurve::new(Date(0), 0.);
    // The small put is lost if computed by subtracting intrinsic from the call.
    let pv = d
        .try_price_at_time(100., 15., 1., &curve, &curve, false)
        .unwrap();
    let exact = ql_vol::black_scholes_price(100., 15., 0.2, 1., 0., 0., false);
    assert!(
        exact > 0. && (pv / exact - 1.).abs() < 1e-12,
        "{pv} vs {exact}"
    );
}

#[test]
fn dated_h1hw_active_zero_vol_of_vol_and_iv_in_cash_units() {
    type D = Dual2<1>;
    let c = D::from_value;
    let curve = FlatForwardCurve::new(Date(0), c(0.));
    let h = HestonParams {
        v0: c(0.04),
        theta: c(0.04),
        kappa: c(1.),
        sigma_v: D::variable(0., 0),
        rho: c(-0.3),
    };
    let d = DatedAnalyticHestonHullWhite::new_h1hw(
        Date(0),
        DayCounter::Act365Fixed,
        h,
        c(0.03),
        c(0.01),
        c(-0.4),
    );
    let pv = d
        .try_price_at_time(c(100.), c(100.), 1., &curve, &curve, true)
        .unwrap();
    let strip = d
        .try_price_strip_dated(c(100.), &[c(80.), c(100.)], Date(365), &curve, &curve, true)
        .unwrap();
    // At κ=T=1, v0=θ and ATM, ∂ξ C = ρ v0 F exp(−1) φ(s/2)/(4s)
    // for total deviation s including the rate and correlation terms.
    for value in [pv, strip[1]] {
        assert!((value.val - 7.889834688641231).abs() < 2e-13);
        assert!((value.d1[0] + 0.22117658101094867).abs() < 2e-12);
    }
    let u = Complex::from_real(c(500.));
    assert!(
        d.try_char_func_unit_forward(u, 1.)
            .unwrap()
            .re
            .all_lanes_finite()
    );
    let v = D::variable(0.04, 0);
    let flat = HestonParams {
        v0: v,
        theta: v,
        sigma_v: c(0.),
        ..h
    };
    let d = DatedAnalyticHestonHullWhite::new_uncorrelated(
        Date(0),
        DayCounter::Act365Fixed,
        flat,
        c(0.03),
        c(0.),
    );
    for level in [1e-200, 1., 1e200] {
        let iv = d
            .try_implied_vol_dated(c(level), c(level), Date(365), &curve, &curve, true)
            .unwrap();
        assert!(
            (iv.val - 0.2).abs() < 1e-13
                && (iv.d1[0] - 2.5).abs() < 1e-10
                && (iv.d2[0][0] + 31.25).abs() < 1e-9,
            "{iv:?}"
        );
    }
}

#[test]
fn dated_h1hw_checks_expiry_date_before_counting_days() {
    let curve = FlatForwardCurve::new(Date(1), 0.);
    let h = HestonParams {
        v0: 0.04,
        theta: 0.04,
        kappa: 1.,
        sigma_v: 0.,
        rho: 0.,
    };
    let d = DatedAnalyticHestonHullWhite::new_uncorrelated(
        Date(1),
        DayCounter::Act360IncludeLast,
        h,
        0.03,
        0.,
    );
    assert!(
        d.try_price_dated(100., 90., Date(0), &curve, &curve, true)
            .is_err()
    );
    assert!(
        d.try_price_strip_dated(100., &[90.], Date(0), &curve, &curve, true)
            .is_err()
    );
}

#[test]
fn h1hw_noncentral_sqrt_moment_tracks_both_sigma_derivatives() {
    type D = Dual2<1>;
    let c = D::from_value;
    // The t=1 CIR half moment was evaluated independently as a Kummer
    // function at 72 decimal digits, then integrated against B(0,1-s).
    for (theta, sigma, v, d, d2) in [
        (
            0.,
            0.005,
            0.0008855435355013135,
            -0.000014033536215209175,
            -0.0028093673376024993,
        ),
        (
            0.,
            0.02,
            0.0008850153891404608,
            -0.00005653907311538769,
            -0.002870791731033827,
        ),
        (
            1e-6,
            0.005,
            0.0008854998125049669,
            -0.000005987713958481808,
            -0.005122323407611398,
        ),
        (
            1e-6,
            0.03,
            0.0008843016324218733,
            -0.00008534928102819556,
            -0.00297738238342165,
        ),
        (
            0.04,
            0.6,
            0.0008365508123453627,
            -0.0004332746966753688,
            0.0003613109503507618,
        ),
    ] {
        let h = HestonParams {
            v0: c(0.04),
            theta: c(theta),
            kappa: c(1.),
            sigma_v: D::variable(sigma, 0),
            rho: c(0.),
        };
        let m = DatedAnalyticHestonHullWhite::new_h1hw(
            Date(0),
            DayCounter::Act365Fixed,
            h,
            c(0.),
            c(0.01),
            c(0.5),
        );
        let got = m.try_hybrid_variance_addon(1.).unwrap();
        assert!(
            (got.val - v).abs() < 2e-16
                && (got.d1[0] - d).abs() < 2e-12
                && (got.d2[0][0] - d2).abs() < 5e-10,
            "{got:?}"
        );
    }
}

#[test]
fn h1hw_fixed_decay_uses_stationary_sqrt_variance_loading() {
    let p = HestonHullWhiteParams {
        v0: 0.04,
        theta_v: 0.04,
        kappa_v: 1.,
        xi_v: 0.4,
        kappa_r: 0.,
        eta_r: 0.01,
        rho_sv: 0.,
        rho_sr: 0.5,
    };
    let (re, im) = h1_hw_char_func_unit_spot(1., 1., 0., 0., &p);
    let phi = HestonParams {
        v0: p.v0,
        theta: p.theta_v,
        kappa: p.kappa_v,
        sigma_v: p.xi_v,
        rho: p.rho_sv,
    }
    .char_func_unit_spot(Complex::one(), 0., 0., 1.);
    let addon = -2. * (Complex::new(re, im) / phi).ln().re;
    let a = (p.theta_v - p.xi_v.powi(2) / (8. * p.kappa_v)).sqrt();
    let expected = p.eta_r.powi(2) / 3. + p.eta_r * (a * 0.5 + (p.v0.sqrt() - a) * (-1_f64).exp());
    assert!((addon - expected).abs() < 1e-14, "{addon} vs {expected}");
}

#[test]
fn h1hw_flat_variance_has_distinct_initial_variance_and_vol_of_vol_limits() {
    type D = Dual2<2>;
    let c = D::from_value;
    let v = 0.04_f64;
    let eta = 0.01;
    // At v0=θ and κ=1, Λ(t)=√v−σv²(1−exp(−2t))/(16√v)+O(σv⁴).
    // For σv=0 instead, dΛ/dv0 = exp(−t)/(2√v).
    let expected = eta / (8. * v.sqrt()) * ((1. + (-2_f64).exp()) / 4. - 0.5);
    for sigma in [0., 1e-8, 1e-7, 1e-6] {
        let h = HestonParams {
            v0: D::variable(v, 0),
            theta: c(v),
            kappa: c(1.),
            sigma_v: D::variable(sigma, 1),
            rho: c(0.),
        };
        let m = DatedAnalyticHestonHullWhite::new_h1hw(
            Date(0),
            DayCounter::Act365Fixed,
            h,
            c(0.),
            c(eta),
            c(0.5),
        );
        let got = m.try_hybrid_variance_addon(1.).unwrap();
        assert!((got.d2[1][1] - expected).abs() < 2e-12, "{got:?}");
        if sigma == 0. {
            assert!((got.d1[0] - eta * (-1_f64).exp() / (2. * v.sqrt())).abs() < 1e-14);
        }
    }
}

fn h1hw_cross<T: Real>(v0: T, sigma: T, t: f64) -> T {
    let c = T::from_f64;
    let h = HestonParams {
        v0,
        kappa: c(1.5),
        theta: c(0.04),
        sigma_v: sigma,
        rho: c(-0.6),
    };
    let addon = |rho| {
        DatedAnalyticHestonHullWhite::new_h1hw(
            Date(0),
            DayCounter::Act365Fixed,
            h,
            c(0.03),
            c(0.01),
            c(rho),
        )
        .try_hybrid_variance_addon(t)
        .unwrap()
    };
    addon(0.6) - addon(0.)
}

#[test]
fn h1hw_growing_moment_fit_recovers_the_cir_half_moment() {
    // Independent 55-digit quadrature of 2 rho eta B(t,T) E[sqrt(V_t)].
    // The expectation uses Kummer's 1F1(-1/2, d/2, -lambda/2)
    // for the scaled noncentral chi-square with d degrees of freedom.
    for (v0, sigma, t, expected) in [
        (0.032, 0.3, 0.01, 1.0726240313576007e-7),
        (0.032, 0.3, 1., 0.0010465126708706326),
        (0.032, 0.3, 10., 0.09848066338317947),
        (0.032, 0.3, 30., 0.7438065180026981),
        (0.03249999, 0.3, 5., 0.025_692_900_921_632_71),
        (0.014, 0.55, 0.25, 0.00004205524789545457),
        (0.014, 0.55, 30., 0.613761972328506),
        (0.017882373034097628, 0.7, 0.0001, 8.022823334364853e-12),
        (0.017882373034097628, 0.7, 30., 0.5441829670753429),
        (0.003444092185781858, 2., 0.0001, 3.504895433648505e-12),
        (0.003444092185781858, 2., 30., 0.2362049541797129),
    ] {
        let got = h1hw_cross(v0, sigma, t);
        assert!(
            (got / expected - 1.).abs() < 1e-10,
            "T={t}: {got} vs {expected}"
        );
    }
}

#[test]
fn h1hw_fallback_is_smooth_across_the_zero_transient() {
    // b vanishes at v0 = theta - sigma²/(8 kappa).
    let sigma = 0.3;
    let price = |v| h1hw_cross(v, sigma, 5.);
    for v in [0.03249999, 0.0325, 0.03250001] {
        let y = h1hw_cross(Dual2::<1>::variable(v, 0), Dual2::from_value(sigma), 5.);
        let h = 1e-5;
        let (lo, mid, hi) = (price(v - h), price(v), price(v + h));
        assert!((y.val - mid).abs() < 1e-14);
        assert!((y.d1[0] - (hi - lo) / (2. * h)).abs() < 1e-8, "{y:?}");
        assert!(
            (y.d2[0][0] - (hi - 2. * mid + lo) / (h * h)).abs() < 1e-5,
            "{y:?}"
        );
    }
}

#[test]
fn h1hw_rate_and_sign_transitions_retain_local_sensitivities() {
    // Both sides of the growing-rate join and the nonreal fit region.
    let jet = |v| h1hw_cross(Dual2::<1>::variable(v, 0), Dual2::from_value(0.3), 5.);
    for v in [
        0.0311, 0.03115, 0.03145, 0.0319, 0.037, 0.0375, 0.038, 0.0382,
    ] {
        let h = 1e-8;
        let (lo, y, hi) = (jet(v - h), jet(v), jet(v + h));
        let d = (hi.val - lo.val) / (2. * h);
        let d2 = (hi.d1[0] - lo.d1[0]) / (2. * h);
        assert!(
            (y.d1[0] - d).abs() < 1e-6 * d.abs().max(1.),
            "{v}: {y:?} vs {d}"
        );
        assert!(
            (y.d2[0][0] - d2).abs() < 1e-5 * d2.abs().max(1.),
            "{v}: {y:?} vs {d2}"
        );
    }
}

#[test]
fn h1hw_perfect_equity_correlation_requires_zero_remaining_loading() {
    for (rho, xr, valid) in [
        (1., 1e-7, false),
        (-1e-7, 1., false),
        (1., 0., true),
        (0., -1., true),
        (-0.8, 0.6, true),
    ] {
        let h = HestonParams {
            v0: 0.04,
            kappa: 1.5,
            theta: 0.04,
            sigma_v: 0.3,
            rho,
        };
        let m = DatedAnalyticHestonHullWhite::new_h1hw(
            Date(0),
            DayCounter::Act365Fixed,
            h,
            0.03,
            0.01,
            xr,
        );
        assert_eq!(m.validate().is_ok(), valid, "rho={rho}, xr={xr}");
    }
}

#[test]
fn andreasen_huge_resolves_the_lower_premium_below_one_ulp_of_intrinsic() {
    let quotes = [80., 100., 120.].map(|k| AndreasenHugeQuote::from_timed_vol(1., k, 0.2));
    let surface =
        flat_ah_surface(&quotes, 100., 0., 0., AndreasenHugeCalibrationType::CallPut).unwrap();
    // Strict positivity follows from the irreducible implicit Dupire step.
    for (t, k) in [(0.01, 40.), (0.001, 70.), (0.001, 80.)] {
        let put = surface
            .try_option_price_ad(t, Dual2::<1>::variable(k, 0), false)
            .unwrap();
        assert!(
            put.val > 0. && put.val < 1e-14 && put.d1[0] > 0. && put.d2[0][0] >= 0.,
            "{k} {put:?}"
        );
        let v = surface.implied_vol(t, k).unwrap();
        let pv = ql_vol::black76_price(100., k, v, t, 1., false);
        assert!((pv / put.val - 1.).abs() < 1e-9, "{v} {pv} {put:?}");
        let h = 1e-4;
        let f = |x| surface.option_price(t, x, false).unwrap();
        assert!(((f(k + h) - f(k - h)) / (2. * h * put.d1[0]) - 1.).abs() < 2e-6);
    }
}

#[test]
fn bates_integrated_jump_law_keeps_right_time_jets_and_exact_stock_moment() {
    let c = Dual2::<1>::from_value;
    let t = Dual2::variable(0., 0);
    for (intensity, second) in [
        (
            DeterministicJumpIntensity::MeanReverting {
                lambda0: c(0.5),
                theta_lambda: c(0.25),
                kappa_lambda: c(0.75),
            },
            -0.1875,
        ),
        (
            DeterministicJumpIntensity::PiecewiseConstant {
                knot_times: vec![0.5],
                intensities: vec![c(0.5), c(0.75)],
            },
            0.,
        ),
    ] {
        let q = intensity.integrated_intensity(t);
        assert_eq!((q.val, q.d1[0], q.d2[0][0]), (0., 0.5, second));
        let h = HestonParams {
            v0: c(0.),
            theta: c(0.),
            kappa: c(0.),
            sigma_v: c(0.),
            rho: c(0.),
        };
        let kou = BatesDoubleExpDetJumpModel {
            base: BatesDoubleExpModel::new(h, c(0.5), c(1.), c(3.), c(1.)),
            intensity,
        };
        let z = Complex::from_f64(0., -0.5);
        let y = kou.char_func_unit_spot(z, c(0.), c(0.), t).re;
        // g=1/2, M_J(g)−1−g(M_J(1)−1) = −1/20.
        assert!((y.d1[0] + 0.025).abs() < 2e-15, "{y:?}");
        assert!((y.d2[0][0] - (0.025 * 0.025 - second * 0.05)).abs() < 2e-15);
        for b in [0., 1.] {
            let phi = kou.char_func_unit_spot(Complex::from_f64(0., -b), c(0.), c(0.), t);
            assert_eq!(phi.re.into_parts(), c(1.).into_parts());
            assert_eq!(phi.im.into_parts(), c(0.).into_parts());
        }
    }
}

#[test]
fn bates_compensation_keeps_aggregate_variance_below_unit_jump_range() {
    // At intensity 1e308, standardized cumulants of order >=3 are
    // O(1e−154) or smaller. Compare with the Gaussian diffusion limit.
    let h = HestonParams {
        v0: 0.,
        theta: 0.,
        kappa: 0.,
        sigma_v: 0.,
        rho: 0.,
    };
    let engine = CosHestonEngine::default();
    for x in [1e-160, 1e-170, 1e-200] {
        let size: f64 = x;
        let intensity = 1e308;
        let sd = 1e154 * size;
        let var = sd * sd;
        let expected = ql_vol::black76_with_difference(1., 1., 0., sd, 1., true);
        let frequency = Complex::from_real(1.);
        let log_psi = Complex::new(-var * 0.5, -var * 0.5);
        let check = |v: f64, reference: f64| {
            assert!(
                (v / reference - 1.).abs() < 5e-12,
                "{x:e}: {v:e} vs {reference:e}"
            )
        };
        let eta = std::f64::consts::SQRT_2 / size;
        let kou = BatesDoubleExpModel::new(h, intensity, 0.5, eta, eta);
        check(
            kou.char_func_unit_spot(frequency, 0., 0., 1.).im,
            log_psi.exp().im,
        );
        check(kou.price_cos(1., 1., 0., 0., 1., true), expected);
        check(kou.price_fourier(1., 1., 0., 0., 1., 96, true), expected);
        for (mu_j, sigma_j) in [(0., size), (size, 0.)] {
            let b = BatesParams {
                heston: h,
                lambda: intensity,
                mu_j,
                sigma_j,
            };
            let det = BatesDetJumpModel::new(b, 1., intensity);
            let cumulants = b.log_return_cumulants_8(1.);
            check(cumulants[0], -var * 0.5);
            check(cumulants[1], var);
            check(b.ln_char_func_unit_forward(frequency, 1.).re, log_psi.re);
            check(
                b.char_func_unit_spot(frequency, 0., 0., 1.).im,
                log_psi.exp().im,
            );
            check(
                det.char_func_unit_spot(frequency, 0., 0., 1.).im,
                log_psi.exp().im,
            );
            check(engine.price_bates(&b, 1., 1., 0., 0., 1., true), expected);
            check(
                engine.price_bates_strikes(&b, 1., 0., 0., 1., &[1.], true)[0],
                expected,
            );
            check(det.price_cos(1., 1., 0., 0., 1., true), expected);
            check(det.price_fourier(1., 1., 0., 0., 1., 96, true), expected);
            check(
                heston_bates_vix_future_and_option_price(&b, 1., 0.1, 1., 1.).vix_future,
                sd,
            );
        }
    }
}

#[test]
fn bates_stock_root_and_frequency_jets_include_the_tilted_jump_rate() {
    // M(g) = exp(g μ + g² σ²/2). Evaluate the compensated logarithm
    // and its derivatives at and near g=1 with 90-digit arithmetic.
    let c = Dual2::<1>::from_value;
    let h = HestonParams {
        v0: c(0.),
        theta: c(0.),
        kappa: c(0.),
        sigma_v: c(0.),
        rho: c(0.),
    };
    for (mu, sigma, count, drift, first, second, near, half) in [
        (
            0.001,
            0.002,
            1e15,
            -2502169710.6774197,
            2504342467.7121005,
            5013036546.905946,
            -0.002504287067346435,
            -625813831.8279951,
        ),
        (
            720.,
            0.,
            1e-310,
            -492.07009302638005,
            353798.3968859673,
            255089136.22487542,
            -3.5379057012931297e-7,
            -246.03504651319003,
        ),
        (
            0.01,
            0.2,
            1.,
            -0.020454533953516856,
            0.02106819274415899,
            0.04379431769302447,
            -2.1067726679473742e-14,
            -0.005177099892590371,
        ),
    ] {
        let b = BatesParams {
            heston: h,
            lambda: c(count),
            mu_j: c(mu),
            sigma_j: c(sigma),
        };
        let log = |g: Dual2<1>| {
            b.ln_char_func_unit_forward(Complex::new(c(0.), -g), c(1.))
                .re
        };
        let root = log(Dual2::variable(1., 0));
        assert_eq!(root.val, 0.);
        for (u, r) in [
            (root.d1[0], first),
            (root.d2[0][0], second),
            (log(c(0.999999999999)).val, near),
            (log(c(0.5)).val, half),
            (b.log_return_cumulants_8(c(1.))[0].val, drift),
        ] {
            assert!((u / r - 1.).abs() < 3e-13, "{mu} {u} vs {r}");
        }
    }
}

#[test]
fn bates_scaled_jump_size_and_count_retain_mixed_price_and_vix_risk() {
    let c = Dual2::<2>::from_value;
    let a = Dual2::variable(1., 0);
    let b = Dual2::variable(1., 1);
    let h = HestonParams {
        v0: c(0.),
        theta: c(0.),
        kappa: c(0.),
        sigma_v: c(0.),
        rho: c(0.),
    };
    let p = BatesParams {
        heston: h,
        lambda: b * 1e308,
        mu_j: c(0.),
        sigma_j: a * 1e-170,
    };
    let eta = c(std::f64::consts::SQRT_2 * 1e170) / a;
    let kou = BatesDoubleExpModel::new(h, p.lambda, c(0.5), eta, eta);
    let scale = 1e-16 / std::f64::consts::TAU.sqrt();
    for x in [
        CosHestonEngine::default().price_bates(&p, c(1.), c(1.), c(0.), c(0.), c(1.), true) / scale,
        kou.price_fourier(c(1.), c(1.), c(0.), c(0.), c(1.), 96, true) / scale,
        heston_bates_vix_future_and_option_price(&p, c(1.), 0.1, c(1.), c(1.)).vix_future / 1e-16,
    ] {
        let expected = a * b.sqrt();
        assert!((x.val - expected.val).abs() < 2e-13);
        for i in 0..2 {
            assert!((x.d1[i] - expected.d1[i]).abs() < 2e-13);
            for j in 0..2 {
                assert!((x.d2[i][j] - expected.d2[i][j]).abs() < 2e-13, "{x:?}");
            }
        }
    }
}
