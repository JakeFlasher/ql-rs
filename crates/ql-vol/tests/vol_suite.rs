mod common;
use common::{assert_close, fd2_first, fd2_second_diag};
use ql_ad::*;
use ql_vol::*;

#[test]
fn implied_volatility_keeps_put_call_parity_in_the_price_jet() {
    // Independent 90-digit inversion of the OTM premium and reciprocal vega.
    // The full ITM premium is exactly three binary64 steps above intrinsic.
    let c = Dual2::<1>::from_value;
    for (black, k, expected, slope) in [
        (true, 99., 0.0013444596497705477, 34_333_454_953.317_65),
        (false, 90., 1.3326759295344907, 4_223_533_775_479.194),
    ] {
        let intrinsic = 100.0_f64 - k;
        let premium = 3. * (intrinsic.next_up() - intrinsic);
        for (f, k, call) in [(100., k, true), (k, 100., false)] {
            let invert = |price, side| {
                let p = Dual2::variable(price, 0);
                if black {
                    implied_black_vol(c(f), c(k), c(1.), p, side)
                } else {
                    implied_normal_vol(c(f), c(k), c(1.), p, side)
                }
                .unwrap()
            };
            let itm = invert(intrinsic + premium, call);
            let otm = invert(premium, !call);
            assert!((itm.val / expected - 1.).abs() < 1e-10, "{itm:?}");
            assert!((itm.d1[0] / slope - 1.).abs() < 1e-9, "{itm:?}");
            assert!((itm.d2[0][0] / otm.d2[0][0] - 1.).abs() < 1e-9);
            assert!((itm.val / otm.val - 1.).abs() < 1e-10);
        }
    }
}

#[test]
fn bergomi_forward_variance_starts_at_spot_and_integrates_to_term_variance() {
    let c = Dual2::<2>::from_value;
    for kappa in [0., 1e-12, 1.2] {
        for t in [0., 1., 3.] {
            let spec = BergomiForwardVarianceSpec {
                spot_variance: c(0.04),
                long_run_variance: c(0.01),
                mean_reversion: Dual2::variable(kappa, 1),
                vol_of_vol: c(0.5),
                correlation: c(-0.7),
                expiry: Dual2::variable(t, 0),
            };
            let result = evaluate_bergomi_forward_variance(&spec);
            let f = 0.01 + 0.03 * (-kappa * t).exp();
            let integral = if kappa == 0. {
                0.04 * t
            } else {
                0.01 * t - 0.03 * (-kappa * t).exp_m1() / kappa
            };
            assert_close(result.forward_variance.val, f, 1e-14, "forward variance");
            assert_close(
                result.forward_volatility.val,
                f.sqrt(),
                1e-14,
                "forward volatility",
            );
            assert_close(result.term_variance.val, integral, 1e-14, "term variance");
            assert_close(
                result.skew_loading.val,
                -0.35 / (1. + kappa * t),
                1e-14,
                "separate skew loading",
            );
            assert_close(result.term_variance.d1[0], f, 1e-14, "term slope");
            assert_close(
                result.term_variance.d2[0][1],
                result.forward_variance.d1[1],
                1e-13,
                "mixed slope",
            );
            if kappa == 0. {
                assert_close(
                    result.term_variance.d1[1],
                    -0.015 * t * t,
                    1e-13,
                    "zero reversion",
                );
            }
        }
    }
    let mut zero = BergomiForwardVarianceSpec {
        spot_variance: 0.,
        long_run_variance: 0.,
        mean_reversion: 0.,
        vol_of_vol: 0.,
        correlation: 0.,
        expiry: 1.,
    };
    assert_eq!(
        evaluate_bergomi_forward_variance(&zero).forward_volatility,
        0.
    );
    assert!(zero.validate().is_ok());
    zero.correlation = 1.1;
    assert!(zero.validate().is_err());
}

#[test]
fn implied_vol_first_and_second_derivatives_match_fd() {
    let f0 = 100.0;
    let k0 = 100.0;
    let t0 = 1.0;
    let p0 = black76_undiscounted(f0, k0, 0.2, t0, true);

    let f = Dual2::<3>::variable(f0, 0);
    let k = Dual2::<3>::variable(k0, 1);
    let p = Dual2::<3>::variable(p0, 2);
    let iv = implied_black_vol(f, k, Dual2::from_value(t0), p, true).unwrap();
    assert_close(iv.val, 0.2, 1e-12, "iv primal");

    let h = 1e-4;
    let eval = |p_val: f64| implied_black_vol(f0, k0, t0, p_val, true).unwrap();
    assert_close(iv.d1[2], fd2_first(eval, p0, h), 1e-6, "d_iv/dp");
    assert_close(iv.d2[2][2], fd2_second_diag(eval, p0, h), 1e-5, "d2_iv/dp2");
}

#[test]
fn svi_and_sabr_sensitivities_match_fd() {
    let s = AdSviSmile::<f64>::new(100.0, 1.0, 0.04, 0.2, -0.3, 0.05, 0.4);
    let g = svi_quote_sensitivities(&s, 105.0);
    let h = 1e-6;
    let dm_fd = fd2_first(
        |m| AdSviSmile::<f64>::new(100.0, 1.0, 0.04, 0.2, -0.3, m, 0.4).total_variance(105.0),
        0.05,
        h,
    );
    assert_close(g[3], dm_fd, 1e-7, "svi d/dm");

    let a = AdSabrSmile::<f64>::new(100.0, 1.0, 0.2, 0.5, -0.2, 0.4);
    let sg = sabr_quote_sensitivities(&a, 105.0);
    let d_alpha_fd = fd2_first(
        |alpha| AdSabrSmile::<f64>::new(100.0, 1.0, alpha, 0.5, -0.2, 0.4).vol(105.0),
        0.2,
        h,
    );
    assert_close(sg[0], d_alpha_fd, 1e-7, "sabr d/dalpha");
}

#[test]
fn lognormal_sabr_keeps_displaced_gaps_and_consistent_units() {
    let shifted = AdSabrSmile::new(1e16, 1., 1e-16, 1., -0.35, 0.4);
    for (gap, expected) in [(1., 1.0996086072728993), (-1., 0.9655173118924518)] {
        assert_close(
            shifted.vol_with_difference(1e16, gap) * 1e16,
            expected,
            2e-15,
            "pre-shift difference",
        );
    }
    // At beta=1/2, scaling spot and strike by x and alpha by sqrt(x)
    // leaves the volatility and proportional alpha response unchanged.
    for f in [1., 1e-220, 1e240] {
        let alpha = 0.2 * f64::sqrt(f);
        let sm = AdSabrSmile::new(f, 1., alpha, 0.5, -0.55, 0.45);
        let v = sm.vol(f);
        let [da, _, dr, dn] = sabr_quote_sensitivities(&sm, f);
        assert_close(v, 0.20068942708333334, 3e-15, "ATM volatility");
        assert_close(da * alpha, 0.19961859375, 3e-15, "ATM scale");
        assert_close(dr, 0.00781875, 3e-15, "ATM rho");
        assert_close(dn, 0.00544375, 3e-15, "ATM nu");
    }
}

#[test]
fn sabr_near_unit_correlation_prices_and_calibrates_the_same_smile() {
    // Independent 128-digit asinh representation of the HKLW formula.
    let c = Dual2::<1>::from_value;
    let rho = Dual2::variable(1_f64.next_down(), 0);
    let sm = AdSabrSmile::new(c(1.), c(1.), c(0.2), c(1.), rho, c(0.4));
    let k = c(0.6065306600158987);
    let v = sm.vol(k);
    let dr = sabr_quote_sensitivities(&sm, k)[2];
    for (a, e) in [
        (v.val, 0.010868060223404008),
        (v.d1[0], -2.4489651018264185e12),
        (dr.val, -2.4489651018264185e12),
        (v.d2[0][0], -2.0166695416200447e28),
        (dr.d1[0], -2.0166695416200447e28),
    ] {
        assert!((a / e - 1.).abs() < 5e-8, "{a} vs {e}");
    }
}

#[test]
fn calibrated_smile_quote_vegas_and_svi_density_are_finite() {
    let quotes = (0..5)
        .map(|i| SmileStrikeQuote {
            strike: 0.02 + i as f64 * 0.002,
            market_vol: 0.20 + 0.01 * (i as f64 - 2.0).abs(),
            weight: 1.0 + i as f64,
        })
        .collect::<Vec<_>>();
    let sabr = CalibratedSabrSmile::calibrate(0.024, 1.0, 0.5, (0.1, -0.2, 0.4), &quotes).unwrap();
    let (_, vega) = sabr.vol_and_quote_vega(0.024);
    assert!(vega.iter().all(|x| x.is_finite()));
    let svi = AdSviSmile::new(0.024, 1.0, 0.02, 0.1, -0.2, 0.0, 0.2);
    assert!(svi_risk_neutral_density(&svi, 0.024).is_finite());
    assert!(svi.is_butterfly_arbitrage_free(&[-1.0, 0.0, 1.0]));
}

#[test]
fn raw_svi_requires_a_nonnegative_minimum_variance() {
    let make = |a| AdSviSmile::try_new(100., 1., a, 0.2, -0.6, 0., 0.1);
    // The global minimum is a + 0.016, away from the ATM strike.
    assert!(matches!(make(-0.018), Err(VolError::InvalidInput)));
    assert!(make(-0.015).is_ok());
}

#[test]
fn svi_butterfly_check_requires_a_vanishing_call_at_the_right_wing() {
    // At right slope two, d+ tends to zero and the call tends to half the forward.
    let right = AdSviSmile::new(1., 1., 3., 1.5, 1. / 3., 0., 0.2);
    let grid = [-600., -1., 0., 1., 600.];
    assert!(
        grid.iter()
            .all(|&k: &f64| svi_durrleman_g(&right, k.exp()) > 0.)
    );
    assert!(!right.is_butterfly_arbitrage_free(&grid));
}

#[test]
fn svi_butterfly_check_uses_the_log_grid_without_recording_trial_nodes() {
    use ql_ad::{Real, TapeScope, TapeVar};
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let a = TapeScope::with_active(|t| t.input(0.02));
    let smile = AdSviSmile::new(c(1.), c(1.), a, c(0.1), c(-0.2), c(0.), c(0.2));
    let before = TapeScope::with_active(|t| t.len());
    assert!(smile.is_butterfly_arbitrage_free(&[-1., 0., 1.]));
    assert_eq!(before, TapeScope::with_active(|t| t.len()));
    assert!(smile.is_butterfly_arbitrage_free(&[-900., 900.]));
}

#[test]
fn tiny_flat_svi_density_matches_black() {
    let flat = AdSviSmile::new(100., 1., 1e-18, 0., 0., 0., 0.1);
    let density = svi_risk_neutral_density(&flat, 100.);
    let expected = 1. / (100. * 1e-9 * std::f64::consts::TAU.sqrt());
    assert!(
        (density / expected - 1.).abs() < 1e-14,
        "{density} vs {expected}"
    );
}

#[test]
fn smile_calibration_needs_distinct_positive_weight_strikes() {
    let sabr = AdSabrSmile::new(100., 1., 0.2, 1., -0.2, 0.4);
    let svi = AdSviSmile::new(100., 1., 0.02, 0.12, -0.35, 0.05, 0.25);
    for duplicate in [false, true] {
        let quotes = |vol: &dyn Fn(f64) -> f64| {
            (0..5)
                .map(|i| {
                    let strike = if duplicate {
                        100.
                    } else {
                        80. + i as f64 * 10.
                    };
                    SmileStrikeQuote {
                        strike,
                        market_vol: vol(strike),
                        weight: if duplicate || i < 2 { 1. } else { 0. },
                    }
                })
                .collect::<Vec<_>>()
        };
        assert!(
            CalibratedSabrSmile::calibrate(
                100.,
                1.,
                1.,
                (sabr.alpha, sabr.rho, sabr.nu),
                &quotes(&|k| sabr.vol(k)),
            )
            .is_err()
        );
        assert!(
            CalibratedSviSmile::calibrate(
                100.,
                1.,
                (svi.a, svi.b, svi.rho, svi.m, svi.sigma),
                &quotes(&|k| svi.vol(k)),
            )
            .is_err()
        );
    }
}

#[test]
fn sabr_common_weight_scale_leaves_the_fit_and_quote_risk_unchanged() {
    let planted = AdSabrSmile::new(100., 1., 0.2, 1., -0.2, 0.4);
    let fit = |weight| {
        let quotes = [80., 90., 100., 110., 120.].map(|strike| SmileStrikeQuote {
            strike,
            market_vol: planted.vol(strike),
            weight,
        });
        CalibratedSabrSmile::calibrate(100., 1., 1., (0.25, 0., 0.5), &quotes).unwrap()
    };
    let base = fit(1.);
    let tiny = fit(1e-40);
    assert!((base.smile.vol(98.) - planted.vol(98.)).abs() < 1e-12);
    assert_eq!(base.smile, tiny.smile);
    assert_eq!(base.vol_and_quote_vega(98.), tiny.vol_and_quote_vega(98.));
    assert_eq!(tiny.quotes[0].weight, 1e-40);
}

#[test]
fn svi_small_weights_still_reprice_an_arbitrage_free_smile() {
    let planted = AdSviSmile::new(100., 1., 0.02, 0.12, -0.35, 0.05, 0.25);
    let quotes = [70., 85., 100., 118., 140.].map(|strike| SmileStrikeQuote {
        strike,
        market_vol: planted.vol(strike),
        weight: 1e-40,
    });
    let initial = (0.025, 0.1, -0.25, 0.02, 0.2);
    let fit = CalibratedSviSmile::calibrate(100., 1., initial, &quotes).unwrap();
    // The optimizer uses |sigma|, so the reflected seed must fit the same smile.
    let mut mirrored = initial;
    mirrored.4 = -mirrored.4;
    let reflected = CalibratedSviSmile::calibrate(100., 1., mirrored, &quotes).unwrap();
    for (i, q) in quotes.iter().enumerate() {
        let (vol, vega) = fit.vol_and_quote_vega(q.strike);
        assert_close(vol, q.market_vol, 1e-12, "SVI pillar");
        assert_close(vega[i], 1., 1e-10, "SVI pillar vega");
        let (vol, vega) = reflected.vol_and_quote_vega(q.strike);
        assert_close(vol, q.market_vol, 1e-12, "reflected SVI pillar");
        assert_close(vega[i], 1., 1e-10, "reflected SVI pillar vega");
    }
    // The disabled strike underflows when divided by the forward.
    let mut masked = quotes.to_vec();
    masked.insert(
        1,
        SmileStrikeQuote {
            strike: f64::from_bits(1),
            market_vol: 0.2,
            weight: 0.,
        },
    );
    let fit = CalibratedSviSmile::calibrate(100., 1., initial, &masked).unwrap();
    let (price, vegas) = fit.vol_and_quote_vega(92.);
    assert_close(price, planted.vol(92.), 1e-12, "SVI off pillar");
    assert_eq!(vegas.len(), masked.len());
    assert_eq!(vegas[1], 0.);
}

#[test]
fn smile_calibrations_reject_unresolved_risk_on_numerical_bounds() {
    let sabr = AdSabrSmile::new(100., 1., 0.2, 1., -0.2, 1e-8);
    let quotes = [80., 90., 100., 110., 120.].map(|strike| SmileStrikeQuote {
        strike,
        market_vol: sabr.vol(strike),
        weight: 1.,
    });
    assert!(CalibratedSabrSmile::calibrate(100., 1., 1., (0.2, -0.2, 1e-8), &quotes).is_err());
    let svi = AdSviSmile::new(100., 1., 0.04, 1e-8, -0.2, 0., 0.1);
    let quotes = quotes.map(|q| SmileStrikeQuote {
        market_vol: svi.vol(q.strike),
        ..q
    });
    assert!(CalibratedSviSmile::calibrate(100., 1., (0.04, 1e-8, -0.2, 0., 0.1), &quotes).is_err());
}

#[test]
fn svi_breeden_litzenberger_density_is_per_strike() {
    let report =
        evaluate_gatheral_jacquier_arbitrage_free_svi_density(&GatheralJacquierSviDensitySpec {
            forward_price: 100.0,
            strike_price: 100.0,
            expiry_years: 1.0,
            svi_a: 0.04,
            svi_b: 0.0,
            svi_rho: 0.0,
            svi_m: 0.0,
            svi_sigma: 1.0,
        });
    assert!((report.breeden_litzenberger_pdf - 0.019_847_627_373_850_59).abs() < 1e-15);
}

#[test]
fn realized_estimators_are_zero_for_constant_bars() {
    let bars = vec![
        OhlcBar {
            open: 100.0,
            high: 100.0,
            low: 100.0,
            close: 100.0,
        },
        OhlcBar {
            open: 100.0,
            high: 100.0,
            low: 100.0,
            close: 100.0,
        },
        OhlcBar {
            open: 100.0,
            high: 100.0,
            low: 100.0,
            close: 100.0,
        },
    ];
    assert_eq!(
        realized_vol_close_to_close(&[100.0, 100.0, 100.0], 252.0).unwrap(),
        0.0
    );
    assert_eq!(realized_vol_parkinson(&bars, 252.0).unwrap(), 0.0);
    assert_eq!(realized_vol_garman_klass(&bars, 252.0).unwrap(), 0.0);
    assert_eq!(realized_vol_yang_zhang(&bars, 252.0).unwrap(), 0.0);
    assert_eq!(rolling_vol_parkinson(&bars, 2, 252.0).unwrap().len(), 2);
}

#[test]
fn realized_log_returns_and_annualization_retain_their_units() {
    let tiny = f64::from_bits(1);
    // Independent 120-digit values of sqrt(days) log(high/low).
    for (low, high, days, width) in [
        (tiny, f64::MAX, 252., 23085.07103702199),
        (1., 10., f64::MAX, 3.0872618669213175e154),
        (1., 1.02, tiny, 4.401646308537552e-164),
        (1.75, 1.75_f64.next_up(), 1., 1.2688263138573217e-16),
    ] {
        let closes = [low, high, low];
        let bars = [OhlcBar {
            open: low,
            high,
            low,
            close: low,
        }; 3];
        let check = |x: f64, expected| assert_close(x / width, expected, 2e-15, "annualized");
        let sample = realized_vol_close_to_close(&closes, days).unwrap();
        check(sample, 2_f64.sqrt());
        assert_eq!(
            rolling_vol_close_to_close(&closes, 2, days).unwrap(),
            [sample]
        );
        for x in realized_vol_ewma_series(&closes, days, 0.94).unwrap() {
            check(x, 1.);
        }
        check(
            realized_vol_parkinson(&bars, days).unwrap(),
            0.5 / std::f64::consts::LN_2.sqrt(),
        );
        check(
            realized_vol_garman_klass(&bars, days).unwrap(),
            1. / 2_f64.sqrt(),
        );
        check(
            realized_vol_yang_zhang(&bars, days).unwrap(),
            (1_f64 - 0.34 / 3.34).sqrt(),
        );
    }

    // A one-tick range above the close contributes to Rogers–Satchell
    // even when H/O and C/O have the same rounded logarithm.
    let bars = [OhlcBar {
        open: 1.,
        low: 1.,
        high: 1e200_f64.next_up(),
        close: 1e200,
    }; 4];
    let yz = realized_vol_yang_zhang(&bars, 1.).unwrap();
    assert_close(yz / 2.634773216902114e-7, 1., 1e-14, "range");
}

#[test]
fn realized_constant_return_and_ewma_decay_limits() {
    let prices: Vec<_> = (0..100).map(|i| 2_f64.powi(i)).collect();
    assert_eq!(realized_vol_close_to_close(&prices, 252.).unwrap(), 0.);
    assert!(
        rolling_vol_close_to_close(&prices, 63, 252.)
            .unwrap()
            .iter()
            .all(|v| *v == 0.)
    );
    let ewma = realized_vol_ewma_series(&[1., 2., 2., 2., 2., 2.], 1e300, 1e-140).unwrap();
    let mut expected = std::f64::consts::LN_2 * 1e150;
    for value in ewma {
        assert_close(value / expected, 1., 1e-14, "flat closes");
        expected *= 1e-70;
    }
}

#[test]
fn realized_yang_zhang_captures_overnight_gap() {
    let bars = vec![
        OhlcBar {
            open: 100.0,
            high: 100.5,
            low: 99.5,
            close: 100.0,
        },
        OhlcBar {
            open: 120.0,
            high: 120.5,
            low: 119.5,
            close: 120.0,
        },
        OhlcBar {
            open: 120.0,
            high: 120.5,
            low: 119.5,
            close: 120.0,
        },
    ];
    let gk = realized_vol_garman_klass(&bars, 252.0).unwrap();
    let yz = realized_vol_yang_zhang_with_previous_close(&bars, 100.0, 252.0).unwrap();
    assert!(yz > gk + 0.1);
}

#[test]
fn realized_rejects_bad_envelopes_and_aligns_rolling_windows() {
    let bad = [OhlcBar {
        open: 10.0,
        high: 9.0,
        low: 10.0,
        close: 10.0,
    }];
    assert_eq!(
        realized_vol_parkinson(&bad, 252.0),
        Err(RealizedVolError::InvalidHighLowEnvelope)
    );
    let prices = [100.0, 101.0, 100.0, 102.0, 101.0];
    let rolling = rolling_vol_close_to_close(&prices, 2, 252.0).unwrap();
    assert_eq!(rolling.len(), 3);
    assert!((rolling[0] - realized_vol_close_to_close(&prices[..3], 252.0).unwrap()).abs() < 1e-14);
    for decay in [0., 1.] {
        assert!(matches!(
            realized_vol_ewma_series(&prices, 252.0, decay),
            Err(RealizedVolError::InvalidDecayLambda)
        ));
    }
}

#[test]
fn option_delta_parity_and_bachelier_second_greeks() {
    let (_, dc, ..) = black76_greeks(100.0, 105.0, 0.2, 1.0, 0.97, true);
    let (_, dp, ..) = black76_greeks(100.0, 105.0, 0.2, 1.0, 0.97, false);
    assert!((dc - dp - 0.97).abs() < 1e-14);
    let (_, bc, ..) = bachelier_greeks(100.0, 105.0, 10.0, 1.0, 0.97, true);
    let (_, bp, ..) = bachelier_greeks(100.0, 105.0, 10.0, 1.0, 0.97, false);
    assert!((bc - bp - 0.97).abs() < 1e-14);
    let (_, _, _, _, _, rho, vanna, _) = bachelier_greeks(100.0, 105.0, 10.0, 1.0, 0.97, true);
    assert!(rho.is_finite() && vanna.is_finite());
}

#[test]
fn calibration_and_surface_boundaries_are_fallible() {
    let quotes = [SmileStrikeQuote {
        strike: 100.0,
        market_vol: 0.2,
        weight: 1.0,
    }];
    assert!(
        CalibratedSviSmile::calibrate(f64::NAN, 1.0, (0.1, 0.2, 0.0, 0.0, 0.2), &quotes).is_err()
    );
    assert!(CalibratedSabrSmile::calibrate(100.0, 1.0, 0.5, (0.2, 0.0, 0.3), &quotes).is_err());
    assert!(
        AdEssviSurface::try_new(vec![
            AdEssviSlice {
                forward: 100.0,
                expiry: 1.0,
                theta: 0.04,
                rho: 0.0,
                psi: 0.2,
            },
            AdEssviSlice {
                forward: 100.0,
                expiry: 1.0,
                theta: 0.05,
                rho: 0.0,
                psi: 0.2,
            },
        ])
        .is_err()
    );
}

#[test]
fn realized_overnight_and_rolling_boundaries() {
    let bars = (0..4)
        .map(|i| {
            let close = if i == 0 {
                100.0
            } else {
                1.02_f64.powi(i) * 100.0
            };
            let open = if i == 0 { close } else { 1.02 * close / 1.02 };
            OhlcBar {
                open,
                high: open,
                low: open,
                close: open,
            }
        })
        .collect::<Vec<_>>();
    assert!(realized_vol_yang_zhang(&bars, 252.0).unwrap().is_finite());
    assert_eq!(rolling_vol_garman_klass(&bars, 3, 252.0).unwrap().len(), 2);
    assert_eq!(rolling_vol_yang_zhang(&bars, 3, 252.0).unwrap().len(), 2);
    assert!(matches!(
        realized_vol_ewma_series(&[100.0, 101.0], 0.5, 2.0),
        Err(RealizedVolError::InvalidDecayLambda)
    ));
    let bad = [OhlcBar {
        open: 1.0,
        high: 0.5,
        low: 1.0,
        close: 1.0,
    }];
    assert!(realized_vol_close_to_close(&[bad[0], bad[0], bad[0]], 252.0).is_err());
}

#[test]
fn rolling_ohlc_estimators_match_their_windows_and_previous_closes() {
    let bars = [100., 110., 104., 106., 99.].map(|open| OhlcBar {
        open,
        high: open + 3.,
        low: open - 2.,
        close: open + 1.,
    });
    let p = rolling_vol_parkinson(&bars, 3, 252.).unwrap();
    let gk = rolling_vol_garman_klass(&bars, 3, 252.).unwrap();
    let yz = rolling_vol_yang_zhang(&bars, 3, 252.).unwrap();
    for (i, window) in bars.windows(3).enumerate() {
        assert_eq!(p[i], realized_vol_parkinson(window, 252.).unwrap());
        assert_eq!(gk[i], realized_vol_garman_klass(window, 252.).unwrap());
        let expected = if i == 0 {
            realized_vol_yang_zhang(window, 252.)
        } else {
            realized_vol_yang_zhang_with_previous_close(window, bars[i - 1].close, 252.)
        };
        assert_eq!(yz[i], expected.unwrap());
    }
}

#[test]
fn close_return_validation_order_and_rolling_windows() {
    use RealizedVolError::*;
    use ql_vol::*;
    let prices = [100.0, 102.0, 99.0, 104.0, 103.0];
    let bars: Vec<_> = prices
        .iter()
        .map(|&close| OhlcBar {
            open: close,
            high: close,
            low: close,
            close,
        })
        .collect();
    for window in [0, 1, 2, 3, 4, 5, usize::MAX] {
        let rolling = rolling_vol_close_to_close(&prices, window, 252.0);
        assert_eq!(rolling, rolling_vol_close_to_close(&bars, window, 252.0));
        if (2..prices.len()).contains(&window) {
            for (i, value) in rolling.unwrap().iter().enumerate() {
                assert_eq!(
                    *value,
                    realized_vol_close_to_close(&prices[i..=i + window], 252.0).unwrap()
                );
            }
        } else {
            assert_eq!(rolling, Err(InsufficientObservations));
        }
    }
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        for i in 0..3 {
            let mut p = [100.0; 3];
            p[i] = bad;
            assert_eq!(
                realized_vol_close_to_close(&p, 252.0),
                Err(NonPositiveOrNonFinitePrice)
            );
            assert_eq!(
                rolling_vol_close_to_close(&p, 2, 252.0),
                Err(NonPositiveOrNonFinitePrice)
            );
            assert_eq!(
                realized_vol_close_to_close(&p, bad),
                Err(InvalidAnnualizationFactor)
            );
            assert_eq!(
                rolling_vol_close_to_close(&p, 0, bad),
                Err(InvalidAnnualizationFactor)
            );
        }
    }
    assert_eq!(
        realized_vol_close_to_close(&[f64::NAN; 2], 252.0),
        Err(InsufficientObservations)
    );
    // Two returns give s = |r₂ − r₁| / √2. These high-precision
    // references remain finite when a price ratio or annual variance overflows.
    for (p, days, expected) in [
        ([f64::MIN_POSITIVE, f64::MAX, 1.], 1., 1504.69625022422),
        ([f64::MAX, f64::from_bits(1), 1.], 1., 1554.6894155411158),
        ([1., 100., 1.], f64::MAX, 8.732095205594817e154),
    ] {
        let value = realized_vol_close_to_close(&p, days).unwrap();
        assert_close(value / expected, 1., 2e-15, "finite log returns");
        assert_eq!(rolling_vol_close_to_close(&p, 2, days).unwrap(), [value]);
    }
    struct Observed<'a> {
        value: f64,
        calls: &'a std::cell::RefCell<Vec<f64>>,
    }
    impl CloseValue for Observed<'_> {
        fn close_value(&self) -> f64 {
            self.calls.borrow_mut().push(self.value);
            self.value
        }
    }
    let calls = std::cell::RefCell::new(Vec::new());
    let p = [1.0, 2.0, -1.0, 4.0].map(|value| Observed {
        value,
        calls: &calls,
    });
    assert_eq!(
        realized_vol_close_to_close(&p, 252.0),
        Err(NonPositiveOrNonFinitePrice)
    );
    assert_eq!(*calls.borrow(), vec![1.0, 2.0, -1.0]);
    calls.borrow_mut().clear();
    assert_eq!(
        rolling_vol_close_to_close(&p, 2, 252.0),
        Err(NonPositiveOrNonFinitePrice)
    );
    assert_eq!(*calls.borrow(), vec![1.0, 2.0, -1.0]);
}

#[test]
fn bachelier_zero_volatility_retains_fixed_atm_right_vega() {
    type D = Dual2<3>;
    let inv_sqrt_2pi = 1.0 / std::f64::consts::TAU.sqrt();
    for is_call in [true, false] {
        let p = bachelier_price(
            D::from_value(100.0),
            D::from_value(100.0),
            D::variable(0.0, 0),
            D::variable(2.0, 1),
            D::variable(0.97, 2),
            is_call,
        );
        let vega = 0.97 * 2.0_f64.sqrt() * inv_sqrt_2pi;
        assert_eq!(p.val, 0.0);
        assert!((p.d1[0] - vega).abs() < 1e-15);
        assert_eq!(p.d2[0][0], 0.0);
        assert!((p.d2[0][1] - vega / 4.0).abs() < 1e-15);
        assert!((p.d2[0][2] - vega / 0.97).abs() < 1e-15);
        let greeks = bachelier_greeks(100.0, 100.0, 0.0, 2.0, 0.97, is_call);
        assert!((greeks.3 - vega).abs() < 1e-15);
        let first = bachelier_price(
            Dual::from_value(100.0),
            Dual::from_value(100.0),
            Dual::<1>::variable(0.0, 0),
            Dual::from_value(2.0),
            Dual::from_value(0.97),
            is_call,
        );
        assert!((first.d[0] - vega).abs() < 1e-15);
        for h in [1e-6, 2e-6] {
            assert!(
                (bachelier_price(100.0, 100.0, h, 2.0, 0.97, is_call) / h - vega).abs() < 1e-15
            );
        }
        for (f, t) in [(90.0, 2.0), (110.0, 2.0), (100.0, 0.0)] {
            let p = bachelier_price(
                D::from_value(f),
                D::from_value(100.0),
                D::variable(0.0, 0),
                D::from_value(t),
                D::from_value(0.97),
                is_call,
            );
            let intrinsic = if is_call {
                (f - 100.0).max(0.0)
            } else {
                (100.0 - f).max(0.0)
            };
            assert_eq!(p.val, 0.97 * intrinsic);
            assert_eq!(p.d1[0], 0.0);
            assert_eq!(bachelier_greeks(f, 100.0, 0.0, t, 0.97, is_call).3, 0.0);
        }
    }
}

#[test]
fn normal_iv_zero_price_preserves_fixed_atm_right_and_time_mixed_jets() {
    type D = Dual2<2>;
    for call in [true, false] {
        for t in [0.25_f64, 1.0, 2.0] {
            let got = implied_normal_vol(
                D::from_value(100.0),
                D::from_value(100.0),
                D::variable(t, 1),
                D::variable(0.0, 0),
                call,
            )
            .unwrap();
            let slope = (std::f64::consts::TAU / t).sqrt();
            assert_eq!(got.val, 0.0);
            assert!((got.d1[0] - slope).abs() < 1e-15);
            assert_eq!(got.d1[1], 0.0);
            assert_eq!(got.d2[0][0], 0.0);
            assert!((got.d2[0][1] + slope / (2.0 * t)).abs() < 2e-15);
            let first = implied_normal_vol(
                Dual::from_value(100.0),
                Dual::from_value(100.0),
                Dual::from_value(t),
                Dual::<1>::variable(0.0, 0),
                call,
            )
            .unwrap();
            assert!((first.d[0] - slope).abs() < 1e-15);
            for p in [1e-8, 1e-6] {
                assert!(
                    (implied_normal_vol(100.0, 100.0, t, p, call).unwrap() / p - slope).abs()
                        < 1e-14
                );
            }
        }
        for f in [90.0_f64, 110.0] {
            let intrinsic = if call {
                (f - 100.0).max(0.0)
            } else {
                (100.0 - f).max(0.0)
            };
            let iv = implied_normal_vol(
                D::from_value(f),
                D::from_value(100.0),
                D::one(),
                D::variable(intrinsic, 0),
                call,
            )
            .unwrap();
            assert_eq!(iv.d1[0], 0.0);
        }
        for (f, k, t, p) in [
            (100.0, 100.0, -1.0, 0.0),
            (100.0, 100.0, 1.0, -1.0),
            (f64::NAN, 100.0, 1.0, 0.0),
        ] {
            assert!(implied_normal_vol(f, k, t, p, call).is_err());
        }
        let zero_time = implied_normal_vol(
            D::from_value(100.0),
            D::from_value(100.0),
            D::zero(),
            D::variable(0.0, 0),
            call,
        );
        assert!(zero_time.is_err() || zero_time.unwrap().d1[0] == 0.0);
    }
}

#[test]
fn black_scholes_delta_keeps_carry_and_small_tail_probabilities() {
    type D = Dual2<1>;
    let c = D::from_value;
    let q = D::variable(0.02, 0);
    for vol in [0.0, 0.2] {
        let put = black_scholes_delta(c(0.), c(100.), c(vol), c(2.), c(0.05), q, false);
        let expected = -(-q * 2.0).exp();
        assert_eq!(put.val, expected.val);
        assert_eq!(put.d1, expected.d1);
        assert_eq!(put.d2, expected.d2);
    }

    // The undiscounted forward is exactly at the strike. Discounting the two
    // levels separately can move the zero-volatility delta by half the carry.
    let k = 100.0 * (0.05_f64 - 0.02).exp();
    for call in [true, false] {
        let delta = black_scholes_delta(100., k, 0., 1., 0.05, 0.02, call);
        let reference = black76_greeks(k, k, 0., 1., (-0.02_f64).exp(), call).1;
        assert_eq!(delta, reference);
    }
    let put = black_scholes_delta(600., 100., 0.2, 1., 0., 0., false);
    let reference = black76_greeks(600., 100., 0.2, 1., 1., false).1;
    assert!(reference < 0. && (put / reference - 1.).abs() < 1e-13);

    // At tiny positive volatility a one-ulp price gap matters for both delta and gamma.
    for (strike, rate, div) in [(100.0_f64.next_up(), 0., 0.), (k, 0.05, 0.02)] {
        let s = D::variable(100., 0);
        let price = black_scholes_price(s, c(strike), c(1e-16), c(1.), c(rate), c(div), true);
        let delta = black_scholes_delta(s, c(strike), c(1e-16), c(1.), c(rate), c(div), true);
        assert!((delta.val - price.d1[0]).abs() < 1e-14);
        assert!((delta.d1[0] / price.d2[0][0] - 1.).abs() < 1e-13);
    }
}

#[test]
fn small_black_gap_and_volatility_can_vary_together() {
    fn price<T: Real>(gap: T) -> T {
        let f = T::from_f64(100.);
        let k = f + gap;
        black76_with_difference(f, k, -gap, gap / k, T::one(), true)
    }

    // At gap → 0+ the call curvature tends to −φ(1)/F. Its separate
    // gamma, vanna and volga contributions each diverge as 1/gap.
    let expected = -1_f64.norm_pdf() / 100.;
    for gap in [1e-14, 1e-16] {
        let dual = price(Dual2::<1>::variable(gap, 0));
        let guard = TapeScope::guard_with_hessian();
        let x = TapeScope::with_active(|t| t.input(gap));
        let y = price(x);
        let tape = guard.stop().unwrap();
        let (_, _, h) = tape.value_grad_and_hessian(&y, &[x]);
        for curvature in [dual.d2[0][0], h[0][0]] {
            assert!((curvature / expected - 1.).abs() < 1e-12, "{curvature:e}");
        }
    }
}

#[test]
fn small_black_tail_hessians_retain_the_forward_scale() {
    let s = 1e-10;
    for (k, u) in [(1e-300, 5_f64), (1e-300, 40.), (1e300, 40.)] {
        let gap = k * (u * s).exp_m1();
        let f = k + gap;
        let d = Dual2::<2>::variable(gap, 0);
        let p = black76_with_difference(
            d + k,
            Dual2::from_value(k),
            d,
            Dual2::variable(s, 1),
            Dual2::one(),
            true,
        );
        // Log-domain gamma and volga stay meaningful even when φ(d1) underflows.
        let d1 = u + 0.5 * s;
        let log_pdf = -0.5 * (d1 * d1 + std::f64::consts::TAU.ln());
        let gamma = (log_pdf - f.ln() - s.ln()).exp();
        let volga = (log_pdf + f.ln() + (d1 * (d1 - s) / s).ln()).exp();
        for (got, want) in [(p.d2[0][0], gamma), (p.d2[1][1], volga)] {
            assert!((got - want).abs() <= 3e-12 * want, "{got:e} vs {want:e}");
        }
    }
}

#[test]
fn failed_optionlet_prices_leave_the_active_tape_unchanged() {
    let _guard = TapeScope::guard();
    let [f, k, shift, vol] =
        TapeScope::with_active(|t| [-0.02, 0.01, 0.01, 0.2].map(|x| t.input(x)));
    let model = OptionletModel::ShiftedLognormal { shift };
    let before = TapeScope::with_active(|t| t.len());
    assert_eq!(
        model.unit_price(f, k, 1., vol, true).unwrap_err(),
        OptionletError::InvalidInput,
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn zero_vol_black_scholes_delta_uses_forward_moneyness_and_carry() {
    type D = Dual2<2>;
    for (spot, strike, rate, div) in [
        (100.0, 105.0, 0.10, 0.02),
        (105.0, 100.0, -0.04, 0.07),
        (100.0, 100.0, 0.02, 0.02),
    ] {
        let t = D::variable(1.0, 0);
        let q = D::variable(div, 1);
        let carry = (-q * t).exp();
        let call = black_scholes_delta(
            D::from_value(spot),
            D::from_value(strike),
            D::zero(),
            t,
            D::from_value(rate),
            q,
            true,
        );
        let put = black_scholes_delta(
            D::from_value(spot),
            D::from_value(strike),
            D::zero(),
            t,
            D::from_value(rate),
            q,
            false,
        );
        let parity = call - put;
        assert!((parity.val - carry.val).abs() < 1e-15);
        for i in 0..2 {
            assert!((parity.d1[i] - carry.d1[i]).abs() < 1e-15);
            for j in 0..2 {
                assert!((parity.d2[i][j] - carry.d2[i][j]).abs() < 1e-15);
            }
        }
        let call_weight = if rate == div {
            0.5
        } else if rate > div {
            1.0
        } else {
            0.0
        };
        assert!((call.val - call_weight * carry.val).abs() < 1e-15);
        for is_call in [true, false] {
            let delta = black_scholes_delta(spot, strike, 0.0, 1.0, rate, div, is_call);
            let h = 1e-3;
            let fd = (black_scholes_price(spot + h, strike, 0.0, 1.0, rate, div, is_call)
                - black_scholes_price(spot - h, strike, 0.0, 1.0, rate, div, is_call))
                / (2.0 * h);
            assert!((delta - fd).abs() < 2e-11);
        }
    }
    assert_eq!(
        black_scholes_delta(100.0, 105.0, 0.0, 0.0, 0.1, 0.02, true),
        0.0
    );
    assert_eq!(
        black_scholes_delta(100.0, 100.0, 0.0, 0.0, 0.1, 0.02, false),
        -0.5
    );
}

#[test]
fn black_fixed_atm_zero_vol_right_jets_and_explicit_vega() {
    type D = Dual2<4>;
    for call in [true, false] {
        for t0 in [0.25_f64, 1.0, 2.0] {
            let f = D::variable(100.0, 2);
            let t = D::variable(t0, 1);
            let discount = D::variable(0.97, 3);
            let vol = D::variable(0.0, 0);
            let vega = discount * f * t.sqrt() / std::f64::consts::TAU.sqrt();
            let got = black76_price(f, f, vol, t, discount, call);
            assert_eq!(got.val, 0.0);
            assert!((got.d1[0] - vega.val).abs() < 2e-14);
            assert_eq!(got.d2[0][0], 0.0);
            for i in 1..4 {
                assert_eq!(got.d1[i], 0.0);
                assert!((got.d2[0][i] - vega.d1[i]).abs() < 2e-14);
                assert_eq!(got.d2[0][i], got.d2[i][0]);
            }
            let greeks = black76_greeks(f, f, vol, t, discount, call);
            assert!(greeks.2.val.is_nan()); // No ordinary deterministic spot gamma.
            assert!((greeks.3.val - vega.val).abs() < 2e-14);
            assert!((greeks.3.d2[0][0] + vega.val * t0 / 4.0).abs() < 2e-14);
            let first = black76_undiscounted(
                Dual::from_value(100.0),
                Dual::from_value(100.0),
                Dual::<1>::variable(0.0, 0),
                Dual::from_value(t0),
                call,
            );
            assert!((first.d[0] - vega.val / 0.97).abs() < 2e-14);
            for h in [1e-4, 1e-5] {
                let price = black76_price(100.0, 100.0, h, t0, 0.97, call);
                assert!((price / h - vega.val).abs() < 1e-7);
            }
        }
        for (f, t) in [(90.0, 1.0), (110.0, 1.0), (100.0, 0.0)] {
            let price = black76_undiscounted(
                D::from_value(f),
                D::from_value(100.0),
                D::variable(0.0, 0),
                D::from_value(t),
                call,
            );
            assert_eq!(price.d1[0], 0.0);
            assert_eq!(black76_greeks(f, 100.0, 0.0, t, 0.97, call).3, 0.0);
        }
    }
}

#[test]
fn black_zero_price_inverse_right_and_mixed_jets() {
    type D = Dual2<3>;
    for call in [true, false] {
        for t0 in [0.25_f64, 1.0, 4.0] {
            let f = D::variable(100.0, 2);
            let t = D::variable(t0, 1);
            let got = implied_black_vol(f, f, t, D::variable(0.0, 0), call).unwrap();
            let slope = std::f64::consts::TAU.sqrt() / (100.0 * t0.sqrt());
            assert_eq!(got.val, 0.0);
            assert!((got.d1[0] - slope).abs() < 1e-16);
            assert_eq!(got.d2[0][0], 0.0);
            assert!((got.d2[0][1] + slope / (2.0 * t0)).abs() < 1e-16);
            assert!((got.d2[0][2] + slope / 100.0).abs() < 1e-16);
            assert_eq!(implied_black_vol(100.0, 100.0, t0, 0.0, call).unwrap(), 0.0);
            let first = implied_black_vol(
                Dual::from_value(100.0),
                Dual::from_value(100.0),
                Dual::from_value(t0),
                Dual::<1>::variable(0.0, 0),
                call,
            )
            .unwrap();
            assert!((first.d[0] - slope).abs() < 1e-16);
            for price in [0.01, 0.1] {
                let u = price * slope;
                let expansion = u + t0 * u * u * u / 24.0;
                assert!(
                    (implied_black_vol(100.0, 100.0, t0, price, call).unwrap() - expansion).abs()
                        < 2e-15
                );
            }
        }
        assert!(implied_black_vol(100.0, 100.0, 0.0, 0.0, call).is_err());
    }
}

#[test]
fn bachelier_deterministic_kink_keeps_right_vega_jets() {
    type D = Dual2<2>;
    let c = D::from_value;
    let mut residual = 0.0_f64;
    for call in [true, false] {
        // vol == 0.0 at positive-time ATM retains the fixed-ATM right-volatility derivative
        // and marks delta/gamma NaN (matching bachelier_price and black76_greeks).
        let got = bachelier_greeks(100.0, 100.0, 0.0, 2.0, 0.97, call);
        assert!(got.1.is_nan() && got.2.is_nan());
        let vega = 0.97 * (2.0 / std::f64::consts::TAU).sqrt();
        residual = residual.max((got.3 - vega).abs());
        let got = bachelier_greeks(
            c(100.0),
            c(100.0),
            c(0.0),
            D::variable(2.0, 0),
            D::variable(0.97, 1),
            call,
        );
        assert!(got.1.val.is_nan() && got.2.val.is_nan());
        residual = residual.max((got.3.d1[0] - vega / 4.0).abs());
        residual = residual.max((got.3.d1[1] - vega / 0.97).abs());
        residual = residual.max((got.3.d2[0][0] + vega / 16.0).abs());
        residual = residual.max((got.3.d2[0][1] - vega / (4.0 * 0.97)).abs());
        let d = Dual::<1>::from_value;
        let first = bachelier_greeks(
            d(100.0),
            d(100.0),
            d(0.0),
            Dual::variable(2.0, 0),
            d(0.97),
            call,
        );
        assert!(first.1.val.is_nan() && first.2.val.is_nan());
        residual = residual.max((first.3.d[0] - vega / 4.0).abs());

        // Negative vol does NOT trigger the vol==0 ATM kink (consistent with bachelier_price
        // and black76_greeks): delta is intrinsic ATM (±0.5 * discount), gamma = 0, vega = 0.
        let neg = bachelier_greeks(100.0, 100.0, -0.1, 2.0, 0.97, call);
        assert_eq!(neg.0, 0.0);
        assert_eq!(neg.1, if call { 0.485 } else { -0.485 });
        assert_eq!(neg.2, 0.0);
        assert_eq!(neg.3, 0.0);

        for vol in [-0.1, 0.0] {
            for f in [90.0, 110.0] {
                let off = bachelier_greeks(f, 100.0, vol, 2.0, 0.97, call);
                assert_eq!(
                    off.1,
                    if call {
                        if f > 100.0 { 0.97 } else { 0.0 }
                    } else if f < 100.0 {
                        -0.97
                    } else {
                        0.0
                    }
                );
                assert_eq!(off.2, 0.0);
                assert_eq!(off.3, 0.0);
            }
        }
    }
    assert!(residual < 2e-16);
    println!("right-vega jet residual={residual:.17e}; ATM delta/gamma NaN");
}

#[test]
fn normal_sabr_exact_cev_chord_and_normal_boundary() {
    use ql_vol::sabr::normal_sabr_vol;
    for (f, k) in [(0.04, 0.04), (-0.04, -0.04), (-0.04, 0.01), (0.0, 0.0)] {
        let c = Dual2::<1>::from_value;
        let vol = normal_sabr_vol(
            c(f),
            c(k),
            c(1.0),
            Dual2::variable(0.01, 0),
            c(0.0),
            c(0.0),
            c(0.0),
        );
        assert!((vol.val - 0.01).abs() < 1e-17);
        assert!((vol.d1[0] - 1.0).abs() < 1e-15 && vol.d2[0][0].abs() < 1e-15);
    }
    let f = 0.06_f64;
    let k = 0.02_f64;
    for beta in [0.0, 0.5, 1.0 - 1e-12, 1.0] {
        let alpha = 0.01;
        let integral = if beta == 1.0 || beta == 1.0 - 1e-12 {
            (f / k).ln()
        } else {
            (f.powf(1.0 - beta) - k.powf(1.0 - beta)) / (1.0 - beta)
        };
        let value = normal_sabr_vol(f, k, 0.0, alpha, beta, -0.3, 0.0);
        assert!((value - alpha * (f - k) / integral).abs() < 2e-15);
    }
    for h in [-0.050000001, -0.049999999, 0.049999999, 0.050000001] {
        let f = 0.04 * (1.0 + h);
        let c = Dual2::<1>::from_value;
        let y = normal_sabr_vol(
            Dual2::variable(f, 0),
            c(0.04),
            c(0.0),
            c(0.01),
            c(0.5),
            c(-0.3),
            c(0.0),
        );
        assert!((y.val - 0.005 * (f.sqrt() + 0.2)).abs() < 1e-16);
        assert!((y.d1[0] - 0.0025 / f.sqrt()).abs() < 1e-14);
        assert!((y.d2[0][0] + 0.00125 / f.powf(1.5)).abs() < 2e-12);
    }
    for (z, value, slope, curvature) in [
        (
            -0.05,
            0.9928672519535103,
            0.13517608624231334,
            0.30438555333148437,
        ),
        (
            0.05,
            1.007853334330432,
            0.16398965041822122,
            0.271094341819971,
        ),
    ] {
        let c = Dual2::<1>::from_value;
        let y = normal_sabr_vol(
            Dual2::variable(z, 0),
            c(0.0),
            c(0.0),
            c(1.0),
            c(0.0),
            c(-0.3),
            c(1.0),
        );
        assert!((y.val - value).abs() < 3e-16);
        assert!((y.d1[0] - slope).abs() < 3e-16);
        assert!((y.d2[0][0] - curvature).abs() < 3e-16);
        for offset in [-1e-10, 1e-10] {
            let y = normal_sabr_vol(
                Dual2::variable(z + offset, 0),
                c(0.0),
                c(0.0),
                c(1.0),
                c(0.0),
                c(-0.3),
                c(1.0),
            );
            assert!((y.d2[0][0] - curvature).abs() < 1e-9);
        }
    }
    // The time correction at beta=0 must not depend on the rate level.
    let expected = 0.01 * (1.0 + (2.0 - 3.0 * 0.3_f64.powi(2)) * 0.2_f64.powi(2) * 1.3 / 24.0);
    assert!((normal_sabr_vol(-0.02, -0.02, 1.3, 0.01, 0.0, -0.3, 0.2) - expected).abs() < 1e-17);
}

#[test]
fn normal_sabr_wide_and_disparate_levels_preserve_the_cev_integral() {
    // At beta=1 the chord is the reciprocal logarithmic mean. At beta=1/2
    // it is the reciprocal arithmetic mean of the square roots.
    for (f, k) in [
        (1e-120_f64, 1.),
        (1., 1e-120),
        (1e-200, 1e200),
        (1e200, 1e-200),
    ] {
        for (beta, mean) in [
            (1., (f - k) / (f.ln() - k.ln())),
            (0.5, (f.sqrt() + k.sqrt()) * 0.5),
        ] {
            let v = try_normal_sabr_vol(f, k, 0., 0.2, beta, -0.3, 0.).unwrap();
            assert!((v / mean - 0.2).abs() < 5e-14);
        }
    }

    // Change the unit of F and K and, consistently, the CEV scale.
    let c = Dual2::<2>::from_value;
    for x in [1e-220_f64, 1., 1e240] {
        let v = try_normal_sabr_vol(
            Dual2::variable(x, 0),
            c(x),
            c(1.),
            Dual2::variable(0.2 * x.sqrt(), 1),
            c(0.5),
            c(-0.55),
            c(0.45),
        )
        .unwrap();
        for (a, e) in [
            (v.val / x, 0.20035609375),
            (v.d1[0], 0.17449373144531252),
            (v.d2[0][0] * x, 0.15982361719970702),
            (v.d2[0][1] * x.sqrt(), 0.2478666015625),
            (v.d2[1][1], -0.099375),
        ] {
            assert!((a - e).abs() < 5e-12, "{x:e}: {a} vs {e}");
        }
    }
}

#[test]
fn normal_sabr_low_alpha_retains_atm_mixed_risk() {
    // At beta=1 the second derivative in F and alpha has a regular
    // limit, although separate derivatives of the z/chi factor diverge.
    let c = Dual2::<3>::from_value;
    for a in [1e-18, 1e-105, 1e-170] {
        let v = normal_sabr_vol(
            Dual2::variable(1., 0),
            Dual2::variable(1., 1),
            c(1.),
            Dual2::variable(a, 2),
            c(1.),
            c(-0.35),
            c(0.4),
        );
        assert_close(v.d2[0][2], 0.5029916666666666, 2e-14, "F/alpha");
        assert_close(v.d2[1][2], 0.5078916666666666, 2e-14, "K/alpha");
        assert_close(v.d2[0][0] * a, 0.04400712111111112, 2e-14, "F/F");
    }
}

#[test]
fn normal_sabr_atm_zero_nu_mixed_hessian_is_smooth() {
    use ql_vol::sabr::normal_sabr_vol;
    // 140-digit CEV-integral oracle at F=K=.04, alpha=.01, nu=0.
    let expected_gradient = [0.01250126953125, 0.01250126953125, 0.1999390625, -4.875e-6];
    let expected_hessian = [
        [-0.156297607421875, 0.0, 1.250380859375, 0.149984765625],
        [0.0, -0.156297607421875, 1.250380859375, -0.149984765625],
        [1.250380859375, 1.250380859375, -0.0121875, -0.000975],
        [
            0.149984765625,
            -0.149984765625,
            -0.000975,
            0.00037483333333333336,
        ],
    ];
    let c = Dual2::<4>::from_value;
    let out = normal_sabr_vol(
        Dual2::variable(0.04, 0),
        Dual2::variable(0.04, 1),
        c(1.3),
        Dual2::variable(0.01, 2),
        c(0.5),
        c(-0.3),
        Dual2::variable(0.0, 3),
    );
    let mut residual = (out.val - 0.001999796875).abs();
    for i in 0..4 {
        residual = residual.max((out.d1[i] - expected_gradient[i]).abs());
        for j in 0..4 {
            residual = residual.max((out.d2[i][j] - expected_hessian[i][j]).abs());
        }
    }
    assert!(residual < 2e-14, "SABR residual={residual:e}");
    for shift in [-1e-10, 0.0, 1e-10] {
        for nu in [0.0, 1e-12] {
            let near = normal_sabr_vol(
                Dual2::variable(0.04 + shift, 0),
                Dual2::variable(0.04, 1),
                c(1.3),
                Dual2::variable(0.01, 2),
                c(0.5),
                c(-0.3),
                Dual2::variable(nu, 3),
            );
            assert!(near.all_lanes_finite());
            for i in 0..4 {
                for j in 0..4 {
                    assert!((near.d2[i][j] - out.d2[i][j]).abs() < 2e-7);
                }
            }
        }
    }
    TapeScope::start_recording();
    let f = TapeScope::with_active(|t| t.input(0.04));
    let a = TapeScope::with_active(|t| t.input(0.01));
    let n = TapeScope::with_active(|t| t.input(0.0));
    let y = normal_sabr_vol(
        f,
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.3),
        a,
        TapeVar::from_f64(0.5),
        TapeVar::from_f64(-0.3),
        n,
    );
    let g = TapeScope::gradient_from(y);
    for (x, expected) in [
        (f, expected_gradient[0]),
        (a, expected_gradient[2]),
        (n, expected_gradient[3]),
    ] {
        assert!((g.gradient(x) - expected).abs() < 1e-14);
    }
    TapeScope::stop_recording();
    println!("normal SABR ATM maximum jet residual={residual:e}");
}

#[test]
fn free_boundary_sabr_density_uses_exact_strike_jet() {
    type D = Dual<1>;
    let quote = |alpha: f64| {
        evaluate_free_boundary_sabr(
            &FreeBoundarySabrParams {
                forward: 0.04,
                expiry: 1.0,
                alpha,
                beta: 0.5,
                rho: -0.3,
                nu: 0.4,
            },
            0.045,
            0.97,
        )
    };
    let scalar = quote(0.01);
    let h = 1e-5;
    let fd =
        (quote(0.01 + h).risk_neutral_density - quote(0.01 - h).risk_neutral_density) / (2.0 * h);
    let dual = evaluate_free_boundary_sabr(
        &FreeBoundarySabrParams {
            forward: D::from_value(0.04),
            expiry: D::from_value(1.0),
            alpha: D::variable(0.01, 0),
            beta: D::from_value(0.5),
            rho: D::from_value(-0.3),
            nu: D::from_value(0.4),
        },
        D::from_value(0.045),
        D::from_value(0.97),
    );
    assert!(
        (dual.risk_neutral_density.val - scalar.risk_neutral_density).abs() < 1e-15,
        "{} vs {}",
        dual.risk_neutral_density.val,
        scalar.risk_neutral_density
    );
    assert!((dual.risk_neutral_density.d[0] - fd).abs() < 2e-6 * (1.0 + fd.abs()));
}

#[test]
fn free_boundary_sabr_keeps_out_of_the_money_puts_and_deltas() {
    let c = Dual2::<1>::from_value;
    let p = FreeBoundarySabrParams {
        forward: c(100.),
        expiry: c(1.),
        alpha: c(5.),
        beta: c(0.),
        rho: c(0.),
        nu: c(0.),
    };
    // At beta=nu=0 both tails reduce to the same Bachelier premium.
    for (strike, is_call) in [(50., false), (150., true)] {
        let r = evaluate_free_boundary_sabr(&p, Dual2::variable(strike, 0), c(1.));
        let otm = if is_call { r.call_price } else { r.put_price };
        assert!((otm.val / 3.737_280_127_294_664e-24 - 1.).abs() < 5e-14);
        assert!((otm.d1[0].abs() / 7.619_853_024_160_527e-24 - 1.).abs() < 5e-14);
        assert!((otm.d2[0][0] / r.risk_neutral_density.val - 1.).abs() < 5e-14);
    }
}

#[test]
fn bartlett_sabr_scales_normal_put_call_tails_before_rounding() {
    use ql_vol::normal_sabr::*;
    let g = try_evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(
        &HaganBartlettNormalSabrGreeksSpec {
            forward_rate_f: 0.,
            strike_rate_k: 39.,
            sabr_alpha: 1.,
            sabr_beta: 0.,
            sabr_rho: 0.,
            sabr_nu: 0.,
            option_expiry_t: 1.,
            ois_discount_factor_df: 1e100,
        },
    )
    .unwrap();
    for (actual, expected) in [
        (g.bachelier_call_option_price, 1.370_795_690_407_386e-234),
        (g.bachelier_flat_smile_delta, 5.353_119_112_150_945_5e-233),
        (g.bachelier_normal_vega, 2.089_087_249_429_276e-231),
    ] {
        assert!((actual / expected - 1.).abs() < 5e-13);
    }
}

#[test]
fn bartlett_analytic_delta_and_alpha_partial_retain_report_jets() {
    use ql_vol::normal_sabr::*;
    type D = Dual2<2>;
    let c = D::from_value;
    let s = HaganBartlettNormalSabrGreeksSpec {
        forward_rate_f: D::variable(0.04, 0),
        strike_rate_k: c(0.015),
        sabr_alpha: D::variable(0.08, 1),
        sabr_beta: c(0.55),
        sabr_rho: c(-0.8),
        sabr_nu: c(0.9),
        option_expiry_t: c(2.0),
        ois_discount_factor_df: c(0.96),
    };
    let r = evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(&s);
    assert!((r.bachelier_call_option_price.d1[0] - r.classic_hagan_sabr_delta.val).abs() < 2e-13);
    for i in 0..2 {
        assert!(
            (r.bachelier_call_option_price.d2[0][i] - r.classic_hagan_sabr_delta.d1[i]).abs()
                < 3e-11
        );
    }
    let alpha_delta = r.bartlett_vanna_volga_delta_correction
        / (s.sabr_rho * s.sabr_nu / s.forward_rate_f.pow(s.sabr_beta));
    assert!((r.bachelier_call_option_price.d1[1] - alpha_delta.val).abs() < 1e-13);
    for i in 0..2 {
        assert!((r.bachelier_call_option_price.d2[1][i] - alpha_delta.d1[i]).abs() < 3e-11);
    }
}

#[test]
fn essvi_moving_expiry_weight_retains_second_jet() {
    use ql_vol::surface::{AdEssviSlice, AdEssviSurface};
    type D = Dual2<1>;
    let c = D::from_value;
    let t0 = D::variable(1.0, 0);
    let lower = AdEssviSlice {
        forward: c(100.0),
        expiry: t0,
        theta: c(0.03),
        rho: c(-0.2),
        psi: c(0.05),
    };
    let upper = AdEssviSlice {
        forward: c(100.0),
        expiry: c(3.0),
        theta: c(0.10),
        rho: c(-0.2),
        psi: c(0.12),
    };
    let surface = AdEssviSurface::try_new(vec![lower, upper]).unwrap();
    let got = surface.total_variance(2.0, c(100.0));
    let w = (c(2.0) - t0) / (c(3.0) - t0);
    let expected = lower.theta * (c(1.0) - w) + upper.theta * w;
    assert!((got.val - expected.val).abs() < 1e-15);
    assert!((got.d1[0] - expected.d1[0]).abs() < 1e-15);
    assert!((got.d2[0][0] - expected.d2[0][0]).abs() < 1e-15);
}

#[test]
fn regularized_sabr_chord_has_no_displaced_atm_pole() {
    type D = Dual2<1>;
    let c = D::from_value;
    let p = FreeBoundarySabrParams {
        forward: c(0.04),
        expiry: c(1.0),
        alpha: c(0.01),
        beta: c(0.5),
        rho: c(-0.3),
        nu: c(0.4),
    };
    for offset in [-2.0, -1.0, 0.0, 1.0, 2.0] {
        let strike = D::variable(0.04 + offset * 2e-13, 0);
        let r = evaluate_free_boundary_sabr(&p, strike, c(0.97));
        assert!(r.call_price.all_lanes_finite() && r.risk_neutral_density.all_lanes_finite());
        assert!(
            (r.call_price.d2[0][0] / 0.97 - r.risk_neutral_density.val).abs() < 2e-10,
            "{r:?}"
        );
    }
}

#[test]
fn heston_cumulants_zero_kappa_match_finite_riccati_polynomials() {
    use ql_vol::normal_sabr::try_heston_log_return_cumulants;
    type D = Dual2<1>;
    let c = D::from_value;
    let sigma = D::variable(0.3, 0);
    let t = c(1.4);
    let v = c(0.04);
    let q = sigma * sigma;
    let got = try_heston_log_return_cumulants(v, c(0.0), c(0.06), sigma, c(0.0), t).unwrap();
    let expected = [
        -v * t * 0.5,
        v * (t + q * t.powf(3.0) / 12.0),
        -v * (q * t.powf(3.0) * 0.5 + q * q * t.powf(5.0) / 40.0),
        v * (q * t.powf(3.0)
            + q * q * t.powf(5.0) * 0.3
            + q * q * q * t.powf(7.0) * (17.0 / 1680.0)),
    ];
    for (a, b) in got.into_iter().zip(expected) {
        assert!((a.val - b.val).abs() < 3e-13, "{a:?} vs {b:?}");
        assert!((a.d1[0] - b.d1[0]).abs() < 3e-12, "{a:?} vs {b:?}");
        assert!((a.d2[0][0] - b.d2[0][0]).abs() < 3e-11, "{a:?} vs {b:?}");
    }
}

#[test]
fn integrated_decay_square_c2_joins_and_accuracy() {
    let c = Dual2::<1>::from_value;
    // At ATM with v0=theta=t=1, rho=0 and eta=2, conditional vol = exp(-H).
    for (center, reference) in [
        (
            -1.0_f64,
            [0.7579643925472347, -0.6785992643708558, 0.7221665994346672],
        ),
        (0.0, [1.0 / 3.0, -0.25, 7.0 / 30.0]),
        (
            1.0,
            [
                0.1680912407245783,
                -0.10469732128000685,
                0.08472479920223053,
            ],
        ),
    ] {
        let mut previous: Option<[f64; 3]> = None;
        for x in [center.next_down(), center, center.next_up()] {
            let s = GatheralLsvGyongyLeverageSpec {
                forward: c(100.0),
                strike: c(100.0),
                expiry: c(1.0),
                svi_a: c(0.04),
                svi_b: c(0.0),
                svi_rho: c(0.0),
                svi_m: c(0.0),
                svi_sigma: c(0.2),
                dw_dt_atm: c(0.04),
                heston_v0: c(1.0),
                heston_theta: c(1.0),
                heston_kappa: Dual2::variable(x, 0),
                heston_eta: c(2.0),
                heston_rho: c(0.0),
            };
            let h = -evaluate_gatheral_gyongy_lsv_leverage(&s)
                .conditional_stochastic_vol
                .ln();
            let jet = [h.val, h.d1[0], h.d2[0][0]];
            for i in 0..3 {
                assert!((jet[i] - reference[i]).abs() < 1e-14, "x={x}, jet={jet:?}");
                if let Some(other) = previous {
                    assert!((jet[i] - other[i]).abs() < 1e-14, "C2 join at {center}");
                }
            }
            previous = Some(jet);
        }
    }
}

#[test]
fn heston_log_return_cumulants_reference_jets_c2_joins_and_domain() {
    use ql_ad::{Dual, Dual2, Real};
    use ql_vol::normal_sabr::try_heston_log_return_cumulants;

    fn cumulants<T: Real>(a: [T; 6]) -> Result<[T; 4], &'static str> {
        try_heston_log_return_cumulants(a[0], a[1], a[2], a[3], a[4], a[5])
    }

    // 200-digit Riccati references: each triple is value, d/dkappa, d2/dkappa2.
    for (k, expected) in [
        (
            0.0,
            [
                [-0.02, -0.004999999999999999, 0.0033333333333333327],
                [0.0433, 0.009312499999999998, -0.006516666666666665],
                [-0.0113931, 0.0029112, -0.001081189285714286],
                [
                    0.006696430071428571,
                    -0.003987084174107143,
                    0.0031042761428571428,
                ],
            ],
        ),
        (
            1.0,
            [
                [
                    -0.023678794411714423,
                    -0.002642411176571153,
                    0.0016060279414278837,
                ],
                [
                    0.050044695990489434,
                    0.004744765561768447,
                    -0.003072168515352136,
                ],
                [
                    -0.008946046598785527,
                    0.0020470469597230244,
                    -0.0006911897956366807,
                ],
                [
                    0.0038783572224669236,
                    -0.0019456948329849635,
                    0.001288132023113552,
                ],
            ],
        ),
        (
            2.0,
            [
                [
                    -0.025676676416183063,
                    -0.0014849853757254046,
                    0.0008083089595423412,
                ],
                [
                    0.053566097576407734,
                    0.0025567300877644967,
                    -0.0015038993577982391,
                ],
                [
                    -0.007203231790463329,
                    0.0014753896595329841,
                    -0.0004691397199168219,
                ],
                [
                    0.002436481165881246,
                    -0.0010503267103593697,
                    0.0006040314692556108,
                ],
            ],
        ),
        (
            512.0,
            [
                [
                    -0.02998046875,
                    -3.8146972656249994e-08,
                    1.4901161193847654e-10,
                ],
                [
                    0.05997847498003393,
                    4.212047533656004e-08,
                    -1.6484348464018691e-10,
                ],
                [
                    -5.264322693170371e-05,
                    1.0264045167342773e-07,
                    -4.0024130178189863e-10,
                ],
                [
                    1.2321939120441078e-07,
                    -4.805885965444736e-10,
                    2.8116248284457768e-12,
                ],
            ],
        ),
    ] {
        let args = [0.04, k, 0.06, 0.3, -0.5, 1.0];
        let mut seeded = args.map(Dual2::<1>::from_value);
        seeded[1] = Dual2::variable(k, 0);
        let center_jet = cumulants(seeded).unwrap();
        let primal = cumulants(args).unwrap();
        for i in 0..4 {
            assert_eq!(center_jet[i].val.to_bits(), primal[i].to_bits());
            for (a, b) in [
                center_jet[i].val,
                center_jet[i].d1[0],
                center_jet[i].d2[0][0],
            ]
            .into_iter()
            .zip(expected[i])
            {
                assert!((a - b).abs() < 1e-15, "k={k}, cumulant={i}: {a} != {b}");
            }
        }
        // C2 switch-point join & curved-seed chain rule at x = kappa * t in {0, 1, 2, 512}.
        for x in [k.next_down().max(0.0), k, k.next_up().min(512.0)] {
            let mut a0 = args;
            a0[1] = x;
            let v0 = cumulants(a0).unwrap();
            let mut a1 = a0.map(Dual::<4>::from_value);
            a1[1] = Dual::variable(x, 2);
            let v1 = cumulants(a1).unwrap();
            let mut a2 = a0.map(Dual2::<2>::from_value);
            a2[1] = Dual2 {
                val: x,
                d1: [2.0, -3.0],
                d2: [[4.0, -5.0], [-5.0, 6.0]],
            };
            let v2 = cumulants(a2).unwrap();
            let mut a_curv = a0.map(Dual2::<1>::from_value);
            a_curv[1] = Dual2 {
                val: x,
                d1: [0.0],
                d2: [[2.0]],
            };
            let v_curv = cumulants(a_curv).unwrap();
            for i in 0..4 {
                assert_eq!(v0[i].to_bits(), v1[i].val.to_bits());
                assert_eq!(v0[i].to_bits(), v2[i].val.to_bits());
                assert!(
                    (v0[i] - center_jet[i].val).abs() < 5e-15,
                    "x={x}, cumulant={i}"
                );
                assert!((v1[i].d[2] - center_jet[i].d1[0]).abs() < 5e-15);
                assert!((v2[i].d1[0] - 2.0 * center_jet[i].d1[0]).abs() < 1e-14);
                assert!(
                    (v2[i].d2[0][1] + 5.0 * center_jet[i].d1[0] + 6.0 * center_jet[i].d2[0][0])
                        .abs()
                        < 5e-14
                );
                assert!((v_curv[i].d2[0][0] - 2.0 * center_jet[i].d1[0]).abs() < 1e-14);
            }
        }
    }
    let valid = [0.04, 1.0, 0.06, 0.3, -0.5, 1.0];
    for i in 0..6 {
        for invalid in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut args = valid;
            args[i] = invalid;
            assert!(cumulants(args).is_err());
            let mut args = valid.map(Dual2::<1>::from_value);
            args[i].d2[0][0] = invalid;
            assert!(cumulants(args).is_err());
        }
        let mut args = valid;
        args[i] = -2.0;
        assert!(cumulants(args).is_err());
    }
    assert!(cumulants([0.04, 512.0_f64.next_up(), 0.06, 0.3, 0.0, 1.0]).is_err());
    assert!(cumulants([f64::MAX, 0.0, 0.0, 1.0, 1.0, 2.0]).is_err());
    assert_eq!(
        cumulants([0.04, 1.0, 0.06, 0.3, -0.5, 0.0]).unwrap(),
        [0.0; 4]
    );
    // Multiplying v*t before applying the decay would spuriously overflow.
    assert!(cumulants([2.0, 512.0 / 1e308, 0.0, 0.0, 0.0, 1e308]).is_ok());
}

#[test]
fn heston_log_return_cumulants_forward_reverse_mixed_jets() {
    use ql_ad::{Dual, Dual2, Real, TapeScope};
    use ql_vol::normal_sabr::try_heston_log_return_cumulants;

    fn cumulants<T: Real>(a: [T; 6]) -> Result<[T; 4], &'static str> {
        try_heston_log_return_cumulants(a[0], a[1], a[2], a[3], a[4], a[5])
    }

    for k in [0.0, 1.35, 4.0] {
        let args = [0.04, k, 0.06, 0.3, -0.5, 1.4];
        let primal = cumulants(args).unwrap();
        let dual = cumulants(std::array::from_fn(|i| Dual::<6>::variable(args[i], i))).unwrap();
        let second = cumulants(std::array::from_fn(|i| Dual2::<6>::variable(args[i], i))).unwrap();
        for hessian in [false, true] {
            let guard = if hessian {
                TapeScope::guard_with_hessian()
            } else {
                TapeScope::guard()
            };
            let vars = TapeScope::with_active(|tape| args.map(|v| tape.input(v)));
            let reverse = cumulants(vars).unwrap();
            let tape = guard.stop().unwrap();
            for i in 0..4 {
                assert_eq!(primal[i].to_bits(), dual[i].val.to_bits());
                assert_eq!(primal[i].to_bits(), second[i].val.to_bits());
                assert_eq!(primal[i].to_bits(), reverse[i].val.to_bits());
                let grad = tape.gradient_from(reverse[i]);
                for j in 0..6 {
                    assert!((dual[i].d[j] - second[i].d1[j]).abs() < 1e-14);
                    assert!((grad.gradient(vars[j]) - second[i].d1[j]).abs() < 1e-14);
                }
                if hessian {
                    let (_, _, h) = tape.value_grad_and_hessian(&reverse[i], &vars);
                    for (a, row) in h.iter().enumerate() {
                        for (b, &entry) in row.iter().enumerate() {
                            assert!((entry - second[i].d2[a][b]).abs() < 2e-14);
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn calibrated_smiles_recover_nested_model_risk_at_and_between_quotes() {
    type J = Jet1<Dual2<1>>;
    let c = J::from_f64;
    let x = J::variable(Dual2::variable(0., 0));
    // Opposite errors at one strike produce a nonzero least-squares
    // residual without changing the model that minimizes the loss.
    for least_squares in [false, true] {
        let inputs = |strikes: &[f64], model: &dyn Fn(J) -> J| {
            let mut rows: Vec<_> = strikes.iter().map(|&k| (k, model(c(k)))).collect();
            if least_squares {
                let (k, v) = rows[1];
                rows[1].1 -= c(0.001);
                rows.push((k, v + 0.001));
            }
            rows.into_iter()
                .map(|(strike, v)| {
                    (
                        SmileStrikeQuote {
                            strike,
                            market_vol: v.val(),
                            weight: 1.,
                        },
                        v,
                    )
                })
                .unzip::<_, _, Vec<_>, Vec<_>>()
        };

        let sabr = AdSabrSmile::new(c(100.), c(1.), c(0.85), c(0.7), c(-0.25), c(0.45) + x);
        let (quotes, q_sabr) = inputs(&[85., 100., 118.], &|k| sabr.vol(k));
        let fit_sabr =
            CalibratedSabrSmile::calibrate(100., 1., 0.7, (0.85, -0.25, 0.45), &quotes).unwrap();

        let svi = AdSviSmile::new(
            c(100.),
            c(1.),
            c(0.02) + x,
            c(0.12),
            c(-0.35),
            c(0.05),
            c(0.25),
        );
        let (quotes, q_svi) = inputs(&[70., 85., 100., 118., 140.], &|k| svi.vol(k));
        let fit_svi =
            CalibratedSviSmile::calibrate(100., 1., (0.02, 0.12, -0.35, 0.05, 0.25), &quotes)
                .unwrap();
        for rmse in [fit_sabr.rmse, fit_svi.rmse] {
            assert_eq!(rmse > 1e-5, least_squares);
        }
        for k in [c(92.), c(85.) + x * 3.] {
            for (fit, target) in [
                (fit_sabr.implied_vol_ad(k, &q_sabr), sabr.vol(k)),
                (fit_svi.implied_vol_ad(k, &q_svi), svi.vol(k)),
            ] {
                let (actual, expected) = (fit.dv.d2[0][0], target.dv.d2[0][0]);
                assert!(
                    (actual - expected).abs() < 1e-8 * (1. + expected.abs()),
                    "{fit:?} vs {target:?}"
                );
            }
        }
    }
}

#[test]
fn calibrated_sabr_and_svi_second_order_quote_ift_matches_central_fd() {
    use ql_ad::{Dual2, Real, TapeScope};
    use ql_vol::{CalibratedSabrSmile, CalibratedSviSmile, SmileStrikeQuote};

    // Exact 3-point SABR smile
    let sabr_quotes = [
        SmileStrikeQuote {
            strike: 85.0,
            market_vol: 0.27,
            weight: 1.0,
        },
        SmileStrikeQuote {
            strike: 100.0,
            market_vol: 0.23,
            weight: 1.0,
        },
        SmileStrikeQuote {
            strike: 118.0,
            market_vol: 0.22,
            weight: 1.0,
        },
    ];
    let sabr = CalibratedSabrSmile::calibrate(
        100.0,
        1.0,
        0.7,
        (0.23 * 100.0_f64.powf(0.3), -0.3, 0.5),
        &sabr_quotes,
    )
    .unwrap();
    assert!(sabr.rmse < 1e-11);

    // Quote length mismatch must panic (no silent truncation).
    assert!(std::panic::catch_unwind(|| { sabr.implied_vol_ad(92.0, &[0.27, 0.23]) }).is_err());

    let q_d2: [Dual2<3>; 3] =
        std::array::from_fn(|i| Dual2::<3>::variable(sabr_quotes[i].market_vol, i));
    // Pillar K = 85: sigma(85; theta*(q)) == q_0 identically -> d1 = [1, 0, 0], d2 == 0.
    let v_pillar = sabr.implied_vol_ad(Dual2::from_value(85.0), &q_d2);
    assert!((v_pillar.val - 0.27).abs() < 1e-11);
    assert!((v_pillar.d1[0] - 1.0).abs() < 1e-10);
    assert!(v_pillar.d1[1].abs() < 1e-10 && v_pillar.d1[2].abs() < 1e-10);
    for (i, row) in v_pillar.d2.iter().enumerate() {
        for (j, &entry) in row.iter().enumerate() {
            assert!(entry.abs() < 1e-11, "pillar d2[{i}][{j}] = {entry}");
        }
    }

    // Off-pillar K = 92: Dual2 and 2nd-order TapeVar must match central FD (d2[1][1] ~ 2.507258).
    let v_off = sabr.implied_vol_ad(Dual2::from_value(92.0), &q_d2);
    let recal_sabr = |dq: [f64; 3]| -> f64 {
        let mut qs = sabr_quotes;
        for i in 0..3 {
            qs[i].market_vol += dq[i];
        }
        CalibratedSabrSmile::calibrate(
            100.0,
            1.0,
            0.7,
            (sabr.smile.alpha, sabr.smile.rho, sabr.smile.nu),
            &qs,
        )
        .unwrap()
        .smile
        .vol(92.0)
    };
    let h = 1e-4;
    let f0 = recal_sabr([0.0; 3]);
    for i in 0..3 {
        let mut ep = [0.0; 3];
        let mut em = [0.0; 3];
        ep[i] = h;
        em[i] = -h;
        let fp = recal_sabr(ep);
        let fm = recal_sabr(em);
        let fd_d1 = (fp - fm) / (2.0 * h);
        let fd_d2 = (fp - 2.0 * f0 + fm) / (h * h);
        assert!(
            (v_off.d1[i] - fd_d1).abs() < 1e-6,
            "SABR d1[{i}]: ad={} fd={}",
            v_off.d1[i],
            fd_d1
        );
        assert!(
            (v_off.d2[i][i] - fd_d2).abs() < 1e-4 * fd_d2.abs().max(1.0),
            "SABR d2[{i}][{i}]: ad={} fd={}",
            v_off.d2[i][i],
            fd_d2
        );
    }
    assert!((v_off.d2[1][1] - 2.507_258).abs() < 1e-3);

    // 2nd-order TapeVar must match Dual2 full 3x3 Hessian to machine precision.
    let guard = TapeScope::guard_with_hessian();
    let q_tv = TapeScope::with_active(|t| {
        [
            t.input(sabr_quotes[0].market_vol),
            t.input(sabr_quotes[1].market_vol),
            t.input(sabr_quotes[2].market_vol),
        ]
    });
    let out_tv = sabr.implied_vol_ad(ql_ad::TapeVar::from_f64(92.0), &q_tv);
    let tape = guard.stop().unwrap();
    let (val_tv, grad_tv, hess_tv) = tape.value_grad_and_hessian(&out_tv, &q_tv);
    assert!((val_tv - v_off.val).abs() < 1e-14);
    for i in 0..3 {
        assert!((grad_tv[i] - v_off.d1[i]).abs() < 1e-12);
        for j in 0..3 {
            assert!(
                (hess_tv[i][j] - v_off.d2[i][j]).abs() < 1e-10,
                "SABR TapeVar hess[{i}][{j}]={} vs Dual2={}",
                hess_tv[i][j],
                v_off.d2[i][j]
            );
        }
    }

    // CalibratedSviSmile: 5-quote exact calibration, Dual2 + 2nd-order TapeVar vs central FD.
    let svi_ref = ql_vol::AdSviSmile::new(100.0, 1.0, 0.02, 0.12, -0.35, 0.05, 0.25);
    let svi_strikes = [70.0, 85.0, 100.0, 118.0, 140.0];
    let svi_quotes: [SmileStrikeQuote; 5] = svi_strikes.map(|strike| SmileStrikeQuote {
        strike,
        market_vol: svi_ref.vol(strike),
        weight: 1.0,
    });
    let svi =
        CalibratedSviSmile::calibrate(100.0, 1.0, (0.025, 0.10, -0.25, 0.02, 0.20), &svi_quotes)
            .unwrap();
    assert!(svi.rmse < 1e-12);
    let sq_d2: [Dual2<5>; 5] =
        std::array::from_fn(|i| Dual2::<5>::variable(svi_quotes[i].market_vol, i));
    let svi_pillar = svi.implied_vol_ad(Dual2::from_value(85.0), &sq_d2);
    for (i, row) in svi_pillar.d2.iter().enumerate() {
        for (j, &entry) in row.iter().enumerate() {
            assert!(entry.abs() < 1e-8, "SVI pillar d2[{i}][{j}] = {entry}");
        }
    }
    let svi_off = svi.implied_vol_ad(Dual2::from_value(92.0), &sq_d2);
    let recal_svi = |dq: [f64; 5]| -> f64 {
        let mut qs = svi_quotes;
        for i in 0..5 {
            qs[i].market_vol += dq[i];
        }
        CalibratedSviSmile::calibrate(
            100.0,
            1.0,
            (
                svi.smile.a,
                svi.smile.b,
                svi.smile.rho,
                svi.smile.m,
                svi.smile.sigma,
            ),
            &qs,
        )
        .unwrap()
        .smile
        .vol(92.0)
    };
    let hs = 1e-5;
    let s0 = recal_svi([0.0; 5]);
    for i in 0..5 {
        let mut ep = [0.0; 5];
        let mut em = [0.0; 5];
        ep[i] = hs;
        em[i] = -hs;
        let fp = recal_svi(ep);
        let fm = recal_svi(em);
        let fd_d1 = (fp - fm) / (2.0 * hs);
        let fd_d2 = (fp - 2.0 * s0 + fm) / (hs * hs);
        assert!(
            (svi_off.d1[i] - fd_d1).abs() < 1e-6,
            "SVI d1[{i}]: ad={} fd={}",
            svi_off.d1[i],
            fd_d1
        );
        assert!(
            (svi_off.d2[i][i] - fd_d2).abs() < 1e-3 * fd_d2.abs().max(1.0),
            "SVI d2[{i}][{i}]: ad={} fd={}",
            svi_off.d2[i][i],
            fd_d2
        );
    }
    let guard_svi = TapeScope::guard_with_hessian();
    let sq_tv = TapeScope::with_active(|t| {
        std::array::from_fn::<_, 5, _>(|i| t.input(svi_quotes[i].market_vol))
    });
    let svi_tv = svi.implied_vol_ad(ql_ad::TapeVar::from_f64(92.0), &sq_tv);
    let tape_svi = guard_svi.stop().unwrap();
    let (_, _, hess_svi) = tape_svi.value_grad_and_hessian(&svi_tv, &sq_tv);
    for i in 0..5 {
        for j in 0..5 {
            assert!(
                (hess_svi[i][j] - svi_off.d2[i][j]).abs() < 1e-7 * svi_off.d2[i][j].abs().max(1.0),
                "SVI TapeVar hess[{i}][{j}]={} vs Dual2={}",
                hess_svi[i][j],
                svi_off.d2[i][j]
            );
        }
    }
}

#[test]
fn try_normal_sabr_vol_and_unclamped_bartlett_greeks_negative_fx_ad_and_rollback() {
    use ql_ad::{Dual2, Real, TapeScope, TapeVar};
    use ql_vol::VolError;
    use ql_vol::normal_sabr::{
        HaganBartlettNormalSabrGreeksSpec,
        evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks,
        try_evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks,
    };
    use ql_vol::sabr::{normal_sabr_vol, try_normal_sabr_vol};

    // 1. try_normal_sabr_vol valid parity (positive, negative beta=0, sub-unity FX)
    let v_neg = try_normal_sabr_vol(-0.005, -0.002, 2.0, 0.0065, 0.0, -0.25, 0.45).unwrap();
    let v_neg_legacy = normal_sabr_vol(-0.005, -0.002, 2.0, 0.0065, 0.0, -0.25, 0.45);
    assert!((v_neg - v_neg_legacy).abs() < 1e-15 && v_neg > 0.0);

    let v_fx = try_normal_sabr_vol(0.65, 0.62, 1.5, 0.09, 0.5, -0.35, 0.40).unwrap();
    let v_fx_legacy = normal_sabr_vol(0.65, 0.62, 1.5, 0.09, 0.5, -0.35, 0.40);
    assert!((v_fx - v_fx_legacy).abs() < 1e-15 && v_fx > 0.0);

    // 2. try_normal_sabr_vol invalid rejections
    assert_eq!(
        try_normal_sabr_vol(0.03, 0.03, 1.0, 0.0, 0.5, 0.0, 0.3),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        try_normal_sabr_vol(0.03, 0.03, 1.0, -0.01, 0.5, 0.0, 0.3),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        try_normal_sabr_vol(0.03, 0.03, 1.0, 0.02, 0.5, 0.0, -0.1),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        try_normal_sabr_vol(0.03, 0.03, 1.0, 0.02, 0.5, 1.0, 0.3),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        try_normal_sabr_vol(0.03, 0.03, 1.0, 0.02, 0.5, -1.0, 0.3),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        try_normal_sabr_vol(0.03, 0.03, -0.1, 0.02, 0.5, 0.0, 0.3),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        try_normal_sabr_vol(-0.005, 0.01, 1.0, 0.02, 0.5, 0.0, 0.3),
        Err(VolError::InvalidInput)
    );
    assert_eq!(
        try_normal_sabr_vol(
            Dual2 {
                val: 0.03,
                d1: [f64::NAN],
                d2: [[0.0]]
            },
            Dual2::from_value(0.03),
            Dual2::from_value(1.0),
            Dual2::from_value(0.02),
            Dual2::from_value(0.5),
            Dual2::from_value(0.0),
            Dual2::from_value(0.3),
        ),
        Err(VolError::InvalidInput)
    );

    // 3. Unclamped Bartlett Normal SABR Greeks for negative rates (F = -0.005, beta = 0)
    //    and zero-midpoint (F = -0.005, K = +0.005, beta = 0)
    for strike_k in [-0.002, 0.005] {
        type D2 = Dual2<2>;
        let c = D2::from_value;
        let spec_neg = HaganBartlettNormalSabrGreeksSpec {
            forward_rate_f: D2::variable(-0.005, 0),
            strike_rate_k: c(strike_k),
            sabr_alpha: D2::variable(0.0065, 1),
            sabr_beta: c(0.0),
            sabr_rho: c(-0.30),
            sabr_nu: c(0.45),
            option_expiry_t: c(2.0),
            ois_discount_factor_df: c(0.98),
        };
        let rep = try_evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(&spec_neg)
            .expect("negative-rate beta=0 Bartlett Greeks must succeed");
        let vol_ref = try_normal_sabr_vol(-0.005, strike_k, 2.0, 0.0065, 0.0, -0.30, 0.45).unwrap();
        assert!((rep.hagan_normal_implied_volatility.val - vol_ref).abs() < 1e-14);
        assert!(
            (rep.bachelier_call_option_price.d1[0] - rep.classic_hagan_sabr_delta.val).abs()
                < 1e-13
        );
        for i in 0..2 {
            assert!(
                (rep.bachelier_call_option_price.d2[0][i] - rep.classic_hagan_sabr_delta.d1[i])
                    .abs()
                    < 1e-11
            );
        }
        let dcall_dalpha =
            rep.bartlett_vanna_volga_delta_correction / (spec_neg.sabr_rho * spec_neg.sabr_nu);
        assert!((rep.bachelier_call_option_price.d1[1] - dcall_dalpha.val).abs() < 1e-13);

        // ArenaTape parity on negative rates
        let guard = TapeScope::guard_with_hessian();
        let [f_tv, a_tv] = TapeScope::with_active(|t| [t.input(-0.005), t.input(0.0065)]);
        let rep_tv = try_evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(
            &HaganBartlettNormalSabrGreeksSpec {
                forward_rate_f: f_tv,
                strike_rate_k: TapeVar::from_f64(strike_k),
                sabr_alpha: a_tv,
                sabr_beta: TapeVar::from_f64(0.0),
                sabr_rho: TapeVar::from_f64(-0.30),
                sabr_nu: TapeVar::from_f64(0.45),
                option_expiry_t: TapeVar::from_f64(2.0),
                ois_discount_factor_df: TapeVar::from_f64(0.98),
            },
        )
        .unwrap();
        let tape = guard.stop().unwrap();
        let (val_tv, grad_tv, hess_tv) =
            tape.value_grad_and_hessian(&rep_tv.bachelier_call_option_price, &[f_tv, a_tv]);
        assert!((val_tv - rep.bachelier_call_option_price.val).abs() < 1e-15);
        for i in 0..2 {
            assert!((grad_tv[i] - rep.bachelier_call_option_price.d1[i]).abs() < 1e-12);
            for j in 0..2 {
                assert!((hess_tv[i][j] - rep.bachelier_call_option_price.d2[i][j]).abs() < 1e-10);
            }
        }
    }

    // 4. Unclamped Bartlett Normal SABR Greeks for sub-unity FX (F = 0.65, beta = 0.5)
    {
        type D2 = Dual2<2>;
        let c = D2::from_value;
        let spec_fx = HaganBartlettNormalSabrGreeksSpec {
            forward_rate_f: D2::variable(0.65, 0),
            strike_rate_k: c(0.62),
            sabr_alpha: D2::variable(0.09, 1),
            sabr_beta: c(0.5),
            sabr_rho: c(-0.35),
            sabr_nu: c(0.40),
            option_expiry_t: c(1.0),
            ois_discount_factor_df: c(0.97),
        };
        let rep = try_evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(&spec_fx)
            .expect("sub-unity FX Bartlett Greeks must succeed");
        let legacy = evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(&spec_fx);
        assert!(
            (rep.bachelier_call_option_price.val - legacy.bachelier_call_option_price.val).abs()
                < 1e-15
        );
        assert!(
            (rep.bachelier_call_option_price.d1[0] - rep.classic_hagan_sabr_delta.val).abs()
                < 1e-12
        );
        let alpha_delta = rep.bartlett_vanna_volga_delta_correction
            / (spec_fx.sabr_rho * spec_fx.sabr_nu / spec_fx.forward_rate_f.pow(spec_fx.sabr_beta));
        assert!((rep.bachelier_call_option_price.d1[1] - alpha_delta.val).abs() < 1e-12);

        let guard = TapeScope::guard_with_hessian();
        let [f_tv, a_tv] = TapeScope::with_active(|t| [t.input(0.65), t.input(0.09)]);
        let rep_tv = try_evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(
            &HaganBartlettNormalSabrGreeksSpec {
                forward_rate_f: f_tv,
                strike_rate_k: TapeVar::from_f64(0.62),
                sabr_alpha: a_tv,
                sabr_beta: TapeVar::from_f64(0.5),
                sabr_rho: TapeVar::from_f64(-0.35),
                sabr_nu: TapeVar::from_f64(0.40),
                option_expiry_t: TapeVar::from_f64(1.0),
                ois_discount_factor_df: TapeVar::from_f64(0.97),
            },
        )
        .unwrap();
        let tape = guard.stop().unwrap();
        let (_, grad_tv, hess_tv) =
            tape.value_grad_and_hessian(&rep_tv.bachelier_call_option_price, &[f_tv, a_tv]);
        for i in 0..2 {
            assert!((grad_tv[i] - rep.bachelier_call_option_price.d1[i]).abs() < 1e-12);
            for j in 0..2 {
                assert!((hess_tv[i][j] - rep.bachelier_call_option_price.d2[i][j]).abs() < 1e-10);
            }
        }
    }

    // 5. TapeScope::rollback_on_err leaves active tape length unchanged on invalid inputs
    {
        let guard = TapeScope::guard();
        let f_tv = TapeScope::with_active(|t| t.input(0.03));
        let alpha_tv = TapeScope::with_active(|t| t.input(0.02));
        let bad_nu = TapeScope::with_active(|t| t.input(-0.1));
        let bad_rho = TapeScope::with_active(|t| t.input(1.0));
        let before = TapeScope::with_active(|t| t.len());

        assert_eq!(
            try_normal_sabr_vol(
                f_tv,
                TapeVar::from_f64(0.03),
                TapeVar::from_f64(1.0),
                alpha_tv,
                TapeVar::from_f64(0.5),
                TapeVar::from_f64(-0.2),
                bad_nu,
            ),
            Err(VolError::InvalidInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        assert_eq!(
            try_normal_sabr_vol(
                f_tv,
                TapeVar::from_f64(0.03),
                TapeVar::from_f64(1.0),
                alpha_tv,
                TapeVar::from_f64(0.5),
                bad_rho,
                TapeVar::from_f64(0.3),
            ),
            Err(VolError::InvalidInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        assert_eq!(
            try_evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(
                &HaganBartlettNormalSabrGreeksSpec {
                    forward_rate_f: f_tv,
                    strike_rate_k: TapeVar::from_f64(0.03),
                    sabr_alpha: alpha_tv,
                    sabr_beta: TapeVar::from_f64(0.5),
                    sabr_rho: bad_rho,
                    sabr_nu: TapeVar::from_f64(0.3),
                    option_expiry_t: TapeVar::from_f64(1.0),
                    ois_discount_factor_df: TapeVar::from_f64(0.97),
                },
            ),
            Err(VolError::InvalidInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        assert_eq!(
            try_evaluate_hagan_bartlett_normal_sabr_minimum_variance_greeks(
                &HaganBartlettNormalSabrGreeksSpec {
                    forward_rate_f: TapeVar::from_f64(-0.005),
                    strike_rate_k: TapeVar::from_f64(0.01),
                    sabr_alpha: alpha_tv,
                    sabr_beta: TapeVar::from_f64(0.5),
                    sabr_rho: TapeVar::from_f64(-0.2),
                    sabr_nu: bad_nu,
                    option_expiry_t: TapeVar::from_f64(1.0),
                    ois_discount_factor_df: TapeVar::from_f64(0.97),
                },
            ),
            Err(VolError::InvalidInput)
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        drop(guard.stop());
    }
}

#[test]
fn gamma_real_reflection_handles_half_integers_and_negative_poles() {
    assert!((gamma_real(0.25_f64) - 3.625_609_908_221_908).abs() < 1e-12);
    assert!((gamma_real(-0.5_f64) + 2.0 * std::f64::consts::PI.sqrt()).abs() < 1e-12);
    let g_dual = gamma_real(Dual::<1>::variable(0.25, 0));
    let h = 1e-6;
    let fd = (gamma_real(0.25 + h) - gamma_real(0.25 - h)) / (2.0 * h);
    assert!((g_dual.d[0] - fd).abs() < 1e-8);

    for pole in [-1.0_f64, -2.0, -20.0, f64::NEG_INFINITY] {
        assert!(gamma_real(pole).is_nan());
        assert!(!gamma_real(Dual::<1>::variable(pole, 0)).all_lanes_finite());
    }
}

fn bg_smile<T: Real>(hurst: T, lambda: T) -> BourgeyGatheralBergomiGuyonSmileSpec<T> {
    BourgeyGatheralBergomiGuyonSmileSpec {
        forward_price: T::from_f64(100.),
        strike_price: T::from_f64(108.),
        maturity: T::one(),
        initial_instantaneous_vol: T::from_f64(0.2),
        vol_of_vol_eta: T::from_f64(0.5),
        spot_vol_corr_rho: T::from_f64(-0.7),
        hurst_exponent: hurst,
        mean_reversion_lambda: lambda,
    }
}

#[test]
fn bergomi_tempered_kernel_gives_consistent_smile_and_ssr() {
    let mut spec = bg_smile(0.1, 1.);
    let r = evaluate_bourgey_gatheral_bergomi_guyon_expansion(&spec);
    // Direct 54-digit integration of the fractional kernel and its primitive.
    // Expand sqrt(total variance / T) through order two in eta.
    for (got, expected) in [
        (r.spot_variance_functional_c_x_xi, -0.001590761376881183),
        (
            r.variance_autocorr_functional_c_xi_xi,
            0.0001438577431142496,
        ),
        (r.cross_derivative_functional_c_mu, 0.00006379018196215018),
        (r.atm_implied_vol_second_order, 0.1947597309468323),
        (r.atm_skew_st, -0.09840115486780313),
        (r.atm_curvature_kt, 0.015187661903369336),
        (r.strike_implied_vol, 0.18723165389400512),
        (r.first_order_ssr, 1.4129544234779328),
        (r.second_order_ssr, 1.4048217132131698),
    ] {
        assert_close(got / expected, 1., 2e-13, "tempered fractional kernel");
    }
    spec.maturity = 0.45;
    for (x, implied, ssr) in [
        (0., 0.1814623440318791, 1.5909540793738206),
        (2.4, 0.1890003310491245, 1.2560169302618756),
    ] {
        spec.mean_reversion_lambda = x / spec.maturity;
        let r = evaluate_bourgey_gatheral_bergomi_guyon_expansion(&spec);
        assert_close(r.strike_implied_vol, implied, 2e-14, "finite expiry");
        assert_close(r.second_order_ssr, ssr, 2e-14, "second-order SSR");
        assert_close(
            r.total_variance_w,
            spec.maturity * r.atm_implied_vol_second_order.powi(2),
            1e-16,
            "ATM variance",
        );
    }
}

#[test]
fn bergomi_unusable_atm_quote_keeps_the_variance_identity() {
    let mut s = bg_smile(0.1, 1.);
    s.maturity = 0.45;
    s.strike_price = s.forward_price;
    s.spot_vol_corr_rho = 0.;
    s.vol_of_vol_eta = 100.;
    let r = evaluate_bourgey_gatheral_bergomi_guyon_expansion(&s);
    assert_eq!(r.atm_implied_vol_second_order, 1e-6);
    assert_eq!(r.strike_implied_vol, r.atm_implied_vol_second_order);
    assert_eq!(
        r.total_variance_w,
        s.maturity * r.strike_implied_vol.powi(2)
    );
    s.vol_of_vol_eta = f64::NAN;
    let r = evaluate_bourgey_gatheral_bergomi_guyon_expansion(&s);
    assert!(r.strike_implied_vol.is_nan() && r.total_variance_w.is_nan());
}

#[test]
fn bergomi_ssr_and_its_risk_have_regular_zero_tempering_and_leverage_limits() {
    type J = Jet1<Dual2<2>>;
    // Differentiate (a+1) 1F1(a,a+1,-x) / 1F1(a,a+2,-x), a=H+1/2.
    for (x, dx3, dhdx2) in [
        (0., -0.03463220597257129, 0.06111026821085993),
        (1e-14, -0.03463220597257129, 0.06111026821085993),
        (2.4, -0.01683671554691599, 0.05216966764457755),
    ] {
        let h = J::constant(Dual2::variable(0.1, 1));
        let lambda = J::variable(Dual2::variable(x, 0));
        let r = evaluate_bourgey_gatheral_bergomi_guyon_expansion(&bg_smile(h, lambda));
        assert_close(r.first_order_ssr.dv.d2[0][0], dx3, 5e-13, "lambda cubed");
        assert_close(
            r.first_order_ssr.dv.d2[1][0],
            dhdx2,
            5e-13,
            "mixed H and lambda",
        );
    }
    for h in [0.005, 0.1, 0.5] {
        let mut spec = bg_smile(h, 0.);
        spec.spot_vol_corr_rho = 0.;
        let r = evaluate_bourgey_gatheral_bergomi_guyon_expansion(&spec);
        assert!(r.atm_implied_vol_second_order < 0.2);
        assert_eq!(r.atm_skew_st, 0.);
        assert_close(r.second_order_ssr, h + 1.5, 1e-14, "zero leverage");
        spec.vol_of_vol_eta = 0.;
        spec.initial_instantaneous_vol = 1e-9;
        let r = evaluate_bourgey_gatheral_bergomi_guyon_expansion(&spec);
        assert_eq!(r.strike_implied_vol, spec.initial_instantaneous_vol);
    }
}

#[test]
fn try_heston_log_return_cumulants_rolls_back_tape_on_overflow() {
    use ql_ad::{TapeScope, TapeVar};
    use ql_vol::normal_sabr::try_heston_log_return_cumulants;

    let guard = TapeScope::guard_with_capacity(4096);
    let v = TapeScope::with_active(|t| t.input(1e300));
    let k = TapeScope::with_active(|t| t.input(0.5));
    let theta = TapeScope::with_active(|t| t.input(1e300));
    let sigma = TapeScope::with_active(|t| t.input(1e100));
    let rho = TapeScope::with_active(|t| t.input(-0.5));
    let t_exp = TapeScope::with_active(|t| t.input(1.0));
    let before = TapeScope::with_active(|t| t.len());
    assert!(try_heston_log_return_cumulants(v, k, theta, sigma, rho, t_exp).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    // Input-validation failure also preserves tape.
    assert!(
        try_heston_log_return_cumulants(v, TapeVar::from_f64(-1.0), theta, sigma, rho, t_exp)
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    drop(guard.stop());
}

#[test]
fn raw_svi_scales_curvature_before_squaring_widths() {
    type D = Dual2<1>;
    let c = D::from_value;
    for width in [1e-160, 1e-200, 1e160, 1e200] {
        let terms = raw_svi_terms(0., 0.02, 0.2, 0., 0., width);
        let curvature = 0.2 / width;
        assert!((terms.wpp / curvature - 1.).abs() < 5e-15, "{terms:?}");
        let smile = AdSviSmile::new(c(1.), c(1.), c(0.02), c(0.2), c(0.), c(0.), c(width));
        let w = smile.total_variance(D::variable(1., 0));
        assert_eq!(w.val, 0.02 + 0.2 * width);
        assert_eq!(w.d1, [0.]);
        assert!(
            (w.d2[0][0] / curvature - 1.).abs() < 5e-15,
            "{width:e} {w:?}"
        );
        let ds = svi_quote_sensitivities(&smile, c(1.));
        assert_eq!(ds.map(|d| d.val), [1., width, 0., 0., 0.2]);
    }
    let rho = 1_f64.next_down();
    assert!(matches!(
        AdSviSmile::try_new(1., 1., -1e301, 1e308, rho, 0., 4.),
        Err(VolError::InvalidInput)
    ));
}

#[test]
fn raw_svi_keeps_cancelling_wings_and_values_near_the_minimum() {
    let eps = 1. - 1_f64.next_down();
    let sigma = 1e-8;
    for sign in [-1., 1.] {
        let v = raw_svi_terms(sign, 0., 0.25, sign * (eps - 1.), 0., sigma);
        let q = sigma.hypot(1.);
        let gap = sigma * sigma / (q + 1.);
        for (x, y) in [
            (v.w, 0.25 * (eps + gap)),
            (v.wp, sign * 0.25 * (eps - gap / q)),
        ] {
            assert!((x / y - 1.).abs() < 2e-15, "{x:e} {y:e}");
        }
    }
    // Here a+b*sigma=0 exactly. At k=0 the minimum is attained.
    let x = raw_svi_terms(1e-12, -0.03125, 0.25, 0., 0., 0.125);
    assert!((x.w / 1e-24 - 1.).abs() < 1e-15, "{x:?}");
}

#[test]
fn raw_svi_uses_log_moneyness_for_adjacent_and_widely_separated_quotes() {
    let f = 1e100_f64;
    let k = f.next_up();
    let delta = ((k - f) / f).ln_1p();
    let s = AdSviSmile::new(f, 1., 0., 0.1, 0.5, 0., delta);
    let expected = 0.1 * (0.5 + 2_f64.sqrt()) * delta;
    assert!((s.total_variance(k) / expected - 1.).abs() < 2e-15);
    let f = 1e200_f64;
    let k = 1e-200_f64;
    let s = AdSviSmile::new(f, 1., 0.01, 0.2, 0.25, 0., 0.25);
    let d = k.ln() - f.ln();
    let expected = 0.01 + 0.2 * (0.25 * d + d.hypot(0.25));
    assert!((s.total_variance(k) / expected - 1.).abs() < 2e-15);
    assert!(svi_durrleman_g(&s, k).is_finite());
}

#[test]
fn raw_svi_density_applies_strike_units_before_rounding_the_tail() {
    // At k=7.98, annual vol 20%, d- is -40. The log-density per
    // strike is still well inside the representable range.
    let f = 1e-300;
    let k = f * 7.98_f64.exp();
    let flat = AdSviSmile::new(f, 1., 0.04, 0., 0., 0., 0.1);
    let pdf = svi_risk_neutral_density(&flat, k);
    let p = (-400_f64).exp();
    let expected = p / k * p / (0.2 * std::f64::consts::TAU.sqrt());
    assert!((pdf / expected - 1.).abs() < 3e-13, "{pdf} vs {expected}");
}

#[test]
fn raw_svi_derivative_and_curvature_match_the_reported_slope_and_width() {
    type D = Dual2<1>;
    let c = D::from_value;
    let k = D::variable(-0.01, 0);
    let slice = raw_svi_terms(k, c(0.01), c(0.2), c(0.), c(0.), c(1e-30));
    assert_eq!(slice.w.d1[0], slice.wp.val);
    assert_eq!(slice.w.d2[0][0], slice.wpp.val);
    assert_eq!(slice.wp.d1[0], slice.wpp.val);
    assert_eq!(slice.wp.d2[0][0], slice.wpp.d1[0]);
    assert!((slice.wpp.val / 2e-55 - 1.).abs() < 1e-14);
    // At a very wide, nearly flat slice, g' retains both terms
    // of (k w')' even though w' rounds to zero before scaling.
    let width = 1e164;
    let k = D::variable(0., 0) * width + 1.;
    let slice = raw_svi_terms(k, c(0.01), c(1e-200), c(0.), c(0.), c(width));
    assert_eq!(slice.wp.val, 0.);
    assert!((slice.g.d1[0] / -2e-198 - 1.).abs() < 1e-14);
    // Differentiate the normalized wing at fixed width and level.
    let k = D::variable(0., 0) * 1e40 + 1e40;
    let wing = raw_svi_terms(k, c(0.01), c(0.2), c(-0.9), c(0.), c(1e-30));
    assert!((wing.g.d1[0] / -2.45e-41 - 1.).abs() < 1e-14);
    assert!((wing.g.d2[0][0] / 4.9e-41 - 1.).abs() < 1e-14);
}
