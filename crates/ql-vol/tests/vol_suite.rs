use ql_ad::*;
use ql_vol::*;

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
    assert!((iv.val - 0.2).abs() < 1e-12);

    let h = 1e-4;
    let iv_p_plus = implied_black_vol(f0, k0, t0, p0 + h, true).unwrap();
    let iv_p_minus = implied_black_vol(f0, k0, t0, p0 - h, true).unwrap();
    let d_iv_dp = (iv_p_plus - iv_p_minus) / (2.0 * h);
    let d2_iv_dp2 = (iv_p_plus - 2.0 * iv.val + iv_p_minus) / (h * h);

    assert!((iv.d1[2] - d_iv_dp).abs() < 1e-6);
    assert!((iv.d2[2][2] - d2_iv_dp2).abs() < 1e-5);
}

#[test]
fn svi_and_sabr_sensitivities_match_fd() {
    let s = AdSviSmile::<f64>::new(100.0, 1.0, 0.04, 0.2, -0.3, 0.05, 0.4);
    let g = svi_quote_sensitivities(&s, 105.0);
    let h = 1e-6;
    let dm_fd = (AdSviSmile::<f64>::new(100.0, 1.0, 0.04, 0.2, -0.3, 0.05 + h, 0.4)
        .total_variance(105.0)
        - AdSviSmile::<f64>::new(100.0, 1.0, 0.04, 0.2, -0.3, 0.05 - h, 0.4).total_variance(105.0))
        / (2.0 * h);
    assert!((g[3] - dm_fd).abs() < 1e-7);

    let a = AdSabrSmile::<f64>::new(100.0, 1.0, 0.2, 0.5, -0.2, 0.4);
    let sg = sabr_quote_sensitivities(&a, 105.0);
    let d_alpha_fd = (AdSabrSmile::<f64>::new(100.0, 1.0, 0.2 + h, 0.5, -0.2, 0.4).vol(105.0)
        - AdSabrSmile::<f64>::new(100.0, 1.0, 0.2 - h, 0.5, -0.2, 0.4).vol(105.0))
        / (2.0 * h);
    assert!((sg[0] - d_alpha_fd).abs() < 1e-7);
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
    assert!(matches!(
        realized_vol_ewma_series(&prices, 252.0, 1.0),
        Err(RealizedVolError::InvalidDecayLambda)
    ));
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
    for p in [
        [f64::MIN_POSITIVE, f64::MAX, 1.0],
        [f64::MAX, f64::from_bits(1), 1.0],
    ] {
        assert_eq!(
            realized_vol_close_to_close(&p, 1.0),
            Err(NonPositiveOrNonFinitePrice)
        );
        assert_eq!(
            rolling_vol_close_to_close(&p, 2, 1.0),
            Err(NonPositiveOrNonFinitePrice)
        );
    }
    // The scalar boundary rejects final overflow; the rolling API returns it.
    let p = [1.0, 100.0, 1.0];
    assert_eq!(
        realized_vol_close_to_close(&p, f64::MAX),
        Err(NonPositiveOrNonFinitePrice)
    );
    assert_eq!(
        rolling_vol_close_to_close(&p, 2, f64::MAX).unwrap(),
        vec![f64::INFINITY]
    );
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
