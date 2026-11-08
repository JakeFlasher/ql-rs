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
