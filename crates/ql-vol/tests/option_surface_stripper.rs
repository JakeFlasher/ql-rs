use ql_ad::{ArenaTape, Dual, Real, TapeScope, TapeVar};
use ql_vol::{
    AdSabrSmile, AdSviSmile, OptionPriceSlice, OptionSurfaceStripper, OptionSurfaceStripperConfig,
    OptionSurfaceStripperError, StripperAtmTieBreak, StripperOptionSide,
    StripperStrikeExtrapolation, StripperTimeExtrapolation, StripperTimeInterpolation,
    StripperVolModel, bachelier_price, black76_price, black76_with_difference, normal_sabr_vol,
};

fn assert_close(actual: f64, expected: f64, tol: f64, label: &str) {
    let diff = (actual - expected).abs();
    assert!(
        diff <= tol,
        "{label}: got {actual:.15e}, want {expected:.15e}, diff {diff:.3e} > tol {tol:.3e}"
    );
}

#[test]
fn single_sided_itm_stripping_retains_the_small_time_value_and_positive_vega() {
    let c = Dual::<1>::from_value;
    let black = StripperVolModel::ShiftedLognormal {
        displacement: c(0.),
    };
    let normal = StripperVolModel::Normal;
    // Independent 90-digit roots and reciprocal undiscounted vegas.
    // At D=0.55 the strictly interior price divided by D rounds to intrinsic.
    for (model, strike, discount, steps, expected, slope) in [
        (
            black,
            99.,
            1.,
            3.,
            0.0013444596497705477,
            34_333_454_953.317_65,
        ),
        (
            normal,
            90.,
            1.,
            3.,
            1.3326759295344907,
            4_223_533_775_479.194,
        ),
        (
            black,
            90.,
            0.55,
            1.,
            0.0136134677780863,
            268_436_407_411.280_43,
        ),
        (
            normal,
            90.,
            0.55,
            1.,
            1.2920744152772383,
            25_477_304_076_848.95,
        ),
    ] {
        let intrinsic = (100.0_f64 - strike) * discount;
        let price = intrinsic + steps * (intrinsic.next_up() - intrinsic);
        let slice = OptionPriceSlice::with_discount_and_forward(
            c(1.),
            c(discount),
            c(100.),
            vec![(c(strike), Dual::variable(price, 0))],
            vec![],
        );
        let config = OptionSurfaceStripperConfig::default().with_vol_model(model);
        let strip = OptionSurfaceStripper::new(config)
            .unwrap()
            .strip_slice(&slice)
            .unwrap();
        let iv = strip.implied_vols[0];
        assert!((iv.val / expected - 1.).abs() < 1e-10, "{iv:?}");
        assert!((iv.d[0] * discount / slope - 1.).abs() < 1e-9, "{iv:?}");
    }
}

#[test]
fn roundtrip_sabr_and_svi_smiles_known_df_and_joint_parity_regression() {
    let expiries = [0.25_f64, 0.75, 1.50];
    let forwards = [98.5_f64, 101.2, 104.8];
    let dfs = [0.9910_f64, 0.9715, 0.9390];
    let moneyness = [0.80_f64, 0.90, 0.95, 1.00, 1.05, 1.12, 1.25];

    // 1. SABR multi-expiry surface: test BOTH known discount factor AND joint (D, F) regression.
    let sabr_slices_known_df: Vec<OptionPriceSlice<f64>> = expiries
        .iter()
        .zip(&forwards)
        .zip(&dfs)
        .enumerate()
        .map(|(idx, ((&t, &f), &df))| {
            let smile = AdSabrSmile::new(f, t, 0.24 + 0.02 * idx as f64, 0.7, -0.35, 0.45);
            let mut calls = Vec::new();
            let mut puts = Vec::new();
            // Intentionally insert in reverse order to test deterministic sorting.
            for &m in moneyness.iter().rev() {
                let k = f * m;
                let v = smile.vol(k);
                calls.push((k, black76_price(f, k, v, t, df, true)));
                puts.push((k, black76_price(f, k, v, t, df, false)));
            }
            OptionPriceSlice::with_discount_factor(t, df, calls, puts)
        })
        .collect();

    let sabr_slices_joint: Vec<OptionPriceSlice<f64>> = sabr_slices_known_df
        .iter()
        .map(|s| {
            OptionPriceSlice::from_parity_regression(s.expiry, s.calls.clone(), s.puts.clone())
        })
        .collect();

    let stripper = OptionSurfaceStripper::new(OptionSurfaceStripperConfig::default()).unwrap();
    let surf_known = stripper.strip(&sabr_slices_known_df).unwrap();
    let surf_joint = stripper.strip(&sabr_slices_joint).unwrap();

    for (idx, ((&t, &f), &df)) in expiries.iter().zip(&forwards).zip(&dfs).enumerate() {
        let smile = AdSabrSmile::new(f, t, 0.24 + 0.02 * idx as f64, 0.7, -0.35, 0.45);
        for (tag, surf) in [("known_df", &surf_known), ("joint_reg", &surf_joint)] {
            let sl = surf.slice(idx).unwrap();
            assert_close(sl.forward, f, 1e-11, &format!("SABR {tag} fwd slice {idx}"));
            assert_close(
                sl.discount_factor,
                df,
                1e-12,
                &format!("SABR {tag} df slice {idx}"),
            );
            assert_eq!(sl.strikes.len(), moneyness.len());
            for (j, &m) in moneyness.iter().enumerate() {
                let k = f * m;
                let expected_vol = smile.vol(k);
                assert_close(
                    sl.implied_vols[j],
                    expected_vol,
                    1e-12,
                    &format!("SABR {tag} vol slice {idx} strike {j}"),
                );
                let queried = surf.implied_vol(t, k).unwrap();
                assert_close(
                    queried,
                    expected_vol,
                    1e-12,
                    &format!("SABR {tag} surf query slice {idx} strike {j}"),
                );
                // OTM selection: puts for K < F, calls for K >= F.
                let expected_side = if k < f - 1e-9 {
                    StripperOptionSide::Put
                } else {
                    StripperOptionSide::Call
                };
                assert_eq!(sl.selected_sides[j], expected_side);
            }
        }
    }

    // 2. SVI multi-expiry surface with BlendCallPut ATM tie-break and joint parity regression.
    let svi_slices: Vec<OptionPriceSlice<f64>> = expiries
        .iter()
        .zip(&forwards)
        .zip(&dfs)
        .enumerate()
        .map(|(idx, ((&t, &f), &df))| {
            let a = 0.03 * t * (1.0 + 0.2 * idx as f64);
            let b = 0.08 * t;
            let svi = AdSviSmile::new(f, t, a, b, -0.45, 0.02, 0.18);
            let calls: Vec<(f64, f64)> = moneyness
                .iter()
                .map(|&m| {
                    let k = f * m;
                    let v = svi.vol(k);
                    (k, black76_price(f, k, v, t, df, true))
                })
                .collect();
            let puts: Vec<(f64, f64)> = moneyness
                .iter()
                .map(|&m| {
                    let k = f * m;
                    let v = svi.vol(k);
                    (k, black76_price(f, k, v, t, df, false))
                })
                .collect();
            OptionPriceSlice::from_parity_regression(t, calls, puts)
        })
        .collect();

    let cfg_blend = OptionSurfaceStripperConfig::default()
        .with_atm_tie_break(StripperAtmTieBreak::BlendCallPut);
    let svi_surf = OptionSurfaceStripper::strip_slices(&svi_slices, cfg_blend).unwrap();
    for (idx, ((&t, &f), &df)) in expiries.iter().zip(&forwards).zip(&dfs).enumerate() {
        let a = 0.03 * t * (1.0 + 0.2 * idx as f64);
        let b = 0.08 * t;
        let svi = AdSviSmile::new(f, t, a, b, -0.45, 0.02, 0.18);
        let sl = svi_surf.slice(idx).unwrap();
        assert_close(sl.forward, f, 1e-11, "SVI joint fwd");
        assert_close(sl.discount_factor, df, 1e-12, "SVI joint df");
        assert_eq!(sl.selected_sides[3], StripperOptionSide::BlendedAtm);
        for (j, &m) in moneyness.iter().enumerate() {
            let k = f * m;
            assert_close(sl.implied_vols[j], svi.vol(k), 1e-12, "SVI stripped vol");
        }
    }
}

#[test]
fn roundtrip_shifted_lognormal_and_bachelier_negative_rates() {
    let t = 1.25_f64;
    let df = 0.962_f64;
    let fwd = -0.0045_f64; // negative forward rate (-45 bps)
    let strikes = [-0.012, -0.008, -0.0045, 0.0, 0.005, 0.012];

    // 1. Shifted-Lognormal with displacement delta = 0.03 (3% shift, so F+delta > 0, K+delta > 0).
    let delta = 0.03_f64;
    let shifted_vols = [0.28_f64, 0.25, 0.23, 0.24, 0.26, 0.29];
    let sl_calls: Vec<(f64, f64)> = strikes
        .iter()
        .zip(&shifted_vols)
        .map(|(&k, &v)| {
            let p = df * black76_with_difference(fwd + delta, k + delta, fwd - k, v, t, true);
            (k, p)
        })
        .collect();
    let sl_puts: Vec<(f64, f64)> = strikes
        .iter()
        .zip(&shifted_vols)
        .map(|(&k, &v)| {
            let p = df * black76_with_difference(fwd + delta, k + delta, fwd - k, v, t, false);
            (k, p)
        })
        .collect();

    let sl_slice = OptionPriceSlice::from_parity_regression(t, sl_calls, sl_puts);
    let sl_cfg =
        OptionSurfaceStripperConfig::default().with_vol_model(StripperVolModel::ShiftedLognormal {
            displacement: delta,
        });
    let sl_surf = OptionSurfaceStripper::strip_slices(&[sl_slice], sl_cfg).unwrap();
    let sl_out = sl_surf.slice(0).unwrap();
    assert_close(sl_out.forward, fwd, 1e-12, "shifted fwd");
    assert_close(sl_out.discount_factor, df, 1e-12, "shifted df");
    for (j, &expected) in shifted_vols.iter().enumerate() {
        assert_close(
            sl_out.implied_vols[j],
            expected,
            1e-12,
            &format!("shifted vol {j}"),
        );
    }

    // 2. Normal (Bachelier) model with normal SABR smile on negative rates.
    let n_vols: Vec<f64> = strikes
        .iter()
        .map(|&k| normal_sabr_vol(fwd + 0.03, k + 0.03, t, 0.0085, 0.0, -0.25, 0.35))
        .collect();
    let n_calls: Vec<(f64, f64)> = strikes
        .iter()
        .zip(&n_vols)
        .map(|(&k, &v)| (k, bachelier_price(fwd, k, v, t, df, true)))
        .collect();
    let n_puts: Vec<(f64, f64)> = strikes
        .iter()
        .zip(&n_vols)
        .map(|(&k, &v)| (k, bachelier_price(fwd, k, v, t, df, false)))
        .collect();

    let n_slice = OptionPriceSlice::from_parity_regression(t, n_calls, n_puts);
    let n_cfg = OptionSurfaceStripperConfig::default().with_vol_model(StripperVolModel::Normal);
    let n_surf = OptionSurfaceStripper::strip_slices(&[n_slice], n_cfg).unwrap();
    let n_out = n_surf.slice(0).unwrap();
    assert_close(n_out.forward, fwd, 1e-12, "bachelier fwd");
    assert_close(n_out.discount_factor, df, 1e-12, "bachelier df");
    for (j, &expected) in n_vols.iter().enumerate() {
        assert_close(
            n_out.implied_vols[j],
            expected,
            1e-12,
            &format!("bachelier vol {j}"),
        );
    }
}

#[test]
fn single_sided_itm_fallback_and_2d_interpolation_extrapolation() {
    let f0 = 100.0_f64;
    let f1 = 105.0_f64;
    let df0 = 0.98_f64;
    let df1 = 0.94_f64;
    let strikes = [85.0_f64, 95.0, 100.0, 110.0, 120.0];
    let vols0 = [0.30_f64, 0.26, 0.24, 0.25, 0.28];
    let vols1 = [0.34_f64, 0.30, 0.28, 0.29, 0.32];

    // Slice 0: ONLY calls (including ITM calls at 85, 95 -> fallback keeps all calls).
    let calls0: Vec<(f64, f64)> = strikes
        .iter()
        .zip(&vols0)
        .map(|(&k, &v)| (k, black76_price(f0, k, v, 0.5, df0, true)))
        .collect();
    let slice0 = OptionPriceSlice::with_discount_and_forward(0.5, df0, f0, calls0, vec![]);

    // Slice 1: ONLY puts (including ITM puts at 110, 120 -> fallback keeps all puts).
    let puts1: Vec<(f64, f64)> = strikes
        .iter()
        .zip(&vols1)
        .map(|(&k, &v)| (k, black76_price(f1, k, v, 1.5, df1, false)))
        .collect();
    let slice1 = OptionPriceSlice::with_discount_and_forward(1.5, df1, f1, vec![], puts1);

    // LinearVariance + Flat strike extrap + FlatVolatility time extrap.
    let cfg_lv = OptionSurfaceStripperConfig::default()
        .with_time_interpolation(StripperTimeInterpolation::LinearVariance)
        .with_time_extrapolation(StripperTimeExtrapolation::FlatVolatility)
        .with_strike_extrapolation(
            StripperStrikeExtrapolation::Flat,
            StripperStrikeExtrapolation::Flat,
        );
    let surf_lv =
        OptionSurfaceStripper::strip_slices(&[slice0.clone(), slice1.clone()], cfg_lv).unwrap();

    assert!(
        surf_lv
            .slice(0)
            .unwrap()
            .selected_sides
            .iter()
            .all(|&s| s == StripperOptionSide::Call)
    );
    assert!(
        surf_lv
            .slice(1)
            .unwrap()
            .selected_sides
            .iter()
            .all(|&s| s == StripperOptionSide::Put)
    );

    // Mid-expiry T = 1.0, K = 100.0: total variance = 0.5 * (0.24^2 * 0.5 + 0.28^2 * 1.5).
    let expected_w = 0.5 * (0.24_f64.powi(2) * 0.5 + 0.28_f64.powi(2) * 1.5);
    assert_close(
        surf_lv.total_variance(1.0, 100.0).unwrap(),
        expected_w,
        1e-12,
        "linear variance mid-expiry",
    );
    assert_close(
        surf_lv.implied_vol(1.0, 100.0).unwrap(),
        expected_w.sqrt(),
        1e-12,
        "linear variance implied vol",
    );
    // Flat strike extrapolation left & right.
    assert_close(
        surf_lv.implied_vol(0.5, 60.0).unwrap(),
        0.30,
        1e-12,
        "flat left",
    );
    assert_close(
        surf_lv.implied_vol(0.5, 150.0).unwrap(),
        0.28,
        1e-12,
        "flat right",
    );
    // Forward & log-linear discount interpolation.
    assert_close(surf_lv.forward(1.0).unwrap(), 102.5, 1e-12, "mid forward");
    assert_close(
        surf_lv.discount_factor(1.0).unwrap(),
        (df0 * df1).sqrt(),
        1e-12,
        "log-linear mid df",
    );

    // BilinearVol + Linear strike extrap + FlatVariance time extrap.
    let cfg_bl = OptionSurfaceStripperConfig::default()
        .with_time_interpolation(StripperTimeInterpolation::BilinearVol)
        .with_time_extrapolation(StripperTimeExtrapolation::FlatVariance)
        .with_strike_extrapolation(
            StripperStrikeExtrapolation::Linear,
            StripperStrikeExtrapolation::Linear,
        );
    let surf_bl = OptionSurfaceStripper::strip_slices(&[slice0, slice1], cfg_bl).unwrap();
    assert_close(
        surf_bl.implied_vol(1.0, 100.0).unwrap(),
        0.5 * (0.24 + 0.28),
        1e-12,
        "bilinear vol mid-expiry",
    );
    // Linear left extrapolation on slice 0: slope = (0.26 - 0.30)/(95 - 85) = -0.004 -> at K=80: 0.30 - 0.004*(-5) = 0.32.
    assert_close(
        surf_bl.implied_vol(0.5, 80.0).unwrap(),
        0.32,
        1e-12,
        "linear left strike extrap",
    );
    // FlatVariance time extrap beyond T=1.5 to T=3.0: vol = 0.28 * sqrt(1.5 / 3.0).
    assert_close(
        surf_bl.implied_vol(3.0, 100.0).unwrap(),
        0.28 * (1.5_f64 / 3.0).sqrt(),
        1e-12,
        "flat variance time extrap",
    );
}

#[test]
fn rejects_arbitrage_bounds_parity_violations_and_invalid_inputs() {
    let stripper = OptionSurfaceStripper::default();
    let f = 100.0_f64;
    let df = 0.96_f64;
    let t = 1.0_f64;

    // 1. Call below intrinsic (K = 90 -> intrinsic = 10, undiscounted price = 9.5).
    let low_call =
        OptionPriceSlice::with_discount_and_forward(t, df, f, vec![(90.0, df * 9.5)], vec![]);
    assert!(matches!(
        stripper.strip_slice(&low_call),
        Err(OptionSurfaceStripperError::ArbitrageBoundViolation { is_call: true, .. })
    ));

    // 2. Call at/above upper bound D * (F + delta).
    let high_call =
        OptionPriceSlice::with_discount_and_forward(t, df, f, vec![(110.0, df * 100.5)], vec![]);
    assert!(matches!(
        stripper.strip_slice(&high_call),
        Err(OptionSurfaceStripperError::ArbitrageBoundViolation { is_call: true, .. })
    ));

    // 3. Put at/below intrinsic (K = 110 -> intrinsic = 10, undiscounted = 10.0).
    let low_put =
        OptionPriceSlice::with_discount_and_forward(t, df, f, vec![], vec![(110.0, df * 10.0)]);
    assert!(matches!(
        stripper.strip_slice(&low_put),
        Err(OptionSurfaceStripperError::ArbitrageBoundViolation { is_call: false, .. })
    ));

    // 4. Put at/above upper bound D * (K + delta).
    let high_put =
        OptionPriceSlice::with_discount_and_forward(t, df, f, vec![], vec![(90.0, df * 90.0)]);
    assert!(matches!(
        stripper.strip_slice(&high_put),
        Err(OptionSurfaceStripperError::ArbitrageBoundViolation { is_call: false, .. })
    ));

    // 5. Put-call parity violation between paired strikes.
    let c90 = black76_price(f, 90.0, 0.25, t, df, true);
    let p90 = black76_price(f, 90.0, 0.25, t, df, false);
    let c110 = black76_price(f, 110.0, 0.25, t, df, true);
    let p110 = black76_price(f, 110.0, 0.25, t, df, false);
    let parity_bad = OptionPriceSlice::with_discount_factor(
        t,
        df,
        vec![(90.0, c90 + 0.5), (110.0, c110)],
        vec![(90.0, p90), (110.0, p110)],
    );
    assert!(matches!(
        stripper.strip_slice(&parity_bad),
        Err(OptionSurfaceStripperError::PutCallParityViolation { .. })
    ));

    // 6. Joint regression with inverted slope (non-positive discount factor).
    let neg_df = OptionPriceSlice::from_parity_regression(
        t,
        vec![(90.0, 1.0), (110.0, 20.0)],
        vec![(90.0, 15.0), (110.0, 1.0)],
    );
    assert!(matches!(
        stripper.strip_slice(&neg_df),
        Err(OptionSurfaceStripperError::NonPositiveDiscountFactor { .. })
    ));

    // 7. Joint regression with only 1 paired strike.
    let too_few =
        OptionPriceSlice::from_parity_regression(t, vec![(100.0, c90)], vec![(100.0, p90)]);
    assert!(matches!(
        stripper.strip_slice(&too_few),
        Err(OptionSurfaceStripperError::InsufficientPairedStrikes { required: 2, .. })
    ));

    // 8. Shifted-lognormal with K + delta <= 0.
    let bad_shift_cfg = OptionSurfaceStripperConfig::default()
        .with_vol_model(StripperVolModel::ShiftedLognormal { displacement: 0.01 });
    let bad_shift =
        OptionPriceSlice::with_discount_and_forward(t, df, 0.02, vec![(-0.02, 0.05)], vec![]);
    assert!(matches!(
        OptionSurfaceStripper::strip_slices(&[bad_shift], bad_shift_cfg),
        Err(OptionSurfaceStripperError::InvalidShiftedCoordinate { .. })
    ));
}

#[test]
fn ad_dual1_and_arena_tape_sensitivities_match_central_fd() {
    let t = 0.85_f64;
    let f_true = 100.0_f64;
    let df_true = 0.965_f64;
    // Choose strikes strictly away from F so FD bumps never cross the K=F OTM boundary.
    let strikes = [86.0_f64, 94.0, 106.0, 115.0];
    let vols = [0.29_f64, 0.25, 0.23, 0.26];
    let calls_f64: Vec<f64> = strikes
        .iter()
        .zip(&vols)
        .map(|(&k, &v)| black76_price(f_true, k, v, t, df_true, true))
        .collect();
    let puts_f64: Vec<f64> = strikes
        .iter()
        .zip(&vols)
        .map(|(&k, &v)| black76_price(f_true, k, v, t, df_true, false))
        .collect();

    // --- Mode A: Known discount factor (sensitivities wrt C_j, P_j, D) ---
    let eval_known_df = |calls: &[f64], puts: &[f64], df: f64| -> Vec<f64> {
        let sl = OptionPriceSlice::with_discount_factor(
            t,
            df,
            strikes.iter().copied().zip(calls.iter().copied()).collect(),
            strikes.iter().copied().zip(puts.iter().copied()).collect(),
        );
        let surf = OptionSurfaceStripper::default().strip(&[sl]).unwrap();
        surf.slice(0).unwrap().implied_vols.clone()
    };

    let h = 1e-6_f64;

    // Check Dual<1> wrt C[2] (OTM call at K=106), P[1] (OTM put at K=94), and D.
    // Note: bumping C[2] or P[1] affects BOTH its own strike directly AND all other strikes via F!
    for &(param_kind, idx) in &[("call", 2usize), ("put", 1usize), ("df", 0usize)] {
        let mut c_p = calls_f64.clone();
        let mut c_m = calls_f64.clone();
        let mut p_p = puts_f64.clone();
        let mut p_m = puts_f64.clone();
        let mut d_p = df_true;
        let mut d_m = df_true;
        match param_kind {
            "call" => {
                c_p[idx] += h;
                c_m[idx] -= h;
            }
            "put" => {
                p_p[idx] += h;
                p_m[idx] -= h;
            }
            "df" => {
                d_p += h;
                d_m -= h;
            }
            _ => unreachable!(),
        }
        let vp = eval_known_df(&c_p, &p_p, d_p);
        let vm = eval_known_df(&c_m, &p_m, d_m);

        let calls_d: Vec<(Dual<1>, Dual<1>)> = strikes
            .iter()
            .zip(&calls_f64)
            .enumerate()
            .map(|(j, (&k, &c))| {
                let d_c = if param_kind == "call" && j == idx {
                    Dual::variable(c, 0)
                } else {
                    Dual::from_value(c)
                };
                (Dual::from_value(k), d_c)
            })
            .collect();
        let puts_d: Vec<(Dual<1>, Dual<1>)> = strikes
            .iter()
            .zip(&puts_f64)
            .enumerate()
            .map(|(j, (&k, &p))| {
                let d_p = if param_kind == "put" && j == idx {
                    Dual::variable(p, 0)
                } else {
                    Dual::from_value(p)
                };
                (Dual::from_value(k), d_p)
            })
            .collect();
        let df_d = if param_kind == "df" {
            Dual::variable(df_true, 0)
        } else {
            Dual::from_value(df_true)
        };
        let sl_d =
            OptionPriceSlice::with_discount_factor(Dual::from_value(t), df_d, calls_d, puts_d);
        let surf_d = OptionSurfaceStripper::default().strip(&[sl_d]).unwrap();
        let out_d = &surf_d.slice(0).unwrap().implied_vols;

        for j in 0..strikes.len() {
            let fd = (vp[j] - vm[j]) / (2.0 * h);
            let tol = 1e-7 * fd.abs().max(1.0);
            assert_close(
                out_d[j].d[0],
                fd,
                tol,
                &format!("Dual<1> known_df d(vol[{j}])/d({param_kind}[{idx}])"),
            );
        }
    }

    // --- Mode B: Joint parity regression on ArenaTape (reverse AD wrt all C_j and P_j) ---
    let eval_joint = |calls: &[f64], puts: &[f64]| -> f64 {
        let sl = OptionPriceSlice::from_parity_regression(
            t,
            strikes.iter().copied().zip(calls.iter().copied()).collect(),
            strikes.iter().copied().zip(puts.iter().copied()).collect(),
        );
        let surf = OptionSurfaceStripper::default().strip(&[sl]).unwrap();
        // Query interpolated vol at an interior off-grid strike K = 100.0.
        surf.implied_vol(t, 100.0).unwrap()
    };

    let guard = TapeScope::guard_with_capacity(4096);
    let c_vars: Vec<TapeVar> = calls_f64
        .iter()
        .map(|&c| TapeScope::with_active(|tape| tape.input(c)))
        .collect();
    let p_vars: Vec<TapeVar> = puts_f64
        .iter()
        .map(|&p| TapeScope::with_active(|tape| tape.input(p)))
        .collect();
    let sl_tv = OptionPriceSlice::from_parity_regression(
        TapeVar::from_f64(t),
        strikes
            .iter()
            .zip(&c_vars)
            .map(|(&k, &c)| (TapeVar::from_f64(k), c))
            .collect(),
        strikes
            .iter()
            .zip(&p_vars)
            .map(|(&k, &p)| (TapeVar::from_f64(k), p))
            .collect(),
    );
    let surf_tv = OptionSurfaceStripper::default().strip(&[sl_tv]).unwrap();
    let vol_mid = surf_tv
        .implied_vol(TapeVar::from_f64(t), TapeVar::from_f64(100.0))
        .unwrap();
    let adj = TapeScope::gradient_from(vol_mid);
    let g_c: Vec<f64> = c_vars.iter().map(|&v| adj.gradient(v)).collect();
    let g_p: Vec<f64> = p_vars.iter().map(|&v| adj.gradient(v)).collect();
    let mut stopped: ArenaTape<f64> = guard.stop().expect("active tape");

    for j in 0..strikes.len() {
        let mut cp = calls_f64.clone();
        let mut cm = calls_f64.clone();
        cp[j] += h;
        cm[j] -= h;
        let fd_c = (eval_joint(&cp, &puts_f64) - eval_joint(&cm, &puts_f64)) / (2.0 * h);
        assert_close(
            g_c[j],
            fd_c,
            1e-7 * fd_c.abs().max(1.0),
            &format!("ArenaTape joint d(vol)/d(C[{j}])"),
        );

        let mut pp = puts_f64.clone();
        let mut pm = puts_f64.clone();
        pp[j] += h;
        pm[j] -= h;
        let fd_p = (eval_joint(&calls_f64, &pp) - eval_joint(&calls_f64, &pm)) / (2.0 * h);
        assert_close(
            g_p[j],
            fd_p,
            1e-7 * fd_p.abs().max(1.0),
            &format!("ArenaTape joint d(vol)/d(P[{j}])"),
        );
    }
    stopped.clear();
    drop(stopped);

    // --- Mode C: Normal (Bachelier) model Dual<1> & ArenaTape vs central FD ---
    let n_vols = [14.0_f64, 12.5, 11.8, 13.2];
    let n_calls: Vec<f64> = strikes
        .iter()
        .zip(&n_vols)
        .map(|(&k, &v)| bachelier_price(f_true, k, v, t, df_true, true))
        .collect();
    let n_puts: Vec<f64> = strikes
        .iter()
        .zip(&n_vols)
        .map(|(&k, &v)| bachelier_price(f_true, k, v, t, df_true, false))
        .collect();
    let eval_normal = |calls: &[f64], puts: &[f64], df: f64| -> f64 {
        let sl = OptionPriceSlice::with_discount_factor(
            t,
            df,
            strikes.iter().copied().zip(calls.iter().copied()).collect(),
            strikes.iter().copied().zip(puts.iter().copied()).collect(),
        );
        let cfg = OptionSurfaceStripperConfig::default().with_vol_model(StripperVolModel::Normal);
        OptionSurfaceStripper::strip_slices(&[sl], cfg)
            .unwrap()
            .implied_vol(t, 100.0)
            .unwrap()
    };

    let guard = TapeScope::guard_with_capacity(4096);
    let nc_vars: Vec<TapeVar> = n_calls
        .iter()
        .map(|&c| TapeScope::with_active(|tape| tape.input(c)))
        .collect();
    let np_vars: Vec<TapeVar> = n_puts
        .iter()
        .map(|&p| TapeScope::with_active(|tape| tape.input(p)))
        .collect();
    let df_var = TapeScope::with_active(|tape| tape.input(df_true));
    let n_sl = OptionPriceSlice::with_discount_factor(
        TapeVar::from_f64(t),
        df_var,
        strikes
            .iter()
            .zip(&nc_vars)
            .map(|(&k, &c)| (TapeVar::from_f64(k), c))
            .collect(),
        strikes
            .iter()
            .zip(&np_vars)
            .map(|(&k, &p)| (TapeVar::from_f64(k), p))
            .collect(),
    );
    let n_cfg = OptionSurfaceStripperConfig::default().with_vol_model(StripperVolModel::Normal);
    let n_surf = OptionSurfaceStripper::strip_slices(&[n_sl], n_cfg).unwrap();
    let n_mid = n_surf
        .implied_vol(TapeVar::from_f64(t), TapeVar::from_f64(100.0))
        .unwrap();
    let adj = TapeScope::gradient_from(n_mid);
    let g_df = adj.gradient(df_var);
    let g_nc: Vec<f64> = nc_vars.iter().map(|&v| adj.gradient(v)).collect();
    let mut stopped = guard.stop().expect("active tape");

    let fd_df = (eval_normal(&n_calls, &n_puts, df_true + h)
        - eval_normal(&n_calls, &n_puts, df_true - h))
        / (2.0 * h);
    assert_close(
        g_df,
        fd_df,
        1e-6 * fd_df.abs().max(1.0),
        "ArenaTape Normal d(vol)/d(D)",
    );
    for j in 0..strikes.len() {
        let mut cp = n_calls.clone();
        let mut cm = n_calls.clone();
        cp[j] += h;
        cm[j] -= h;
        let fd_c =
            (eval_normal(&cp, &n_puts, df_true) - eval_normal(&cm, &n_puts, df_true)) / (2.0 * h);
        assert_close(
            g_nc[j],
            fd_c,
            1e-6 * fd_c.abs().max(1.0),
            &format!("ArenaTape Normal d(vol)/d(C[{j}])"),
        );
    }
    stopped.clear();
    drop(stopped);
}

#[test]
fn tape_scope_rollback_on_err_leaves_zero_leaked_ops() {
    let guard = TapeScope::guard_with_capacity(2048);
    let c0 = TapeScope::with_active(|t| t.input(black76_price(100.0, 95.0, 0.25, 0.5, 0.98, true)));
    let p0 =
        TapeScope::with_active(|t| t.input(black76_price(100.0, 95.0, 0.25, 0.5, 0.98, false)));
    let c1 =
        TapeScope::with_active(|t| t.input(black76_price(100.0, 105.0, 0.25, 0.5, 0.98, true)));
    let p1 =
        TapeScope::with_active(|t| t.input(black76_price(100.0, 105.0, 0.25, 0.5, 0.98, false)));
    let bad_call = TapeScope::with_active(|t| t.input(2.0)); // below intrinsic 100 - 90 = 10

    let ops_before = TapeScope::with_active(|t| t.ops.len());

    // Slice 0 succeeds and allocates many tape ops; Slice 1 fails an arbitrage bound check.
    let good_slice = OptionPriceSlice::from_parity_regression(
        TapeVar::from_f64(0.5),
        vec![
            (TapeVar::from_f64(95.0), c0),
            (TapeVar::from_f64(105.0), c1),
        ],
        vec![
            (TapeVar::from_f64(95.0), p0),
            (TapeVar::from_f64(105.0), p1),
        ],
    );
    let bad_slice = OptionPriceSlice::with_discount_and_forward(
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(0.95),
        TapeVar::from_f64(100.0),
        vec![(TapeVar::from_f64(90.0), bad_call)],
        vec![],
    );

    let err = OptionSurfaceStripper::default().strip(&[good_slice.clone(), bad_slice]);
    assert!(matches!(
        err,
        Err(OptionSurfaceStripperError::ArbitrageBoundViolation { .. })
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.ops.len()),
        ops_before,
        "failed multi-slice strip must roll back all intermediate ArenaTape ops"
    );

    // Strip the valid slice, then verify a failing implied_vol query also leaves zero leaked ops.
    let surf = OptionSurfaceStripper::default()
        .strip(&[good_slice])
        .unwrap();
    let ops_after_valid = TapeScope::with_active(|t| t.ops.len());
    assert!(ops_after_valid > ops_before);
    assert!(
        surf.implied_vol(TapeVar::from_f64(-0.1), TapeVar::from_f64(100.0))
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.ops.len()), ops_after_valid);

    let mut stopped = guard.stop().expect("active tape");
    stopped.clear();
    drop(stopped);
}

#[test]
fn ad_known_df_near_atm_gaussian_kernel_scale_propagates_strike_and_quote_tangents() {
    let t = 0.75_f64;
    let f_true = 100.0_f64;
    let df_true = 0.97_f64;
    let strikes = [85.0_f64, 95.0, 105.0, 118.0];
    let vols = [0.28_f64, 0.25, 0.24, 0.27];
    // Introduce small within-tolerance parity spreads so Gaussian weights actively shift the forward.
    let call_noise = [4.0e-3_f64, -3.0e-3, 2.5e-3, -5.0e-3];
    let calls_f64: Vec<f64> = strikes
        .iter()
        .zip(&vols)
        .zip(&call_noise)
        .map(|((&k, &v), &n)| black76_price(f_true, k, v, t, df_true, true) + n)
        .collect();
    let puts_f64: Vec<f64> = strikes
        .iter()
        .zip(&vols)
        .map(|(&k, &v)| black76_price(f_true, k, v, t, df_true, false))
        .collect();

    let cfg = OptionSurfaceStripperConfig::default().with_parity_tolerance(1e-2);
    let eval_f64 = |ks: &[f64; 4], cs: &[f64]| -> (f64, Vec<f64>) {
        let sl = OptionPriceSlice::with_discount_factor(
            t,
            df_true,
            ks.iter().copied().zip(cs.iter().copied()).collect(),
            ks.iter().copied().zip(puts_f64.iter().copied()).collect(),
        );
        let stripped = OptionSurfaceStripper::new(cfg)
            .unwrap()
            .strip_slice(&sl)
            .unwrap();
        (stripped.forward, stripped.implied_vols)
    };

    let h = 1e-6_f64;
    let mut k0_p = strikes;
    let mut k0_m = strikes;
    k0_p[0] += h;
    k0_m[0] -= h;
    let (fp_k0, vp_k0) = eval_f64(&k0_p, &calls_f64);
    let (fm_k0, vm_k0) = eval_f64(&k0_m, &calls_f64);
    let fd_f_k0 = (fp_k0 - fm_k0) / (2.0 * h);

    // Dual<1> on boundary strike k_min (enters kernel scale directly):
    let calls_d: Vec<(Dual<1>, Dual<1>)> = strikes
        .iter()
        .zip(&calls_f64)
        .enumerate()
        .map(|(j, (&k, &c))| {
            let dk = if j == 0 {
                Dual::variable(k, 0)
            } else {
                Dual::from_value(k)
            };
            (dk, Dual::from_value(c))
        })
        .collect();
    let puts_d: Vec<(Dual<1>, Dual<1>)> = strikes
        .iter()
        .zip(&puts_f64)
        .enumerate()
        .map(|(j, (&k, &p))| {
            let dk = if j == 0 {
                Dual::variable(k, 0)
            } else {
                Dual::from_value(k)
            };
            (dk, Dual::from_value(p))
        })
        .collect();
    let sl_d = OptionPriceSlice::with_discount_factor(
        Dual::from_value(t),
        Dual::from_value(df_true),
        calls_d,
        puts_d,
    );
    let cfg_d = OptionSurfaceStripperConfig::<Dual<1>>::default().with_parity_tolerance(1e-2);
    let out_d = OptionSurfaceStripper::new(cfg_d)
        .unwrap()
        .strip_slice(&sl_d)
        .unwrap();
    assert_close(
        out_d.forward.d[0],
        fd_f_k0,
        1e-7 * fd_f_k0.abs().max(1.0),
        "Dual<1> d(forward)/d(k_min) through Gaussian kernel scale",
    );
    for j in 0..4 {
        let fd_v = (vp_k0[j] - vm_k0[j]) / (2.0 * h);
        assert_close(
            out_d.implied_vols[j].d[0],
            fd_v,
            1e-7 * fd_v.abs().max(1.0),
            &format!("Dual<1> d(vol[{j}])/d(k_min)"),
        );
    }

    // ArenaTape reverse AD wrt both boundary strikes (k_min, k_max) and a quote:
    let guard = TapeScope::guard_with_capacity(4096);
    let k_vars: Vec<TapeVar> = strikes
        .iter()
        .map(|&k| TapeScope::with_active(|tape| tape.input(k)))
        .collect();
    let c_vars: Vec<TapeVar> = calls_f64
        .iter()
        .map(|&c| TapeScope::with_active(|tape| tape.input(c)))
        .collect();
    let sl_tv = OptionPriceSlice::with_discount_factor(
        TapeVar::from_f64(t),
        TapeVar::from_f64(df_true),
        k_vars.iter().copied().zip(c_vars.iter().copied()).collect(),
        k_vars
            .iter()
            .copied()
            .zip(puts_f64.iter().map(|&p| TapeVar::from_f64(p)))
            .collect(),
    );
    let cfg_tv = OptionSurfaceStripperConfig::<TapeVar>::default().with_parity_tolerance(1e-2);
    let out_tv = OptionSurfaceStripper::new(cfg_tv)
        .unwrap()
        .strip_slice(&sl_tv)
        .unwrap();
    let adj = TapeScope::gradient_from(out_tv.forward);
    let g_k0 = adj.gradient(k_vars[0]);
    let g_k3 = adj.gradient(k_vars[3]);
    let g_c1 = adj.gradient(c_vars[1]);
    let mut stopped = guard.stop().expect("active tape");

    let mut k3_p = strikes;
    let mut k3_m = strikes;
    k3_p[3] += h;
    k3_m[3] -= h;
    let fd_f_k3 = (eval_f64(&k3_p, &calls_f64).0 - eval_f64(&k3_m, &calls_f64).0) / (2.0 * h);
    let mut c1_p = calls_f64.clone();
    let mut c1_m = calls_f64.clone();
    c1_p[1] += h;
    c1_m[1] -= h;
    let fd_f_c1 = (eval_f64(&strikes, &c1_p).0 - eval_f64(&strikes, &c1_m).0) / (2.0 * h);

    assert_close(
        g_k0,
        fd_f_k0,
        1e-7 * fd_f_k0.abs().max(1.0),
        "ArenaTape d(forward)/d(k_min)",
    );
    assert_close(
        g_k3,
        fd_f_k3,
        1e-7 * fd_f_k3.abs().max(1.0),
        "ArenaTape d(forward)/d(k_max)",
    );
    assert_close(
        g_c1,
        fd_f_c1,
        1e-7 * fd_f_c1.abs().max(1.0),
        "ArenaTape d(forward)/d(C[1])",
    );
    stopped.clear();
    drop(stopped);
}

#[test]
fn displacement_rounding_preserves_the_economic_otm_side() {
    let displacement = 1e16;
    let vol = 1e-16;
    let puts = [0.0, 0.5].map(|k| {
        (
            k,
            black76_with_difference(displacement, displacement, 1.0 - k, vol, 1.0, false),
        )
    });
    let slice = OptionPriceSlice::with_discount_and_forward(1.0, 1.0, 1.0, vec![], puts.to_vec());
    let cfg = OptionSurfaceStripperConfig::default()
        .with_vol_model(StripperVolModel::ShiftedLognormal { displacement })
        .with_strike_extrapolation(
            StripperStrikeExtrapolation::Linear,
            StripperStrikeExtrapolation::Linear,
        );
    let surface = OptionSurfaceStripper::strip_slices(&[slice], cfg).unwrap();
    for strike in [0.0, 0.5] {
        assert_close(
            surface.implied_vol(1.0, strike).unwrap(),
            vol,
            1e-28,
            "rounded shifted put",
        );
    }
}

#[test]
fn sorted_strike_selection_keeps_atm_ties_and_fallback_order() {
    use StripperOptionSide::{BlendedAtm, Call, Put};

    let quote = |k, call| (k, black76_price(100.0, k, 0.25, 1.0, 1.0, call));
    for (otm, sides) in [
        (true, [Put, BlendedAtm, Call]),
        (false, [Call, BlendedAtm, Put]),
    ] {
        let cfg = OptionSurfaceStripperConfig::default()
            .with_prefer_out_of_the_money(otm)
            .with_atm_tie_break(StripperAtmTieBreak::BlendCallPut);
        let stripper = OptionSurfaceStripper::new(cfg).unwrap();
        let strikes = [110.0, 90.0, 100.0];
        let slice = OptionPriceSlice::with_discount_and_forward(
            1.0,
            1.0,
            100.0,
            strikes.map(|k| quote(k, true)).to_vec(),
            strikes.map(|k| quote(k, false)).to_vec(),
        );
        let smile = stripper.strip_slice(&slice).unwrap();
        assert_eq!(smile.strikes, [90.0, 100.0, 110.0]);
        assert_eq!(smile.selected_sides, sides);

        let (kc, kp) = if otm { (90.0, 110.0) } else { (110.0, 90.0) };
        let empty_wings = OptionPriceSlice::with_discount_and_forward(
            1.0,
            1.0,
            100.0,
            vec![quote(kc, true)],
            vec![quote(kp, false)],
        );
        let fallback = stripper.strip_slice(&empty_wings).unwrap();
        assert_eq!(fallback.strikes, [90.0, 110.0]);
        assert_eq!(fallback.selected_sides, [sides[2], sides[0]]);
    }
}

#[test]
fn primal_surface_preserves_shifted_smiles_and_interpolation() {
    let c = Dual::<1>::from_value;
    let slices = [1.0, 2.0].map(|t| {
        OptionPriceSlice::with_discount_and_forward(
            c(t),
            c(0.98),
            c(1.0),
            vec![(c(1.0), Dual::variable(0.2 * t, 0)), (c(1.1), c(0.15 * t))],
            vec![],
        )
    });
    let cfg = OptionSurfaceStripperConfig::default()
        .with_vol_model(StripperVolModel::ShiftedLognormal {
            displacement: c(0.5),
        })
        .with_time_interpolation(StripperTimeInterpolation::BilinearVol)
        .with_time_extrapolation(StripperTimeExtrapolation::FlatVariance);
    let surface = OptionSurfaceStripper::strip_slices(&slices, cfg).unwrap();
    let primal = surface.clone().into_primal();
    assert_eq!(
        primal.vol_model(),
        StripperVolModel::ShiftedLognormal { displacement: 0.5 }
    );
    for (t, k) in [(1.0, 1.0), (1.5, 1.05), (2.0, 1.1), (3.0, 1.05)] {
        assert_close(
            primal.implied_vol(t, k).unwrap(),
            surface.implied_vol(c(t), c(k)).unwrap().val,
            1e-15,
            "primal interpolation",
        );
    }
}

#[test]
fn parity_regression_keeps_strike_units_and_exact_identifiability() {
    let config = OptionSurfaceStripperConfig {
        strike_match_tolerance: 1e-200,
        ..Default::default()
    };
    let stripper = OptionSurfaceStripper::new(config).unwrap();
    for scale in [1e-160, 1e-14, 1., 1e160] {
        let f = 100. * scale;
        let prices = |call| {
            [90., 100., 110.]
                .map(|x| {
                    let k = x * scale;
                    (k, black76_price(f, k, 0.2, 1., 0.97, call))
                })
                .to_vec()
        };
        let sample = OptionPriceSlice::from_parity_regression(1., prices(true), prices(false));
        for forward in [None, Some(f)] {
            let sl = stripper
                .strip_slice(&OptionPriceSlice {
                    forward,
                    ..sample.clone()
                })
                .unwrap();
            assert_close(sl.forward / scale, 100., 2e-12, "forward");
            assert_close(sl.discount_factor, 0.97, 1e-14, "discount");
            for v in sl.implied_vols {
                assert_close(v, 0.2, 1e-14, "volatility");
            }
        }
        let atm = OptionPriceSlice {
            expiry: 1.,
            forward: Some(f),
            discount_factor: None,
            calls: vec![(f, scale)],
            puts: vec![(f, scale)],
        };
        assert!(matches!(
            stripper.strip_slice(&atm),
            Err(OptionSurfaceStripperError::InsufficientPairedStrikes { .. })
        ));
    }
}

#[test]
fn known_discount_weights_retain_the_nearest_strike_in_the_gaussian_tail() {
    let config = OptionSurfaceStripperConfig::default().with_vol_model(StripperVolModel::Normal);
    let s = OptionPriceSlice::with_discount_factor(
        1.,
        1.,
        vec![(1100., 1.), (1101., 1.)],
        vec![(1100., 1001.001), (1101., 1001.998)],
    );
    let sl = OptionSurfaceStripper::new(config)
        .unwrap()
        .strip_slice(&s)
        .unwrap();
    // The second weight relative to the first is below exp(-8000).
    assert_close(sl.forward, 99.999, 1e-13, "far strike weighting");
}

#[test]
fn discount_origin_and_narrow_volatility_interpolation_retain_limits() {
    use ql_ad::Dual2;
    type D = Dual2<1>;
    let c = D::from_value;
    let quoted = OptionPriceSlice::with_discount_and_forward(
        c(2.),
        c(0.97),
        c(1.),
        vec![(c(1.), c(0.03))],
        vec![],
    );
    let s = OptionSurfaceStripper::default().strip(&[quoted]).unwrap();
    let df = s.discount_factor(D::variable(0., 0)).unwrap();
    let slope = 0.97_f64.ln() / 2.;
    assert_eq!(df.val, 1.);
    assert_close(df.d1[0], slope, 1e-15, "discount slope");
    assert_close(df.d2[0][0], slope * slope, 1e-15, "discount curvature");
    assert!(matches!(
        s.discount_factor(c(1e6)),
        Err(OptionSurfaceStripperError::NonPositiveDiscountFactor { .. })
    ));
    for scale in [1e-200, 1e-160, 1e-3, 0.2] {
        let slice = |t, v| {
            OptionPriceSlice::with_discount_and_forward(
                t,
                1.,
                1.,
                vec![(1., black76_price(1., 1., v, t, 1., true))],
                vec![],
            )
        };
        let s = OptionSurfaceStripper::default()
            .strip(&[slice(1., scale), slice(2., 2. * scale)])
            .unwrap();
        let u = s.slices()[0].implied_vols[0] / scale;
        let v = s.slices()[1].implied_vols[0] / scale;
        let midpoint = s.implied_vol(1.5, 1.).unwrap() / scale;
        assert_close(
            midpoint,
            u.hypot(2_f64.sqrt() * v) / 3_f64.sqrt(),
            1e-14,
            "scaled variance",
        );
        if scale < 1e-150 {
            assert_close(midpoint, 3_f64.sqrt(), 1e-14, "tiny Black round trip");
        }
    }
}

#[test]
fn cash_prices_preserve_inverse_risk_when_unit_premiums_leave_binary64() {
    type D = ql_ad::Dual2<3>;
    let c = D::from_value;
    let normal = StripperVolModel::Normal;
    let black = StripperVolModel::ShiftedLognormal {
        displacement: c(1.),
    };
    // Independent 110-digit Gaussian premiums and annual vegas at 40σ,
    // followed by a normal ATM price whose undiscounted value overflows.
    for (model, strike, t, df, price, vega, sigma, d1d2) in [
        (
            normal,
            40.,
            1.,
            1e300,
            9.128344722912972e-52,
            1.4632702508383034e-48,
            1.,
            1600.,
        ),
        (
            black,
            0.4_f64.exp_m1(),
            1.,
            1e300,
            1.1149246229004963e-53,
            1.7872199799181684e-48,
            0.01,
            1600. - 0.000025,
        ),
        (
            normal,
            0.,
            1e300,
            1e-250,
            3.989422804014327e99,
            3.989422804014327e-101,
            1e200,
            0.,
        ),
    ] {
        let slice = OptionPriceSlice::with_discount_and_forward(
            D::variable(1., 2) * t,
            D::variable(1., 1) * df,
            c(0.),
            vec![(c(strike), D::variable(1., 0) * price)],
            vec![],
        );
        let cfg = OptionSurfaceStripperConfig::default().with_vol_model(model);
        let vol = OptionSurfaceStripper::new(cfg)
            .unwrap()
            .strip_slice(&slice)
            .unwrap()
            .implied_vols[0];
        let a = price / vega;
        let b = -d1d2 * (a / sigma) * a;
        let gradient = [a, -a, -0.5 * sigma];
        let hessian = [
            [b, -a - b, -0.5 * a],
            [-a - b, 2. * a + b, 0.5 * a],
            [-0.5 * a, 0.5 * a, 0.75 * sigma],
        ];
        assert_close(vol.val / sigma, 1., 2e-14, "scaled inverse");
        for i in 0..3 {
            assert_close(
                vol.d1[i],
                gradient[i],
                5e-12 * gradient[i].abs(),
                "inverse gradient",
            );
            for j in 0..3 {
                assert_close(
                    vol.d2[i][j],
                    hessian[i][j],
                    5e-12 * a + 1e-14 * hessian[i][j].abs(),
                    "inverse curvature",
                );
            }
        }
    }
}

#[test]
fn atm_blend_inverts_the_quoted_strikes_before_publishing_the_midpoint() {
    let cfg = OptionSurfaceStripperConfig::default()
        .with_vol_model(StripperVolModel::Normal)
        .with_atm_tie_break(StripperAtmTieBreak::BlendCallPut);
    for vol in [1e-10, 1e-12] {
        let quote = |k, call| (k, bachelier_price(1., k, vol, 1., 1., call));
        let slice = OptionPriceSlice::with_discount_and_forward(
            1.,
            1.,
            1.,
            vec![quote(1. + vol / 2., true)],
            vec![quote(1. - vol / 2., false)],
        );
        let s = OptionSurfaceStripper::new(cfg)
            .unwrap()
            .strip_slice(&slice)
            .unwrap();
        assert_eq!(s.strikes, [1.]);
        assert_eq!(s.selected_sides, [StripperOptionSide::BlendedAtm]);
        assert_close(s.implied_vols[0] / vol, 1., 1e-14, "paired quotes");
    }
}

#[test]
fn parity_fit_resolves_adjacent_strikes_and_extreme_units() {
    let cfg = OptionSurfaceStripperConfig {
        vol_model: StripperVolModel::Normal,
        strike_match_tolerance: 1e-200,
        ..Default::default()
    };
    let stripper = OptionSurfaceStripper::new(cfg).unwrap();
    for f in [1_f64, 1e100, 1e300] {
        let k = f.next_up();
        let h = k - f;
        // The two parity observations are (F,0) and (F+h,-h).
        let slice = OptionPriceSlice::from_parity_regression(
            1.,
            vec![(f, h), (k, h)],
            vec![(f, h), (k, 2. * h)],
        );
        let fit = stripper.strip_slice(&slice).unwrap();
        assert_eq!(fit.forward, f);
        assert_eq!(fit.discount_factor, 1.);
    }
    for (f, df, width, vol) in [(1e308, 0.95, 1e306, 5e306), (0., 1e308, 0.01, 0.025)] {
        let quotes = |side| {
            [f - width, f, f + width]
                .map(|k| (k, bachelier_price(f, k, vol, 1., df, side)))
                .to_vec()
        };
        let mut sample = OptionPriceSlice::from_parity_regression(1., quotes(true), quotes(false));
        for (d, forward) in [(None, None), (Some(df), None), (None, Some(f))] {
            sample.forward = forward;
            sample.discount_factor = d;
            let fit = stripper.strip_slice(&sample).unwrap();
            assert_close(fit.discount_factor / df, 1., 1e-13, "discount");
            assert_close((fit.forward - f) / width, 0., 5e-14, "forward");
        }
    }
    let bad = OptionPriceSlice::with_discount_and_forward(
        1.,
        1e300,
        1e20,
        vec![(1e20, 1e300)],
        vec![(1e20, 1.01e300)],
    );
    assert!(matches!(
        OptionSurfaceStripper::new(cfg.with_parity_tolerance(0.))
            .unwrap()
            .strip_slice(&bad),
        Err(OptionSurfaceStripperError::PutCallParityViolation { .. })
    ));
}

#[test]
fn flat_total_variance_and_linear_wings_keep_representable_values() {
    let cfg = OptionSurfaceStripperConfig::default()
        .with_vol_model(StripperVolModel::Normal)
        .with_time_extrapolation(StripperTimeExtrapolation::FlatVariance);
    for (t, v, query, expected, total) in [
        (1e-300, 1e180, 1e-300, 1e180, 1e60),
        (1e200, 1e-200, 1e200, 1e-200, 1e-200),
        (1e-200, 0.2, 1e200, 2e-201, 4e-202),
    ] {
        let slice = OptionPriceSlice::with_discount_and_forward(
            t,
            1.,
            0.,
            vec![(0., bachelier_price(0., 0., v, t, 1., true))],
            vec![],
        );
        let surface = OptionSurfaceStripper::strip_slices(&[slice], cfg).unwrap();
        assert_close(
            surface.implied_vol(query, 0.).unwrap() / expected,
            1.,
            2e-14,
            "vol",
        );
        assert_close(
            surface.total_variance(query, 0.).unwrap() / total,
            1.,
            2e-14,
            "variance",
        );
        assert_eq!(surface.discount_factor(query).unwrap(), 1.);
    }
    let linear = StripperStrikeExtrapolation::Linear;
    let mut smile = ql_vol::StrippedSmileSlice {
        expiry: 1.,
        forward: 0.,
        discount_factor: 1.,
        strikes: vec![-f64::MAX, f64::MAX],
        implied_vols: vec![0.1, 0.3],
        selected_sides: vec![StripperOptionSide::Put, StripperOptionSide::Call],
    };
    assert_close(
        smile.implied_vol(0., linear, linear).unwrap(),
        0.2,
        1e-15,
        "wide",
    );
    smile.strikes = vec![0., 1e-320];
    assert_eq!(smile.implied_vol(0., linear, linear).unwrap(), 0.1);
    assert_close(
        smile.implied_vol(2e-320, linear, linear).unwrap(),
        0.5,
        1e-15,
        "wing",
    );
}

#[test]
fn shift_validation_includes_discarded_inputs_and_queries_on_the_active_tape() {
    let _scope = TapeScope::guard();
    let c = TapeVar::from_f64;
    let x = TapeScope::with_active(|t| t.input(3.));
    let mut sl = OptionPriceSlice::with_discount_and_forward(
        c(1.),
        c(1.),
        c(100.),
        vec![(c(110.), x)],
        vec![(c(90.), x)],
    );
    let strip = OptionSurfaceStripper::default();
    let surf = strip.strip(std::slice::from_ref(&sl)).unwrap();
    let mut malformed = surf.slice(0).unwrap().clone();
    malformed.implied_vols[0] = c(-0.2);
    sl.calls.push((c(-1.), x));
    let mark = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        strip.strip_slice(&sl),
        Err(OptionSurfaceStripperError::InvalidShiftedCoordinate { .. })
    ));
    assert!(matches!(
        surf.implied_vol(c(1.), c(0.)),
        Err(OptionSurfaceStripperError::InvalidShiftedCoordinate { .. })
    ));
    let flat = StripperStrikeExtrapolation::Flat;
    assert!(matches!(
        malformed.implied_vol(c(90.), flat, flat),
        Err(OptionSurfaceStripperError::InvalidInput(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
}

#[test]
fn annualized_variance_blend_retains_small_weights_and_moving_clock_risk() {
    type D = ql_ad::Dual2<5>;
    let c = D::from_value;
    let [u, v, t, l, r] = std::array::from_fn(|i| D::variable(1., i));
    let cfg = OptionSurfaceStripperConfig::default().with_vol_model(StripperVolModel::Normal);
    let slice = |maturity: f64, clock: D, annual: D| {
        // ATM normal premium is σ√T/√(2π).
        let price = annual * clock.sqrt() * (maturity.sqrt() / (2. * std::f64::consts::PI).sqrt());
        OptionPriceSlice::with_discount_and_forward(
            clock * maturity,
            c(1.),
            c(0.),
            vec![(c(0.), price)],
            vec![],
        )
    };
    let surface = OptionSurfaceStripper::strip_slices(
        &[slice(1e-300, l, u * 1e200), slice(1e300, r, v * 1e-10)],
        cfg,
    )
    .unwrap();
    // The short pillar's annual weight is 1e-400 to leading order.
    let vol = surface.implied_vol(t * 1e100, c(0.)).unwrap();
    assert_close(vol.val, 1., 1e-14, "vol");
    assert_close(vol.d1[0], 1., 1e-14, "short quote");
    assert_close(vol.d1[1] / 1e-20, 1., 1e-14, "long quote");
    assert_close(vol.d1[2], -0.5, 1e-14, "query time");
    assert_close(vol.d2[2][2], 0.75, 1e-14, "query curvature");
    assert_close(vol.d2[0][2], -0.5, 1e-14, "query/quote");
    assert_close(
        surface.total_variance(c(1e100), c(0.)).unwrap().val / 1e100,
        1.,
        1e-14,
        "variance",
    );

    for unit in [1., 1e-300, 1e300] {
        let (a, b) = (u * 0.4, v * 0.2);
        let s =
            OptionSurfaceStripper::strip_slices(&[slice(unit, l, a), slice(2. * unit, r, b)], cfg)
                .unwrap();
        let right = r * 2.;
        for h in [1., 1_f64.next_up(), 1.5, 2_f64.next_down(), 2.] {
            let time = t * h;
            let q = s.implied_vol(time * unit, c(0.)).unwrap();
            let expected = if (time * unit).val == unit {
                a
            } else if (time * unit).val == 2. * unit {
                b
            } else {
                // Check the five-variable jet against the dimensionless formula.
                (((right - time) * l * a * a + (time - l) * right * b * b) / ((right - l) * time))
                    .sqrt()
            };
            assert_close(q.val, expected.val, 2e-14, "value");
            for i in 0..5 {
                assert_close(q.d1[i], expected.d1[i], 2e-14, "slope");
                for j in 0..5 {
                    assert_close(q.d2[i][j], expected.d2[i][j], 5e-14, "curvature");
                }
            }
        }
    }
}

#[test]
fn discounted_black_caps_and_overflowing_normal_gaps_use_the_original_cash_units() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    // 160-digit roots at the exact binary cash quotes. Relative premium
    // sensitivity is P/Vega and curvature is −d1 d2 (P/Vega)²/σ.
    #[rustfmt::skip]
    let inputs = [
        (1.3,1.3,0.75,0.975,16.74281309668486,4.138717416701083e15,7.169683543496899e31),
        (1.3,1.,0.75,0.975,16.711845747315326,4.146194973416514e15,7.182280059068991e31),
        (1e-307,1e-307,1e300,9.999999999999988e-8,16.00926836662326,2.0540869355456213e14,1.6886868997700274e29),
        (1e-320,1e-320,1e300,9.999255254041972e-21,8.000000000000476,7471.680271047204,111652012.1455187),
    ];
    let stripper = OptionSurfaceStripper::default();
    for (f, k, df, price, iv, g, h) in inputs {
        for call in [true, false] {
            let quote = |cash| {
                let (forward, strike) = if call { (f, k) } else { (k, f) };
                let pair = (c(strike), D::variable(1., 0) * cash);
                let (calls, puts) = if call {
                    (vec![pair], vec![])
                } else {
                    (vec![], vec![pair])
                };
                OptionPriceSlice::with_discount_and_forward(c(1.), c(df), c(forward), calls, puts)
            };
            let v = stripper.strip_slice(&quote(price)).unwrap().implied_vols[0];
            assert_close(v.val / iv, 1., 2e-13, "near cap");
            assert_close(v.d1[0] / g, 1., 5e-12, "near-cap slope");
            assert_close(v.d2[0][0] / h, 1., 1e-11, "near-cap curvature");
            assert!(matches!(
                stripper.strip_slice(&quote(df * f)),
                Err(OptionSurfaceStripperError::ArbitrageBoundViolation { .. })
            ));
        }
    }

    let normal = OptionSurfaceStripper::new(
        OptionSurfaceStripperConfig::default().with_vol_model(StripperVolModel::Normal),
    )
    .unwrap();
    let slice = |price| {
        OptionPriceSlice::with_discount_and_forward(
            c(100.),
            c(0.1),
            c(1e308),
            vec![(c(-1e308), D::variable(price, 0))],
            vec![],
        )
    };
    let v = normal
        .strip_slice(&slice(2.0084907026168297e307))
        .unwrap()
        .implied_vols[0];
    assert_close(v.val / 1e307, 1., 1e-14, "large gap");
    assert_close(v.d1[0], 18.521616940414324, 2e-12, "large gap slope");
    assert!(matches!(
        normal.strip_slice(&slice(2e307)),
        Err(OptionSurfaceStripperError::ArbitrageBoundViolation { .. })
    ));
}

#[test]
fn direct_and_explicit_gaps_have_distinct_cash_roots_near_the_cap() {
    use ql_vol::{implied_black_vol, implied_black_with_difference};
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    // 100 − binary64(0.1) and binary64(99.9) differ in the last cash
    // increment. Solve F Φ(−d1) + K Φ(d2) = cap − P for each convention.
    let p = D::variable(1., 0) * 100_f64.next_down();
    for (f, k, call) in [(100., 0.1, true), (0.1, 100., false)] {
        let quoted = implied_black_vol(c(f), c(k), c(1.), p, call).unwrap();
        let explicit = implied_black_with_difference(c(f), c(k), c(f - k), c(1.), p, call).unwrap();
        let model = ql_vol::OptionletModel::ShiftedLognormal { shift: 0. };
        assert_eq!(
            model.implied_vol(f, k, 1., p.val, call).unwrap(),
            quoted.val
        );
        for (v, root, g, h) in [
            (
                quoted,
                15.656928711535589,
                1.7749873234904118e15,
                1.2292932411639074e31,
            ),
            (
                explicit,
                15.571759008197357,
                1.2742956409137825e15,
                6.300948816245446e30,
            ),
        ] {
            assert_close(v.val, root, 1e-13, "root");
            assert_close(v.d1[0] / g, 1., 1e-13, "slope");
            assert_close(v.d2[0][0] / h, 1., 2e-13, "curvature");
        }
    }
}

#[test]
fn complementary_black_tails_agree_across_the_switch_and_at_large_widths() {
    use ql_ad::ScaledJetCoeff as Wide;
    let model = ql_vol::OptionletModel::ShiftedLognormal { shift: 0. };
    // These knots put the nearer d at ±1. Test both neighboring floats
    // against the analytic vega and a 145-digit Gaussian integral.
    for (ratio, width, price) in [
        (1., 2_f64, 0.6826894921370859),
        (1.5_f64.exp(), 3., 0.7393857283676394),
        (4_f64.exp(), 4., 0.767642810808157),
        (12_f64.exp(), 6., 0.7946908292774151),
    ] {
        for (f, k) in [(1., ratio), (ratio, 1.)] {
            let mut last = Wide::ZERO;
            for v in [width.next_down(), width, width.next_up()] {
                let (p, g) = model.time_value_and_vega(f, k, 1., v).unwrap();
                assert!((p - last).hi >= 0.);
                last = p;
                assert_close(p.to_f64(), price, 6e-16, "transition price");
                assert_close(g.to_f64(), 0.24197072451914335, 6e-16, "transition vega");
                assert_close(
                    model.implied_from_time_value(f, k, 1., p).unwrap(),
                    v,
                    5e-15,
                    "transition inverse",
                );
            }
        }
    }
    for (vol, deficit, vega) in [
        (10., 5.733031437583878e-7, 1.4867195147342977e-6),
        (16., 1.2441921148543568e-15, 5.052271083536892e-15),
        (20., 1.523970604832105e-23, 7.694598626706419e-23),
        (40., 5.507248237212467e-89, 5.520948362159763e-88),
        (70., 2.2498214129448125e-268, 3.940396277136024e-267),
    ] {
        let (p, g) = model.time_value_and_vega(1., 1., 1., vol).unwrap();
        assert_close(
            (Wide::from_f64(1.) - p).to_f64() / deficit,
            1.,
            2e-13,
            "cap deficit",
        );
        assert_close(g.to_f64() / vega, 1., 2e-13, "tail vega");
        assert_close(
            model.implied_from_time_value(1., 1., 1., p).unwrap(),
            vol,
            1e-13,
            "tail inverse",
        );
    }
}

#[test]
fn nested_variance_interpolation_retains_clock_risk_across_quote_scales() {
    type J = ql_ad::Jet1<ql_ad::Dual2<1>>;
    let c = J::from_f64;
    let t = J::variable(ql_ad::Dual2::variable(2., 0));
    let config = OptionSurfaceStripperConfig::default()
        .with_vol_model(StripperVolModel::Normal)
        .with_time_interpolation(StripperTimeInterpolation::LinearVariance);
    let stripper = OptionSurfaceStripper::new(config).unwrap();
    for scale in [1e-160, 0.2, 1e150] {
        let slice = |expiry: f64, vol: f64| {
            let price = bachelier_price(1., 1., vol * scale, expiry, 1., true);
            OptionPriceSlice::with_discount_and_forward(
                c(expiry),
                c(1.),
                c(1.),
                vec![(c(1.), c(price))],
                vec![],
            )
        };
        let mut slices = [slice(1., 1.), slice(3., 1.5)];
        let surface = stripper.strip(&slices).unwrap();
        let vol = surface.implied_vol(t, c(1.)).unwrap() / scale;
        // Interpolate the total variances 1 and 6.75 before annualizing.
        let expected = (c(2.875) - c(1.875) / t).sqrt();
        assert_close(
            vol.dv.d2[0][0],
            expected.dv.d2[0][0],
            1e-12,
            "third time derivative",
        );
        slices.reverse();
        assert!(matches!(
            stripper.strip(&slices),
            Err(OptionSurfaceStripperError::InvalidInput(_))
        ));
    }
}

#[test]
fn itm_quotes_retain_the_cash_difference_before_and_after_discount() {
    type D = ql_ad::Dual2<1>;
    let c = D::from_value;
    let black = StripperVolModel::ShiftedLognormal {
        displacement: c(0.),
    };
    let normal = StripperVolModel::Normal;
    // 112-digit inversions of the exact binary cash quotes one step above
    // displayed intrinsic. For D = 1, P − F + K is exactly 5 * 2^-60.
    #[rustfmt::skip]
    let inputs = [
        (black, 1., 0.24381235851571545, 933757892389536.9, -2.049135351827379e32),
        (normal, 1., 0.002108332416686339, 8035691256467.308, -1.7638806283786353e30),
        (black, 0.98, 0.24332945773639203, 1067685715421991.9, -2.6950877561122263e32),
        (normal, 0.98, 0.0021041766316201006, 9188504139989.668, -2.3199734594098626e30),
    ];
    for (model, discount, v, g, h) in inputs {
        let stripper = OptionSurfaceStripper::new(
            OptionSurfaceStripperConfig::default().with_vol_model(model),
        )
        .unwrap();
        let verify = |iv: D| {
            assert_close(iv.val / v, 1., 2e-13, "volatility");
            assert_close(iv.d1[0] / g, 1., 2e-12, "slope");
            assert_close(iv.d2[0][0] / h, 1., 2e-12, "curvature");
        };
        for (f, k, call) in [(0.019_f64, 0.003_f64, true), (0.003, 0.019, false)] {
            let px = D::variable((discount * (f - k).abs()).next_up(), 0);
            let quotes = vec![(c(k), px)];
            let (calls, puts) = if call {
                (quotes, vec![])
            } else {
                (vec![], quotes)
            };
            let slice =
                OptionPriceSlice::with_discount_and_forward(c(1.), c(discount), c(f), calls, puts);
            verify(stripper.strip_slice(&slice).unwrap().implied_vols[0]);
            if discount == 1. {
                if matches!(model, StripperVolModel::Normal) {
                    verify(ql_vol::implied_normal_vol(c(f), c(k), c(1.), px, call).unwrap());
                    assert_eq!(
                        ql_vol::implied_normal_vol(f, k, 1., (f - k).abs(), call).unwrap(),
                        0.
                    );
                } else {
                    verify(ql_vol::implied_black_vol(c(f), c(k), c(1.), px, call).unwrap());
                    let explicit =
                        ql_vol::implied_black_with_difference(f, k, f - k, 1., px.val, call)
                            .unwrap();
                    assert_close(explicit, 0.2429135718372865, 2e-14, "supplied difference");
                    assert!(ql_vol::implied_black_vol(f, k, 1., (f - k).abs(), call).is_err());
                }
            }
        }
    }
}

#[test]
fn shifting_the_levels_keeps_the_unrounded_distance_to_the_black_cap() {
    type D = ql_ad::Dual2<5>;
    // Invert the original binary cash quotes at 130 digits. The small
    // residual D(F + shift) - premium includes the low part of F + shift.
    #[rustfmt::skip]
    let inputs = [
        (1.3,0.2,0.5,1.,16.446416357687507,1.079860170216516e15,0.17243241825264743,4.7942994285241466e30),
        (0.2,1.3,0.1,0.9,17.240251162333564,5.894161129488446e16,0.0809714667660387,1.497203869445376e34),
        (-0.01,-0.02,0.1,0.9,16.74797933967827,5.538096845010132e16,1.4734864305413133,1.2841720428634001e34),
    ];
    for (a, b, shift, df, sigma, dp, dk, dpp) in inputs {
        let cap: f64 = (a + shift) * df;
        let price = cap.next_down();
        let [q, x, y, s, d] = std::array::from_fn(|i| D::variable([price, a, b, shift, df][i], i));
        let cfg = OptionSurfaceStripperConfig::default()
            .with_vol_model(StripperVolModel::ShiftedLognormal { displacement: s });
        let strip = OptionSurfaceStripper::new(cfg).unwrap();
        for call in [true, false] {
            let (f, k) = if call { (x, y) } else { (y, x) };
            let build = |p| {
                let one = vec![(k, p)];
                let (calls, puts) = if call { (one, vec![]) } else { (vec![], one) };
                let market =
                    OptionPriceSlice::with_discount_and_forward(D::one(), d, f, calls, puts);
                strip.strip_slice(&market)
            };
            assert!(matches!(
                build(D::from_value(cap)),
                Err(OptionSurfaceStripperError::ArbitrageBoundViolation { .. })
            ));
            let smile = build(q).unwrap();
            let v = smile.implied_vols[0];
            assert_eq!(smile.forward.val, f.val);
            assert_eq!(smile.strikes[0].val, k.val);
            assert_close(v.val, sigma, 1e-12, "shifted IV");
            // Near saturation the signed large-level delta equals one
            // up to a binary tick. Retain the small other partial too.
            for (g, want) in
                v.d1.into_iter()
                    .zip([dp, -df * dp, dk, dk - df * dp, -price * dp / df])
            {
                assert_close(g / want, 1., 1e-11, "cash gradient");
            }
            assert_close(v.d2[0][0] / dpp, 1., 1e-10, "cash curvature");
        }
    }
}
