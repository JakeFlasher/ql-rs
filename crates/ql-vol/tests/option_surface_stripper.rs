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
