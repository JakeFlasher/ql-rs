//! Verification suite for Multi-Currency Cross-Asset Heston Stochastic Volatility
//! (`FxHestonComponent`, `EqHestonComponent`, `CrossAssetHestonModel`,
//! `CrossAssetHestonPropagator`, `AnalyticCcLgmFxHestonEngine`,
//! `AnalyticCrossAssetLgmEqHestonEngine`, `CamImpliedFxHestonSmile`, `CamImpliedEqHestonSmile`,
//! `calibrate_cam_fx_heston_smile`, `calibrate_cam_eq_heston_smile`).

use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_curves::{FlatForwardCurve, YieldTermStructure};
use ql_math::PhiloxRng;
use ql_models::cross_asset_model::{
    AnalyticCcLgmFxHestonEngine, AnalyticCcLgmFxOptionEngine, AnalyticCrossAssetLgmEqEngine,
    AnalyticCrossAssetLgmEqHestonEngine, CamEqComponent, CamFxComponent,
    CamHestonCalibrationConfig, CamHestonSmileQuote, CamImpliedEqHestonSmile,
    CamImpliedFxHestonSmile, CrossAssetError, CrossAssetHestonModel, CrossAssetHestonPropagator,
    CrossAssetLgmEqPayoffMode, CrossAssetModel, DividendYieldSpec, EqBsComponent,
    EqHestonComponent, FxBsComponent, FxHestonComponent, IrLgm1fParametrization,
    calibrate_cam_eq_heston_smile, calibrate_cam_fx_heston_smile,
};
use ql_models::{
    CertifiedCosConfig, Complex, ComplexUnitLogCharFunc, CosHestonEngine, HestonParams,
};
use ql_time::Date;

fn flat_curve<T: Real>(rate: T) -> FlatForwardCurve<T> {
    FlatForwardCurve::new(Date(0), rate)
}

fn uniform_grid(t_end: f64, n_steps: usize) -> Vec<f64> {
    (0..=n_steps)
        .map(|i| t_end * (i as f64) / (n_steps as f64))
        .collect()
}

/// Runs antithetic Monte Carlo over `CrossAssetHestonPropagator<f64>` evaluating `eval_path`
/// on each terminal state, returning `(mean, std_error)` for each metric.
fn run_antithetic_mc<const M: usize>(
    prop: &CrossAssetHestonPropagator<f64>,
    n_pairs: usize,
    seed: u64,
    mut eval_path: impl FnMut(&[f64]) -> [f64; M],
) -> ([f64; M], [f64; M]) {
    let rng = PhiloxRng::new(seed);
    let n_steps = prop.num_steps();
    let g_dim = prop.gauss_dim();
    let s_dim = prop.state_dim();
    let mut sum = [0.0_f64; M];
    let mut sum_sq = [0.0_f64; M];

    let mut draws_pos = vec![0.0_f64; g_dim];
    let mut draws_neg = vec![0.0_f64; g_dim];
    let mut s_pos = vec![0.0_f64; s_dim];
    let mut s_neg = vec![0.0_f64; s_dim];
    let mut next_pos = vec![0.0_f64; s_dim];
    let mut next_neg = vec![0.0_f64; s_dim];

    for path_id in 0..(n_pairs as u64) {
        s_pos.copy_from_slice(prop.initial_state());
        s_neg.copy_from_slice(prop.initial_state());
        let mut block = 0_u32;
        for k in 0..n_steps {
            let rank = prop.step(k).active_rank;
            let mut d = 0;
            while d < rank {
                let n4 = rng.normal4(path_id, block);
                block += 1;
                for &z in &n4 {
                    if d < rank {
                        draws_pos[d] = z;
                        draws_neg[d] = -z;
                        d += 1;
                    }
                }
            }
            prop.advance_step(k, &s_pos, &draws_pos, &mut next_pos);
            prop.advance_step(k, &s_neg, &draws_neg, &mut next_neg);
            std::mem::swap(&mut s_pos, &mut next_pos);
            std::mem::swap(&mut s_neg, &mut next_neg);
        }
        let v_pos = eval_path(&s_pos);
        let v_neg = eval_path(&s_neg);
        for m in 0..M {
            let pair_avg = 0.5 * (v_pos[m] + v_neg[m]);
            sum[m] += pair_avg;
            sum_sq[m] += pair_avg * pair_avg;
        }
    }

    let inv_n = 1.0 / (n_pairs as f64);
    let means = std::array::from_fn(|m| sum[m] * inv_n);
    let ses = std::array::from_fn(|m| {
        let var = (sum_sq[m] * inv_n - means[m] * means[m]).max(0.0);
        (var * inv_n).sqrt()
    });
    (means, ses)
}

// =============================================================================
// 1. Exact Limiting Cases (< 1e-11 vs CosHestonEngine & AnalyticCcLgm / LgmEq)
// =============================================================================

#[test]
fn limit_zero_ir_vol_matches_cos_heston_fx_and_eq() {
    let dom_curve = flat_curve(0.035_f64);
    let for_curve = flat_curve(0.015_f64);
    let ir_dom = IrLgm1fParametrization::from_lgm_constant(0.05, 0.0).unwrap();
    let ir_for = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0).unwrap();

    // 1a. FX Heston with alpha_0 = alpha_1 = 0 -> exact CosHestonEngine (< 1e-11)
    let fx_spot = 1.18_f64;
    let fx_v0 = 0.0225_f64;
    let fx_kappa = 1.8_f64;
    let fx_theta = 0.0289_f64;
    let fx_sigma_v = 0.38_f64;
    let fx_rho = -0.55_f64;

    let fx_h = FxHestonComponent::try_new(fx_spot, fx_v0, fx_kappa, fx_theta, fx_sigma_v).unwrap();
    let fx_eng = AnalyticCcLgmFxHestonEngine::try_new(
        &ir_dom, &ir_for, &fx_h, 0.25, -0.2, 0.15, fx_rho, 0.1, -0.1,
    )
    .unwrap();
    let cos = CosHestonEngine {
        n_terms: 512,
        l_trunc: 18.0,
    };
    let hp_fx = HestonParams {
        v0: fx_v0,
        kappa: fx_kappa,
        theta: fx_theta,
        sigma_v: fx_sigma_v,
        rho: fx_rho,
    };

    for &expiry in &[0.5_f64, 1.5, 3.0] {
        let fwd = fx_h.fx_forward(&dom_curve, &for_curve, expiry);
        let strikes: Vec<f64> = [0.85, 0.95, 1.0, 1.05, 1.18]
            .iter()
            .map(|&m| fwd * m)
            .collect();
        for &is_call in &[true, false] {
            let hyb_strip = fx_eng
                .price_strip(&dom_curve, &for_curve, expiry, &strikes, is_call)
                .unwrap();
            let ref_strip =
                cos.price_strikes(&hp_fx, fx_spot, 0.035, 0.015, expiry, &strikes, is_call);
            for (k_idx, (&p_hyb, &p_ref)) in hyb_strip.iter().zip(&ref_strip).enumerate() {
                let diff = (p_hyb - p_ref).abs();
                assert!(
                    diff < 1e-11,
                    "FX zero-IR-vol mismatch at T={expiry}, k_idx={k_idx}, call={is_call}: hyb={p_hyb:.15}, ref={p_ref:.15}, diff={diff:.3e}"
                );
            }
        }
        // Put-call parity check < 1e-13:
        let calls = fx_eng
            .price_strip(&dom_curve, &for_curve, expiry, &strikes, true)
            .unwrap();
        let puts = fx_eng
            .price_strip(&dom_curve, &for_curve, expiry, &strikes, false)
            .unwrap();
        let df_d = dom_curve.discount_factor(expiry);
        for ((&c, &p), &k) in calls.iter().zip(&puts).zip(&strikes) {
            let pcp_err = ((c - p) - df_d * (fwd - k)).abs();
            assert!(pcp_err < 1e-13, "FX PCP error {pcp_err:.3e}");
        }
    }

    // 1b. Domestic & foreign Equity Heston (with dividend + repo curve) with alpha = 0 -> exact CosHestonEngine (< 1e-11)
    let eq_spot = 100.0_f64;
    let q_div = 0.02_f64;
    let q_repo = 0.005_f64; // net carry yield = 0.025
    let eq_v0 = 0.04_f64;
    let eq_kappa = 2.1_f64;
    let eq_theta = 0.0484_f64;
    let eq_sigma_v = 0.45_f64;
    let eq_rho = -0.65_f64;

    let eq_dom = EqHestonComponent::try_with_curves(
        0,
        eq_spot,
        DividendYieldSpec::Flat(q_div),
        Some(DividendYieldSpec::Flat(q_repo)),
        eq_v0,
        eq_kappa,
        eq_theta,
        eq_sigma_v,
    )
    .unwrap();
    let eq_for = EqHestonComponent::try_new(1, 250.0, 0.018, 0.035, 1.7, 0.042, 0.42).unwrap();

    // Factors: [z0, z1, x0, v_fx0, s0, s1, v_eq0, v_eq1] (dim = 8)
    let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(8);
    CrossAssetHestonModel::set_corr(&mut corr, 2, 3, fx_rho);
    CrossAssetHestonModel::set_corr(&mut corr, 4, 6, eq_rho);
    CrossAssetHestonModel::set_corr(&mut corr, 5, 7, -0.58);
    let cam = CrossAssetHestonModel::try_new(
        vec![ir_dom, ir_for],
        vec![CamFxComponent::Heston(fx_h)],
        vec![
            CamEqComponent::Heston(eq_dom),
            CamEqComponent::Heston(eq_for),
        ],
        corr,
    )
    .unwrap();

    let curves = [&dom_curve, &for_curve];
    let eng_dom = AnalyticCrossAssetLgmEqHestonEngine::try_native(&cam, 0).unwrap();
    let eng_for = AnalyticCrossAssetLgmEqHestonEngine::try_native(&cam, 1).unwrap();
    let hp_eq0 = HestonParams {
        v0: eq_v0,
        kappa: eq_kappa,
        theta: eq_theta,
        sigma_v: eq_sigma_v,
        rho: eq_rho,
    };
    let hp_eq1 = HestonParams {
        v0: 0.035,
        kappa: 1.7,
        theta: 0.042,
        sigma_v: 0.42,
        rho: -0.58,
    };

    for &expiry in &[0.75_f64, 2.0] {
        let strikes_0 = [85.0, 100.0, 115.0];
        for &is_call in &[true, false] {
            let p_hyb = eng_dom
                .price_strip(
                    &curves,
                    expiry,
                    &strikes_0,
                    is_call,
                    CrossAssetLgmEqPayoffMode::Native,
                )
                .unwrap();
            let p_ref = cos.price_strikes(
                &hp_eq0,
                eq_spot,
                0.035,
                q_div + q_repo,
                expiry,
                &strikes_0,
                is_call,
            );
            for (&a, &b) in p_hyb.iter().zip(&p_ref) {
                assert!(
                    (a - b).abs() < 1e-11,
                    "Dom EQ zero-IR-vol mismatch: hyb={a:.15}, ref={b:.15}"
                );
            }
        }
        let strikes_1 = [210.0, 250.0, 290.0];
        let p_hyb1 = eng_for
            .price_strip(
                &curves,
                expiry,
                &strikes_1,
                true,
                CrossAssetLgmEqPayoffMode::Native,
            )
            .unwrap();
        let p_ref1 = cos.price_strikes(&hp_eq1, 250.0, 0.015, 0.018, expiry, &strikes_1, true);
        for (&a, &b) in p_hyb1.iter().zip(&p_ref1) {
            assert!(
                (a - b).abs() < 1e-11,
                "For EQ zero-IR-vol mismatch: hyb={a:.15}, ref={b:.15}"
            );
        }
    }
}

#[test]
fn limit_zero_vov_matches_analytic_cc_lgm_fx_and_lgm_eq_all_modes() {
    let dom_curve = flat_curve(0.04_f64);
    let for_curve = flat_curve(0.015_f64);
    let ir_dom =
        IrLgm1fParametrization::from_lgm_piecewise(vec![1.0], vec![0.04, 0.05], vec![0.011, 0.013])
            .unwrap();
    let ir_for = IrLgm1fParametrization::from_lgm_piecewise(
        vec![1.0],
        vec![0.03, 0.035],
        vec![0.009, 0.010],
    )
    .unwrap();

    let fx_spot = 1.25_f64;
    let fx_vol = 0.14_f64;
    let eq_spot = 120.0_f64;
    let eq_vol = 0.22_f64;
    let eq_div = 0.015_f64;

    // Correlations over [z0, z1, x0, s0]:
    let rho_01 = 0.35;
    let rho_0x = -0.25;
    let rho_1x = 0.20;
    let rho_0s = 0.15;
    let rho_1s = -0.18;
    let rho_xs = -0.35;

    let fx_bs = FxBsComponent::constant(fx_spot, fx_vol).unwrap();
    let eq_bs = EqBsComponent::constant(1, eq_spot, eq_div, eq_vol).unwrap();
    let corr_bs = vec![
        vec![1.0, rho_01, rho_0x, rho_0s],
        vec![rho_01, 1.0, rho_1x, rho_1s],
        vec![rho_0x, rho_1x, 1.0, rho_xs],
        vec![rho_0s, rho_1s, rho_xs, 1.0],
    ];
    let bs_cam = CrossAssetModel::try_new(
        vec![ir_dom.clone(), ir_for.clone()],
        vec![fx_bs.clone()],
        Vec::new(),
        Vec::new(),
        vec![eq_bs],
        Vec::new(),
        corr_bs,
    )
    .unwrap();

    // 1. FX Heston with sigma_v = 0, v0 = theta = fx_vol^2 -> matches AnalyticCcLgmFxOptionEngine (< 1e-11)
    let fx_h_zero =
        FxHestonComponent::try_new(fx_spot, fx_vol * fx_vol, 1.5, fx_vol * fx_vol, 0.0).unwrap();
    let eq_h_zero = EqHestonComponent::try_new(
        1,
        eq_spot,
        eq_div,
        eq_vol * eq_vol,
        1.8,
        eq_vol * eq_vol,
        0.0,
    )
    .unwrap();

    // Case A: Heston FX (sigma_v = 0) + Heston EQ (sigma_v = 0)
    // Factor order: [z0, z1, x0, v_fx0, s0, v_eq0] (dim = 6)
    let mut corr_hh = CrossAssetHestonModel::<f64>::identity_correlation(6);
    CrossAssetHestonModel::set_corr(&mut corr_hh, 0, 1, rho_01);
    CrossAssetHestonModel::set_corr(&mut corr_hh, 0, 2, rho_0x);
    CrossAssetHestonModel::set_corr(&mut corr_hh, 1, 2, rho_1x);
    CrossAssetHestonModel::set_corr(&mut corr_hh, 0, 4, rho_0s);
    CrossAssetHestonModel::set_corr(&mut corr_hh, 1, 4, rho_1s);
    CrossAssetHestonModel::set_corr(&mut corr_hh, 2, 4, rho_xs);
    CrossAssetHestonModel::set_corr(&mut corr_hh, 2, 3, -0.45);
    CrossAssetHestonModel::set_corr(&mut corr_hh, 4, 5, -0.55);

    let cam_hh = CrossAssetHestonModel::try_new(
        vec![ir_dom.clone(), ir_for.clone()],
        vec![CamFxComponent::Heston(fx_h_zero)],
        vec![CamEqComponent::Heston(eq_h_zero.clone())],
        corr_hh,
    )
    .unwrap();

    // Case B: BS FX + Heston EQ (sigma_v = 0)
    // Factor order: [z0, z1, x0, s0, v_eq0] (dim = 5)
    let mut corr_bh = CrossAssetHestonModel::<f64>::identity_correlation(5);
    CrossAssetHestonModel::set_corr(&mut corr_bh, 0, 1, rho_01);
    CrossAssetHestonModel::set_corr(&mut corr_bh, 0, 2, rho_0x);
    CrossAssetHestonModel::set_corr(&mut corr_bh, 1, 2, rho_1x);
    CrossAssetHestonModel::set_corr(&mut corr_bh, 0, 3, rho_0s);
    CrossAssetHestonModel::set_corr(&mut corr_bh, 1, 3, rho_1s);
    CrossAssetHestonModel::set_corr(&mut corr_bh, 2, 3, rho_xs);
    CrossAssetHestonModel::set_corr(&mut corr_bh, 3, 4, -0.55);

    let cam_bh = CrossAssetHestonModel::try_new(
        vec![ir_dom, ir_for],
        vec![CamFxComponent::Bs(fx_bs)],
        vec![CamEqComponent::Heston(eq_h_zero)],
        corr_bh,
    )
    .unwrap();

    let fx_ref = AnalyticCcLgmFxOptionEngine::from_cam(&bs_cam, 0).unwrap();
    let fx_sv = AnalyticCcLgmFxHestonEngine::from_model(&cam_hh, 0).unwrap();

    for &expiry in &[0.75_f64, 2.5] {
        for &strike in &[1.10, 1.28, 1.45] {
            for &is_call in &[true, false] {
                let p_ref = fx_ref
                    .price(&dom_curve, &for_curve, expiry, strike, is_call)
                    .unwrap();
                let p_sv = fx_sv
                    .price(&dom_curve, &for_curve, expiry, strike, is_call)
                    .unwrap();
                assert!(
                    (p_sv - p_ref).abs() < 1e-11,
                    "FX zero-vov mismatch T={expiry}, K={strike}, call={is_call}: sv={p_sv:.15}, ref={p_ref:.15}"
                );
            }
        }
    }

    let curves = [&dom_curve, &for_curve];
    let eq_ref = AnalyticCrossAssetLgmEqEngine::try_new(bs_cam, 0, 0).unwrap();
    let eq_sv_hh = AnalyticCrossAssetLgmEqHestonEngine::try_new(&cam_hh, 0, 0).unwrap();
    let eq_sv_bh = AnalyticCrossAssetLgmEqHestonEngine::try_new(&cam_bh, 0, 0).unwrap();

    let modes = [
        CrossAssetLgmEqPayoffMode::Native,
        CrossAssetLgmEqPayoffMode::Composite,
        CrossAssetLgmEqPayoffMode::Quanto {
            fx_conversion_rate: 1.20,
        },
    ];

    for &mode in &modes {
        let strikes = match mode {
            CrossAssetLgmEqPayoffMode::Composite => [130.0, 155.0, 185.0],
            _ => [100.0, 122.0, 145.0],
        };
        for &expiry in &[0.75_f64, 2.25] {
            for &strike in &strikes {
                for &is_call in &[true, false] {
                    let p_ref = eq_ref
                        .price(&curves, expiry, strike, is_call, mode)
                        .unwrap();
                    let p_hh = eq_sv_hh
                        .price(&curves, expiry, strike, is_call, mode)
                        .unwrap();
                    let p_bh = eq_sv_bh
                        .price(&curves, expiry, strike, is_call, mode)
                        .unwrap();
                    assert!(
                        (p_hh - p_ref).abs() < 1e-11,
                        "EQ (Heston-FX) zero-vov mismatch mode={mode:?}, T={expiry}, K={strike}: hh={p_hh:.15}, ref={p_ref:.15}"
                    );
                    assert!(
                        (p_bh - p_ref).abs() < 1e-11,
                        "EQ (BS-FX) zero-vov mismatch mode={mode:?}, T={expiry}, K={strike}: bh={p_bh:.15}, ref={p_ref:.15}"
                    );
                }
            }
        }
    }
}

#[test]
fn fx_heston_currency_inversion_symmetry() {
    let c0 = flat_curve(0.032_f64);
    let c1 = flat_curve(0.014_f64);
    let ir0 = IrLgm1fParametrization::from_lgm_constant(0.04, 0.011).unwrap();
    let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.009).unwrap();

    let spot = 1.25_f64;
    let fx = FxHestonComponent::try_new(spot, 0.025, 1.8, 0.03, 0.35).unwrap();
    let rho_01 = 0.30;
    let rho_0x = 0.25;
    let rho_1x = -0.20;
    let rho_xv = -0.50;
    let rho_0v = 0.15;
    let rho_1v = -0.10;

    // Direct call on X_T struck at K priced in ccy 0:
    // By currency inversion, C_dom(X_0, K) = X_0 * K * P_for(1/X_0, 1/K) under the foreign measure,
    // where kappa_for = kappa - rho_xv * sigma_v, theta_for = kappa * theta / kappa_for, rho_xv_for = -rho_xv!
    let eng_direct = AnalyticCcLgmFxHestonEngine::try_new(
        &ir0, &ir1, &fx, rho_01, rho_0x, rho_1x, rho_xv, rho_0v, rho_1v,
    )
    .unwrap();

    let kappa_inv = fx.kappa() - rho_xv * fx.sigma_v();
    let theta_inv = fx.kappa() * fx.theta() / kappa_inv;
    let fx_inv =
        FxHestonComponent::try_new(1.0 / spot, fx.v0(), kappa_inv, theta_inv, fx.sigma_v())
            .unwrap();
    let eng_inv = AnalyticCcLgmFxHestonEngine::try_new(
        &ir1, &ir0, &fx_inv, rho_01, -rho_1x, -rho_0x, -rho_xv, rho_1v, rho_0v,
    )
    .unwrap();

    let expiry = 2.0;
    for &k in &[1.10, 1.28, 1.45] {
        let call_dom = eng_direct.price(&c0, &c1, expiry, k, true).unwrap();
        let put_for = eng_inv.price(&c1, &c0, expiry, 1.0 / k, false).unwrap();
        let inv_equiv = spot * k * put_for;
        assert!(
            (call_dom - inv_equiv).abs() < 2e-4,
            "FX currency inversion mismatch at K={k}: direct={call_dom:.6}, inv={inv_equiv:.6}"
        );
    }
}

// =============================================================================
// 2. Hybrid COS vs CrossAssetHestonPropagator MC Parity (< 2.5 SE)
// =============================================================================

#[test]
fn hybrid_cos_vs_mc_parity_fx_and_eq_all_modes() {
    let dom_curve = flat_curve(0.035_f64);
    let for_curve = flat_curve(0.015_f64);
    let ir_dom = IrLgm1fParametrization::from_lgm_constant(0.04, 0.011).unwrap();
    let ir_for = IrLgm1fParametrization::from_lgm_constant(0.03, 0.009).unwrap();
    let curves = [&dom_curve, &for_curve];

    let expiry = 1.5_f64;
    let grid = uniform_grid(expiry, 75);

    // 2a. Coupled FX Heston + Foreign EQ Heston (testing FX, Native, Composite, Quanto against FxHestonComponent!)
    let fx_h = FxHestonComponent::try_new(1.20, 0.0225, 2.0, 0.0256, 0.32).unwrap();
    let eq_dom = EqHestonComponent::try_new(0, 100.0, 0.015, 0.04, 1.8, 0.0441, 0.36).unwrap();
    let eq_for = EqHestonComponent::try_new(1, 80.0, 0.012, 0.036, 1.9, 0.04, 0.34).unwrap();

    // Factors: [z0(0), z1(1), x0(2), v_fx0(3), s_dom(4), s_for(5), v_eq_dom(6), v_eq_for(7)]
    let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(8);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 1, 0.35);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 2, -0.25); // negative IR-FX correlation!
    CrossAssetHestonModel::set_corr(&mut corr, 1, 2, 0.20);
    CrossAssetHestonModel::set_corr(&mut corr, 2, 3, -0.45);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 3, 0.12);
    CrossAssetHestonModel::set_corr(&mut corr, 1, 3, -0.08);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 4, -0.20);
    CrossAssetHestonModel::set_corr(&mut corr, 4, 6, -0.55);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 6, 0.10);
    CrossAssetHestonModel::set_corr(&mut corr, 1, 5, -0.15);
    CrossAssetHestonModel::set_corr(&mut corr, 5, 7, -0.50);
    CrossAssetHestonModel::set_corr(&mut corr, 2, 5, -0.30); // FX-EQ quanto correlation!
    CrossAssetHestonModel::set_corr(&mut corr, 2, 7, 0.12); // FX spot to EQ var quanto correlation!
    CrossAssetHestonModel::set_corr(&mut corr, 3, 7, 0.25); // FX var to EQ var correlation!

    let model = CrossAssetHestonModel::try_new(
        vec![ir_dom.clone(), ir_for.clone()],
        vec![CamFxComponent::Heston(fx_h)],
        vec![
            CamEqComponent::Heston(eq_dom),
            CamEqComponent::Heston(eq_for),
        ],
        corr,
    )
    .unwrap();

    let prop = CrossAssetHestonPropagator::try_new(&model, &curves, &grid).unwrap();

    let fx_eng = AnalyticCcLgmFxHestonEngine::from_model(&model, 0).unwrap();
    let dom_eq_eng = AnalyticCrossAssetLgmEqHestonEngine::try_native(&model, 0).unwrap();
    let for_eq_eng = AnalyticCrossAssetLgmEqHestonEngine::try_new(&model, 1, 0).unwrap();

    let fx_k_lo = 1.12;
    let fx_k_atm = 1.24;
    let fx_k_hi = 1.38;
    let dom_eq_k = 105.0;
    let for_eq_native_k = 82.0;
    let for_eq_comp_k = 100.0;
    let for_eq_quanto_k = 80.0;
    let q_rate = 1.25;

    let an_fx_lo = fx_eng
        .price(&dom_curve, &for_curve, expiry, fx_k_lo, false)
        .unwrap();
    let an_fx_atm = fx_eng
        .price(&dom_curve, &for_curve, expiry, fx_k_atm, true)
        .unwrap();
    let an_fx_hi = fx_eng
        .price(&dom_curve, &for_curve, expiry, fx_k_hi, true)
        .unwrap();
    let an_dom_eq = dom_eq_eng
        .price(
            &curves,
            expiry,
            dom_eq_k,
            true,
            CrossAssetLgmEqPayoffMode::Native,
        )
        .unwrap();
    let an_for_native = for_eq_eng
        .price(
            &curves,
            expiry,
            for_eq_native_k,
            true,
            CrossAssetLgmEqPayoffMode::Native,
        )
        .unwrap();
    let an_for_comp = for_eq_eng
        .price(
            &curves,
            expiry,
            for_eq_comp_k,
            true,
            CrossAssetLgmEqPayoffMode::Composite,
        )
        .unwrap();
    let an_for_quanto = for_eq_eng
        .price(
            &curves,
            expiry,
            for_eq_quanto_k,
            true,
            CrossAssetLgmEqPayoffMode::Quanto {
                fx_conversion_rate: q_rate,
            },
        )
        .unwrap();

    let analytic = [
        an_fx_lo,
        an_fx_atm,
        an_fx_hi,
        an_dom_eq,
        an_for_native,
        an_for_comp,
        an_for_quanto,
    ];
    let labels = [
        "FX OTM put",
        "FX ATM call",
        "FX OTM call",
        "Dom EQ Native call",
        "For EQ Native call (dom PV)",
        "For EQ Composite call (Heston FX)",
        "For EQ Quanto call (Heston FX)",
    ];

    let n_pairs_a = if cfg!(debug_assertions) {
        5_000
    } else {
        60_000
    };
    let (mc_means, mc_ses) = run_antithetic_mc::<7>(&prop, n_pairs_a, 2026_0401, |st| {
        let n0 = model.ir[0].numeraire(&dom_curve, expiry, st[0]);
        let inv_n0 = 1.0 / n0;
        let fx_t = model.fx_spot(0, st);
        let s_dom_t = model.eq_spot(0, st);
        let s_for_t = model.eq_spot(1, st);
        [
            (fx_k_lo - fx_t).max(0.0) * inv_n0,
            (fx_t - fx_k_atm).max(0.0) * inv_n0,
            (fx_t - fx_k_hi).max(0.0) * inv_n0,
            (s_dom_t - dom_eq_k).max(0.0) * inv_n0,
            fx_t * (s_for_t - for_eq_native_k).max(0.0) * inv_n0,
            (fx_t * s_for_t - for_eq_comp_k).max(0.0) * inv_n0,
            q_rate * (s_for_t - for_eq_quanto_k).max(0.0) * inv_n0,
        ]
    });

    for i in 0..7 {
        let z_score = (analytic[i] - mc_means[i]).abs() / mc_ses[i];
        assert!(
            z_score < 2.5,
            "{}: analytic={:.6}, mc={:.6} ± {:.6} (z={:.2} >= 2.5)",
            labels[i],
            analytic[i],
            mc_means[i],
            mc_ses[i],
            z_score
        );
    }

    // 2b. Foreign EQ Heston quantoed & composited against FxBsComponent vs MC:
    let fx_bs = FxBsComponent::constant(1.15, 0.13).unwrap();
    let eq_for_bs = EqHestonComponent::try_new(1, 90.0, 0.01, 0.04, 1.7, 0.045, 0.35).unwrap();
    // Factors: [z0(0), z1(1), x0(2), s_for(3), v_eq(4)]
    let mut corr_b = CrossAssetHestonModel::<f64>::identity_correlation(5);
    CrossAssetHestonModel::set_corr(&mut corr_b, 0, 1, 0.30);
    CrossAssetHestonModel::set_corr(&mut corr_b, 0, 2, 0.22);
    CrossAssetHestonModel::set_corr(&mut corr_b, 1, 2, -0.18);
    CrossAssetHestonModel::set_corr(&mut corr_b, 1, 3, -0.15);
    CrossAssetHestonModel::set_corr(&mut corr_b, 2, 3, -0.40);
    CrossAssetHestonModel::set_corr(&mut corr_b, 2, 4, 0.15);
    CrossAssetHestonModel::set_corr(&mut corr_b, 3, 4, -0.55);

    let model_b = CrossAssetHestonModel::try_new(
        vec![ir_dom, ir_for],
        vec![CamFxComponent::Bs(fx_bs)],
        vec![CamEqComponent::Heston(eq_for_bs)],
        corr_b,
    )
    .unwrap();
    let prop_b = CrossAssetHestonPropagator::try_new(&model_b, &curves, &grid).unwrap();
    let eng_b = AnalyticCrossAssetLgmEqHestonEngine::try_new(&model_b, 0, 0).unwrap();

    let comp_k = 105.0;
    let quanto_k = 92.0;
    let an_b_comp = eng_b
        .price(
            &curves,
            expiry,
            comp_k,
            true,
            CrossAssetLgmEqPayoffMode::Composite,
        )
        .unwrap();
    let an_b_quanto = eng_b
        .price(
            &curves,
            expiry,
            quanto_k,
            false,
            CrossAssetLgmEqPayoffMode::Quanto {
                fx_conversion_rate: 1.15,
            },
        )
        .unwrap();

    let n_pairs_b = if cfg!(debug_assertions) {
        5_000
    } else {
        50_000
    };
    let (mc_b, se_b) = run_antithetic_mc::<2>(&prop_b, n_pairs_b, 2026_0402, |st| {
        let inv_n0 = 1.0 / model_b.ir[0].numeraire(&dom_curve, expiry, st[0]);
        let fx_t = model_b.fx_spot(0, st);
        let s_t = model_b.eq_spot(0, st);
        [
            (fx_t * s_t - comp_k).max(0.0) * inv_n0,
            1.15 * (quanto_k - s_t).max(0.0) * inv_n0,
        ]
    });

    for (idx, (an, lbl)) in [
        (an_b_comp, "For EQ Composite call (BS FX)"),
        (an_b_quanto, "For EQ Quanto put (BS FX)"),
    ]
    .iter()
    .enumerate()
    {
        let z_score = (an - mc_b[idx]).abs() / se_b[idx];
        assert!(
            z_score < 2.5,
            "{lbl}: analytic={an:.6}, mc={:.6} ± {:.6} (z={z_score:.2} >= 2.5)",
            mc_b[idx],
            se_b[idx]
        );
    }
}

// =============================================================================
// 3. N_0-Deflated Martingale Diagnostics & CIR Variance Positivity
// =============================================================================

fn one_step_qe<T: Real>(sigma: T) -> CrossAssetHestonPropagator<T> {
    let ir = IrLgm1fParametrization::from_lgm_constant(T::from_f64(0.03), T::zero()).unwrap();
    let v = T::from_f64(0.16);
    let fx = FxHestonComponent::try_new(T::one(), v, T::one(), v, sigma).unwrap();
    let mut corr = CrossAssetHestonModel::<T>::identity_correlation(4);
    CrossAssetHestonModel::set_corr(&mut corr, 2, 3, -T::one());
    let model =
        CrossAssetHestonModel::try_ir_fx_heston(vec![ir.clone(), ir], vec![fx], corr).unwrap();
    let disc = flat_curve(T::zero());
    CrossAssetHestonPropagator::try_new(&model, &[&disc, &disc], &[0., 1.]).unwrap()
}

#[test]
fn qe_correlated_log_return_recovers_integrated_variance_at_zero_vol_of_vol() {
    // The rank-one case puts the entire spot diffusion on the CIR shock.
    // With v0 = theta = 0.16 the one-year increment is -0.08 +/- 0.4 z.
    for sigma in [0., 1e-10] {
        let prop = one_step_qe(sigma);
        let step = prop.step(0);
        assert_eq!(step.active_rank, 1);
        let log_spot = |z| step.advance_vec(prop.initial_state(), &[z])[2];
        let drift = log_spot(0.);
        let loading = (log_spot(1.) - log_spot(-1.)).abs() * 0.5;
        assert!((drift + 0.08).abs() < 1e-9, "{drift}");
        assert!((loading - 0.4).abs() < 1e-9, "{loading}");
    }
}

#[test]
fn qe_exponential_branch_matches_gaussian_tail_value_and_risk() {
    // At ψ = 16 the tail is linear in log(mass / Φ(-z)). Integrating
    // the Gaussian tail at 90 digits gives the following local derivatives.
    let c = Dual2::<1>::from_value;
    let (variance, _) = ql_models::smooth_heston_qe_step(
        c(0.04),
        c(0.8),
        c(0.04),
        Dual2::variable(30., 0),
        c(0.),
        c(0.04),
        c(1.),
    );
    assert!((variance.val - 153.741_347_554_896_7).abs() < 1e-12);
    assert!((variance.d1[0] - 10.21129149000687).abs() < 1e-13);
    assert!((variance.d2[0][0] - 0.339624159025965).abs() < 1e-13);
}

#[test]
fn blended_qe_preserves_the_conditional_forward_and_variance_mean() {
    // At rho = -1 there is one independent Gaussian. Integrate both sides
    // of the smoothed exponential atom, without MC sampling error.
    let rule = ql_math::quadrature::gauss_legendre(64);
    for psi in [1.1, 1.3, 1.5, 1.6, 1.8, 2.] {
        let sigma = (2. * psi * 0.16 / (1. - (-2_f64).exp())).sqrt();
        let prop = one_step_qe(sigma);
        let step = prop.step(0);
        assert_eq!(step.active_rank, 1);
        let x = ql_math::inv_norm_cdf_f64(2. / (1. + psi));
        let edges = [-10., -x - 0.05, -x, -x + 0.05, x - 0.05, x, x + 0.05, 10.];
        let mut forward = 0.;
        let mut variance = 0.;
        for pair in edges.windows(2) {
            let half = (pair[1] - pair[0]) * 0.5;
            for (&u, &w) in rule.nodes().iter().zip(rule.weights()) {
                let z = pair[0] + (1. + u) * half;
                let state = step.advance_vec(prop.initial_state(), &[z]);
                forward += half * w * z.norm_pdf() * state[2].exp();
                variance += half * w * z.norm_pdf() * state[3];
            }
        }
        assert!((forward - 1.).abs() < 5e-11, "psi={psi} forward={forward}");
        assert!(
            (variance - 0.16).abs() < 5e-11,
            "psi={psi} variance={variance}"
        );
    }

    let value = |sigma| {
        let prop = one_step_qe(sigma);
        prop.step(0).advance_vec(prop.initial_state(), &[0.35])[2]
    };
    let sigma = 0.745;
    let h = 2e-5;
    let prop = one_step_qe(Dual2::<1>::variable(sigma, 0));
    let y = prop
        .step(0)
        .advance_vec(prop.initial_state(), &[Dual2::from_value(0.35)])[2];
    let (a, b, c) = (value(sigma - h), value(sigma), value(sigma + h));
    assert!((y.d1[0] - (c - a) / (2. * h)).abs() < 2e-7);
    assert!((y.d2[0][0] - (a - 2. * b + c) / (h * h)).abs() < 2e-5);
}

#[test]
fn variance_measure_change_keeps_the_zero_carry_equity_forward() {
    // FX and equity spot shocks are uncorrelated. The FX/variance
    // correlation changes the variance law but adds no equity carry.
    let ir = IrLgm1fParametrization::from_lgm_constant(0.03, 0.).unwrap();
    let disc = flat_curve(0.);
    let rule = ql_math::quadrature::gauss_legendre(64);
    for (n, fx) in [
        (
            5,
            CamFxComponent::Bs(FxBsComponent::constant(1., 0.2).unwrap()),
        ),
        (
            6,
            CamFxComponent::Heston(FxHestonComponent::try_new(1., 0.04, 1., 0.04, 0.4).unwrap()),
        ),
    ] {
        let eq = EqHestonComponent::try_new(1, 1., 0., 0.04, 1., 0.04, 0.9).unwrap();
        let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(n);
        for i in [3, n - 1] {
            if i != n - 2 {
                CrossAssetHestonModel::set_corr(&mut corr, 2, i, 0.6);
                CrossAssetHestonModel::set_corr(&mut corr, n - 2, i, -0.6);
            }
        }
        if n == 6 {
            CrossAssetHestonModel::set_corr(&mut corr, 3, 5, 1.);
        }
        let model = CrossAssetHestonModel::try_new(
            vec![ir.clone(), ir.clone()],
            vec![fx],
            vec![CamEqComponent::Heston(eq)],
            corr,
        )
        .unwrap();
        let prop = CrossAssetHestonPropagator::try_new(&model, &[&disc, &disc], &[0., 1.]).unwrap();
        let step = prop.step(0);
        // Project on the common variance shock and integrate the remaining
        // independent normal log return analytically.
        let start = (step.gauss_dim - 1) * step.gauss_dim;
        let row = &step.gauss_diffusion_sqrt[start..start + step.active_rank];
        let mut z = vec![0.; row.len()];
        let mut state = vec![0.; n];
        let mut mean = 0.;
        for panel in 0..200 {
            for (&u, &w) in rule.nodes().iter().zip(rule.weights()) {
                let t = -10. + (2. * panel as f64 + 1. + u) * 0.05;
                for (zi, &r) in z.iter_mut().zip(row) {
                    *zi = t * r;
                }
                step.advance(prop.initial_state(), &z, &mut state);
                let iv = 0.5 * (0.04 + state[n - 1]);
                mean += 0.05 * w * t.norm_pdf() * (state[n - 2] + 0.5 * (1. - 0.36) * iv).exp();
            }
        }
        assert!((mean - 1.).abs() < 1e-7, "n={n} mean={mean}");
    }
}

#[test]
fn deterministic_variance_spots_and_foreign_bonds_are_deflated_martingales() {
    let dom = IrLgm1fParametrization::from_lgm_constant(0.03, 0.02).unwrap();
    let foreign = IrLgm1fParametrization::from_lgm_constant(0.02, 0.03).unwrap();
    let disc = flat_curve(0.);
    for (fx_sv, eq_sv) in [(false, true), (true, false), (true, true), (false, false)] {
        let fx = if fx_sv {
            CamFxComponent::Heston(FxHestonComponent::try_new(1., 0.01, 3., 0.25, 0.).unwrap())
        } else {
            CamFxComponent::Bs(FxBsComponent::constant(1., 0.2).unwrap())
        };
        let equity = |c| {
            if eq_sv {
                CamEqComponent::Heston(
                    EqHestonComponent::try_new(c, 1., 0., 0.01, 3., 0.25, 0.).unwrap(),
                )
            } else {
                CamEqComponent::Bs(EqBsComponent::constant(c, 1., 0., 0.2).unwrap())
            }
        };
        let e = 3 + usize::from(fx_sv);
        let mut corr =
            CrossAssetHestonModel::<f64>::identity_correlation(e + 2 + 2 * usize::from(eq_sv));
        for (i, j, rho) in [
            (0, 2, 0.4),
            (1, 2, -0.35),
            (0, e, 0.4),
            (0, e + 1, -0.25),
            (2, e + 1, 0.3),
        ] {
            CrossAssetHestonModel::set_corr(&mut corr, i, j, rho);
        }
        let model = CrossAssetHestonModel::try_new(
            vec![dom.clone(), foreign.clone()],
            vec![fx],
            vec![equity(0), equity(1)],
            corr,
        )
        .unwrap();
        let prop = CrossAssetHestonPropagator::try_new(&model, &[&disc, &disc], &[0., 1.]).unwrap();
        let step = prop.step(0);
        // With deterministic variances, each deflated log price is affine
        // in independent normals. Its expectation follows from the loadings.
        let log_values = |z: &[f64]| {
            let st = step.advance_vec(prop.initial_state(), z);
            let n = dom.numeraire(&disc, 1., st[0]).ln();
            let bond = foreign.discount_bond(&disc, 1., 5., st[1]).ln();
            [
                st[2] - n,
                st[2] + bond - n,
                st[e] - n,
                st[2] + st[e + 1] - n,
            ]
        };
        let mut z = vec![0.; step.active_rank];
        let constants = log_values(&z);
        let mut means = constants;
        for j in 0..z.len() {
            z[j] = 1.;
            let up = log_values(&z);
            z[j] = 0.;
            for i in 0..4 {
                means[i] += 0.5 * (up[i] - constants[i]).powi(2);
            }
        }
        assert!(
            means.iter().all(|l| l.abs() < 2e-13),
            "FX SV={fx_sv} EQ SV={eq_sv} {means:?}"
        );
    }
}

#[test]
fn qe_scale_and_deterministic_cir_limits() {
    let run = |v, k, theta, sigma, scale, ir, draws: &[f64]| {
        let domestic = IrLgm1fParametrization::from_lgm_constant(0.03, ir).unwrap();
        let foreign = IrLgm1fParametrization::from_lgm_constant(0.03, 0.).unwrap();
        let fx = FxHestonComponent::try_with_vol_scale(1., v, k, theta, sigma, vec![], vec![scale])
            .unwrap();
        let mut corr = CrossAssetHestonModel::identity_correlation(4);
        CrossAssetHestonModel::set_corr(&mut corr, 2, 3, -0.6);
        CrossAssetHestonModel::set_corr(&mut corr, 0, 3, 0.2);
        let model =
            CrossAssetHestonModel::try_ir_fx_heston(vec![domestic, foreign], vec![fx], corr)
                .unwrap();
        let disc = flat_curve(0.);
        let prop = CrossAssetHestonPropagator::try_new(&model, &[&disc, &disc], &[0., 1.]).unwrap();
        prop.step(0).advance_vec(prop.initial_state(), draws)
    };
    for sigma in [0., 0.3, 0.9] {
        let draw = [0.7, -0.3, 0.2, -0.1, 0., 0.];
        for ir in [0., 0.01] {
            let unit = run(0.04, 1., 0.04, sigma, 1., ir, &draw);
            for c in [1e-24, 1e-12, 1e12, 1e24] {
                let v = 0.04 * c * c;
                let st = run(v, 1., v, sigma * c, 1. / c, ir, &draw);
                assert!(
                    (st[2] - unit[2]).abs() < 1e-12,
                    "scale={c} {st:?} vs {unit:?}"
                );
                assert!((st[3] / (c * c) - unit[3]).abs() < 1e-12);
            }
        }
    }
    let zero = run(0., 1., 0., 0.3, 1., 0.01, &[0.; 6]);
    assert_eq!(zero[3], 0.);
    // At vanishing kappa with kappa*theta=0.04, variance rises linearly
    // from zero to 0.04 and integrates to 0.02.
    let st = run(0., 1e-16, 4e14, 0., 1., 0., &[0.; 6]);
    assert!((st[2] + 0.01).abs() < 1e-14);
    assert!((st[3] - 0.04).abs() < 1e-14);
}

#[test]
fn checked_heston_step_rejects_malformed_factors_and_preserves_output_on_failure() {
    let prop = one_step_qe(0.7);
    let mut step = prop.step(0).clone();
    let mut output = [42.; 4];
    let state = prop.initial_state();
    for edit in 0..5 {
        let mut malformed = step.clone();
        match edit {
            0 => malformed.active_rank = 0,
            1 => malformed.active_rank += 1,
            2 => malformed.gauss_covariance[0] = f64::NAN,
            3 => *malformed.gauss_diffusion_sqrt.last_mut().unwrap() = f64::NAN,
            _ => malformed.gauss_diffusion_sqrt.fill(0.),
        }
        assert!(malformed.try_advance(state, &[0.; 6], &mut output).is_err());
        assert_eq!(output, [42.; 4]);
    }
    assert!(step.try_advance(state, &[f64::MAX], &mut output).is_err());
    assert_eq!(output, [42.; 4]);
    step.dt = 2.;
    assert!(matches!(
        step.try_advance(state, &[0.], &mut output),
        Err(CrossAssetError::InvalidTimeWindow(_))
    ));
    assert_eq!(output, [42.; 4]);
    step.dt = 1.;
    step.gauss_diffusion_sqrt.clear();
    assert!(matches!(
        step.try_advance(state, &[0.], &mut output),
        Err(CrossAssetError::ParameterLengthMismatch(_))
    ));
    assert_eq!(output, [42.; 4]);
}

#[test]
fn n0_deflated_martingale_diagnostics_and_positivity() {
    let dom_curve = flat_curve(0.042_f64);
    let for_curve = flat_curve(0.018_f64);
    let curves = [&dom_curve, &for_curve];

    let ir_dom =
        IrLgm1fParametrization::from_lgm_piecewise(vec![1.0], vec![0.04, 0.05], vec![0.012, 0.014])
            .unwrap();
    let ir_for =
        IrLgm1fParametrization::from_lgm_piecewise(vec![1.0], vec![0.03, 0.04], vec![0.010, 0.011])
            .unwrap();

    // Intentionally violate Feller (2*kappa*theta = 0.06 < sigma_v^2 = 0.36) on FX & EQ to stress
    // positivity preservation and quintic QE exponential-branch blending under negative Girsanov drift!
    let fx_h = FxHestonComponent::try_new(1.22, 0.025, 1.2, 0.025, 0.60).unwrap();
    assert!(!fx_h.feller_satisfied());
    let eq_dom = EqHestonComponent::try_with_curves(
        0,
        100.0,
        DividendYieldSpec::Flat(0.02),
        Some(DividendYieldSpec::Flat(0.005)),
        0.04,
        1.5,
        0.04,
        0.55,
    )
    .unwrap();
    let eq_for = EqHestonComponent::try_new(1, 85.0, 0.015, 0.035, 1.3, 0.035, 0.58).unwrap();
    assert!(!eq_for.feller_satisfied());

    let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(8);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 1, 0.30);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 2, -0.35);
    CrossAssetHestonModel::set_corr(&mut corr, 1, 2, 0.25);
    CrossAssetHestonModel::set_corr(&mut corr, 2, 3, -0.50);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 3, -0.25); // negative Girsanov shift on v_fx!
    CrossAssetHestonModel::set_corr(&mut corr, 0, 4, 0.20);
    CrossAssetHestonModel::set_corr(&mut corr, 4, 6, -0.60);
    CrossAssetHestonModel::set_corr(&mut corr, 1, 5, -0.20);
    CrossAssetHestonModel::set_corr(&mut corr, 5, 7, -0.55);
    CrossAssetHestonModel::set_corr(&mut corr, 2, 5, -0.35);
    CrossAssetHestonModel::set_corr(&mut corr, 2, 7, 0.30); // negative quanto Girsanov shift on v_eq!
    CrossAssetHestonModel::set_corr(&mut corr, 3, 7, 0.25);

    let model = CrossAssetHestonModel::try_new(
        vec![ir_dom, ir_for],
        vec![CamFxComponent::Heston(fx_h)],
        vec![
            CamEqComponent::Heston(eq_dom),
            CamEqComponent::Heston(eq_for),
        ],
        corr,
    )
    .unwrap();

    let t_obs = 2.0_f64;
    let t_bond = 5.0_f64;
    let grid = uniform_grid(t_obs, 100);
    let prop = CrossAssetHestonPropagator::try_new(&model, &curves, &grid).unwrap();

    // Check strict positivity across all steps on a path bank first:
    let rng = PhiloxRng::new(99_001);
    let mut s = vec![0.0; prop.state_dim()];
    let mut next = vec![0.0; prop.state_dim()];
    let mut z = vec![0.0; prop.gauss_dim()];
    for path_id in 0..500_u64 {
        s.copy_from_slice(prop.initial_state());
        let mut block = 0_u32;
        for k in 0..prop.num_steps() {
            let rank = prop.step(k).active_rank;
            let mut d = 0;
            while d < rank {
                let n4 = rng.normal4(path_id, block);
                block += 1;
                for &nv in &n4 {
                    if d < rank {
                        z[d] = nv;
                        d += 1;
                    }
                }
            }
            prop.advance_step(k, &s, &z, &mut next);
            std::mem::swap(&mut s, &mut next);
            assert!(
                s[model.fx_var_state_idx(0).unwrap()] >= 0.0,
                "FX CIR variance went negative"
            );
            assert!(
                s[model.eq_var_state_idx(0).unwrap()] >= 0.0,
                "Dom EQ CIR variance went negative"
            );
            assert!(
                s[model.eq_var_state_idx(1).unwrap()] >= 0.0,
                "For EQ CIR variance went negative"
            );
        }
    }

    let q_dom_t = model.eq[0].dividend_discount(t_obs);
    let q_for_t = model.eq[1].dividend_discount(t_obs);

    let targets = [
        dom_curve.discount_factor(t_bond), // E[P_0(t, T) / N_0(t)]
        model.fx[0].spot0() * for_curve.discount_factor(t_bond), // E[X(t) P_1(t, T) / N_0(t)]
        model.fx[0].spot0() * for_curve.discount_factor(t_obs), // E[X(t) / N_0(t)]
        model.eq[0].spot0(),               // E[S_0(t) / (Q_0(0,t) N_0(t))]
        model.fx[0].spot0() * model.eq[1].spot0(), // E[X(t) S_1(t) / (Q_1(0,t) N_0(t))]
    ];
    let names = [
        "Dom bond P_0(t,T)/N_0(t)",
        "For bond X(t)P_1(t,T)/N_0(t)",
        "FX spot X(t)/N_0(t)",
        "Dom equity S_0(t)/(Q_0 N_0(t))",
        "Composite foreign equity X(t)S_1(t)/(Q_1 N_0(t))",
    ];

    let n_pairs_mart = if cfg!(debug_assertions) {
        5_000
    } else {
        60_000
    };
    let (means, ses) = run_antithetic_mc::<5>(&prop, n_pairs_mart, 2026_0403, |st| {
        let inv_n0 = 1.0 / model.ir[0].numeraire(&dom_curve, t_obs, st[0]);
        let p0_t_bigt = model.ir[0].discount_bond(&dom_curve, t_obs, t_bond, st[0]);
        let p1_t_bigt = model.ir[1].discount_bond(&for_curve, t_obs, t_bond, st[1]);
        let fx_t = model.fx_spot(0, st);
        let s0_t = model.eq_spot(0, st);
        let s1_t = model.eq_spot(1, st);
        [
            p0_t_bigt * inv_n0,
            fx_t * p1_t_bigt * inv_n0,
            fx_t * inv_n0,
            (s0_t / q_dom_t) * inv_n0,
            (fx_t * s1_t / q_for_t) * inv_n0,
        ]
    });

    let max_rel_err = if cfg!(debug_assertions) { 1.5e-2 } else { 3e-3 };
    for i in 0..5 {
        let z_score = (means[i] - targets[i]).abs() / ses[i];
        let rel_err = (means[i] - targets[i]).abs() / targets[i];
        assert!(
            z_score < 2.5 && rel_err < max_rel_err,
            "Martingale diagnostic failed for {}: mc={:.6} ± {:.6}, target={:.6} (z={z_score:.2}, rel={rel_err:.2e})",
            names[i],
            means[i],
            ses[i],
            targets[i]
        );
    }
}

// =============================================================================
// 4. Implied Smiles, Calibration Recovery, AD (Dual/Dual2/TapeVar) & Tape Rollback
// =============================================================================

#[test]
fn state_conditional_implied_smiles_fx_and_eq() {
    let dom_curve = flat_curve(0.035_f64);
    let for_curve = flat_curve(0.015_f64);
    let curves = [&dom_curve, &for_curve];

    let ir_dom = IrLgm1fParametrization::from_lgm_constant(0.04, 0.010).unwrap();
    let ir_for = IrLgm1fParametrization::from_lgm_constant(0.03, 0.008).unwrap();
    let fx_h = FxHestonComponent::try_new(1.18, 0.0225, 1.8, 0.0256, 0.40).unwrap();
    let eq_for = EqHestonComponent::try_new(1, 95.0, 0.015, 0.04, 1.9, 0.0441, 0.45).unwrap();

    let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(6);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 1, 0.3);
    CrossAssetHestonModel::set_corr(&mut corr, 0, 2, -0.2);
    CrossAssetHestonModel::set_corr(&mut corr, 2, 3, -0.60); // negative FX skew
    CrossAssetHestonModel::set_corr(&mut corr, 4, 5, -0.65); // negative EQ skew
    CrossAssetHestonModel::set_corr(&mut corr, 2, 4, -0.25);

    let model = CrossAssetHestonModel::try_new(
        vec![ir_dom, ir_for],
        vec![CamFxComponent::Heston(fx_h)],
        vec![CamEqComponent::Heston(eq_for)],
        corr,
    )
    .unwrap();

    let t0 = 0.5;
    let state = vec![0.012, -0.008, 1.21_f64.ln(), 0.032, 98.0_f64.ln(), 0.055];
    let mut fx_smile = CamImpliedFxHestonSmile::try_from_state(&model, 0, t0, &state).unwrap();
    let fwd_fx = fx_smile
        .conditional_forward(&dom_curve, &for_curve, 1.5)
        .unwrap();
    let fx_vols = fx_smile
        .implied_vol_strip(
            &dom_curve,
            &for_curve,
            1.5,
            &[fwd_fx * 0.88, fwd_fx, fwd_fx * 1.12],
        )
        .unwrap();
    // Negative rho_xv produces downward-sloping FX skew (low strike vol > high strike vol):
    assert!(
        fx_vols[0] > fx_vols[2] + 5e-3,
        "Expected negative FX skew: {:?}",
        fx_vols
    );
    // Smooth short-maturity limit T -> t0+ (evaluated at the short-maturity ATM forward!):
    let fwd_short = fx_smile
        .conditional_forward(&dom_curve, &for_curve, t0 + 1e-4)
        .unwrap();
    assert!(
        (fx_smile
            .implied_vol(&dom_curve, &for_curve, t0, fwd_short)
            .unwrap()
            - fx_smile.spot_vol())
        .abs()
            < 1e-14
    );
    let vol_short = fx_smile
        .implied_vol(&dom_curve, &for_curve, t0 + 1e-4, fwd_short)
        .unwrap();
    assert!(
        (vol_short - fx_smile.spot_vol()).abs() < 2e-3,
        "Short-maturity smile limit mismatch: vol_short={vol_short:.6}, spot_vol={:.6}",
        fx_smile.spot_vol()
    );

    // Increasing v_fx via move_state strictly raises implied volatility:
    fx_smile
        .move_state(t0, 0.012, -0.008, 1.21_f64.ln(), 0.050)
        .unwrap();
    let v_atm_hi = fx_smile
        .implied_vol(&dom_curve, &for_curve, 1.5, fwd_fx)
        .unwrap();
    assert!(v_atm_hi > fx_vols[1] + 0.01);

    let eq_smile = CamImpliedEqHestonSmile::try_new(&model, 0, 0, t0, state).unwrap();
    let eq_vols = eq_smile
        .implied_vol_strip(
            &curves,
            1.5,
            &[85.0, 98.0, 112.0],
            CrossAssetLgmEqPayoffMode::Quanto {
                fx_conversion_rate: 1.20,
            },
        )
        .unwrap();
    assert!(
        eq_vols[0] > eq_vols[2] + 5e-3,
        "Expected negative EQ skew: {:?}",
        eq_vols
    );
}

#[test]
fn smile_calibration_recovery_and_ift_dual_dual2_tapevar() {
    let dom_curve = flat_curve(0.035_f64);
    let for_curve = flat_curve(0.015_f64);
    let ir_dom = IrLgm1fParametrization::from_lgm_constant(0.04, 0.010).unwrap();
    let ir_for = IrLgm1fParametrization::from_lgm_constant(0.03, 0.008).unwrap();

    // 4a. Multi-expiry FX Heston 5-param recovery (v0, kappa, theta, sigma_v, rho_xv):
    let spot = 1.20_f64;
    let true_v0 = 0.024_f64;
    let true_kappa = 1.9_f64;
    let true_theta = 0.030_f64;
    let true_sigma_v = 0.36_f64;
    let true_rho = -0.48_f64;
    let rho_01 = 0.30;
    let rho_0x = -0.20;
    let rho_1x = 0.15;
    let rho_0v = 0.08;
    let rho_1v = -0.05;

    let cfg = if cfg!(debug_assertions) {
        CamHestonCalibrationConfig {
            tol: 1e-10,
            cos_config: CertifiedCosConfig {
                eps_trunc: 1e-9,
                eps_series: 1e-9,
                moment_order: 6,
                smoothness_order_s: 8,
                max_terms: 512,
            },
            ..CamHestonCalibrationConfig::default()
        }
    } else {
        CamHestonCalibrationConfig::default()
    };

    let true_fx =
        FxHestonComponent::try_new(spot, true_v0, true_kappa, true_theta, true_sigma_v).unwrap();
    let true_eng = AnalyticCcLgmFxHestonEngine::try_new(
        &ir_dom, &ir_for, &true_fx, rho_01, rho_0x, rho_1x, true_rho, rho_0v, rho_1v,
    )
    .unwrap()
    .with_cos_config(cfg.cos_config);

    let fx_exps: &[f64] = if cfg!(debug_assertions) {
        &[0.5, 2.0]
    } else {
        &[0.5, 1.5, 3.0]
    };
    let fx_mon: &[f64] = if cfg!(debug_assertions) {
        &[0.88, 0.96, 1.04, 1.13]
    } else {
        &[0.88, 0.94, 1.00, 1.06, 1.13]
    };
    let mut quotes_f64 = Vec::new();
    for &exp in fx_exps {
        let fwd = true_fx.fx_forward(&dom_curve, &for_curve, exp);
        for &m in fx_mon {
            let k = fwd * m;
            let is_call = m >= 1.0;
            let px = true_eng
                .price(&dom_curve, &for_curve, exp, k, is_call)
                .unwrap();
            quotes_f64.push(CamHestonSmileQuote::price(exp, k, is_call, px));
        }
    }

    let init_fx = FxHestonComponent::try_new(spot, 0.030, 1.4, 0.025, 0.28).unwrap();
    let res = calibrate_cam_fx_heston_smile(
        &ir_dom,
        &ir_for,
        &dom_curve,
        &for_curve,
        &init_fx,
        rho_01,
        rho_0x,
        rho_1x,
        -0.30,
        rho_0v,
        rho_1v,
        &quotes_f64,
        &cfg,
    )
    .unwrap();

    assert!(
        res.rmse < 1e-10,
        "FX calib RMSE too large: {:.3e}",
        res.rmse
    );
    assert!(res.gradient_norm < 1e-10);
    assert!(res.hessian_condition_number < 1e7);
    assert!((res.fx.v0() - true_v0).abs() < 1e-6);
    assert!((res.fx.kappa() - true_kappa).abs() < 1e-5);
    assert!((res.fx.theta() - true_theta).abs() < 1e-6);
    assert!((res.fx.sigma_v() - true_sigma_v).abs() < 1e-5);
    assert!((res.rho_fx_var - true_rho).abs() < 1e-5);

    let q_idx_fx = if cfg!(debug_assertions) { 5 } else { 7 };
    // Perturb quote q_idx_fx slightly so the optimum has non-zero residual (testing full 2nd-order H_0 = J^T J + sum r_i H_i!)
    let mut noisy_quotes = quotes_f64.clone();
    if let ql_models::cross_asset_model::CamHestonSmileQuoteKind::Price(ref mut p) =
        noisy_quotes[q_idx_fx].quote
    {
        *p += 1.5e-4;
    }

    let run_fx_cal_f64 = |bump_q7: f64| -> [f64; 5] {
        let mut qs = noisy_quotes.clone();
        if let ql_models::cross_asset_model::CamHestonSmileQuoteKind::Price(ref mut p) =
            qs[q_idx_fx].quote
        {
            *p += bump_q7;
        }
        let r = calibrate_cam_fx_heston_smile(
            &ir_dom, &ir_for, &dom_curve, &for_curve, &init_fx, rho_01, rho_0x, rho_1x, -0.30,
            rho_0v, rho_1v, &qs, &cfg,
        )
        .unwrap();
        [
            r.fx.v0(),
            r.fx.theta(),
            r.fx.sigma_v(),
            r.rho_fx_var,
            r.fx.kappa(),
        ]
    };

    // Dual<1> & Dual2<1> IFT vs central finite difference wrt quote 7 price:
    let h = 1e-5_f64;
    let p_m = run_fx_cal_f64(-h);
    let p_0 = run_fx_cal_f64(0.0);
    let p_p = run_fx_cal_f64(h);
    let fd1: [f64; 5] = std::array::from_fn(|i| (p_p[i] - p_m[i]) / (2.0 * h));
    let fd2: [f64; 5] = std::array::from_fn(|i| (p_p[i] - 2.0 * p_0[i] + p_m[i]) / (h * h));

    let ir_dom_d2 = IrLgm1fParametrization::from_lgm_constant(
        Dual2::<1>::from_value(0.04),
        Dual2::from_value(0.010),
    )
    .unwrap();
    let ir_for_d2 = IrLgm1fParametrization::from_lgm_constant(
        Dual2::<1>::from_value(0.03),
        Dual2::from_value(0.008),
    )
    .unwrap();
    let dc_d2 = flat_curve(Dual2::<1>::from_value(0.035));
    let fc_d2 = flat_curve(Dual2::<1>::from_value(0.015));
    let init_fx_d2 = FxHestonComponent::try_new(
        Dual2::<1>::from_value(spot),
        Dual2::from_value(0.030),
        Dual2::from_value(1.4),
        Dual2::from_value(0.025),
        Dual2::from_value(0.28),
    )
    .unwrap();
    let qs_d2: Vec<CamHestonSmileQuote<Dual2<1>>> = noisy_quotes
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let ql_models::cross_asset_model::CamHestonSmileQuoteKind::Price(pv) = q.quote else {
                unreachable!()
            };
            let p_var = if i == q_idx_fx {
                Dual2::<1>::variable(pv, 0)
            } else {
                Dual2::<1>::from_value(pv)
            };
            CamHestonSmileQuote::price(q.expiry, Dual2::from_value(q.strike), q.is_call, p_var)
                .with_weight(q.weight)
        })
        .collect();

    let res_d2 = calibrate_cam_fx_heston_smile(
        &ir_dom_d2,
        &ir_for_d2,
        &dc_d2,
        &fc_d2,
        &init_fx_d2,
        Dual2::from_value(rho_01),
        Dual2::from_value(rho_0x),
        Dual2::from_value(rho_1x),
        Dual2::from_value(-0.30),
        Dual2::from_value(rho_0v),
        Dual2::from_value(rho_1v),
        &qs_d2,
        &cfg,
    )
    .unwrap();

    let ad_vals = [
        res_d2.fx.v0(),
        res_d2.fx.theta(),
        res_d2.fx.sigma_v(),
        res_d2.rho_fx_var,
        res_d2.fx.kappa(),
    ];
    for i in 0..5 {
        let d1_err = (ad_vals[i].d1[0] - fd1[i]).abs();
        let d1_tol = 1e-4 * fd1[i].abs().max(1.0);
        assert!(
            d1_err < d1_tol,
            "FX IFT Dual2 d1[{i}] mismatch: ad={:.6e}, fd={:.6e}, err={:.3e}",
            ad_vals[i].d1[0],
            fd1[i],
            d1_err
        );
        let jac_err = (res_d2.ift_jacobian_dtheta_dq[(i, q_idx_fx)] - ad_vals[i].d1[0]).abs();
        assert!(
            jac_err < 1e-9,
            "IFT Jacobian matrix mismatch at {i}: {jac_err:.3e}"
        );

        let d2_err = (ad_vals[i].d2[0][0] - fd2[i]).abs();
        let d2_tol = 2e-2 * fd2[i].abs().max(1.0);
        assert!(
            d2_err < d2_tol,
            "FX IFT Dual2 d2[{i}] mismatch: ad={:.6e}, fd={:.6e}, err={:.3e}",
            ad_vals[i].d2[0][0],
            fd2[i],
            d2_err
        );
    }

    // TapeVar reverse-mode IFT verification (1st-order reverse AD via TapeScope::guard()):
    let _guard = TapeScope::guard();
    let q7_primal = match noisy_quotes[q_idx_fx].quote {
        ql_models::cross_asset_model::CamHestonSmileQuoteKind::Price(pv) => pv,
        _ => unreachable!(),
    };
    let q7_var = TapeScope::with_active(|t| t.input(q7_primal));
    let (v0_tv, rho_tv) = {
        let ir_dom_t = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(0.010),
        )
        .unwrap();
        let ir_for_t = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.008),
        )
        .unwrap();
        let dc_t = flat_curve(TapeVar::from_f64(0.035));
        let fc_t = flat_curve(TapeVar::from_f64(0.015));
        let init_fx_t = FxHestonComponent::try_new(
            TapeVar::from_f64(spot),
            TapeVar::from_f64(0.030),
            TapeVar::from_f64(1.4),
            TapeVar::from_f64(0.025),
            TapeVar::from_f64(0.28),
        )
        .unwrap();
        let qs_t: Vec<CamHestonSmileQuote<TapeVar>> = noisy_quotes
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let ql_models::cross_asset_model::CamHestonSmileQuoteKind::Price(pv) = q.quote
                else {
                    unreachable!()
                };
                let p_var = if i == q_idx_fx {
                    q7_var
                } else {
                    TapeVar::from_f64(pv)
                };
                CamHestonSmileQuote::price(q.expiry, TapeVar::from_f64(q.strike), q.is_call, p_var)
                    .with_weight(q.weight)
            })
            .collect();

        let r_t = calibrate_cam_fx_heston_smile(
            &ir_dom_t,
            &ir_for_t,
            &dc_t,
            &fc_t,
            &init_fx_t,
            TapeVar::from_f64(rho_01),
            TapeVar::from_f64(rho_0x),
            TapeVar::from_f64(rho_1x),
            TapeVar::from_f64(-0.30),
            TapeVar::from_f64(rho_0v),
            TapeVar::from_f64(rho_1v),
            &qs_t,
            &cfg,
        )
        .unwrap();
        (r_t.fx.v0(), r_t.rho_fx_var)
    };
    let v0_adj = TapeScope::gradient_from(v0_tv).gradient(q7_var);
    let rho_adj = TapeScope::gradient_from(rho_tv).gradient(q7_var);
    drop(_guard);
    assert!(
        (v0_adj - ad_vals[0].d1[0]).abs() < 1e-8 * ad_vals[0].d1[0].abs().max(1.0),
        "FX IFT TapeVar v0 adjoint mismatch: tape={v0_adj:.6e}, dual={:.6e}",
        ad_vals[0].d1[0]
    );
    assert!(
        (rho_adj - ad_vals[3].d1[0]).abs() < 1e-8 * ad_vals[3].d1[0].abs().max(1.0),
        "FX IFT TapeVar rho adjoint mismatch: tape={rho_adj:.6e}, dual={:.6e}",
        ad_vals[3].d1[0]
    );

    // 4a-ii. Two-expiry 4-param (calibrate_kappa: false) BlackVol quote FX calibration check:
    let corr4 = vec![
        vec![1.0, rho_01, rho_0x, rho_0v],
        vec![rho_01, 1.0, rho_1x, rho_1v],
        vec![rho_0x, rho_1x, 1.0, true_rho],
        vec![rho_0v, rho_1v, true_rho, 1.0],
    ];
    let true_fx_cam = CrossAssetHestonModel::try_ir_fx_heston(
        vec![ir_dom.clone(), ir_for.clone()],
        vec![true_fx.clone()],
        corr4,
    )
    .unwrap();
    let fx_smile_0 =
        CamImpliedFxHestonSmile::try_new(&true_fx_cam, 0, 0.0, 0.0, 0.0, spot.ln(), true_v0)
            .unwrap()
            .with_cos_config(cfg.cos_config);
    let vol_4p_mon: &[f64] = if cfg!(debug_assertions) {
        &[0.90, 1.00, 1.10]
    } else {
        &[0.88, 0.94, 1.00, 1.06, 1.12]
    };
    let mut vol_quotes_4p = Vec::new();
    for &exp in &[0.75_f64, 1.75] {
        let fwd_e = true_fx.fx_forward(&dom_curve, &for_curve, exp);
        for &m in vol_4p_mon {
            let k = fwd_e * m;
            let v = fx_smile_0
                .implied_vol(&dom_curve, &for_curve, exp, k)
                .unwrap();
            vol_quotes_4p.push(CamHestonSmileQuote::black_vol(exp, k, m >= 1.0, v));
        }
    }
    let init_fx_4p = FxHestonComponent::try_new(spot, 0.030, true_kappa, 0.024, 0.28).unwrap();
    let cfg_4p = CamHestonCalibrationConfig {
        calibrate_kappa: false,
        ..cfg
    };
    let res_4p = calibrate_cam_fx_heston_smile(
        &ir_dom,
        &ir_for,
        &dom_curve,
        &for_curve,
        &init_fx_4p,
        rho_01,
        rho_0x,
        rho_1x,
        -0.30,
        rho_0v,
        rho_1v,
        &vol_quotes_4p,
        &cfg_4p,
    )
    .unwrap();
    assert!(
        res_4p.rmse < 1e-8,
        "4-param BlackVol FX calib RMSE: {:.3e}",
        res_4p.rmse
    );
    assert!((res_4p.fx.kappa() - true_kappa).abs() < 1e-15);
    assert!((res_4p.rho_fx_var - true_rho).abs() < 1e-4);

    // 4b. Foreign Equity Heston smile calibration in Quanto mode against FxHestonComponent (with rho_vv != 0!):
    let fx_h = FxHestonComponent::try_new(1.20, 0.0225, 2.0, 0.0256, 0.32).unwrap();
    let true_eq = EqHestonComponent::try_new(1, 90.0, 0.015, 0.038, 1.85, 0.044, 0.38).unwrap();
    let mut corr_eq = CrossAssetHestonModel::<f64>::identity_correlation(6);
    CrossAssetHestonModel::set_corr(&mut corr_eq, 0, 1, 0.30);
    CrossAssetHestonModel::set_corr(&mut corr_eq, 0, 2, -0.20);
    CrossAssetHestonModel::set_corr(&mut corr_eq, 2, 3, -0.45);
    CrossAssetHestonModel::set_corr(&mut corr_eq, 1, 4, -0.15);
    CrossAssetHestonModel::set_corr(&mut corr_eq, 2, 4, -0.30);
    CrossAssetHestonModel::set_corr(&mut corr_eq, 2, 5, 0.10);
    CrossAssetHestonModel::set_corr(&mut corr_eq, 3, 5, 0.25); // non-zero FX-var to EQ-var corr!
    CrossAssetHestonModel::set_corr(&mut corr_eq, 4, 5, -0.58);

    let true_cam = CrossAssetHestonModel::try_new(
        vec![ir_dom.clone(), ir_for.clone()],
        vec![CamFxComponent::Heston(fx_h.clone())],
        vec![CamEqComponent::Heston(true_eq)],
        corr_eq.clone(),
    )
    .unwrap();
    let curves = [&dom_curve, &for_curve];
    let true_eq_eng = AnalyticCrossAssetLgmEqHestonEngine::try_new(&true_cam, 0, 0)
        .unwrap()
        .with_cos_config(cfg.cos_config);
    let q_mode = CrossAssetLgmEqPayoffMode::Quanto {
        fx_conversion_rate: 1.20,
    };

    let eq_exps: &[f64] = if cfg!(debug_assertions) {
        &[0.5, 2.0]
    } else {
        &[0.5, 1.5, 2.5]
    };
    let eq_strikes: &[f64] = if cfg!(debug_assertions) {
        &[80.0, 90.0, 102.0]
    } else {
        &[78.0, 84.0, 90.0, 96.0, 104.0]
    };
    let mut eq_quotes = Vec::new();
    for &exp in eq_exps {
        for &k in eq_strikes {
            let is_call = k >= 90.0;
            let px = true_eq_eng.price(&curves, exp, k, is_call, q_mode).unwrap();
            eq_quotes.push(CamHestonSmileQuote::price(exp, k, is_call, px));
        }
    }

    let init_eq = EqHestonComponent::try_new(1, 90.0, 0.015, 0.045, 1.4, 0.036, 0.30).unwrap();
    let mut init_corr_eq = corr_eq;
    CrossAssetHestonModel::set_corr(&mut init_corr_eq, 4, 5, -0.35);
    let init_cam = CrossAssetHestonModel::try_new(
        vec![ir_dom, ir_for],
        vec![CamFxComponent::Heston(fx_h)],
        vec![CamEqComponent::Heston(init_eq)],
        init_corr_eq,
    )
    .unwrap();

    let eq_cal =
        calibrate_cam_eq_heston_smile(&init_cam, 0, 0, &curves, q_mode, &eq_quotes, &cfg).unwrap();
    assert!(
        eq_cal.rmse < 1e-8,
        "EQ Quanto calib RMSE: {:.3e}",
        eq_cal.rmse
    );
    assert!((eq_cal.eq.v0() - 0.038).abs() < 1e-5);
    assert!((eq_cal.eq.theta() - 0.044).abs() < 1e-5);
    assert!((eq_cal.eq.sigma_v() - 0.38).abs() < 1e-4);
    assert!((eq_cal.rho_eq_var - (-0.58)).abs() < 1e-4);

    let q_idx_eq = if cfg!(debug_assertions) { 3 } else { 6 };
    // Verify Dual<1> IFT sensitivity on EQ Quanto calibration wrt quote q_idx_eq price:
    let h_eq = 1e-4;
    let eq_cal_at = |bump: f64| -> f64 {
        let mut qs = eq_quotes.clone();
        if let ql_models::cross_asset_model::CamHestonSmileQuoteKind::Price(ref mut p) =
            qs[q_idx_eq].quote
        {
            *p += bump;
        }
        calibrate_cam_eq_heston_smile(&init_cam, 0, 0, &curves, q_mode, &qs, &cfg)
            .unwrap()
            .eq
            .sigma_v()
    };
    let fd_eq = (eq_cal_at(h_eq) - eq_cal_at(-h_eq)) / (2.0 * h_eq);

    let ir_d_d1 = IrLgm1fParametrization::from_lgm_constant(
        Dual::<1>::from_value(0.04),
        Dual::from_value(0.010),
    )
    .unwrap();
    let ir_f_d1 = IrLgm1fParametrization::from_lgm_constant(
        Dual::<1>::from_value(0.03),
        Dual::from_value(0.008),
    )
    .unwrap();
    let fx_h_d1 = FxHestonComponent::try_new(
        Dual::<1>::from_value(1.20),
        Dual::from_value(0.0225),
        Dual::from_value(2.0),
        Dual::from_value(0.0256),
        Dual::from_value(0.32),
    )
    .unwrap();
    let init_eq_d1 = EqHestonComponent::try_new(
        1,
        Dual::<1>::from_value(90.0),
        Dual::from_value(0.015),
        Dual::from_value(0.045),
        Dual::from_value(1.4),
        Dual::from_value(0.036),
        Dual::from_value(0.30),
    )
    .unwrap();
    let corr_d1: Vec<Vec<Dual<1>>> = init_cam
        .corr
        .iter()
        .map(|row| row.iter().map(|&v| Dual::from_value(v)).collect())
        .collect();
    let cam_d1 = CrossAssetHestonModel::try_new(
        vec![ir_d_d1, ir_f_d1],
        vec![CamFxComponent::Heston(fx_h_d1)],
        vec![CamEqComponent::Heston(init_eq_d1)],
        corr_d1,
    )
    .unwrap();
    let dc_d1 = flat_curve(Dual::<1>::from_value(0.035));
    let fc_d1 = flat_curve(Dual::<1>::from_value(0.015));
    let curves_d1 = [&dc_d1, &fc_d1];
    let qs_eq_d1: Vec<CamHestonSmileQuote<Dual<1>>> = eq_quotes
        .iter()
        .enumerate()
        .map(|(i, q)| {
            let ql_models::cross_asset_model::CamHestonSmileQuoteKind::Price(pv) = q.quote else {
                unreachable!()
            };
            let p_var = if i == q_idx_eq {
                Dual::<1>::variable(pv, 0)
            } else {
                Dual::<1>::from_value(pv)
            };
            CamHestonSmileQuote::price(q.expiry, Dual::from_value(q.strike), q.is_call, p_var)
        })
        .collect();
    let eq_cal_d1 = calibrate_cam_eq_heston_smile(
        &cam_d1,
        0,
        0,
        &curves_d1,
        CrossAssetLgmEqPayoffMode::Quanto {
            fx_conversion_rate: Dual::from_value(1.20),
        },
        &qs_eq_d1,
        &cfg,
    )
    .unwrap();
    let ad_eq = eq_cal_d1.eq.sigma_v().d[0];
    assert!(
        (ad_eq - fd_eq).abs() < 5e-4 * fd_eq.abs().max(1.0),
        "EQ Quanto IFT Dual mismatch: ad={ad_eq:.6e}, fd={fd_eq:.6e}"
    );
}

#[test]
fn ad_sensitivities_interior_and_zero_vov_and_zero_ir_vol_edges() {
    // Tests Dual, Dual2, and TapeVar vs central FD on AnalyticCcLgmFxHestonEngine and
    // CrossAssetHestonPropagator at:
    // (1) interior point (sigma_v > 0, alpha > 0),
    // (2) zero-vov edge (sigma_v = 0.0 with active AD lane on sigma_v!),
    // (3) zero-IR-vol edge (alpha_0 = 0.0 with active AD lane on alpha_0!).
    let eval_fx_price = |alpha0: f64, sigma_v: f64| -> f64 {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.04, alpha0).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.008).unwrap();
        let fx = FxHestonComponent::try_new(1.20, 0.025, 1.8, 0.030, sigma_v).unwrap();
        let eng = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0, &ir1, &fx, 0.25, -0.30, 0.15, -0.50, 0.10, -0.05,
        )
        .unwrap();
        eng.price(&flat_curve(0.035), &flat_curve(0.015), 1.5, 1.15, true)
            .unwrap()
    };

    // (1) Interior point: Dual2<2> wrt (alpha0, sigma_v):
    let (a0_int, sv_int) = (0.011_f64, 0.35_f64);
    let ir0_d2 = IrLgm1fParametrization::from_lgm_constant(
        Dual2::<2>::from_value(0.04),
        Dual2::<2>::variable(a0_int, 0),
    )
    .unwrap();
    let ir1_d2 = IrLgm1fParametrization::from_lgm_constant(
        Dual2::<2>::from_value(0.03),
        Dual2::from_value(0.008),
    )
    .unwrap();
    let fx_d2 = FxHestonComponent::try_new(
        Dual2::from_value(1.20),
        Dual2::from_value(0.025),
        Dual2::from_value(1.8),
        Dual2::from_value(0.030),
        Dual2::<2>::variable(sv_int, 1),
    )
    .unwrap();
    let p_int_d2 = AnalyticCcLgmFxHestonEngine::try_new(
        &ir0_d2,
        &ir1_d2,
        &fx_d2,
        Dual2::from_value(0.25),
        Dual2::from_value(-0.30),
        Dual2::from_value(0.15),
        Dual2::from_value(-0.50),
        Dual2::from_value(0.10),
        Dual2::from_value(-0.05),
    )
    .unwrap()
    .price(
        &flat_curve(Dual2::from_value(0.035)),
        &flat_curve(Dual2::from_value(0.015)),
        1.5,
        Dual2::from_value(1.15),
        true,
    )
    .unwrap();

    let ha = 1e-4;
    let hs = 1e-4;
    let fd_a1 =
        (eval_fx_price(a0_int + ha, sv_int) - eval_fx_price(a0_int - ha, sv_int)) / (2.0 * ha);
    let fd_s1 =
        (eval_fx_price(a0_int, sv_int + hs) - eval_fx_price(a0_int, sv_int - hs)) / (2.0 * hs);
    let fd_a2 = (eval_fx_price(a0_int + ha, sv_int) - 2.0 * eval_fx_price(a0_int, sv_int)
        + eval_fx_price(a0_int - ha, sv_int))
        / (ha * ha);
    let fd_s2 = (eval_fx_price(a0_int, sv_int + hs) - 2.0 * eval_fx_price(a0_int, sv_int)
        + eval_fx_price(a0_int, sv_int - hs))
        / (hs * hs);
    let fd_as = (eval_fx_price(a0_int + ha, sv_int + hs)
        - eval_fx_price(a0_int + ha, sv_int - hs)
        - eval_fx_price(a0_int - ha, sv_int + hs)
        + eval_fx_price(a0_int - ha, sv_int - hs))
        / (4.0 * ha * hs);

    assert!((p_int_d2.d1[0] - fd_a1).abs() < 1e-6);
    assert!((p_int_d2.d1[1] - fd_s1).abs() < 1e-6);
    assert!((p_int_d2.d2[0][0] - fd_a2).abs() < 1e-4 * fd_a2.abs().max(1.0));
    assert!((p_int_d2.d2[1][1] - fd_s2).abs() < 1e-4 * fd_s2.abs().max(1.0));
    assert!((p_int_d2.d2[0][1] - fd_as).abs() < 1e-4 * fd_as.abs().max(1.0));

    // (2) Zero-vov edge: sigma_v = 0.0 (right-hand one-sided FD vs Dual2 at sigma_v = 0.0!)
    let ir0_z = IrLgm1fParametrization::from_lgm_constant(
        Dual2::<1>::from_value(0.04),
        Dual2::from_value(a0_int),
    )
    .unwrap();
    let ir1_z = IrLgm1fParametrization::from_lgm_constant(
        Dual2::<1>::from_value(0.03),
        Dual2::from_value(0.008),
    )
    .unwrap();
    let fx_zero_vov = FxHestonComponent::try_new(
        Dual2::from_value(1.20),
        Dual2::from_value(0.025),
        Dual2::from_value(1.8),
        Dual2::from_value(0.030),
        Dual2::<1>::variable(0.0, 0),
    )
    .unwrap();
    let p_zv = AnalyticCcLgmFxHestonEngine::try_new(
        &ir0_z,
        &ir1_z,
        &fx_zero_vov,
        Dual2::from_value(0.25),
        Dual2::from_value(-0.30),
        Dual2::from_value(0.15),
        Dual2::from_value(-0.50),
        Dual2::from_value(0.10),
        Dual2::from_value(-0.05),
    )
    .unwrap()
    .price(
        &flat_curve(Dual2::from_value(0.035)),
        &flat_curve(Dual2::from_value(0.015)),
        1.5,
        Dual2::from_value(1.15),
        true,
    )
    .unwrap();
    assert!(p_zv.all_lanes_finite());
    let h0 = 1e-4;
    let f0 = eval_fx_price(a0_int, 0.0);
    let f1 = eval_fx_price(a0_int, h0);
    let f2 = eval_fx_price(a0_int, 2.0 * h0);
    let fd_zv_1 = (-3.0 * f0 + 4.0 * f1 - f2) / (2.0 * h0);
    let fd_zv_2 = (f0 - 2.0 * f1 + f2) / (h0 * h0);
    assert!(
        (p_zv.d1[0] - fd_zv_1).abs() < 1e-5,
        "Zero-vov Dual2 d1 mismatch: ad={:.6e}, fd={:.6e}",
        p_zv.d1[0],
        fd_zv_1
    );
    assert!(
        (p_zv.d2[0][0] - fd_zv_2).abs() < 2e-3 * fd_zv_2.abs().max(1.0),
        "Zero-vov Dual2 d2 mismatch: ad={:.6e}, fd={:.6e}",
        p_zv.d2[0][0],
        fd_zv_2
    );

    // (3) Zero-IR-vol edge: alpha_0 = 0.0, alpha_1 = 0.0 with active Dual2 lane on alpha_0!
    let eval_zero_ir_edge = |a0: f64| -> f64 {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.04, a0).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0).unwrap();
        let fx = FxHestonComponent::try_new(1.20, 0.025, 1.8, 0.030, 0.35).unwrap();
        AnalyticCcLgmFxHestonEngine::try_new(&ir0, &ir1, &fx, 0.25, -0.30, 0.15, -0.50, 0.10, 0.0)
            .unwrap()
            .price(&flat_curve(0.035), &flat_curve(0.015), 1.5, 1.15, true)
            .unwrap()
    };
    let ir0_e = IrLgm1fParametrization::from_lgm_constant(
        Dual2::<1>::from_value(0.04),
        Dual2::<1>::variable(0.0, 0),
    )
    .unwrap();
    let ir1_e = IrLgm1fParametrization::from_lgm_constant(
        Dual2::<1>::from_value(0.03),
        Dual2::from_value(0.0),
    )
    .unwrap();
    let fx_e = FxHestonComponent::try_new(
        Dual2::from_value(1.20),
        Dual2::from_value(0.025),
        Dual2::from_value(1.8),
        Dual2::from_value(0.030),
        Dual2::from_value(0.35),
    )
    .unwrap();
    let p_zir = AnalyticCcLgmFxHestonEngine::try_new(
        &ir0_e,
        &ir1_e,
        &fx_e,
        Dual2::from_value(0.25),
        Dual2::from_value(-0.30),
        Dual2::from_value(0.15),
        Dual2::from_value(-0.50),
        Dual2::from_value(0.10),
        Dual2::from_value(0.0),
    )
    .unwrap()
    .price(
        &flat_curve(Dual2::from_value(0.035)),
        &flat_curve(Dual2::from_value(0.015)),
        1.5,
        Dual2::from_value(1.15),
        true,
    )
    .unwrap();
    assert!(p_zir.all_lanes_finite());
    let g0 = eval_zero_ir_edge(0.0);
    let g1 = eval_zero_ir_edge(h0);
    let g2 = eval_zero_ir_edge(2.0 * h0);
    let fd_zir_1 = (-3.0 * g0 + 4.0 * g1 - g2) / (2.0 * h0);
    let fd_zir_2 = (g0 - 2.0 * g1 + g2) / (h0 * h0);
    assert!(
        (p_zir.d1[0] - fd_zir_1).abs() < 1e-5,
        "Zero-IR-vol Dual2 d1 mismatch: ad={:.6e}, fd={:.6e}",
        p_zir.d1[0],
        fd_zir_1
    );
    assert!(
        (p_zir.d2[0][0] - fd_zir_2).abs() < 2e-3 * fd_zir_2.abs().max(1.0),
        "Zero-IR-vol Dual2 d2 mismatch: ad={:.6e}, fd={:.6e}",
        p_zir.d2[0][0],
        fd_zir_2
    );

    // (4) Pathwise TapeVar AD on CrossAssetHestonPropagator vs central FD (including sigma_v = 0.0!):
    let fixed_normals = vec![
        vec![0.4, -0.7, 0.9, -0.3, 0.2, -0.5, 0.6, -0.1],
        vec![-0.5, 0.8, -0.2, 0.6, -0.4, 0.3, -0.7, 0.5],
    ];
    let prop_eval = |sv_fx: f64| -> f64 {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.04, 0.010).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.008).unwrap();
        let fx = FxHestonComponent::try_new(1.20, 0.025, 1.8, 0.030, sv_fx).unwrap();
        let mut c = CrossAssetHestonModel::<f64>::identity_correlation(4);
        CrossAssetHestonModel::set_corr(&mut c, 0, 1, 0.3);
        CrossAssetHestonModel::set_corr(&mut c, 0, 2, -0.25);
        CrossAssetHestonModel::set_corr(&mut c, 2, 3, -0.50);
        CrossAssetHestonModel::set_corr(&mut c, 0, 3, 0.15);
        let m = CrossAssetHestonModel::try_ir_fx_heston(vec![ir0, ir1], vec![fx], c).unwrap();
        let dc = flat_curve(0.035);
        let fc = flat_curve(0.015);
        let prop = CrossAssetHestonPropagator::try_new(&m, &[&dc, &fc], &[0.0, 0.5, 1.0]).unwrap();
        let path = prop.propagate_path(&fixed_normals).unwrap();
        let last = path.last().unwrap();
        m.fx_spot(0, last)
    };

    for &sv0 in &[0.35_f64, 0.0_f64] {
        let guard = TapeScope::guard_with_hessian();
        let sv_var = TapeScope::with_active(|t| t.input(sv0));
        let spot_t = {
            let ir0 = IrLgm1fParametrization::from_lgm_constant(
                TapeVar::from_f64(0.04),
                TapeVar::from_f64(0.010),
            )
            .unwrap();
            let ir1 = IrLgm1fParametrization::from_lgm_constant(
                TapeVar::from_f64(0.03),
                TapeVar::from_f64(0.008),
            )
            .unwrap();
            let fx = FxHestonComponent::try_new(
                TapeVar::from_f64(1.20),
                TapeVar::from_f64(0.025),
                TapeVar::from_f64(1.8),
                TapeVar::from_f64(0.030),
                sv_var,
            )
            .unwrap();
            let mut c = CrossAssetHestonModel::<TapeVar>::identity_correlation(4);
            CrossAssetHestonModel::set_corr(&mut c, 0, 1, TapeVar::from_f64(0.3));
            CrossAssetHestonModel::set_corr(&mut c, 0, 2, TapeVar::from_f64(-0.25));
            CrossAssetHestonModel::set_corr(&mut c, 2, 3, TapeVar::from_f64(-0.50));
            CrossAssetHestonModel::set_corr(&mut c, 0, 3, TapeVar::from_f64(0.15));
            let m = CrossAssetHestonModel::try_ir_fx_heston(vec![ir0, ir1], vec![fx], c).unwrap();
            let dc = flat_curve(TapeVar::from_f64(0.035));
            let fc = flat_curve(TapeVar::from_f64(0.015));
            let prop =
                CrossAssetHestonPropagator::try_new(&m, &[&dc, &fc], &[0.0, 0.5, 1.0]).unwrap();
            let z_t: Vec<Vec<TapeVar>> = fixed_normals
                .iter()
                .map(|row| row.iter().map(|&v| TapeVar::from_f64(v)).collect())
                .collect();
            let path = prop.propagate_path(&z_t).unwrap();
            m.fx_spot(0, path.last().unwrap())
        };
        let mut tape = guard.stop().unwrap();
        let (_, g_vec, _) = tape.value_grad_and_hessian(&spot_t, &[sv_var]);
        let tape_grad = g_vec[0];
        tape.clear();
        let fd_grad = if sv0 > 0.0 {
            (prop_eval(sv0 + 1e-5) - prop_eval(sv0 - 1e-5)) / 2e-5
        } else {
            (-3.0 * prop_eval(0.0) + 4.0 * prop_eval(1e-5) - prop_eval(2e-5)) / 2e-5
        };
        assert!(
            (tape_grad - fd_grad).abs() < 1e-6 * fd_grad.abs().max(1.0),
            "Propagator TapeVar grad mismatch at sv0={sv0}: tape={tape_grad:.6e}, fd={fd_grad:.6e}"
        );
    }
}

#[test]
fn failure_contracts_and_tape_rollback_on_err() {
    let guard = TapeScope::guard_with_hessian();
    // Record a live computation on the active tape before triggering error paths:
    let [x, neg_sv] = TapeScope::with_active(|t| [t.input(2.0), t.input(-0.1)]);
    let y = x * x + x * 3.0;
    let len_before = TapeScope::with_active(|t| t.len());

    // 1. Negative volatility rejected & tape rolled back:
    let err_neg = FxHestonComponent::try_new(
        TapeVar::from_f64(1.2),
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.5),
        TapeVar::from_f64(0.04),
        neg_sv,
    );
    assert!(matches!(
        err_neg,
        Err(CrossAssetError::NegativeVolatility(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // 2. Non-PSD correlation matrix rejected & tape rolled back:
    let ir0 =
        IrLgm1fParametrization::from_lgm_constant(TapeVar::from_f64(0.04), TapeVar::from_f64(0.01))
            .unwrap();
    let ir1 =
        IrLgm1fParametrization::from_lgm_constant(TapeVar::from_f64(0.03), TapeVar::from_f64(0.01))
            .unwrap();
    let fx = FxHestonComponent::try_new(
        TapeVar::from_f64(1.2),
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(1.5),
        TapeVar::from_f64(0.04),
        TapeVar::from_f64(0.3),
    )
    .unwrap();
    let len_after_valid = TapeScope::with_active(|t| t.len());

    let mut bad_corr = CrossAssetHestonModel::<TapeVar>::identity_correlation(4);
    CrossAssetHestonModel::set_corr(&mut bad_corr, 0, 1, TapeVar::from_f64(0.9));
    CrossAssetHestonModel::set_corr(&mut bad_corr, 0, 2, TapeVar::from_f64(0.9));
    CrossAssetHestonModel::set_corr(&mut bad_corr, 1, 2, TapeVar::from_f64(-0.9));
    let err_psd = CrossAssetHestonModel::try_ir_fx_heston(
        vec![ir0.clone(), ir1.clone()],
        vec![fx.clone()],
        bad_corr,
    );
    assert!(matches!(err_psd, Err(CrossAssetError::NonPsdCorrelation)));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_after_valid);

    // 3. Non-finite strike / negative expiry rejected & tape rolled back:
    let eng = AnalyticCcLgmFxHestonEngine::try_new(
        &ir0,
        &ir1,
        &fx,
        TapeVar::from_f64(0.2),
        TapeVar::from_f64(-0.2),
        TapeVar::from_f64(0.1),
        TapeVar::from_f64(-0.4),
        TapeVar::from_f64(0.0),
        TapeVar::from_f64(0.0),
    )
    .unwrap();
    let dc = flat_curve(TapeVar::from_f64(0.03));
    let fc = flat_curve(TapeVar::from_f64(0.01));
    let len_pre_price = TapeScope::with_active(|t| t.len());
    let err_nan = eng.price(&dc, &fc, 1.0, TapeVar::from_f64(f64::NAN), true);
    assert!(matches!(err_nan, Err(CrossAssetError::NonFiniteInput(_))));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_pre_price);

    let err_time = eng.price(&dc, &fc, -0.5, TapeVar::from_f64(1.2), true);
    assert!(matches!(
        err_time,
        Err(CrossAssetError::InvalidTimeWindow(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_pre_price);

    // 4. Under-determined unregularized calibration rejected & tape rolled back:
    let q1 = vec![CamHestonSmileQuote::price(
        1.0,
        TapeVar::from_f64(1.2),
        true,
        TapeVar::from_f64(0.08),
    )];
    let err_cal = calibrate_cam_fx_heston_smile(
        &ir0,
        &ir1,
        &dc,
        &fc,
        &fx,
        TapeVar::from_f64(0.2),
        TapeVar::from_f64(-0.2),
        TapeVar::from_f64(0.1),
        TapeVar::from_f64(-0.4),
        TapeVar::from_f64(0.0),
        TapeVar::from_f64(0.0),
        &q1,
        &CamHestonCalibrationConfig::default(),
    );
    assert!(matches!(
        err_cal,
        Err(CrossAssetError::ParameterLengthMismatch(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), len_pre_price);

    // 5. Verify original live node's 1st and 2nd derivatives dy/dx = 7.0, d^2y/dx^2 = 2.0 are completely intact!
    let mut tape = guard.stop().unwrap();
    let (_, grad, hess) = tape.value_grad_and_hessian(&y, &[x]);
    assert!((grad[0] - 7.0).abs() < 1e-14);
    assert!((hess[0][0] - 2.0).abs() < 1e-14);
    tape.clear();
}

#[test]
fn adversarial_regressions_go_quanto_girsanov_composite_calib_qe_and_smiles() {
    let fast_cos = CertifiedCosConfig {
        eps_trunc: 1e-9,
        eps_series: 1e-9,
        moment_order: 6,
        smoothness_order_s: 8,
        max_terms: 512,
    };
    let fast_cfg = CamHestonCalibrationConfig {
        tol: 1e-10,
        cos_config: fast_cos,
        ..CamHestonCalibrationConfig::default()
    };

    // 1. GO sqrt(v) at (theta == 0, sigma_v == 0, v0 > 0) and large noncentrality half_lam > 40:
    {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.008).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.02, 0.007).unwrap();
        let dc = flat_curve(0.03);
        let fc = flat_curve(0.01);

        // 1a. theta == 0, sigma_v == 0, v0 > 0 with non-unit vol_scale and active IR vol:
        let fx_zero_th = FxHestonComponent::try_with_vol_scale(
            1.20,
            0.04,
            1.5,
            0.0,
            0.0,
            vec![1.0],
            vec![1.1, 0.9],
        )
        .unwrap();
        let eng_zero_th = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0,
            &ir1,
            &fx_zero_th,
            0.2,
            -0.15,
            0.10,
            -0.4,
            0.05,
            -0.05,
        )
        .unwrap()
        .with_cos_config(fast_cos);
        let p0 = eng_zero_th.price(&dc, &fc, 1.5, 1.22, true).unwrap();
        assert!(p0.is_finite() && p0 > 0.0, "theta=0, sigma_v=0 price={p0}");

        // Active Dual2 lane on sigma_v == 0 with theta == 0:
        let ir0_d2 = IrLgm1fParametrization::from_lgm_constant(
            Dual2::<1>::from_value(0.03),
            Dual2::from_value(0.008),
        )
        .unwrap();
        let ir1_d2 = IrLgm1fParametrization::from_lgm_constant(
            Dual2::<1>::from_value(0.02),
            Dual2::from_value(0.007),
        )
        .unwrap();
        let fx_d2 = FxHestonComponent::try_new(
            Dual2::<1>::from_value(1.20),
            Dual2::from_value(0.04),
            Dual2::from_value(1.5),
            Dual2::from_value(0.0),
            Dual2::<1>::variable(0.0, 0),
        )
        .unwrap();
        let p0_d2 = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0_d2,
            &ir1_d2,
            &fx_d2,
            Dual2::from_value(0.2),
            Dual2::from_value(-0.15),
            Dual2::from_value(0.10),
            Dual2::from_value(-0.4),
            Dual2::from_value(0.05),
            Dual2::from_value(-0.05),
        )
        .unwrap()
        .with_cos_config(fast_cos)
        .price(
            &flat_curve(Dual2::from_value(0.03)),
            &flat_curve(Dual2::from_value(0.01)),
            1.5,
            Dual2::from_value(1.22),
            true,
        )
        .unwrap();
        assert!(
            p0_d2.all_lanes_finite() && p0_d2.val > 0.0,
            "Dual2 at theta=0, sigma_v=0 non-finite: {p0_d2:?}"
        );

        // 1b. Large noncentrality (8*kappa*theta <= sigma_v^2, half_lam ~ 3142):
        let fx_big_lam = FxHestonComponent::try_new(1.20, 0.09, 3.0, 1e-6, 0.01).unwrap();
        let eng_big_lam = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0,
            &ir1,
            &fx_big_lam,
            0.2,
            -0.15,
            0.10,
            -0.4,
            0.05,
            -0.05,
        )
        .unwrap()
        .with_cos_config(fast_cos);
        let p_lam = eng_big_lam.price(&dc, &fc, 1.0, 1.20, true).unwrap();
        assert!(
            p_lam.is_finite() && p_lam > 0.0,
            "Large half_lam price={p_lam}"
        );
    }

    // 2. Finite-time Riccati blow-up & branch-cut guard in Quanto mode:
    {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.005).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.005).unwrap();
        let dc = flat_curve(0.02);
        let fc = flat_curve(0.02);
        let curves = [&dc, &fc];
        let fx_bs = FxBsComponent::constant(1.10, 0.25).unwrap();
        let q_mode = CrossAssetLgmEqPayoffMode::Quanto {
            fx_conversion_rate: 1.10,
        };

        for &(v_level, expiry) in &[(0.01_f64, 5.0_f64), (1e-6_f64, 2.0_f64)] {
            let eq =
                EqHestonComponent::try_new(1, 100.0, 0.0, v_level, 0.5, v_level, 0.80).unwrap();
            let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(5);
            CrossAssetHestonModel::set_corr(&mut corr, 2, 3, -0.60);
            CrossAssetHestonModel::set_corr(&mut corr, 3, 4, 0.50);
            let cam = CrossAssetHestonModel::try_new(
                vec![ir0.clone(), ir1.clone()],
                vec![CamFxComponent::Bs(fx_bs.clone())],
                vec![CamEqComponent::Heston(eq)],
                corr,
            )
            .unwrap();
            let eng = AnalyticCrossAssetLgmEqHestonEngine::try_new(&cam, 0, 0)
                .unwrap()
                .with_cos_config(fast_cos);
            let x0 = cam.initial_state();
            let (cf, q_adj) = eng.hybrid_char_func(0.0, expiry, &x0, q_mode).unwrap();
            assert!(
                q_adj.is_finite() && q_adj > 0.5 && q_adj < 2.0,
                "q_adj={q_adj}"
            );
            let phi_neg_i = cf.eval_char_func(Complex::new(0.0, -1.0));
            assert!(
                (phi_neg_i.re - 1.0).abs() < 1e-12 && phi_neg_i.im.abs() < 1e-12,
                "Quanto Phi(-i) != 1: {phi_neg_i:?}"
            );
            let strikes = [85.0, 100.0, 115.0];
            let prices = eng
                .price_strip(&curves, expiry, &strikes, true, q_mode)
                .unwrap();
            for &p in &prices {
                assert!(p.is_finite() && p >= 0.0, "Quanto price invalid: {p}");
            }
            assert!(prices[0] >= prices[1] && prices[1] >= prices[2]);
        }
    }

    // 3. Foreign-settlement (d >= 1) FX-to-FX-variance Girsanov shift in multi-SV Composite:
    {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.04, 0.0).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.04, 0.0).unwrap();
        let dc = flat_curve(0.0);
        let fc = flat_curve(0.0);
        let curves = [&dc, &fc];
        let x0_fx = 1.25_f64;
        let v_fx = 0.04_f64;
        let k_fx = 1.8_f64;
        let th_fx = 0.04_f64;
        let sv_fx = 0.50_f64;
        let rho_xv = -0.60_f64;

        let fx_h = FxHestonComponent::try_new(x0_fx, v_fx, k_fx, th_fx, sv_fx).unwrap();
        let eq_dom = EqHestonComponent::try_new(0, 1.0, 0.0, 1e-12, 1.0, 1e-12, 0.0).unwrap();
        let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(6);
        CrossAssetHestonModel::set_corr(&mut corr, 2, 3, rho_xv);
        let cam = CrossAssetHestonModel::try_new(
            vec![ir0, ir1],
            vec![CamFxComponent::Heston(fx_h)],
            vec![CamEqComponent::Heston(eq_dom)],
            corr,
        )
        .unwrap();
        let eng = AnalyticCrossAssetLgmEqHestonEngine::try_new(&cam, 0, 1)
            .unwrap()
            .with_cos_config(fast_cos);

        let k_for = k_fx - rho_xv * sv_fx;
        let inv_heston = HestonParams {
            v0: v_fx,
            kappa: k_for,
            theta: k_fx * th_fx / k_for,
            sigma_v: sv_fx,
            rho: -rho_xv,
        };
        let cos_ref = CosHestonEngine {
            n_terms: 512,
            l_trunc: 18.0,
        };
        let expiry = 2.0_f64;
        let fwd_inv = 1.0 / x0_fx;
        for &m in &[0.85_f64, 1.0, 1.15] {
            let k = fwd_inv * m;
            let p_cam = eng
                .price(
                    &curves,
                    expiry,
                    k,
                    m >= 1.0,
                    CrossAssetLgmEqPayoffMode::Composite,
                )
                .unwrap();
            let p_ref =
                cos_ref.price_strikes(&inv_heston, fwd_inv, 0.0, 0.0, expiry, &[k], m >= 1.0)[0];
            assert!(
                (p_cam - p_ref).abs() < 2e-5,
                "Foreign-settlement d=1 composite currency-inversion mismatch at m={m}: cam={p_cam:.8}, ref={p_ref:.8}"
            );
        }
    }

    // 4. Symmetric multi-SV Composite variance split for positive rho_{s,x} > 0:
    {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0).unwrap();
        let dc = flat_curve(0.0);
        let fc = flat_curve(0.0);
        let curves = [&dc, &fc];
        let v0 = 0.03_f64;
        let kappa = 1.8_f64;
        let theta = 0.03_f64;
        let sv = 0.45_f64;
        let rho_sv = -0.45_f64;

        let fx_h = FxHestonComponent::try_new(1.0, v0, kappa, theta, sv).unwrap();
        let eq_h = EqHestonComponent::try_new(1, 100.0, 0.0, v0, kappa, theta, sv).unwrap();
        let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(6);
        CrossAssetHestonModel::set_corr(&mut corr, 2, 4, 0.50);
        CrossAssetHestonModel::set_corr(&mut corr, 3, 5, 0.9999);
        CrossAssetHestonModel::set_corr(&mut corr, 2, 3, rho_sv);
        CrossAssetHestonModel::set_corr(&mut corr, 2, 5, rho_sv);
        CrossAssetHestonModel::set_corr(&mut corr, 4, 3, rho_sv);
        CrossAssetHestonModel::set_corr(&mut corr, 4, 5, rho_sv);
        let cam = CrossAssetHestonModel::try_new(
            vec![ir0, ir1],
            vec![CamFxComponent::Heston(fx_h)],
            vec![CamEqComponent::Heston(eq_h)],
            corr,
        )
        .unwrap();
        let eng = AnalyticCrossAssetLgmEqHestonEngine::try_new(&cam, 0, 0)
            .unwrap()
            .with_cos_config(fast_cos);

        let exact_comp_params = HestonParams {
            v0: 3.0 * v0,
            kappa,
            theta: 3.0 * theta,
            sigma_v: 3.0_f64.sqrt() * sv,
            rho: 2.0 * rho_sv / 3.0_f64.sqrt(),
        };
        let cos_ref = CosHestonEngine {
            n_terms: 512,
            l_trunc: 18.0,
        };
        let expiry = 1.5_f64;
        for &(k, is_call) in &[(80.0_f64, false), (100.0, true), (125.0, true)] {
            let p_cam = eng
                .price(
                    &curves,
                    expiry,
                    k,
                    is_call,
                    CrossAssetLgmEqPayoffMode::Composite,
                )
                .unwrap();
            let p_exact =
                cos_ref.price_strikes(&exact_comp_params, 100.0, 0.0, 0.0, expiry, &[k], is_call)
                    [0];
            assert!(
                (p_cam - p_exact).abs() < 0.15,
                "Positive rho_{{s,x}} cloned multi-SV composite mismatch at K={k}: cam={p_cam:.5}, exact={p_exact:.5}"
            );
        }
    }

    // 5. Quanto + BlackVol quote calibration recovery, zero init_eq AD leak, & Black76 Vega/Vanna in ift_jacobian_dtheta_dq:
    {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.04, 0.008).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.007).unwrap();
        let dc = flat_curve(0.035);
        let fc = flat_curve(0.015);
        let curves = [&dc, &fc];
        let fx_bs = FxBsComponent::constant(1.20, 0.14).unwrap();
        let true_eq = EqHestonComponent::try_new(1, 100.0, 0.01, 0.036, 1.8, 0.042, 0.35).unwrap();
        let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(5);
        CrossAssetHestonModel::set_corr(&mut corr, 2, 3, -0.45);
        CrossAssetHestonModel::set_corr(&mut corr, 3, 4, -0.55);
        let true_cam = CrossAssetHestonModel::try_new(
            vec![ir0.clone(), ir1.clone()],
            vec![CamFxComponent::Bs(fx_bs.clone())],
            vec![CamEqComponent::Heston(true_eq)],
            corr.clone(),
        )
        .unwrap();
        let q_mode = CrossAssetLgmEqPayoffMode::Quanto {
            fx_conversion_rate: 1.20,
        };
        let smile =
            CamImpliedEqHestonSmile::try_new(&true_cam, 0, 0, 0.0, true_cam.initial_state())
                .unwrap()
                .with_cos_config(fast_cos);

        let mut vol_quotes = Vec::new();
        for &exp in &[0.75_f64, 1.75] {
            for &(k, is_call) in &[(88.0, false), (100.0, false), (100.0, true), (114.0, true)] {
                let v = smile.implied_vol(&curves, exp, k, q_mode).unwrap();
                vol_quotes.push(CamHestonSmileQuote::black_vol(exp, k, is_call, v));
            }
        }

        let init_eq = EqHestonComponent::try_new(1, 100.0, 0.01, 0.060, 1.8, 0.025, 0.25).unwrap();
        let mut init_corr = corr.clone();
        CrossAssetHestonModel::set_corr(&mut init_corr, 3, 4, -0.30);
        let init_cam = CrossAssetHestonModel::try_new(
            vec![ir0.clone(), ir1.clone()],
            vec![CamFxComponent::Bs(fx_bs.clone())],
            vec![CamEqComponent::Heston(init_eq)],
            init_corr.clone(),
        )
        .unwrap();
        let cfg_4p = CamHestonCalibrationConfig {
            calibrate_kappa: false,
            ..fast_cfg
        };
        let cal =
            calibrate_cam_eq_heston_smile(&init_cam, 0, 0, &curves, q_mode, &vol_quotes, &cfg_4p)
                .unwrap();
        assert!(cal.rmse < 1e-8, "Quanto BlackVol RMSE={:.3e}", cal.rmse);
        assert!((cal.eq.v0() - 0.036).abs() < 1e-4);
        assert!((cal.eq.theta() - 0.042).abs() < 1e-4);
        assert!((cal.eq.sigma_v() - 0.35).abs() < 1e-3);
        assert!((cal.rho_eq_var - (-0.55)).abs() < 1e-3);

        let mut noisy_vol_quotes = vol_quotes.clone();
        if let ql_models::cross_asset_model::CamHestonSmileQuoteKind::BlackVol(ref mut v) =
            noisy_vol_quotes[2].quote
        {
            *v += 5e-4;
        }
        let ir0_d = IrLgm1fParametrization::from_lgm_constant(
            Dual::<2>::from_value(0.04),
            Dual::from_value(0.008),
        )
        .unwrap();
        let ir1_d = IrLgm1fParametrization::from_lgm_constant(
            Dual::<2>::from_value(0.03),
            Dual::from_value(0.007),
        )
        .unwrap();
        let fx_d = FxBsComponent::constant(Dual::from_value(1.20), Dual::from_value(0.14)).unwrap();
        let init_eq_d = EqHestonComponent::try_new(
            1,
            Dual::from_value(100.0),
            Dual::from_value(0.01),
            Dual::<2>::variable(0.060, 0),
            Dual::from_value(1.8),
            Dual::from_value(0.025),
            Dual::from_value(0.25),
        )
        .unwrap();
        let corr_d: Vec<Vec<Dual<2>>> = init_corr
            .iter()
            .map(|r| r.iter().map(|&x| Dual::from_value(x)).collect())
            .collect();
        let cam_d = CrossAssetHestonModel::try_new(
            vec![ir0_d, ir1_d],
            vec![CamFxComponent::Bs(fx_d)],
            vec![CamEqComponent::Heston(init_eq_d)],
            corr_d,
        )
        .unwrap();
        let dc_d = flat_curve(Dual::<2>::from_value(0.035));
        let fc_d = flat_curve(Dual::<2>::from_value(0.015));
        let curves_d = [&dc_d, &fc_d];
        let qs_d: Vec<CamHestonSmileQuote<Dual<2>>> = noisy_vol_quotes
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let ql_models::cross_asset_model::CamHestonSmileQuoteKind::BlackVol(bv) = q.quote
                else {
                    unreachable!()
                };
                let v_d = if i == 2 {
                    Dual::<2>::variable(bv, 1)
                } else {
                    Dual::from_value(bv)
                };
                CamHestonSmileQuote::black_vol(q.expiry, Dual::from_value(q.strike), q.is_call, v_d)
            })
            .collect();
        let cal_d = calibrate_cam_eq_heston_smile(
            &cam_d,
            0,
            0,
            &curves_d,
            CrossAssetLgmEqPayoffMode::Quanto {
                fx_conversion_rate: Dual::from_value(1.20),
            },
            &qs_d,
            &cfg_4p,
        )
        .unwrap();
        let params_d = [
            cal_d.eq.v0(),
            cal_d.eq.theta(),
            cal_d.eq.sigma_v(),
            cal_d.rho_eq_var,
        ];
        for (a, pd) in params_d.iter().enumerate() {
            assert!(
                pd.d[0].abs() < 1e-12,
                "Quanto BlackVol leaked initial guess tangent at param {a}: {:.3e}",
                pd.d[0]
            );
            let jac_a = cal_d.ift_jacobian_dtheta_dq[(a, 2)];
            assert!(
                (jac_a - pd.d[1]).abs() < 1e-8 * pd.d[1].abs().max(1.0),
                "Quanto BlackVol ift_jacobian_dtheta_dq[{a}, 2] mismatch: jac={jac_a:.6e}, dual={:.6e}",
                pd.d[1]
            );
        }
    }

    // 6. ForwardJet small-argument decay_ratio nested AD + ridge_lambda > 0 prior AD:
    {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.04, 0.008).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.007).unwrap();
        let dc = flat_curve(0.03);
        let fc = flat_curve(0.01);
        let true_fx = FxHestonComponent::try_new(1.20, 0.03, 0.25, 0.035, 0.30).unwrap();
        let true_eng = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0, &ir1, &true_fx, 0.2, -0.2, 0.1, -0.4, 0.1, -0.05,
        )
        .unwrap()
        .with_cos_config(fast_cos);
        let mut qs = Vec::new();
        for &exp in &[0.5_f64, 1.0] {
            let f = true_fx.fx_forward(&dc, &fc, exp);
            for &m in &[0.90_f64, 1.00, 1.10] {
                let k = f * m;
                let px = true_eng.price(&dc, &fc, exp, k, m >= 1.0).unwrap();
                qs.push(CamHestonSmileQuote::price(exp, k, m >= 1.0, px));
            }
        }
        let cfg_ridge = CamHestonCalibrationConfig {
            ridge_lambda: 5e-3,
            calibrate_kappa: false,
            ..fast_cfg
        };
        let run_prior_v0 = |v0_prior: f64| -> f64 {
            let init = FxHestonComponent::try_new(1.20, v0_prior, 0.25, 0.040, 0.25).unwrap();
            calibrate_cam_fx_heston_smile(
                &ir0, &ir1, &dc, &fc, &init, 0.2, -0.2, 0.1, -0.3, 0.1, -0.05, &qs, &cfg_ridge,
            )
            .unwrap()
            .fx
            .v0()
        };
        let h_p = 1e-4;
        let fd_prior = (run_prior_v0(0.045 + h_p) - run_prior_v0(0.045 - h_p)) / (2.0 * h_p);
        assert!(
            fd_prior.abs() > 1e-4,
            "expected non-trivial ridge prior sensitivity"
        );

        let ir0_d2 = IrLgm1fParametrization::from_lgm_constant(
            Dual2::<1>::from_value(0.04),
            Dual2::from_value(0.008),
        )
        .unwrap();
        let ir1_d2 = IrLgm1fParametrization::from_lgm_constant(
            Dual2::<1>::from_value(0.03),
            Dual2::from_value(0.007),
        )
        .unwrap();
        let init_d2 = FxHestonComponent::try_new(
            Dual2::<1>::from_value(1.20),
            Dual2::<1>::variable(0.045, 0),
            Dual2::from_value(0.25),
            Dual2::from_value(0.040),
            Dual2::from_value(0.25),
        )
        .unwrap();
        let qs_d2: Vec<CamHestonSmileQuote<Dual2<1>>> = qs
            .iter()
            .map(|q| {
                let ql_models::cross_asset_model::CamHestonSmileQuoteKind::Price(pv) = q.quote
                else {
                    unreachable!()
                };
                CamHestonSmileQuote::price(
                    q.expiry,
                    Dual2::from_value(q.strike),
                    q.is_call,
                    Dual2::from_value(pv),
                )
            })
            .collect();
        let cal_ridge_d2 = calibrate_cam_fx_heston_smile(
            &ir0_d2,
            &ir1_d2,
            &flat_curve(Dual2::from_value(0.03)),
            &flat_curve(Dual2::from_value(0.01)),
            &init_d2,
            Dual2::from_value(0.2),
            Dual2::from_value(-0.2),
            Dual2::from_value(0.1),
            Dual2::from_value(-0.3),
            Dual2::from_value(0.1),
            Dual2::from_value(-0.05),
            &qs_d2,
            &cfg_ridge,
        )
        .unwrap();
        let ad_prior = cal_ridge_d2.fx.v0().d1[0];
        assert!(
            (ad_prior - fd_prior).abs() < 1e-4 * fd_prior.abs().max(1.0),
            "ridge_lambda prior AD mismatch: ad={ad_prior:.6e}, fd={fd_prior:.6e}"
        );
    }

    // 7. Propagator at (v0 = Dual::variable(0, 0), theta = 0) + extreme coarse-step positive-rho QE martingale:
    {
        for &sv in &[0.0_f64, 0.40_f64] {
            let ir0_d = IrLgm1fParametrization::from_lgm_constant(
                Dual::<1>::from_value(0.03),
                Dual::from_value(0.005),
            )
            .unwrap();
            let ir1_d = IrLgm1fParametrization::from_lgm_constant(
                Dual::<1>::from_value(0.02),
                Dual::from_value(0.005),
            )
            .unwrap();
            let fx_d = FxHestonComponent::try_new(
                Dual::from_value(1.15),
                Dual::<1>::variable(0.0, 0),
                Dual::from_value(1.5),
                Dual::from_value(0.0),
                Dual::from_value(sv),
            )
            .unwrap();
            let corr_d = CrossAssetHestonModel::<Dual<1>>::identity_correlation(4);
            let cam_d =
                CrossAssetHestonModel::try_ir_fx_heston(vec![ir0_d, ir1_d], vec![fx_d], corr_d)
                    .unwrap();
            let dc_d = flat_curve(Dual::<1>::from_value(0.03));
            let fc_d = flat_curve(Dual::<1>::from_value(0.01));
            let curves_d = [&dc_d, &fc_d];
            let prop_d =
                CrossAssetHestonPropagator::try_new(&cam_d, &curves_d, &[0.0, 0.5, 1.0]).unwrap();
            let mut st = cam_d.initial_state();
            let mut next = vec![Dual::<1>::from_value(0.0); cam_d.state_dim()];
            let base_draws = [0.3, -0.4, 0.5, -0.2, 0.15, -0.35, 0.25, -0.1];
            let draws: Vec<Dual<1>> = (0..prop_d.gauss_dim())
                .map(|idx| Dual::from_value(base_draws[idx % base_draws.len()]))
                .collect();
            prop_d.step(0).try_advance(&st, &draws, &mut next).unwrap();
            assert!(
                next.iter().all(|x| x.all_lanes_finite()),
                "Propagator v0=0, theta=0, sv={sv} non-finite: {next:?}"
            );
            st.copy_from_slice(&next);
            prop_d.step(1).try_advance(&st, &draws, &mut next).unwrap();
            assert!(next.iter().all(|x| x.all_lanes_finite()));
        }

        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0).unwrap();
        let fx_ext = FxHestonComponent::try_new(1.20, 0.04, 0.5, 0.04, 1.5).unwrap();
        let mut corr_ext = CrossAssetHestonModel::<f64>::identity_correlation(4);
        CrossAssetHestonModel::set_corr(&mut corr_ext, 2, 3, 0.85);
        let cam_ext =
            CrossAssetHestonModel::try_ir_fx_heston(vec![ir0, ir1], vec![fx_ext], corr_ext)
                .unwrap();
        let dc = flat_curve(0.02);
        let fc = flat_curve(0.02);
        let curves = [&dc, &fc];
        let prop_ext = CrossAssetHestonPropagator::try_new(&cam_ext, &curves, &[0.0, 1.0]).unwrap();
        let n_pairs_ext = if cfg!(debug_assertions) {
            5_000
        } else {
            20_000
        };
        let (mean_ext, se_ext) = run_antithetic_mc::<1>(&prop_ext, n_pairs_ext, 2026_0999, |st| {
            let n0 = cam_ext.ir[0].numeraire(&dc, 1.0, st[0]);
            [cam_ext.fx_spot(0, st) / n0]
        });
        let target_ext = 1.20 * fc.discount_factor(1.0);
        assert!(
            mean_ext[0].is_finite()
                && (mean_ext[0] - target_ext).abs() < (4.0 * se_ext[0]).max(5e-3),
            "Coarse-step positive-rho QE martingale failed: mc={:.6} ± {:.6}, target={:.6}",
            mean_ext[0],
            se_ext[0],
            target_ext
        );
    }

    // 8 & 9. Smile option_price_strip tape rollback on error, continuous
    // Composite dt -> 0 implied-vol limit, and negative v_fx rejection in CamImpliedEqHestonSmile:
    {
        let _guard = TapeScope::guard();
        let ir0 = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.008),
        )
        .unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(0.007),
        )
        .unwrap();
        let fx_h = FxHestonComponent::try_new(
            TapeVar::from_f64(1.20),
            TapeVar::from_f64(0.0225),
            TapeVar::from_f64(1.8),
            TapeVar::from_f64(0.0225),
            TapeVar::from_f64(0.30),
        )
        .unwrap();
        let eq_h = EqHestonComponent::try_new(
            1,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(1.5),
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(0.35),
        )
        .unwrap();
        let mut corr = CrossAssetHestonModel::<TapeVar>::identity_correlation(6);
        CrossAssetHestonModel::set_corr(&mut corr, 2, 4, TapeVar::from_f64(-0.35));
        let cam = CrossAssetHestonModel::try_new(
            vec![ir0, ir1],
            vec![CamFxComponent::Heston(fx_h)],
            vec![CamEqComponent::Heston(eq_h)],
            corr,
        )
        .unwrap();
        let dc = flat_curve(TapeVar::from_f64(0.03));
        let fc = flat_curve(TapeVar::from_f64(0.01));
        let curves = [&dc, &fc];
        let x0 = cam.initial_state();

        let fx_smile = CamImpliedFxHestonSmile::try_from_state(&cam, 0, 0.5, &x0).unwrap();
        let eq_smile = CamImpliedEqHestonSmile::try_new(&cam, 0, 0, 0.5, x0.clone()).unwrap();
        let len_before = TapeScope::with_active(|t| t.len());

        assert!(
            fx_smile
                .option_price_strip(&dc, &fc, 0.25, &[TapeVar::from_f64(1.2)], true)
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        assert!(
            eq_smile
                .option_price_strip(
                    &curves,
                    0.25,
                    &[TapeVar::from_f64(100.0)],
                    true,
                    CrossAssetLgmEqPayoffMode::Composite,
                )
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        let mut bad_state = x0.clone();
        bad_state[cam.fx_var_state_idx(0).unwrap()] = TapeVar::from_f64(-1e-4);
        assert!(CamImpliedEqHestonSmile::try_new(&cam, 0, 0, 0.5, bad_state.clone()).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);
        let mut eq_smile_mut = eq_smile.clone();
        assert!(eq_smile_mut.move_state(0.5, bad_state).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

        let expected_comp_vol = (0.04 + 0.0225 + 2.0 * (-0.35) * 0.20 * 0.15_f64).sqrt();
        let v_at_t0 = eq_smile
            .implied_vol(
                &curves,
                0.5,
                TapeVar::from_f64(120.0),
                CrossAssetLgmEqPayoffMode::Composite,
            )
            .unwrap()
            .val();
        assert!(
            (v_at_t0 - expected_comp_vol).abs() < 1e-12,
            "Composite dt=0 vol mismatch: got={v_at_t0:.8}, expected={expected_comp_vol:.8}"
        );
        let v_near_t0 = eq_smile
            .implied_vol(
                &curves,
                0.5 + 1e-4,
                TapeVar::from_f64(120.0),
                CrossAssetLgmEqPayoffMode::Composite,
            )
            .unwrap()
            .val();
        assert!(
            (v_near_t0 - expected_comp_vol).abs() < 5e-3,
            "Composite dt->0 discontinuity: t0={v_at_t0:.6}, t0+1e-4={v_near_t0:.6}"
        );
    }

    // 11. CamHybridHestonCharFunc::ln_char_func_unit_forward respects arbitrary expiry,
    // smooth kappa <= 1e-8 for sigma_v^2 * tau >= 4*v0, and numeraire/bond overflow rejection:
    {
        let ir0 = IrLgm1fParametrization::from_lgm_constant(0.04, 0.01).unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.008).unwrap();
        let fx_h = FxHestonComponent::try_new(1.20, 0.03, 1.5, 0.035, 0.35).unwrap();
        let eng = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0, &ir1, &fx_h, 0.2, -0.2, 0.1, -0.45, 0.05, -0.05,
        )
        .unwrap();
        let cf = eng.hybrid_char_func(0.0, 2.0, 0.03).unwrap();
        let z = Complex::new(3.0, -0.5);
        let v_full = cf.ln_char_func_unit_forward(z, 2.0);
        let v_half = cf.ln_char_func_unit_forward(z, 1.0);
        assert!(
            (v_full.re - v_half.re).abs() > 0.05,
            "CamHybridHestonCharFunc ignored expiry argument: full={v_full:?}, half={v_half:?}"
        );

        let eval_small_k = |sv: f64| -> f64 {
            let fx = FxHestonComponent::try_new(1.20, 0.01, 1e-10, 0.01, sv).unwrap();
            AnalyticCcLgmFxHestonEngine::try_new(&ir0, &ir1, &fx, 0.2, -0.2, 0.1, -0.4, 0.05, -0.05)
                .unwrap()
                .with_cos_config(fast_cos)
                .price(&flat_curve(0.03), &flat_curve(0.01), 1.0, 1.20, true)
                .unwrap()
        };
        let p_k0 = eval_small_k(0.50);
        let h_k = 1e-4;
        let fd_k0 = (eval_small_k(0.50 + h_k) - eval_small_k(0.50 - h_k)) / (2.0 * h_k);
        let ir0_d1 = IrLgm1fParametrization::from_lgm_constant(
            Dual::<1>::from_value(0.04),
            Dual::from_value(0.01),
        )
        .unwrap();
        let ir1_d1 = IrLgm1fParametrization::from_lgm_constant(
            Dual::<1>::from_value(0.03),
            Dual::from_value(0.008),
        )
        .unwrap();
        let fx_d1 = FxHestonComponent::try_new(
            Dual::from_value(1.20),
            Dual::from_value(0.01),
            Dual::from_value(1e-10),
            Dual::from_value(0.01),
            Dual::<1>::variable(0.50, 0),
        )
        .unwrap();
        let p_k0_d1 = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0_d1,
            &ir1_d1,
            &fx_d1,
            Dual::from_value(0.2),
            Dual::from_value(-0.2),
            Dual::from_value(0.1),
            Dual::from_value(-0.4),
            Dual::from_value(0.05),
            Dual::from_value(-0.05),
        )
        .unwrap()
        .with_cos_config(fast_cos)
        .price(
            &flat_curve(Dual::from_value(0.03)),
            &flat_curve(Dual::from_value(0.01)),
            1.0,
            Dual::from_value(1.20),
            true,
        )
        .unwrap();
        assert!(p_k0.is_finite() && (p_k0_d1.d[0] - fd_k0).abs() < 1e-4);

        let cam_ov = CrossAssetHestonModel::try_ir_fx_heston(
            vec![ir0, ir1],
            vec![fx_h],
            CrossAssetHestonModel::<f64>::identity_correlation(4),
        )
        .unwrap();
        let mut huge_state = cam_ov.initial_state();
        huge_state[0] = 1e6;
        assert!(
            cam_ov
                .domestic_numeraire(&flat_curve(0.03), 1.0, &huge_state)
                .is_err()
        );
        assert!(
            cam_ov
                .discount_bond(0, &flat_curve(0.03), 1.0, 2.0, &huge_state)
                .is_err()
        );
    }
}

#[test]
fn alpha_zero_dual_ir_vol_tangents_multi_sv_sigma_zero_parity_and_boundary_guards() {
    use ql_models::CamHestonSmileQuoteKind;
    use ql_models::cross_asset_model::{CrossAssetModel, CrossAssetStepPropagator, FxBsComponent};

    let fast_cos = CertifiedCosConfig {
        eps_trunc: 1e-12,
        eps_series: 1e-12,
        moment_order: 8,
        smoothness_order_s: 12,
        max_terms: 4096,
    };

    // 1. Dual vs Dual2/FD IR-vol tangent at alpha = 0 with nonzero IR-FX / IR-EQ correlation:
    // 1a. AnalyticCcLgmFxHestonEngine (both LGM alpha = 0 and Hull-White sigma = 0)
    {
        let eval_fx = |a0: f64| -> f64 {
            let ir0 = IrLgm1fParametrization::from_lgm_constant(0.03, a0).unwrap();
            let ir1 = IrLgm1fParametrization::from_lgm_constant(0.02, 0.0).unwrap();
            let fx = FxHestonComponent::try_new(1.20, 0.03, 1.5, 0.03, 0.35).unwrap();
            AnalyticCcLgmFxHestonEngine::try_new(&ir0, &ir1, &fx, 0.0, -0.5, 0.0, -0.4, 0.35, 0.0)
                .unwrap()
                .with_cos_config(fast_cos)
                .price(&flat_curve(0.03), &flat_curve(0.01), 1.0, 1.22, true)
                .unwrap()
        };
        let eps = 1e-6;
        let fd_a0 = (eval_fx(eps) - eval_fx(0.0)) / eps;

        let ir0_d = IrLgm1fParametrization::from_lgm_constant(
            Dual::<1>::from_value(0.03),
            Dual::<1>::variable(0.0, 0),
        )
        .unwrap();
        let ir1_d = IrLgm1fParametrization::from_lgm_constant(
            Dual::<1>::from_value(0.02),
            Dual::from_value(0.0),
        )
        .unwrap();
        let fx_d = FxHestonComponent::try_new(
            Dual::from_value(1.20),
            Dual::from_value(0.03),
            Dual::from_value(1.5),
            Dual::from_value(0.03),
            Dual::from_value(0.35),
        )
        .unwrap();
        let p_d = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0_d,
            &ir1_d,
            &fx_d,
            Dual::from_value(0.0),
            Dual::from_value(-0.5),
            Dual::from_value(0.0),
            Dual::from_value(-0.4),
            Dual::from_value(0.35),
            Dual::from_value(0.0),
        )
        .unwrap()
        .with_cos_config(fast_cos)
        .price(
            &flat_curve(Dual::from_value(0.03)),
            &flat_curve(Dual::from_value(0.01)),
            1.0,
            Dual::from_value(1.22),
            true,
        )
        .unwrap();

        let ir0_d2 = IrLgm1fParametrization::from_lgm_constant(
            Dual2::<1>::from_value(0.03),
            Dual2::<1>::variable(0.0, 0),
        )
        .unwrap();
        let ir1_d2 = IrLgm1fParametrization::from_lgm_constant(
            Dual2::<1>::from_value(0.02),
            Dual2::from_value(0.0),
        )
        .unwrap();
        let fx_d2 = FxHestonComponent::try_new(
            Dual2::from_value(1.20),
            Dual2::from_value(0.03),
            Dual2::from_value(1.5),
            Dual2::from_value(0.03),
            Dual2::from_value(0.35),
        )
        .unwrap();
        let p_d2 = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0_d2,
            &ir1_d2,
            &fx_d2,
            Dual2::from_value(0.0),
            Dual2::from_value(-0.5),
            Dual2::from_value(0.0),
            Dual2::from_value(-0.4),
            Dual2::from_value(0.35),
            Dual2::from_value(0.0),
        )
        .unwrap()
        .with_cos_config(fast_cos)
        .price(
            &flat_curve(Dual2::from_value(0.03)),
            &flat_curve(Dual2::from_value(0.01)),
            1.0,
            Dual2::from_value(1.22),
            true,
        )
        .unwrap();

        assert!(
            p_d.d[0].abs() > 1e-2
                && (p_d.d[0] - p_d2.d1[0]).abs() < 1e-12
                && (p_d.d[0] - fd_a0).abs() < 5e-4,
            "FX Heston Dual alpha=0 tangent mismatch: dual={}, dual2={}, fd={fd_a0}",
            p_d.d[0],
            p_d2.d1[0]
        );

        // Also verify calibrate_cam_fx_heston_smile preserves Dual IR-vol sensitivity at alpha = 0.
        let true_fx = FxHestonComponent::try_new(1.20, 0.032, 1.5, 0.036, 0.35).unwrap();
        let ir0_z = IrLgm1fParametrization::from_lgm_constant(0.03, 0.0).unwrap();
        let ir1_z = IrLgm1fParametrization::from_lgm_constant(0.02, 0.0).unwrap();
        let dc_f = flat_curve(0.03);
        let fc_f = flat_curve(0.01);
        let true_eng = AnalyticCcLgmFxHestonEngine::try_new(
            &ir0_z, &ir1_z, &true_fx, 0.0, -0.5, 0.0, -0.45, 0.3, 0.0,
        )
        .unwrap()
        .with_cos_config(fast_cos);
        let strikes = [1.10, 1.20, 1.32];
        let mut quotes_f = Vec::new();
        for &t in &[0.5, 1.5] {
            for &k in &strikes {
                let px = true_eng.price(&dc_f, &fc_f, t, k, true).unwrap();
                quotes_f.push(CamHestonSmileQuote::price(t, k, true, px));
            }
        }
        let cal_cfg = CamHestonCalibrationConfig {
            calibrate_kappa: false,
            cos_config: fast_cos,
            ..Default::default()
        };
        let eval_cal_fx = |a0: f64| -> f64 {
            let ir0 = IrLgm1fParametrization::from_lgm_constant(0.03, a0).unwrap();
            let ir1 = IrLgm1fParametrization::from_lgm_constant(0.02, 0.0).unwrap();
            let init_fx = FxHestonComponent::try_new(1.20, 0.030, 1.5, 0.034, 0.32).unwrap();
            calibrate_cam_fx_heston_smile(
                &ir0, &ir1, &dc_f, &fc_f, &init_fx, 0.0, -0.5, 0.0, -0.40, 0.3, 0.0, &quotes_f,
                &cal_cfg,
            )
            .unwrap()
            .fx
            .v0()
        };
        let fd_cal_fx = (eval_cal_fx(1e-5) - eval_cal_fx(0.0)) / 1e-5;
        let quotes_d: Vec<CamHestonSmileQuote<Dual<1>>> = quotes_f
            .iter()
            .map(|q| match q.quote {
                CamHestonSmileQuoteKind::Price(p) => CamHestonSmileQuote::price(
                    q.expiry,
                    Dual::from_value(q.strike),
                    q.is_call,
                    Dual::from_value(p),
                ),
                _ => unreachable!(),
            })
            .collect();
        let cal_fx_d = calibrate_cam_fx_heston_smile(
            &ir0_d,
            &ir1_d,
            &flat_curve(Dual::from_value(0.03)),
            &flat_curve(Dual::from_value(0.01)),
            &FxHestonComponent::try_new(
                Dual::from_value(1.20),
                Dual::from_value(0.030),
                Dual::from_value(1.5),
                Dual::from_value(0.034),
                Dual::from_value(0.32),
            )
            .unwrap(),
            Dual::from_value(0.0),
            Dual::from_value(-0.5),
            Dual::from_value(0.0),
            Dual::from_value(-0.40),
            Dual::from_value(0.3),
            Dual::from_value(0.0),
            &quotes_d,
            &cal_cfg,
        )
        .unwrap();
        assert!(
            cal_fx_d.fx.v0().d[0].abs() > 1e-2 && (cal_fx_d.fx.v0().d[0] - fd_cal_fx).abs() < 1e-3,
            "FX Heston calibration Dual alpha=0 tangent mismatch: dual={}, fd={fd_cal_fx}",
            cal_fx_d.fx.v0().d[0]
        );
    }

    // 1b. AnalyticCrossAssetLgmEqHestonEngine Native + calibrate_cam_eq_heston_smile at alpha = 0:
    {
        let build_eq_cam = |a0: f64| {
            let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.03, a0).unwrap();
            let eq = EqHestonComponent::try_new(0, 100.0, 0.01, 0.04, 1.5, 0.04, 0.35).unwrap();
            let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(3);
            CrossAssetHestonModel::set_corr(&mut corr, 0, 1, -0.5);
            CrossAssetHestonModel::set_corr(&mut corr, 0, 2, 0.3);
            CrossAssetHestonModel::set_corr(&mut corr, 1, 2, -0.45);
            CrossAssetHestonModel::try_new(
                vec![ir0],
                Vec::new(),
                vec![CamEqComponent::Heston(eq)],
                corr,
            )
            .unwrap()
        };
        let eval_eq = |a0: f64| -> f64 {
            let cam = build_eq_cam(a0);
            let dc = flat_curve(0.03);
            let curves = [&dc];
            AnalyticCrossAssetLgmEqHestonEngine::try_native(&cam, 0)
                .unwrap()
                .with_cos_config(fast_cos)
                .price(&curves, 1.0, 105.0, true, CrossAssetLgmEqPayoffMode::Native)
                .unwrap()
        };
        let fd_eq = (eval_eq(1e-6) - eval_eq(0.0)) / 1e-6;

        let ir0_d = IrLgm1fParametrization::from_hull_white_constant(
            Dual::<1>::from_value(0.03),
            Dual::<1>::variable(0.0, 0),
        )
        .unwrap();
        let eq_d = EqHestonComponent::try_new(
            0,
            Dual::from_value(100.0),
            Dual::from_value(0.01),
            Dual::from_value(0.04),
            Dual::from_value(1.5),
            Dual::from_value(0.04),
            Dual::from_value(0.35),
        )
        .unwrap();
        let mut corr_d = CrossAssetHestonModel::<Dual<1>>::identity_correlation(3);
        CrossAssetHestonModel::set_corr(&mut corr_d, 0, 1, Dual::from_value(-0.5));
        CrossAssetHestonModel::set_corr(&mut corr_d, 0, 2, Dual::from_value(0.3));
        CrossAssetHestonModel::set_corr(&mut corr_d, 1, 2, Dual::from_value(-0.45));
        let cam_d = CrossAssetHestonModel::try_new(
            vec![ir0_d],
            Vec::new(),
            vec![CamEqComponent::Heston(eq_d)],
            corr_d,
        )
        .unwrap();
        let dc_d = flat_curve(Dual::from_value(0.03));
        let curves_d = [&dc_d];
        let p_eq_d = AnalyticCrossAssetLgmEqHestonEngine::try_native(&cam_d, 0)
            .unwrap()
            .with_cos_config(fast_cos)
            .price(
                &curves_d,
                1.0,
                Dual::from_value(105.0),
                true,
                CrossAssetLgmEqPayoffMode::Native,
            )
            .unwrap();
        assert!(
            p_eq_d.d[0].abs() > 1.0 && (p_eq_d.d[0] - fd_eq).abs() < 1e-2,
            "EQ Heston Native Dual hw_sigma=0 tangent mismatch: dual={}, fd={fd_eq}",
            p_eq_d.d[0]
        );

        // Also verify calibrate_cam_eq_heston_smile preserves Dual IR-vol sensitivity at hw_sigma = 0.
        let cam_eq_true = build_eq_cam(0.0);
        let dc_eq_f = flat_curve(0.03);
        let curves_eq_f = [&dc_eq_f];
        let eq_eng_true = AnalyticCrossAssetLgmEqHestonEngine::try_native(&cam_eq_true, 0)
            .unwrap()
            .with_cos_config(fast_cos);
        let mut eq_quotes_f = Vec::new();
        for &t in &[0.5, 1.5] {
            for &k in &[90.0, 100.0, 112.0] {
                let px = eq_eng_true
                    .price(&curves_eq_f, t, k, true, CrossAssetLgmEqPayoffMode::Native)
                    .unwrap();
                eq_quotes_f.push(CamHestonSmileQuote::price(t, k, true, px));
            }
        }
        let cal_cfg = CamHestonCalibrationConfig {
            calibrate_kappa: false,
            cos_config: fast_cos,
            ..Default::default()
        };
        let eval_cal_eq = |a0: f64| -> f64 {
            let ir0 = IrLgm1fParametrization::from_hull_white_constant(0.03, a0).unwrap();
            let eq = EqHestonComponent::try_new(0, 100.0, 0.01, 0.038, 1.5, 0.038, 0.32).unwrap();
            let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(3);
            CrossAssetHestonModel::set_corr(&mut corr, 0, 1, -0.5);
            CrossAssetHestonModel::set_corr(&mut corr, 0, 2, 0.3);
            CrossAssetHestonModel::set_corr(&mut corr, 1, 2, -0.40);
            let cam = CrossAssetHestonModel::try_new(
                vec![ir0],
                Vec::new(),
                vec![CamEqComponent::Heston(eq)],
                corr,
            )
            .unwrap();
            calibrate_cam_eq_heston_smile(
                &cam,
                0,
                0,
                &curves_eq_f,
                CrossAssetLgmEqPayoffMode::Native,
                &eq_quotes_f,
                &cal_cfg,
            )
            .unwrap()
            .eq
            .v0()
        };
        let fd_cal_eq = (eval_cal_eq(1e-5) - eval_cal_eq(0.0)) / 1e-5;
        let eq_quotes_d: Vec<CamHestonSmileQuote<Dual<1>>> = eq_quotes_f
            .iter()
            .map(|q| match q.quote {
                CamHestonSmileQuoteKind::Price(p) => CamHestonSmileQuote::price(
                    q.expiry,
                    Dual::from_value(q.strike),
                    q.is_call,
                    Dual::from_value(p),
                ),
                _ => unreachable!(),
            })
            .collect();
        let cal_eq_d = calibrate_cam_eq_heston_smile(
            &cam_d,
            0,
            0,
            &curves_d,
            CrossAssetLgmEqPayoffMode::Native,
            &eq_quotes_d,
            &cal_cfg,
        )
        .unwrap();
        assert!(
            cal_eq_d.eq.v0().d[0].abs() > 1e-2 && (cal_eq_d.eq.v0().d[0] - fd_cal_eq).abs() < 1e-3,
            "EQ Heston calibration Dual hw_sigma=0 tangent mismatch: dual={}, fd={fd_cal_eq}",
            cal_eq_d.eq.v0().d[0]
        );
    }

    // 2. Multi-SV Composite at sigma_v = 0 with v0 != theta: exact Dual/f64 primal
    //    invariance and smooth forward FD in both sigma_v_eq and sigma_v_fx.
    {
        let build_multi_sv = |sv_eq: f64, sv_fx: f64| {
            let ir0 = IrLgm1fParametrization::from_lgm_constant(0.03, 0.008).unwrap();
            let ir1 = IrLgm1fParametrization::from_lgm_constant(0.02, 0.007).unwrap();
            let fx = FxHestonComponent::try_new(1.20, 0.04, 1.5, 0.015, sv_fx).unwrap();
            let eq = EqHestonComponent::try_new(1, 100.0, 0.01, 0.09, 2.0, 0.03, sv_eq).unwrap();
            let mut corr = CrossAssetHestonModel::<f64>::identity_correlation(6);
            CrossAssetHestonModel::set_corr(&mut corr, 2, 3, -0.4);
            CrossAssetHestonModel::set_corr(&mut corr, 2, 4, -0.3);
            CrossAssetHestonModel::set_corr(&mut corr, 4, 5, -0.5);
            CrossAssetHestonModel::try_new(
                vec![ir0, ir1],
                vec![CamFxComponent::Heston(fx)],
                vec![CamEqComponent::Heston(eq)],
                corr,
            )
            .unwrap()
        };
        let eval_comp = |sv_eq: f64, sv_fx: f64| -> f64 {
            let cam = build_multi_sv(sv_eq, sv_fx);
            let dc = flat_curve(0.03);
            let fc = flat_curve(0.01);
            let curves = [&dc, &fc];
            AnalyticCrossAssetLgmEqHestonEngine::try_new(&cam, 0, 0)
                .unwrap()
                .with_cos_config(fast_cos)
                .price(
                    &curves,
                    1.0,
                    125.0,
                    true,
                    CrossAssetLgmEqPayoffMode::Composite,
                )
                .unwrap()
        };
        let p0 = eval_comp(0.0, 0.0);
        let eps = 1e-5;
        let fd_eq = (eval_comp(eps, 0.0) - p0) / eps;
        let fd_fx = (eval_comp(0.0, eps) - p0) / eps;

        let ir0_d = IrLgm1fParametrization::from_lgm_constant(
            Dual::<2>::from_value(0.03),
            Dual::from_value(0.008),
        )
        .unwrap();
        let ir1_d = IrLgm1fParametrization::from_lgm_constant(
            Dual::<2>::from_value(0.02),
            Dual::from_value(0.007),
        )
        .unwrap();
        let fx_d = FxHestonComponent::try_new(
            Dual::from_value(1.20),
            Dual::from_value(0.04),
            Dual::from_value(1.5),
            Dual::from_value(0.015),
            Dual::<2>::variable(0.0, 1),
        )
        .unwrap();
        let eq_d = EqHestonComponent::try_new(
            1,
            Dual::from_value(100.0),
            Dual::from_value(0.01),
            Dual::from_value(0.09),
            Dual::from_value(2.0),
            Dual::from_value(0.03),
            Dual::<2>::variable(0.0, 0),
        )
        .unwrap();
        let mut corr_d = CrossAssetHestonModel::<Dual<2>>::identity_correlation(6);
        CrossAssetHestonModel::set_corr(&mut corr_d, 2, 3, Dual::from_value(-0.4));
        CrossAssetHestonModel::set_corr(&mut corr_d, 2, 4, Dual::from_value(-0.3));
        CrossAssetHestonModel::set_corr(&mut corr_d, 4, 5, Dual::from_value(-0.5));
        let cam_d = CrossAssetHestonModel::try_new(
            vec![ir0_d, ir1_d],
            vec![CamFxComponent::Heston(fx_d)],
            vec![CamEqComponent::Heston(eq_d)],
            corr_d,
        )
        .unwrap();
        let dc_d = flat_curve(Dual::from_value(0.03));
        let fc_d = flat_curve(Dual::from_value(0.01));
        let curves_d = [&dc_d, &fc_d];
        let p_d = AnalyticCrossAssetLgmEqHestonEngine::try_new(&cam_d, 0, 0)
            .unwrap()
            .with_cos_config(fast_cos)
            .price(
                &curves_d,
                1.0,
                Dual::from_value(125.0),
                true,
                CrossAssetLgmEqPayoffMode::Composite,
            )
            .unwrap();
        assert!(
            (p_d.val() - p0).abs() < 1e-12,
            "Multi-SV Composite primal mismatch at sigma_v=0: dual={}, f64={p0}",
            p_d.val()
        );
        assert!(
            (p_d.d[0] - fd_eq).abs() < 5e-3 && (p_d.d[1] - fd_fx).abs() < 5e-3,
            "Multi-SV Composite sigma_v=0 FD mismatch: ad=({}, {}), fd=({fd_eq}, {fd_fx})",
            p_d.d[0],
            p_d.d[1]
        );
    }

    // 3. Finiteness checks in propagators + smile implied_vol_strip dt <= 1e-14 validation:
    {
        let _guard = TapeScope::guard();
        let ir0 = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.0),
        )
        .unwrap();
        let ir1 = IrLgm1fParametrization::from_lgm_constant(
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(0.0),
        )
        .unwrap();
        let fx_bs =
            FxBsComponent::constant(TapeVar::from_f64(1.2), TapeVar::from_f64(0.15)).unwrap();
        let cam_bs = CrossAssetModel::try_ir_fx(
            vec![ir0.clone(), ir1.clone()],
            vec![fx_bs],
            CrossAssetModel::<TapeVar>::identity_correlation(3),
        )
        .unwrap();
        let dc = flat_curve(TapeVar::from_f64(0.03));
        let fc = flat_curve(TapeVar::from_f64(0.01));
        let curves = [&dc, &fc];
        let prop_bs = CrossAssetStepPropagator::new(&cam_bs, &curves, &[0.0, 0.5]).unwrap();
        let snap = TapeScope::with_active(|t| t.len());
        let bad_draws = vec![
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(f64::NAN),
            TapeVar::from_f64(0.0),
        ];
        assert!(
            prop_bs
                .propagate_path(std::slice::from_ref(&bad_draws))
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap);
        assert!(prop_bs.propagate_terminal(&bad_draws).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), snap);

        // Rank-deficient CrossAssetHestonStep::try_advance must reject NaN in trailing draws > active_rank.
        let fx_h = FxHestonComponent::try_new(
            TapeVar::from_f64(1.2),
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(1.5),
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(0.3),
        )
        .unwrap();
        let eq_h = EqHestonComponent::try_new(
            1,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(1.5),
            TapeVar::from_f64(0.04),
            TapeVar::from_f64(0.3),
        )
        .unwrap();
        let cam_h = CrossAssetHestonModel::try_new(
            vec![ir0, ir1],
            vec![CamFxComponent::Heston(fx_h)],
            vec![CamEqComponent::Heston(eq_h)],
            CrossAssetHestonModel::<TapeVar>::identity_correlation(6),
        )
        .unwrap();
        let prop_h = CrossAssetHestonPropagator::try_new(&cam_h, &curves, &[0.0, 0.5]).unwrap();
        let step0 = prop_h.step(0);
        assert!(step0.active_rank < prop_h.gauss_dim());
        let mut h_draws = vec![TapeVar::from_f64(0.0); prop_h.gauss_dim()];
        *h_draws.last_mut().unwrap() = TapeVar::from_f64(f64::NAN);
        let mut next_h = vec![TapeVar::from_f64(0.0); cam_h.state_dim()];
        let snap2 = TapeScope::with_active(|t| t.len());
        assert!(
            step0
                .try_advance(&cam_h.initial_state(), &h_draws, &mut next_h)
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap2);

        // Smile implied_vol_strip validates curves & horizon DFs even when maturity == horizon.
        let x0 = cam_h.initial_state();
        let fx_smile = CamImpliedFxHestonSmile::try_from_state(&cam_h, 0, 0.5, &x0).unwrap();
        let eq_smile = CamImpliedEqHestonSmile::try_new(&cam_h, 0, 0, 0.5, x0).unwrap();
        let bad_curve = flat_curve(TapeVar::from_f64(f64::NAN));
        let snap3 = TapeScope::with_active(|t| t.len());
        assert!(
            fx_smile
                .implied_vol_strip(&bad_curve, &fc, 0.5, &[TapeVar::from_f64(1.2)])
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap3);
        let one_curve = [&dc];
        assert!(
            eq_smile
                .implied_vol_strip(
                    &one_curve,
                    0.5,
                    &[TapeVar::from_f64(100.0)],
                    CrossAssetLgmEqPayoffMode::Native,
                )
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap3);
        let bad_curves = [&dc, &bad_curve];
        assert!(
            eq_smile
                .implied_vol_strip(
                    &bad_curves,
                    0.5,
                    &[TapeVar::from_f64(100.0)],
                    CrossAssetLgmEqPayoffMode::Composite,
                )
                .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), snap3);
    }
}

#[test]
fn heston_redundant_scale_knots_preserve_one_step_log_spot_and_scale_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    let curve = flat_curve(c(0.));
    // With deterministic variance and zero correlation the conditional
    // log return is w z − w²/2, where w = η sqrt(v0 T).
    for (eta, v0) in [(1e-200, 0.04_f64), (1e160, 1e-300), (0.5, 0.04)] {
        let scale = D::variable(1., 0) * eta;
        let width = scale * v0.sqrt();
        let expected = width * (c(1.) - width * 0.5);
        for (knots, vols) in [(vec![], vec![scale]), (vec![0.5], vec![scale, scale])] {
            let fx = FxHestonComponent::try_with_vol_scale(
                c(1.),
                c(v0),
                c(1.),
                c(v0),
                c(0.),
                knots,
                vols,
            )
            .unwrap();
            let model = CrossAssetHestonModel::try_ir_fx_heston(
                vec![ir.clone(), ir.clone()],
                vec![fx],
                CrossAssetHestonModel::identity_correlation(4),
            )
            .unwrap();
            let propagator =
                CrossAssetHestonPropagator::try_new(&model, &[&curve, &curve], &[0., 1.]).unwrap();
            let state = propagator
                .propagate_terminal(&vec![c(1.); propagator.gauss_dim()])
                .unwrap();
            let got = state[model.fx_spot_state_idx(0)];
            let error = (got - expected) / expected.val;
            assert!(
                error.val.abs() < 1e-12
                    && error.d1[0].abs() < 1e-12
                    && error.d2[0][0].abs() < 1e-12,
                "{eta:e} {v0:e} {got:?} {expected:?}"
            );
        }
    }
}

#[test]
fn nested_heston_fit_reproduces_its_own_surface_through_third_order() {
    type J = ql_ad::Jet1<Dual2<1>>;
    let c = J::from_f64;
    let ir = IrLgm1fParametrization::from_lgm_constant(c(0.), c(0.)).unwrap();
    let v0 = J::variable(Dual2::variable(0.024, 0));
    // Move the discount factor, strike and variance together.
    let rate = v0 - c(0.024);
    let flat = flat_curve(rate);
    let fx = FxHestonComponent::try_new(c(1.2), v0, c(1.9), c(0.03), c(0.36)).unwrap();
    let cfg = CamHestonCalibrationConfig {
        calibrate_kappa: false,
        cos_config: CertifiedCosConfig {
            eps_trunc: 1e-9,
            eps_series: 1e-9,
            moment_order: 6,
            smoothness_order_s: 8,
            max_terms: 512,
        },
        ..Default::default()
    };
    let rho = c(-0.48);
    let z = c(0.);
    let eng = AnalyticCcLgmFxHestonEngine::try_new(&ir, &ir, &fx, z, z, z, rho, z, z)
        .unwrap()
        .with_cos_config(cfg.cos_config);
    let mut quotes = vec![];
    for expiry in [0.5, 2.] {
        for m in [0.65, 0.88, 0.96, 1.04, 1.13, 1.5] {
            let k = c(1.2 * m) * rate.exp();
            let call = m >= 1.;
            let px = eng.price(&flat, &flat, expiry, k, call).unwrap();
            quotes.push(CamHestonSmileQuote::price(expiry, k, call, px));
        }
    }
    // A genuine put premium smaller than one ulp of the call's intrinsic.
    let wing = eng.price(&flat, &flat, 0.5, c(0.012), false).unwrap();
    quotes.push(CamHestonSmileQuote::price(0.5, c(0.012), false, wing));
    let out = calibrate_cam_fx_heston_smile(
        &ir, &ir, &flat, &flat, &fx, z, z, z, rho, z, z, &quotes, &cfg,
    )
    .unwrap();
    let fitted = out.model_prices.last().unwrap().val();
    assert!(
        wing.val() > 0. && (fitted / wing.val() - 1.).abs() < 1e-9,
        "{fitted} {wing}"
    );
    for (got, expected) in [
        (out.fx.v0(), v0),
        (out.fx.theta(), fx.theta()),
        (out.fx.sigma_v(), fx.sigma_v()),
        (out.rho_fx_var, rho),
    ] {
        assert!((got.val() - expected.val()).abs() < 1e-12);
        assert!((got.dv.val - expected.dv.val).abs() < 1e-10);
        assert!(
            got.dv.d1[0].abs() < 1e-8 && got.dv.d2[0][0].abs() < 1e-6,
            "{got:?}"
        );
    }
}

fn native_equity_model<T: Real>(
    spot: T,
    variance: T,
    sigma: T,
    rho: T,
) -> CrossAssetHestonModel<T> {
    let ir = IrLgm1fParametrization::from_lgm_constant(T::zero(), T::zero()).unwrap();
    let eq = EqHestonComponent::try_new(0, spot, T::zero(), variance, T::one(), variance, sigma)
        .unwrap();
    let mut corr = CrossAssetHestonModel::identity_correlation(3);
    CrossAssetHestonModel::set_corr(&mut corr, 1, 2, rho);
    CrossAssetHestonModel::try_ir_fx_eq_heston(vec![ir], vec![], vec![eq], corr).unwrap()
}

#[test]
fn heston_wings_match_independent_premiums_and_invert_the_otm_leg() {
    let curve = flat_curve(0.);
    let m = native_equity_model(100., 0.04, 0.3, -0.65);
    let engine = AnalyticCrossAssetLgmEqHestonEngine::try_native(&m, 0).unwrap();
    let smile = CamImpliedEqHestonSmile::try_native(&m, 0, 0., m.initial_state()).unwrap();
    let mode = CrossAssetLgmEqPayoffMode::Native;
    // 55-digit Fourier inversion of the constant Heston law, with a different
    // damping parameter and independently scaled integration panels.
    for (expiry, k, premium) in [
        (1., 10., 2.011608265521566e-7),
        (1., 1., 9.175546201857765e-16),
        (1., 500., 8.440871143742556e-14),
        (1., 1000., 8.147902181452147e-21),
        (1., 1e10, 9.894995061297572e-195),
        (0.1, 200., 1.114235935827583e-32),
        (0.01, 150., 3.710343426132395e-129),
    ] {
        let call = k > 100.;
        let otm = engine.valuation(&[&curve], expiry, k, call, mode).unwrap();
        assert!(
            (otm.price / premium - 1.).abs() < 1e-9,
            "{expiry} {k} {otm:?}"
        );
        let itm = engine.valuation(&[&curve], expiry, k, !call, mode).unwrap();
        let vol = smile.implied_vol(&[&curve], expiry, k, mode).unwrap();
        assert_eq!(otm.implied_vol, vol);
        assert_eq!(itm.implied_vol, vol);
        assert_eq!(itm.price, otm.price + (100. - k).abs());
        let price = ql_vol::black76_price(100., k, vol, expiry, 1., call);
        assert!(
            (price / premium - 1.).abs() < 1e-8,
            "{expiry} {k} {price} {vol}"
        );
    }
}

#[test]
fn heston_wings_preserve_greeks_and_restore_tape_on_unidentified_vol() {
    type D = Dual2<1>;
    let c = D::from_f64;
    let m = native_equity_model(D::variable(100., 0), c(0.04), c(0.3), c(-0.65));
    let engine = AnalyticCrossAssetLgmEqHestonEngine::try_native(&m, 0).unwrap();
    let curve = flat_curve(c(0.));
    // The independent inversion weights are iz/F and iz(iz−1)/F².
    for (k, delta, gamma) in [
        (10., -1.4341565936062183e-8, 1.160813848838716e-9),
        (500., 2.0264404043339327e-14, 4.653548927120584e-15),
    ] {
        let p = engine
            .price(
                &[&curve],
                1.,
                c(k),
                k > 100.,
                CrossAssetLgmEqPayoffMode::Native,
            )
            .unwrap();
        assert!(
            (p.d1[0] / delta - 1.).abs() < 1e-9 && (p.d2[0][0] / gamma - 1.).abs() < 1e-9,
            "{p:?}"
        );
    }
    let _guard = TapeScope::guard();
    let spot = TapeScope::with_active(|t| t.input(100.));
    let c = TapeVar::from_f64;
    let m = native_equity_model(spot, c(0.04), c(0.3), c(-0.65));
    let engine = AnalyticCrossAssetLgmEqHestonEngine::try_native(&m, 0).unwrap();
    let curve = flat_curve(c(0.));
    let mode = CrossAssetLgmEqPayoffMode::Native;
    let p = engine.price(&[&curve], 1., c(10.), false, mode).unwrap();
    let snap = TapeScope::with_active(|t| t.len());
    let v = engine.valuation(&[&curve], 0.01, c(1e10), true, mode);
    assert!(
        matches!(v, Err(CrossAssetError::CalibrationFailed { .. })),
        "{v:?}"
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    let delta = TapeScope::gradient_from(p).gradient(spot);
    assert!((delta / -1.4341565936062183e-8 - 1.).abs() < 1e-9);
}

#[test]
fn heston_wings_keep_parity_convexity_and_checked_cos_requests() {
    let curve = flat_curve(0.);
    let m = native_equity_model(100., 0.04, 0.3, -0.65);
    let engine = AnalyticCrossAssetLgmEqHestonEngine::try_native(&m, 0).unwrap();
    let mode = CrossAssetLgmEqPayoffMode::Native;
    // Include both joins between the ordinary grid and the damped wing.
    let strikes = [
        -4., -2., -0.5001, -0.5, -0.4999, -0.1, 0., 0.1, 0.4999, 0.5, 0.5001, 1., 2.,
    ]
    .map(|x: f64| 100. * x.exp());
    let calls = engine
        .price_strip(&[&curve], 1., &strikes, true, mode)
        .unwrap();
    let puts = engine
        .price_strip(&[&curve], 1., &strikes, false, mode)
        .unwrap();
    for (i, &k) in strikes.iter().enumerate() {
        assert!((calls[i] - puts[i] - (100. - k)).abs() < 2e-13);
        assert!(calls[i] >= 0. && puts[i] >= 0.);
    }
    for (prices, lower) in [(&calls, -1.), (&puts, 0.)] {
        let mut previous = lower;
        for (pair, ks) in prices.windows(2).zip(strikes.windows(2)) {
            let slope = (pair[1] - pair[0]) / (ks[1] - ks[0]);
            assert!(
                slope >= previous - 1e-10 && slope <= lower + 1. + 1e-10,
                "{ks:?} {previous} {slope}"
            );
            previous = slope;
        }
    }
    for max_terms in [1, 2] {
        let engine = AnalyticCrossAssetLgmEqHestonEngine::try_native(&m, 0)
            .unwrap()
            .with_cos_config(CertifiedCosConfig {
                max_terms,
                ..Default::default()
            });
        assert!(
            engine
                .price_strip_certified_cos(&[&curve], 1., &[10.], false, mode)
                .is_err()
        );
        assert_eq!(
            engine.price(&[&curve], 1., 10., false, mode).is_ok(),
            max_terms == 2
        );
    }
}

#[test]
fn heston_wings_preserve_rapid_and_slow_variance_limits() {
    let curve = flat_curve(0.);
    let mode = CrossAssetLgmEqPayoffMode::Native;
    // Independent 52-digit Lewis contour through -i/2.
    for (v, sigma, rho, expiry, k, expected) in [
        (0.04, 1.5, 0.99, 20., 2., 0.310197944737504),
        (0.04, 1.5, 1., 20., 2., 0.31319334500319324),
        (0.04, 1.5, -1., 1., 1., 0.03615180727694785),
        (1., 0.3, -0.65, 5., 250., 0.015306764426956162),
        (0., 0.3, -0.65, 1., 1., 0.),
        (
            0.04,
            0.3,
            -0.65,
            1e-16,
            1.,
            0.2e-8 / (2. * std::f64::consts::PI).sqrt(),
        ),
    ] {
        let m = native_equity_model(1., v, sigma, rho);
        let engine = AnalyticCrossAssetLgmEqHestonEngine::try_native(&m, 0).unwrap();
        let p = engine.price(&[&curve], expiry, k, true, mode).unwrap();
        assert!(
            (p - expected).abs() <= 2e-10 * expected,
            "{v} {sigma} {rho} {expiry} {k} {p}"
        );
    }
    // With v0=0 and deterministic variance, V(T)/T ~ kappa*theta*T/2.
    let ir = IrLgm1fParametrization::from_lgm_constant(0., 0.).unwrap();
    let fx = FxHestonComponent::try_new(1., 0., 1., 0.04, 0.).unwrap();
    let eq = EqHestonComponent::try_new(0, 1., 0., 0., 1., 0.04, 0.).unwrap();
    let m = CrossAssetHestonModel::try_ir_fx_eq_heston(
        vec![ir.clone(), ir],
        vec![CamFxComponent::Heston(fx)],
        vec![eq],
        CrossAssetHestonModel::identity_correlation(6),
    )
    .unwrap();
    let fx = CamImpliedFxHestonSmile::try_from_state(&m, 0, 0., &m.initial_state()).unwrap();
    let eq = CamImpliedEqHestonSmile::try_native(&m, 0, 0., m.initial_state()).unwrap();
    for vol in [
        fx.implied_vol(&curve, &curve, 1e-16, 1.).unwrap(),
        eq.implied_vol(&[&curve, &curve], 1e-16, 1., mode).unwrap(),
    ] {
        assert!((vol / 2e-18_f64.sqrt() - 1.).abs() < 1e-13, "{vol:e}");
    }
}

#[test]
fn heston_wings_and_central_smile_share_frequencies_in_both_orders() {
    let _guard = TapeScope::guard();
    let variance = TapeScope::with_active(|t| t.input(0.04));
    let c = TapeVar::from_f64;
    let m = native_equity_model(c(1.), variance, c(0.3), c(-0.65));
    let curve = flat_curve(c(0.));
    let mode = CrossAssetLgmEqPayoffMode::Native;
    // Force Lewis, then allow the certified grid. Either way a call and a
    // put share the expensive transform. Only the payoff is strike-specific.
    for max_terms in [2, 4096] {
        let config = CertifiedCosConfig {
            eps_trunc: 1e-6,
            eps_series: 1e-6,
            max_terms,
            ..Default::default()
        };
        let smile = CamImpliedEqHestonSmile::try_native(&m, 0, 0., m.initial_state())
            .unwrap()
            .with_cos_config(config);
        let eval = |ks: &[TapeVar]| {
            let before = TapeScope::with_active(|t| t.len());
            let vols = smile.implied_vol_strip(&[&curve], 1., ks, mode).unwrap();
            let nodes = TapeScope::with_active(|t| t.len()) - before;
            let values: Vec<_> = vols
                .into_iter()
                .map(|vol| (vol.val(), TapeScope::gradient_from(vol).gradient(variance)))
                .collect();
            (values, nodes)
        };
        let (put, np) = eval(&[c(0.8)]);
        let (call, nc) = eval(&[c(1.2)]);
        let (mixed, nm) = eval(&[c(0.8), c(1.2)]);
        assert!(4 * nm < 3 * (np + nc), "mixed {nm} separate {np} + {nc}");
        for ((iv, dv), single) in mixed.iter().zip([put, call]) {
            assert!((iv - single[0].0).abs() < 2e-7 && (dv - single[0].1).abs() < 1e-5);
        }
        let (mut reversed, _) = eval(&[c(1.2), c(0.8)]);
        reversed.reverse();
        assert_eq!(mixed, reversed);
    }
}

#[test]
fn heston_wings_resolve_the_cir_atom_and_density_near_support() {
    type D = Dual2<1>;
    let c = D::from_f64;
    let z = c(0.);
    let flat = flat_curve(z);
    let ir = IrLgm1fParametrization::from_lgm_constant(z, z).unwrap();
    // At rho=1 and sigma=2*kappa, log(S_T/F)=(V_T-v0-kappa*theta*T)/sigma.
    // The reference put and delta use the CIR Poisson-gamma mixture under
    // the two numeraires. Gamma uses its density at the exercise boundary.
    for (theta, k, pv, delta, gamma) in [
        (0., 95., 0., 0., 0.),
        (0.04, 100. * (-0.14_f64).exp(), 0., 0., 0.),
        (
            0.,
            97.,
            0.9177843637668949,
            -0.9573943951176202,
            3.727615680977294e-5,
        ),
        (
            0.04,
            86.93591047570412,
            4.915485749422708e-5,
            -0.5112105230397635,
            204.4843130346857,
        ),
    ] {
        let fx = FxHestonComponent::try_new(D::variable(100., 0), c(0.04), c(0.5), c(theta), c(1.))
            .unwrap();
        let e = AnalyticCcLgmFxHestonEngine::try_new(&ir, &ir, &fx, z, z, z, c(1.), z, z).unwrap();
        let p = e.price(&flat, &flat, 5., c(k), false).unwrap();
        assert!(
            (p.val - pv).abs() < 2e-11
                && (p.d1[0] - delta).abs() < 2e-9
                && (p.d2[0][0] - gamma).abs() < 2e-9 * (1. + gamma),
            "{k} {p:?}"
        );
    }

    // At sigma=0.5 the lower support is exp(-0.28) in forward units.
    // A finite negative moment bounds this just-inside premium below exp(-10000).
    let fx =
        FxHestonComponent::try_new(D::variable(100., 0), c(0.04), c(0.5), c(0.04), c(0.5)).unwrap();
    let e = AnalyticCcLgmFxHestonEngine::try_new(&ir, &ir, &fx, z, z, z, c(1.), z, z).unwrap();
    let k = 100. * (-0.28_f64).exp() * (1. + 1e-6);
    let p = e.price(&flat, &flat, 5., c(k), false).unwrap();
    assert_eq!((p.val, p.d1[0], p.d2[0][0]), (0., 0., 0.));
}

#[test]
fn heston_characteristic_function_rescales_deterministic_variance_on_the_requested_clock() {
    type D = Dual2<1>;
    let c = D::from_f64;
    let z = c(0.);
    let ir = IrLgm1fParametrization::from_lgm_constant(z, z).unwrap();
    for (first, last) in [(1., 1.), (1.5, 0.75)] {
        let fx = FxHestonComponent::try_with_vol_scale(
            c(1.),
            c(0.09),
            c(1.),
            c(0.01),
            z,
            vec![0.5],
            vec![c(first), c(last)],
        )
        .unwrap();
        let e = AnalyticCcLgmFxHestonEngine::try_new(&ir, &ir, &fx, z, z, z, z, z, z).unwrap();
        let cf = e.hybrid_char_func(0., 1., fx.v0()).unwrap();
        let area = |t: D| t * 0.01 - (-t).exp_m1() * 0.08;
        for expiry in [D::variable(1., 0), D::variable(2., 0)] {
            let expected =
                area(expiry * 0.5) * (first * first - last * last) + area(expiry) * (last * last);
            for got in [
                cf.gaussian_total_variance(expiry).unwrap(),
                cf.log_return_cumulants_8(expiry)[1],
                cf.ln_char_func_unit_forward(Complex::one(), expiry).re * (-2.),
            ] {
                let err = got - expected;
                assert!(
                    err.val.abs() < 1e-13 && err.d1[0].abs() < 1e-13 && err.d2[0][0].abs() < 1e-13,
                    "{got:?} {expected:?}"
                );
            }
        }
    }
}
