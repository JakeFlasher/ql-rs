use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_math::PhiloxRng;
use ql_models::{
    Complex, QrhMatrixRiccatiModel, QrhMatrixRiccatiSpec, try_price_qrh_matrix_riccati_spx,
    try_price_qrh_matrix_riccati_vix,
};
use ql_vol::black_scholes_price;

#[test]
fn qrh_matrix_riccati_martingale_and_bs_collapse_and_parity_and_skews() {
    // 1. Stiff multi-factor rough-kernel lift (H = 0.1, n = 4, gamma_max >> 1).
    let stiff_spec = QrhMatrixRiccatiSpec::with_rough_lift(
        0.45, 0.12, 0.004, 1.4, 0.0, 0.70, -1.0, 0.10, 4, 4.5,
    )
    .unwrap();
    let stiff_model = QrhMatrixRiccatiModel::try_new(&stiff_spec).unwrap();
    for &expiry in &[0.08, 0.25, 0.5, 1.0, 2.0] {
        let ln_m = stiff_model
            .try_ln_char_func(Complex::new(0.0, -1.0), expiry)
            .unwrap();
        let err_m = (ln_m.exp() - Complex::one()).abs();
        assert!(
            err_m < 1e-12,
            "martingale error at T={expiry}: {err_m:.3e} (ln={ln_m:?})"
        );
        let ln_0 = stiff_model
            .try_ln_char_func(Complex::new(0.0, 0.0), expiry)
            .unwrap();
        assert!(ln_0.abs() < 1e-14, "phi(0) error at T={expiry}: {ln_0:?}");
    }

    // 2. Exact Black-Scholes collapse as a -> 0 at sigma = sqrt(c).
    let c_var = 0.04;
    let bs_spec = QrhMatrixRiccatiSpec {
        a: 0.0,
        b: 0.15,
        c: c_var,
        lambda: 1.5,
        theta0: 0.02,
        eta: 0.8,
        rho: -0.9,
        factor_weights: vec![0.6, 0.4],
        factor_mean_reversions: vec![0.5, 8.0],
        initial_factors: vec![0.0, 0.0],
    };
    let strikes = [85.0, 95.0, 100.0, 105.0, 115.0];
    let bs_rep =
        try_price_qrh_matrix_riccati_spx(&bs_spec, 100.0, &strikes, 0.03, 0.01, 0.75, true, None)
            .unwrap();
    for (&k, (&p, &iv)) in strikes
        .iter()
        .zip(bs_rep.option_prices.iter().zip(&bs_rep.implied_vols))
    {
        let exact = black_scholes_price(100.0, k, c_var.sqrt(), 0.75, 0.03, 0.01, true);
        assert!(
            (p - exact).abs() < 1e-13,
            "BS collapse price K={k}: got={p}, exact={exact}"
        );
        assert!(
            (iv - c_var.sqrt()).abs() < 1e-12,
            "BS collapse iv K={k}: got={iv}"
        );
    }
    // Small a -> 0 continuous limit.
    let mut tiny_a_spec = bs_spec.clone();
    tiny_a_spec.a = 1e-9;
    let tiny_a_rep = try_price_qrh_matrix_riccati_spx(
        &tiny_a_spec,
        100.0,
        &strikes,
        0.03,
        0.01,
        0.75,
        true,
        None,
    )
    .unwrap();
    for (&k, &p) in strikes.iter().zip(&tiny_a_rep.option_prices) {
        let exact = black_scholes_price(100.0, k, c_var.sqrt(), 0.75, 0.03, 0.01, true);
        assert!((p - exact).abs() < 1e-6, "tiny-a K={k}: {p} vs {exact}");
    }

    // 3. Certified COS SPX strip: put-call parity + genuine downward Zumbach skew!
    let spx_spec = QrhMatrixRiccatiSpec {
        a: 0.60,
        b: 0.14,
        c: 0.005,
        lambda: 1.5,
        theta0: 0.0,
        eta: 0.75,
        rho: -0.95,
        factor_weights: vec![0.6, 0.4],
        factor_mean_reversions: vec![0.8, 12.0],
        initial_factors: vec![0.0, 0.0],
    };
    let spot = 100.0;
    let r = 0.025;
    let q = 0.01;
    let t = 0.5;
    let spx_strikes = [80.0, 90.0, 95.0, 100.0, 105.0, 110.0, 120.0];
    let calls =
        try_price_qrh_matrix_riccati_spx(&spx_spec, spot, &spx_strikes, r, q, t, true, None)
            .unwrap();
    let puts =
        try_price_qrh_matrix_riccati_spx(&spx_spec, spot, &spx_strikes, r, q, t, false, None)
            .unwrap();
    assert!(calls.martingale_error < 1e-12);
    assert!(
        calls.log_return_cumulants[2] < -1e-4,
        "expected negative 3rd cumulant (downward Zumbach skew), got {}",
        calls.log_return_cumulants[2]
    );
    let df_r = (-r * t).exp();
    let df_q = (-q * t).exp();
    for i in 0..spx_strikes.len() {
        let parity = spot * df_q - spx_strikes[i] * df_r;
        let diff = calls.option_prices[i] - puts.option_prices[i];
        assert!(
            (diff - parity).abs() < 1e-7,
            "SPX parity K={}: diff={diff} vs {parity}",
            spx_strikes[i]
        );
    }
    // Genuine downward SPX skew around ATM: IV(90) > IV(100) > IV(110).
    assert!(
        calls.implied_vols[1] > calls.implied_vols[3] + 1e-3
            && calls.implied_vols[3] > calls.implied_vols[5] + 1e-3,
        "expected downward SPX skew, got ivs={:?}",
        calls.implied_vols
    );

    // 4. VIX futures & options: Jensen inequality, put-call parity, genuine upward VIX smile!
    let vix_strikes = [0.10, 0.14, 0.18, 0.22, 0.28, 0.35];
    let vix_rep =
        try_price_qrh_matrix_riccati_vix(&spx_spec, 0.25, 30.0 / 365.0, &vix_strikes, 0.99)
            .unwrap();
    assert!(vix_rep.vix2_mean > 0.0 && vix_rep.vix2_variance > 0.0);
    // Strict Jensen inequality: E[VIX_T] < sqrt(E[VIX_T^2]).
    assert!(
        vix_rep.vix_future < vix_rep.vix2_mean.sqrt() - 1e-5,
        "Jensen inequality failed: fut={} vs sqrt(E[VIX^2])={}",
        vix_rep.vix_future,
        vix_rep.vix2_mean.sqrt()
    );
    for i in 0..vix_strikes.len() {
        let lhs = vix_rep.call_prices[i] - vix_rep.put_prices[i];
        let rhs = 0.99 * (vix_rep.vix_future - vix_strikes[i]);
        assert!(
            (lhs - rhs).abs() < 1e-11,
            "VIX put-call parity K={}: lhs={lhs} vs rhs={rhs}",
            vix_strikes[i]
        );
    }
    // Genuine upward VIX smile across OTM/ATM/OTM-call strikes!
    assert!(
        vix_rep.implied_vols[5] > vix_rep.implied_vols[2] + 1e-2,
        "expected upward VIX smile, got ivs={:?}",
        vix_rep.implied_vols
    );
}

#[test]
fn qrh_matrix_riccati_matches_1factor_and_multifactor_monte_carlo_within_2se() {
    type McBand = (Vec<(f64, f64)>, (f64, f64), Vec<(f64, f64)>);

    #[allow(clippy::too_many_arguments)]
    fn run_mc(
        spec: &QrhMatrixRiccatiSpec<f64>,
        spot: f64,
        spx_strikes: &[f64],
        vix_strikes: &[f64],
        expiry: f64,
        vix_window: f64,
        n_steps: usize,
        n_paths: usize,
        seed: u64,
    ) -> McBand {
        let model = QrhMatrixRiccatiModel::try_new(spec).unwrap();
        let (alpha_vix, beta_vix, gamma_vix) =
            model.vix2_quadratic_coefficients(vix_window).unwrap();
        let n = spec.factor_weights.len();
        let dt = expiry / (n_steps as f64);
        let sqrt_dt = dt.sqrt();
        let sqrt_a = spec.a.sqrt();
        let sqrt_c = spec.c.sqrt();
        let rho_perp = (1.0 - spec.rho * spec.rho).max(0.0).sqrt();
        let lam_eta = spec.lambda * spec.eta;

        // Precompute exact factor drift step exp(A dt) & exact Gaussian step noise via small sub-stepping.
        let rng = PhiloxRng::new(seed);
        let mut spx_sum = vec![0.0_f64; spx_strikes.len()];
        let mut spx_sum2 = vec![0.0_f64; spx_strikes.len()];
        let mut vix_f_sum = 0.0_f64;
        let mut vix_f_sum2 = 0.0_f64;
        let mut vix_c_sum = vec![0.0_f64; vix_strikes.len()];
        let mut vix_c_sum2 = vec![0.0_f64; vix_strikes.len()];

        let half_paths = n_paths / 2;
        for pid in 0..half_paths {
            let mut pair_spx = vec![0.0_f64; spx_strikes.len()];
            let mut pair_vix_f = 0.0_f64;
            let mut pair_vix_c = vec![0.0_f64; vix_strikes.len()];

            for anti in [1.0_f64, -1.0_f64] {
                let mut log_s = spot.ln();
                let mut y = spec.initial_factors.clone();
                for step in 0..n_steps {
                    let g = rng.normal4(pid as u64, step as u32);
                    let dw = g[0] * anti * sqrt_dt;
                    let dw_perp = g[1] * anti * sqrt_dt;
                    let dw2 = g[2] * anti * sqrt_dt;

                    let z_t: f64 = spec
                        .factor_weights
                        .iter()
                        .zip(&y)
                        .map(|(&w, &yi)| w * yi)
                        .sum();
                    let dz = z_t - spec.b;
                    let v_t = spec.a * dz * dz + spec.c;
                    log_s += -0.5 * v_t * dt
                        + sqrt_a * dz * (spec.rho * dw + rho_perp * dw_perp)
                        + sqrt_c * dw2;

                    // Semi-implicit exponential Euler on each factor gamma_i for stability.
                    for i in 0..n {
                        let gi = spec.factor_mean_reversions[i];
                        let decay = (-gi * dt).exp();
                        let phi1 = if gi * dt > 1e-8 {
                            (1.0 - decay) / (gi * dt)
                        } else {
                            1.0 - 0.5 * gi * dt
                        };
                        y[i] = decay * y[i]
                            + phi1 * (spec.lambda * (spec.theta0 - z_t) * dt + lam_eta * dw);
                    }
                }
                let s_t = log_s.exp();
                for (idx, &k) in spx_strikes.iter().enumerate() {
                    pair_spx[idx] += 0.5 * (s_t - k).max(0.0);
                }
                let mut vix2 = alpha_vix;
                for i in 0..n {
                    vix2 += beta_vix[i] * y[i];
                    for j in 0..n {
                        vix2 += y[i] * gamma_vix[i * n + j] * y[j];
                    }
                }
                let vix_t = vix2.max(0.0).sqrt();
                pair_vix_f += 0.5 * vix_t;
                for (idx, &k) in vix_strikes.iter().enumerate() {
                    pair_vix_c[idx] += 0.5 * (vix_t - k).max(0.0);
                }
            }
            for idx in 0..spx_strikes.len() {
                spx_sum[idx] += pair_spx[idx];
                spx_sum2[idx] += pair_spx[idx] * pair_spx[idx];
            }
            vix_f_sum += pair_vix_f;
            vix_f_sum2 += pair_vix_f * pair_vix_f;
            for idx in 0..vix_strikes.len() {
                vix_c_sum[idx] += pair_vix_c[idx];
                vix_c_sum2[idx] += pair_vix_c[idx] * pair_vix_c[idx];
            }
        }

        let m = half_paths as f64;
        let spx_stats = (0..spx_strikes.len())
            .map(|i| {
                let mean = spx_sum[i] / m;
                let var = (spx_sum2[i] / m - mean * mean).max(0.0);
                (mean, (var / m).sqrt())
            })
            .collect();
        let vf_mean = vix_f_sum / m;
        let vf_se = ((vix_f_sum2 / m - vf_mean * vf_mean).max(0.0) / m).sqrt();
        let vix_c_stats = (0..vix_strikes.len())
            .map(|i| {
                let mean = vix_c_sum[i] / m;
                let var = (vix_c_sum2[i] / m - mean * mean).max(0.0);
                (mean, (var / m).sqrt())
            })
            .collect();
        (spx_stats, (vf_mean, vf_se), vix_c_stats)
    }

    let spot = 100.0;
    let spx_strikes = [90.0, 100.0, 110.0];
    let vix_strikes = [0.16, 0.22, 0.30];
    let expiry = 0.25;
    let vix_window = 30.0 / 365.0;

    // Case A: 1-factor QRH (tests 1D closed-form VIX branch + 1x1 Riccati).
    let spec_1f = QrhMatrixRiccatiSpec {
        a: 0.45,
        b: 0.14,
        c: 0.015,
        lambda: 1.0,
        theta0: 0.0,
        eta: 0.55,
        rho: -0.8,
        factor_weights: vec![1.0],
        factor_mean_reversions: vec![1.5],
        initial_factors: vec![0.0],
    };
    // Case B: 3-factor QRH (tests multi-factor Imhof-Fresnel VIX branch + 3x3 Matrix Riccati).
    let spec_3f = QrhMatrixRiccatiSpec {
        a: 0.50,
        b: 0.12,
        c: 0.015,
        lambda: 1.1,
        theta0: 0.0,
        eta: 0.55,
        rho: -0.85,
        factor_weights: vec![0.45, 0.35, 0.20],
        factor_mean_reversions: vec![0.6, 2.5, 9.0],
        initial_factors: vec![0.0, 0.0, 0.0],
    };

    for (label, spec, seed) in [("1F", &spec_1f, 101_u64), ("3F", &spec_3f, 202_u64)] {
        let spx_rep = try_price_qrh_matrix_riccati_spx(
            spec,
            spot,
            &spx_strikes,
            0.0,
            0.0,
            expiry,
            true,
            None,
        )
        .unwrap();
        let vix_rep =
            try_price_qrh_matrix_riccati_vix(spec, expiry, vix_window, &vix_strikes, 1.0).unwrap();
        let (mc_spx, (mc_vf, se_vf), mc_vc) = run_mc(
            spec,
            spot,
            &spx_strikes,
            &vix_strikes,
            expiry,
            vix_window,
            160,
            24_000,
            seed,
        );
        for (idx, (&ana, &(mc, se))) in spx_rep.option_prices.iter().zip(&mc_spx).enumerate() {
            let tol = (2.0 * se).max(0.03);
            assert!(
                (ana - mc).abs() <= tol,
                "{label} SPX K={}: ana={ana:.6}, mc={mc:.6}, se={se:.6}",
                spx_strikes[idx]
            );
        }
        assert!(
            (vix_rep.vix_future - mc_vf).abs() <= (2.0 * se_vf).max(1.5e-3),
            "{label} VIX future: ana={:.6}, mc={mc_vf:.6}, se={se_vf:.6}",
            vix_rep.vix_future
        );
        for (idx, (&ana, &(mc, se))) in vix_rep.call_prices.iter().zip(&mc_vc).enumerate() {
            let tol = (2.0 * se).max(1.5e-3);
            assert!(
                (ana - mc).abs() <= tol,
                "{label} VIX call K={}: ana={ana:.6}, mc={mc:.6}, se={se:.6}",
                vix_strikes[idx]
            );
        }
    }
}

#[test]
fn qrh_matrix_riccati_ad_parity_dual_dual2_tapevar_and_tape_rollback() {
    let make_spec = |a: f64, eta: f64| QrhMatrixRiccatiSpec {
        a,
        b: 0.12,
        c: 0.012,
        lambda: 1.2,
        theta0: 0.0,
        eta,
        rho: -0.85,
        factor_weights: vec![0.6, 0.4],
        factor_mean_reversions: vec![0.7, 4.5],
        initial_factors: vec![0.0, 0.0],
    };

    let a0 = 0.48_f64;
    let eta0 = 0.60_f64;
    let h = 1e-4_f64;

    let eval_f64 = |a: f64, eta: f64| -> (f64, f64, f64) {
        let sp = make_spec(a, eta);
        let spx = try_price_qrh_matrix_riccati_spx(&sp, 100.0, &[95.0], 0.02, 0.0, 0.5, true, None)
            .unwrap();
        let vix = try_price_qrh_matrix_riccati_vix(&sp, 0.25, 30.0 / 365.0, &[0.22], 0.99).unwrap();
        (spx.option_prices[0], vix.vix_future, vix.call_prices[0])
    };
    let (p_ap, vf_ap, vc_ap) = eval_f64(a0 + h, eta0);
    let (p_am, vf_am, vc_am) = eval_f64(a0 - h, eta0);
    let (p_ep, vf_ep, vc_ep) = eval_f64(a0, eta0 + h);
    let (p_em, vf_em, vc_em) = eval_f64(a0, eta0 - h);
    let (p_0, vf_0, _vc_0) = eval_f64(a0, eta0);

    let fd_p_a = (p_ap - p_am) / (2.0 * h);
    let fd_p_aa = (p_ap - 2.0 * p_0 + p_am) / (h * h);
    let fd_p_e = (p_ep - p_em) / (2.0 * h);
    let fd_vf_a = (vf_ap - vf_am) / (2.0 * h);
    let fd_vf_aa = (vf_ap - 2.0 * vf_0 + vf_am) / (h * h);
    let fd_vf_e = (vf_ep - vf_em) / (2.0 * h);
    let fd_vc_a = (vc_ap - vc_am) / (2.0 * h);
    let fd_vc_e = (vc_ep - vc_em) / (2.0 * h);

    // Dual<2> and Dual2<2> parity.
    let spec_d1 = QrhMatrixRiccatiSpec {
        a: Dual::<2>::variable(a0, 0),
        b: Dual::from_value(0.12),
        c: Dual::from_value(0.012),
        lambda: Dual::from_value(1.2),
        theta0: Dual::from_value(0.0),
        eta: Dual::variable(eta0, 1),
        rho: Dual::from_value(-0.85),
        factor_weights: vec![Dual::from_value(0.6), Dual::from_value(0.4)],
        factor_mean_reversions: vec![Dual::from_value(0.7), Dual::from_value(4.5)],
        initial_factors: vec![Dual::from_value(0.0), Dual::from_value(0.0)],
    };
    let spx_d1 = try_price_qrh_matrix_riccati_spx(
        &spec_d1,
        Dual::from_value(100.0),
        &[Dual::from_value(95.0)],
        Dual::from_value(0.02),
        Dual::from_value(0.0),
        Dual::from_value(0.5),
        true,
        None,
    )
    .unwrap();
    let vix_d1 = try_price_qrh_matrix_riccati_vix(
        &spec_d1,
        Dual::from_value(0.25),
        30.0 / 365.0,
        &[Dual::from_value(0.22)],
        Dual::from_value(0.99),
    )
    .unwrap();
    assert!((spx_d1.option_prices[0].d[0] - fd_p_a).abs() < 1e-5 * (1.0 + fd_p_a.abs()));
    assert!((spx_d1.option_prices[0].d[1] - fd_p_e).abs() < 1e-5 * (1.0 + fd_p_e.abs()));
    assert!((vix_d1.vix_future.d[0] - fd_vf_a).abs() < 1e-5 * (1.0 + fd_vf_a.abs()));
    assert!((vix_d1.vix_future.d[1] - fd_vf_e).abs() < 1e-5 * (1.0 + fd_vf_e.abs()));
    assert!((vix_d1.call_prices[0].d[0] - fd_vc_a).abs() < 1e-4 * (1.0 + fd_vc_a.abs()));
    assert!((vix_d1.call_prices[0].d[1] - fd_vc_e).abs() < 1e-4 * (1.0 + fd_vc_e.abs()));

    let spec_d2 = QrhMatrixRiccatiSpec {
        a: Dual2::<2>::variable(a0, 0),
        b: Dual2::from_value(0.12),
        c: Dual2::from_value(0.012),
        lambda: Dual2::from_value(1.2),
        theta0: Dual2::from_value(0.0),
        eta: Dual2::variable(eta0, 1),
        rho: Dual2::from_value(-0.85),
        factor_weights: vec![Dual2::from_value(0.6), Dual2::from_value(0.4)],
        factor_mean_reversions: vec![Dual2::from_value(0.7), Dual2::from_value(4.5)],
        initial_factors: vec![Dual2::from_value(0.0), Dual2::from_value(0.0)],
    };
    let spx_d2 = try_price_qrh_matrix_riccati_spx(
        &spec_d2,
        Dual2::from_value(100.0),
        &[Dual2::from_value(95.0)],
        Dual2::from_value(0.02),
        Dual2::from_value(0.0),
        Dual2::from_value(0.5),
        true,
        None,
    )
    .unwrap();
    let vix_d2 = try_price_qrh_matrix_riccati_vix(
        &spec_d2,
        Dual2::from_value(0.25),
        30.0 / 365.0,
        &[Dual2::from_value(0.22)],
        Dual2::from_value(0.99),
    )
    .unwrap();
    assert!((spx_d2.option_prices[0].d2[0][0] - fd_p_aa).abs() < 2e-3 * (1.0 + fd_p_aa.abs()));
    assert!((vix_d2.vix_future.d2[0][0] - fd_vf_aa).abs() < 2e-3 * (1.0 + fd_vf_aa.abs()));

    // TapeVar reverse-AD parity + TapeScope::rollback_on_err zero-leak check.
    let guard = TapeScope::guard_with_capacity(2_000_000);
    let a_tv = TapeScope::with_active(|t| t.input(a0));
    let eta_tv = TapeScope::with_active(|t| t.input(eta0));
    let spec_tv = QrhMatrixRiccatiSpec {
        a: a_tv,
        b: TapeVar::from_f64(0.12),
        c: TapeVar::from_f64(0.012),
        lambda: TapeVar::from_f64(1.2),
        theta0: TapeVar::from_f64(0.0),
        eta: eta_tv,
        rho: TapeVar::from_f64(-0.85),
        factor_weights: vec![TapeVar::from_f64(0.6), TapeVar::from_f64(0.4)],
        factor_mean_reversions: vec![TapeVar::from_f64(0.7), TapeVar::from_f64(4.5)],
        initial_factors: vec![TapeVar::from_f64(0.0), TapeVar::from_f64(0.0)],
    };

    // Invalid calls must roll back every TapeVar op.
    let before = TapeScope::with_active(|t| t.len());
    assert!(
        try_price_qrh_matrix_riccati_spx(
            &spec_tv,
            TapeVar::from_f64(100.0),
            &[TapeVar::from_f64(-1.0)],
            TapeVar::from_f64(0.02),
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(0.5),
            true,
            None,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        try_price_qrh_matrix_riccati_vix(
            &spec_tv,
            TapeVar::from_f64(0.25),
            -0.1,
            &[TapeVar::from_f64(0.22)],
            TapeVar::from_f64(0.99),
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // Valid reverse-AD gradients match Dual<2> to machine precision.
    let vix_tv = try_price_qrh_matrix_riccati_vix(
        &spec_tv,
        TapeVar::from_f64(0.25),
        30.0 / 365.0,
        &[TapeVar::from_f64(0.22)],
        TapeVar::from_f64(0.99),
    )
    .unwrap();
    let grad_vf = TapeScope::gradient_from(vix_tv.vix_future);
    assert!((grad_vf.gradient(a_tv) - vix_d1.vix_future.d[0]).abs() < 1e-11);
    assert!((grad_vf.gradient(eta_tv) - vix_d1.vix_future.d[1]).abs() < 1e-11);
    let grad_vc = TapeScope::gradient_from(vix_tv.call_prices[0]);
    assert!((grad_vc.gradient(a_tv) - vix_d1.call_prices[0].d[0]).abs() < 1e-11);
    assert!((grad_vc.gradient(eta_tv) - vix_d1.call_prices[0].d[1]).abs() < 1e-11);
    drop(guard.stop());
}

#[test]
fn qrh_matrix_riccati_rejects_moment_explosion_and_overflowing_rough_lift() {
    // 1. Overflowing rough-kernel geometric grid must return Err rather than NaN weights.
    assert!(
        QrhMatrixRiccatiSpec::<f64>::with_rough_lift(
            0.3, 0.1, 0.01, 1.0, 0.0, 0.5, -0.7, 0.1, 10, 1e100
        )
        .is_err()
    );

    // 2. Past Riccati moment explosion T*(3) ~= 3.023 at z = -3i, try_ln_char_func must return Err.
    let spec = QrhMatrixRiccatiSpec {
        a: 0.5,
        b: 0.0,
        c: 0.01,
        lambda: 1.0,
        theta0: 0.0,
        eta: 1.0,
        rho: 0.0,
        factor_weights: vec![1.0],
        factor_mean_reversions: vec![0.5],
        initial_factors: vec![0.0],
    };
    let model = QrhMatrixRiccatiModel::try_new(&spec).unwrap();
    let res = model.try_ln_char_func(ql_models::Complex::new(0.0, -3.0), 3.5);
    assert!(
        res.is_err(),
        "expected Err past Riccati moment explosion, got {res:?}"
    );

    // 3. Mutating pub fields into an invalid state returns Err / NaN without OOB panics.
    let mut bad_model = model;
    bad_model.weights.clear();
    assert!(
        bad_model
            .try_ln_char_func(ql_models::Complex::new(0.5, 0.0), 0.5)
            .is_err()
    );
    assert!(bad_model.factor_gaussian_moments(0.5).is_err());
    assert!(bad_model.vix2_quadratic_coefficients(30.0 / 365.0).is_err());
    use ql_models::ComplexUnitLogCharFunc;
    assert!(bad_model.primal_log_return_cumulants_8(0.5)[0].is_nan());
    assert!(
        bad_model
            .primal_ln_char_func_unit_forward(ql_models::Complex::new(0.0, 0.0), 0.0)
            .re
            .is_nan()
    );
    bad_model.a = 0.0;
    assert!(bad_model.gaussian_total_variance(0.5).is_none());
    let mut out_a = Vec::new();
    bad_model.fill_certified_cos_a_coeffs(0.5, 0.5, -1.0, 4, &mut out_a);
    assert_eq!(out_a.len(), 4);
    assert!(out_a.iter().all(|v| v.is_nan()));
}

#[test]
fn qrh_matrix_riccati_adjoint_primal_lu_and_cumulants_all_ad_parity() {
    use ql_models::ComplexUnitLogCharFunc;

    // Test 1F, 2F, 3F, 4F rough lift, and 9F (dynamic fallback) across all AD modes.
    let specs = [
        QrhMatrixRiccatiSpec {
            a: 0.42,
            b: 0.08,
            c: 0.014,
            lambda: 1.1,
            theta0: 0.02,
            eta: 0.55,
            rho: -0.82,
            factor_weights: vec![1.0],
            factor_mean_reversions: vec![1.8],
            initial_factors: vec![0.03],
        },
        QrhMatrixRiccatiSpec {
            a: 0.45,
            b: -0.08,
            c: 0.015,
            lambda: 1.2,
            theta0: 0.01,
            eta: 0.45,
            rho: -0.85,
            factor_weights: vec![0.55, 0.45],
            factor_mean_reversions: vec![0.5, 6.0],
            initial_factors: vec![0.02, -0.01],
        },
        QrhMatrixRiccatiSpec::with_rough_lift(
            0.38, 0.06, 0.012, 1.15, 0.012, 0.48, -0.80, 0.14, 3, 3.0,
        )
        .unwrap(),
        QrhMatrixRiccatiSpec::with_rough_lift(
            0.40, 0.09, 0.01, 1.3, 0.015, 0.50, -0.78, 0.12, 4, 3.5,
        )
        .unwrap(),
        QrhMatrixRiccatiSpec::with_rough_lift(
            0.35, 0.07, 0.012, 1.1, 0.01, 0.42, -0.72, 0.15, 9, 2.2,
        )
        .unwrap(),
    ];

    let z_re0 = 3.25_f64;
    let z_im0 = -0.35_f64;
    let t0 = 0.35_f64;
    let h = 1e-5_f64;

    for (idx, base) in specs.iter().enumerate() {
        let eval_f64 = |x: [f64; 12]| -> Complex<f64> {
            let mut sp = base.clone();
            sp.a = x[0];
            sp.b = x[1];
            sp.c = x[2];
            sp.lambda = x[3];
            sp.theta0 = x[4];
            sp.eta = x[5];
            sp.rho = x[6];
            sp.factor_weights[0] = x[9];
            sp.factor_mean_reversions[0] = x[10];
            sp.initial_factors[0] = x[11];
            let m = QrhMatrixRiccatiModel::try_new(&sp).unwrap();
            m.try_ln_char_func(Complex::new(x[7], z_im0), x[8]).unwrap()
        };
        let x0 = [
            base.a,
            base.b,
            base.c,
            base.lambda,
            base.theta0,
            base.eta,
            base.rho,
            z_re0,
            t0,
            base.factor_weights[0],
            base.factor_mean_reversions[0],
            base.initial_factors[0],
        ];
        let v0 = eval_f64(x0);

        // Dual<12> exercises the holomorphic reverse-mode adjoint path across all 12 inputs.
        let make_dual = |sp_in: &QrhMatrixRiccatiSpec<f64>| {
            let mut weights: Vec<Dual<12>> = sp_in
                .factor_weights
                .iter()
                .copied()
                .map(Dual::from_value)
                .collect();
            let mut gammas: Vec<Dual<12>> = sp_in
                .factor_mean_reversions
                .iter()
                .copied()
                .map(Dual::from_value)
                .collect();
            let mut init: Vec<Dual<12>> = sp_in
                .initial_factors
                .iter()
                .copied()
                .map(Dual::from_value)
                .collect();
            weights[0] = Dual::variable(sp_in.factor_weights[0], 9);
            gammas[0] = Dual::variable(sp_in.factor_mean_reversions[0], 10);
            init[0] = Dual::variable(sp_in.initial_factors[0], 11);
            QrhMatrixRiccatiModel::try_new(&QrhMatrixRiccatiSpec {
                a: Dual::variable(sp_in.a, 0),
                b: Dual::variable(sp_in.b, 1),
                c: Dual::variable(sp_in.c, 2),
                lambda: Dual::variable(sp_in.lambda, 3),
                theta0: Dual::variable(sp_in.theta0, 4),
                eta: Dual::variable(sp_in.eta, 5),
                rho: Dual::variable(sp_in.rho, 6),
                factor_weights: weights,
                factor_mean_reversions: gammas,
                initial_factors: init,
            })
            .unwrap()
        };
        let m_d1 = make_dual(base);
        let out_d1 = m_d1
            .try_ln_char_func(
                Complex::new(Dual::variable(z_re0, 7), Dual::from_value(z_im0)),
                Dual::variable(t0, 8),
            )
            .unwrap();
        assert!((out_d1.re.val - v0.re).abs() < 1e-13);
        assert!((out_d1.im.val - v0.im).abs() < 1e-13);

        for lane in 0..12 {
            let mut xp = x0;
            let mut xm = x0;
            xp[lane] += h;
            xm[lane] -= h;
            let fp = eval_f64(xp);
            let fm = eval_f64(xm);
            let fd_re = (fp.re - fm.re) / (2.0 * h);
            let fd_im = (fp.im - fm.im) / (2.0 * h);
            assert!(
                (out_d1.re.d[lane] - fd_re).abs() < 1e-7 * (1.0 + fd_re.abs()),
                "spec {idx} lane {lane} re: ad={} fd={fd_re}",
                out_d1.re.d[lane]
            );
            assert!(
                (out_d1.im.d[lane] - fd_im).abs() < 1e-7 * (1.0 + fd_im.abs()),
                "spec {idx} lane {lane} im: ad={} fd={fd_im}",
                out_d1.im.d[lane]
            );
        }

        // Dual2<3> exercises the primal-LU + 2nd-order nilpotent lift path on (a, eta, z_re).
        let m_d2 = QrhMatrixRiccatiModel::try_new(&QrhMatrixRiccatiSpec {
            a: Dual2::<3>::variable(base.a, 0),
            b: Dual2::from_value(base.b),
            c: Dual2::from_value(base.c),
            lambda: Dual2::from_value(base.lambda),
            theta0: Dual2::from_value(base.theta0),
            eta: Dual2::variable(base.eta, 1),
            rho: Dual2::from_value(base.rho),
            factor_weights: base
                .factor_weights
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
            factor_mean_reversions: base
                .factor_mean_reversions
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
            initial_factors: base
                .initial_factors
                .iter()
                .copied()
                .map(Dual2::from_value)
                .collect(),
        })
        .unwrap();
        let out_d2 = m_d2
            .try_ln_char_func(
                Complex::new(Dual2::variable(z_re0, 2), Dual2::from_value(z_im0)),
                Dual2::from_value(t0),
            )
            .unwrap();
        // Dual vs Dual2 first-order parity to machine precision.
        assert!((out_d2.re.d1[0] - out_d1.re.d[0]).abs() < 1e-12);
        assert!((out_d2.re.d1[1] - out_d1.re.d[5]).abs() < 1e-12);
        assert!((out_d2.re.d1[2] - out_d1.re.d[7]).abs() < 1e-12);
        assert!((out_d2.im.d1[0] - out_d1.im.d[0]).abs() < 1e-12);
        assert!((out_d2.im.d1[1] - out_d1.im.d[5]).abs() < 1e-12);
        assert!((out_d2.im.d1[2] - out_d1.im.d[7]).abs() < 1e-12);

        // Dual2 mixed and diagonal 2nd partials vs central FD.
        let hs = 2e-4;
        let map_idx = [0usize, 5usize, 7usize];
        for i in 0..3 {
            let mut xp = x0;
            let mut xm = x0;
            xp[map_idx[i]] += hs;
            xm[map_idx[i]] -= hs;
            let fp = eval_f64(xp);
            let fm = eval_f64(xm);
            let fd_ii_re = (fp.re - 2.0 * v0.re + fm.re) / (hs * hs);
            let fd_ii_im = (fp.im - 2.0 * v0.im + fm.im) / (hs * hs);
            assert!(
                (out_d2.re.d2[i][i] - fd_ii_re).abs() < 5e-5 * (1.0 + fd_ii_re.abs()),
                "spec {idx} d2[{i}][{i}] re: ad={} fd={fd_ii_re}",
                out_d2.re.d2[i][i]
            );
            assert!(
                (out_d2.im.d2[i][i] - fd_ii_im).abs() < 5e-5 * (1.0 + fd_ii_im.abs()),
                "spec {idx} d2[{i}][{i}] im: ad={} fd={fd_ii_im}",
                out_d2.im.d2[i][i]
            );
            for j in (i + 1)..3 {
                let (mut xpp, mut xpm, mut xmp, mut xmm) = (x0, x0, x0, x0);
                xpp[map_idx[i]] += hs;
                xpp[map_idx[j]] += hs;
                xpm[map_idx[i]] += hs;
                xpm[map_idx[j]] -= hs;
                xmp[map_idx[i]] -= hs;
                xmp[map_idx[j]] += hs;
                xmm[map_idx[i]] -= hs;
                xmm[map_idx[j]] -= hs;
                let (fpp, fpm, fmp, fmm) =
                    (eval_f64(xpp), eval_f64(xpm), eval_f64(xmp), eval_f64(xmm));
                let fd_ij_re = (fpp.re - fpm.re - fmp.re + fmm.re) / (4.0 * hs * hs);
                let fd_ij_im = (fpp.im - fpm.im - fmp.im + fmm.im) / (4.0 * hs * hs);
                assert!(
                    (out_d2.re.d2[i][j] - fd_ij_re).abs() < 5e-5 * (1.0 + fd_ij_re.abs()),
                    "spec {idx} d2[{i}][{j}] re: ad={} fd={fd_ij_re}",
                    out_d2.re.d2[i][j]
                );
                assert!(
                    (out_d2.im.d2[i][j] - fd_ij_im).abs() < 5e-5 * (1.0 + fd_ij_im.abs()),
                    "spec {idx} d2[{i}][{j}] im: ad={} fd={fd_ij_im}",
                    out_d2.im.d2[i][j]
                );
            }
        }

        // Primal vs AD cumulants parity + exact degree-by-degree forward-substitution check.
        let m_f64 = QrhMatrixRiccatiModel::try_new(base).unwrap();
        let c_f64 = m_f64.log_return_cumulants_8(t0);
        let c_primal = m_d1.primal_log_return_cumulants_8(t0);
        let c_d1 = m_d1.log_return_cumulants_8(Dual::from_value(t0));
        for k in 0..8 {
            assert!((c_f64[k] - c_primal[k]).abs() < 1e-14);
            assert!((c_f64[k] - c_d1[k].val).abs() < 1e-14);
        }
    }

    // TapeVar reverse-AD parity on try_price_qrh_matrix_riccati_spx (matches Dual<2> to < 1e-11).
    let base2 = &specs[1];
    let sp_d2 = QrhMatrixRiccatiSpec {
        a: Dual::<2>::variable(base2.a, 0),
        b: Dual::from_value(base2.b),
        c: Dual::from_value(base2.c),
        lambda: Dual::from_value(base2.lambda),
        theta0: Dual::from_value(base2.theta0),
        eta: Dual::variable(base2.eta, 1),
        rho: Dual::from_value(base2.rho),
        factor_weights: base2
            .factor_weights
            .iter()
            .copied()
            .map(Dual::from_value)
            .collect(),
        factor_mean_reversions: base2
            .factor_mean_reversions
            .iter()
            .copied()
            .map(Dual::from_value)
            .collect(),
        initial_factors: base2
            .initial_factors
            .iter()
            .copied()
            .map(Dual::from_value)
            .collect(),
    };
    let spx_d2 = try_price_qrh_matrix_riccati_spx(
        &sp_d2,
        Dual::from_value(100.0),
        &[Dual::from_value(95.0), Dual::from_value(100.0)],
        Dual::from_value(0.02),
        Dual::from_value(0.01),
        Dual::from_value(0.25),
        true,
        None,
    )
    .unwrap();

    let guard = TapeScope::guard_with_capacity(262_144);
    let a_tv = TapeScope::with_active(|t| t.input(base2.a));
    let eta_tv = TapeScope::with_active(|t| t.input(base2.eta));
    let sp_tv = QrhMatrixRiccatiSpec {
        a: a_tv,
        b: TapeVar::from_f64(base2.b),
        c: TapeVar::from_f64(base2.c),
        lambda: TapeVar::from_f64(base2.lambda),
        theta0: TapeVar::from_f64(base2.theta0),
        eta: eta_tv,
        rho: TapeVar::from_f64(base2.rho),
        factor_weights: base2
            .factor_weights
            .iter()
            .copied()
            .map(TapeVar::from_f64)
            .collect(),
        factor_mean_reversions: base2
            .factor_mean_reversions
            .iter()
            .copied()
            .map(TapeVar::from_f64)
            .collect(),
        initial_factors: base2
            .initial_factors
            .iter()
            .copied()
            .map(TapeVar::from_f64)
            .collect(),
    };
    let spx_tv = try_price_qrh_matrix_riccati_spx(
        &sp_tv,
        TapeVar::from_f64(100.0),
        &[TapeVar::from_f64(95.0), TapeVar::from_f64(100.0)],
        TapeVar::from_f64(0.02),
        TapeVar::from_f64(0.01),
        TapeVar::from_f64(0.25),
        true,
        None,
    )
    .unwrap();
    for s_idx in 0..2 {
        let g = TapeScope::gradient_from(spx_tv.option_prices[s_idx]);
        assert!(
            (spx_tv.option_prices[s_idx].val() - spx_d2.option_prices[s_idx].val).abs() < 1e-13
        );
        assert!((g.gradient(a_tv) - spx_d2.option_prices[s_idx].d[0]).abs() < 1e-11);
        assert!((g.gradient(eta_tv) - spx_d2.option_prices[s_idx].d[1]).abs() < 1e-11);
    }
    drop(guard.stop());

    // All-11-parameter active fill_certified_cos_a_coeffs parity (including expiry & factors)
    // plus Dual2 fallback parity on try_price_qrh_matrix_riccati_spx.
    let eval_spx_f64 = |x: [f64; 11]| -> [f64; 2] {
        let sp = QrhMatrixRiccatiSpec {
            a: x[0],
            b: x[1],
            c: x[2],
            lambda: x[3],
            theta0: x[4],
            eta: x[5],
            rho: x[6],
            factor_weights: vec![x[8], base2.factor_weights[1]],
            factor_mean_reversions: vec![x[9], base2.factor_mean_reversions[1]],
            initial_factors: vec![x[10], base2.initial_factors[1]],
        };
        let r = try_price_qrh_matrix_riccati_spx(
            &sp,
            100.0,
            &[95.0, 100.0],
            0.02,
            0.01,
            x[7],
            true,
            None,
        )
        .unwrap();
        [r.option_prices[0], r.option_prices[1]]
    };
    let x11 = [
        base2.a,
        base2.b,
        base2.c,
        base2.lambda,
        base2.theta0,
        base2.eta,
        base2.rho,
        0.25,
        base2.factor_weights[0],
        base2.factor_mean_reversions[0],
        base2.initial_factors[0],
    ];
    let sp11 = QrhMatrixRiccatiSpec {
        a: Dual::<11>::variable(x11[0], 0),
        b: Dual::variable(x11[1], 1),
        c: Dual::variable(x11[2], 2),
        lambda: Dual::variable(x11[3], 3),
        theta0: Dual::variable(x11[4], 4),
        eta: Dual::variable(x11[5], 5),
        rho: Dual::variable(x11[6], 6),
        factor_weights: vec![
            Dual::variable(x11[8], 8),
            Dual::from_value(base2.factor_weights[1]),
        ],
        factor_mean_reversions: vec![
            Dual::variable(x11[9], 9),
            Dual::from_value(base2.factor_mean_reversions[1]),
        ],
        initial_factors: vec![
            Dual::variable(x11[10], 10),
            Dual::from_value(base2.initial_factors[1]),
        ],
    };
    let r11 = try_price_qrh_matrix_riccati_spx(
        &sp11,
        Dual::from_value(100.0),
        &[Dual::from_value(95.0), Dual::from_value(100.0)],
        Dual::from_value(0.02),
        Dual::from_value(0.01),
        Dual::variable(x11[7], 7),
        true,
        None,
    )
    .unwrap();
    let p11_0 = eval_spx_f64(x11);
    for s_idx in 0..2 {
        assert!((r11.option_prices[s_idx].val - p11_0[s_idx]).abs() < 1e-12);
    }
    let h_spx = 1e-5;
    for lane in 0..11 {
        let mut xp = x11;
        let mut xm = x11;
        xp[lane] += h_spx;
        xm[lane] -= h_spx;
        let pp = eval_spx_f64(xp);
        let pm = eval_spx_f64(xm);
        for s_idx in 0..2 {
            let fd = (pp[s_idx] - pm[s_idx]) / (2.0 * h_spx);
            let ad = r11.option_prices[s_idx].d[lane];
            assert!(
                (ad - fd).abs() < 5e-5 * (1.0 + fd.abs()),
                "SPX 11-param lane {lane} strike {s_idx}: ad={ad} fd={fd}"
            );
        }
    }

    // Dual2 fallback path on try_price_qrh_matrix_riccati_spx matches Dual<11> 1st derivatives.
    let sp_dual2 = QrhMatrixRiccatiSpec {
        a: Dual2::<2>::variable(x11[0], 0),
        b: Dual2::from_value(x11[1]),
        c: Dual2::from_value(x11[2]),
        lambda: Dual2::from_value(x11[3]),
        theta0: Dual2::from_value(x11[4]),
        eta: Dual2::variable(x11[5], 1),
        rho: Dual2::from_value(x11[6]),
        factor_weights: base2
            .factor_weights
            .iter()
            .copied()
            .map(Dual2::from_value)
            .collect(),
        factor_mean_reversions: base2
            .factor_mean_reversions
            .iter()
            .copied()
            .map(Dual2::from_value)
            .collect(),
        initial_factors: base2
            .initial_factors
            .iter()
            .copied()
            .map(Dual2::from_value)
            .collect(),
    };
    let r_dual2 = try_price_qrh_matrix_riccati_spx(
        &sp_dual2,
        Dual2::from_value(100.0),
        &[Dual2::from_value(95.0), Dual2::from_value(100.0)],
        Dual2::from_value(0.02),
        Dual2::from_value(0.01),
        Dual2::from_value(x11[7]),
        true,
        None,
    )
    .unwrap();
    for s_idx in 0..2 {
        assert!((r_dual2.option_prices[s_idx].val - r11.option_prices[s_idx].val).abs() < 1e-12);
        assert!((r_dual2.option_prices[s_idx].d1[0] - r11.option_prices[s_idx].d[0]).abs() < 1e-10);
        assert!((r_dual2.option_prices[s_idx].d1[1] - r11.option_prices[s_idx].d[5]).abs() < 1e-10);
    }
}

#[test]
fn qrh_tapevar_adjoint_overflow_rejected_with_zero_tape_leak_and_dynamic_n5_parity() {
    use ql_models::{ComplexUnitLogCharFunc, ModelsError};

    // 1. Overflowing holomorphic adjoint gradient (bar_a = bar_two_q_a * 2q overflows f64::MAX
    //    while primal two_q_a = -2.25 and val are O(1) finite) must be rejected BEFORE
    //    T::lift_jet2_fn for TapeVar as well as Dual, with zero tape leak or NaN poisoning.
    let spec_d = QrhMatrixRiccatiSpec {
        a: Dual::<1>::variable(1e-308, 0),
        b: Dual::from_value(0.0),
        c: Dual::from_value(0.0),
        lambda: Dual::from_value(1.2),
        theta0: Dual::from_value(0.0),
        eta: Dual::from_value(0.5),
        rho: Dual::from_value(-0.7),
        factor_weights: vec![Dual::from_value(1.0)],
        factor_mean_reversions: vec![Dual::from_value(1.0)],
        initial_factors: vec![Dual::from_value(0.0)],
    };
    let model_d = QrhMatrixRiccatiModel::try_new(&spec_d).unwrap();
    let z_huge_d = Complex::from_f64(1.5e154, 0.0);
    assert!(
        model_d
            .try_ln_char_func(z_huge_d, Dual::from_value(1.0))
            .is_err()
    );

    let guard = TapeScope::guard_with_capacity(512);
    let a_tiny_tv = TapeScope::with_active(|t| t.input(1e-308));
    let spec_tv = QrhMatrixRiccatiSpec {
        a: a_tiny_tv,
        b: TapeVar::from_f64(0.0),
        c: TapeVar::from_f64(0.0),
        lambda: TapeVar::from_f64(1.2),
        theta0: TapeVar::from_f64(0.0),
        eta: TapeVar::from_f64(0.5),
        rho: TapeVar::from_f64(-0.7),
        factor_weights: vec![TapeVar::from_f64(1.0)],
        factor_mean_reversions: vec![TapeVar::from_f64(1.0)],
        initial_factors: vec![TapeVar::from_f64(0.0)],
    };
    let model_tv = QrhMatrixRiccatiModel::try_new(&spec_tv).unwrap();
    let len_before = TapeScope::with_active(|t| t.len());
    let err = model_tv.try_ln_char_func(Complex::from_f64(1.5e154, 0.0), TapeVar::from_f64(1.0));
    assert!(
        matches!(err, Err(ModelsError::InvalidInput(_))),
        "TapeVar must reject overflowing adjoint gradient, got {err:?}"
    );
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before,
        "TapeScope::rollback_on_err must leave tape length unchanged"
    );

    // Certified COS coefficient builder must also reject overflowing adjoint gradients cleanly.
    let mut a_coeffs = Vec::new();
    model_tv.fill_certified_cos_a_coeffs(TapeVar::from_f64(1.0), 1.5e154, -1.0, 2, &mut a_coeffs);
    assert_eq!(a_coeffs.len(), 2);
    assert!(a_coeffs[1].val().is_nan());
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before);

    // Subsequent valid evaluation on the same tape remains unpoisoned.
    let a_ok_tv = TapeScope::with_active(|t| t.input(0.35));
    let spec_ok_tv = QrhMatrixRiccatiSpec {
        a: a_ok_tv,
        b: TapeVar::from_f64(0.1),
        c: TapeVar::from_f64(0.0025),
        lambda: TapeVar::from_f64(1.2),
        theta0: TapeVar::from_f64(0.02),
        eta: TapeVar::from_f64(0.55),
        rho: TapeVar::from_f64(-0.8),
        factor_weights: vec![TapeVar::from_f64(0.6), TapeVar::from_f64(0.4)],
        factor_mean_reversions: vec![TapeVar::from_f64(0.5), TapeVar::from_f64(4.0)],
        initial_factors: vec![TapeVar::from_f64(0.05), TapeVar::from_f64(-0.02)],
    };
    let model_ok_tv = QrhMatrixRiccatiModel::try_new(&spec_ok_tv).unwrap();
    let cf_ok = model_ok_tv
        .try_ln_char_func(Complex::from_f64(1.5, -0.3), TapeVar::from_f64(0.5))
        .unwrap();
    let g_re = TapeScope::gradient_from(cf_ok.re);
    let g_im = TapeScope::gradient_from(cf_ok.im);
    assert!(g_re.gradient(a_ok_tv).is_finite() && g_im.gradient(a_ok_tv).is_finite());
    drop(guard.stop());

    // 2. Dynamic n = 5 unified SDA primal & adjoint parity (Dual, TapeVar, Dual2 vs central FD).
    let base5 = QrhMatrixRiccatiSpec::with_rough_lift(
        0.36, 0.08, 0.003, 1.15, 0.015, 0.52, -0.85, 0.14, 5, 2.4,
    )
    .unwrap();
    let z5 = Complex::new(2.2, -0.4);
    let t5 = 0.45;
    let eval_f64 = |x: [f64; 11]| -> Complex<f64> {
        let mut weights = base5.factor_weights.clone();
        let mut gammas = base5.factor_mean_reversions.clone();
        let mut y0 = vec![0.04, -0.02, 0.01, -0.015, 0.025];
        weights[0] = x[8];
        gammas[0] = x[9];
        y0[0] = x[10];
        let sp = QrhMatrixRiccatiSpec {
            a: x[0],
            b: x[1],
            c: x[2],
            lambda: x[3],
            theta0: x[4],
            eta: x[5],
            rho: x[6],
            factor_weights: weights,
            factor_mean_reversions: gammas,
            initial_factors: y0,
        };
        QrhMatrixRiccatiModel::try_new(&sp)
            .unwrap()
            .try_ln_char_func(z5, x[7])
            .unwrap()
    };
    let x0 = [
        base5.a,
        base5.b,
        base5.c,
        base5.lambda,
        base5.theta0,
        base5.eta,
        base5.rho,
        t5,
        base5.factor_weights[0],
        base5.factor_mean_reversions[0],
        0.04,
    ];
    let mut w_d = base5
        .factor_weights
        .iter()
        .copied()
        .map(Dual::<11>::from_value)
        .collect::<Vec<_>>();
    let mut g_d = base5
        .factor_mean_reversions
        .iter()
        .copied()
        .map(Dual::<11>::from_value)
        .collect::<Vec<_>>();
    let mut y0_d = [0.04, -0.02, 0.01, -0.015, 0.025]
        .into_iter()
        .map(Dual::<11>::from_value)
        .collect::<Vec<_>>();
    w_d[0] = Dual::variable(x0[8], 8);
    g_d[0] = Dual::variable(x0[9], 9);
    y0_d[0] = Dual::variable(x0[10], 10);
    let sp5_d = QrhMatrixRiccatiSpec {
        a: Dual::variable(x0[0], 0),
        b: Dual::variable(x0[1], 1),
        c: Dual::variable(x0[2], 2),
        lambda: Dual::variable(x0[3], 3),
        theta0: Dual::variable(x0[4], 4),
        eta: Dual::variable(x0[5], 5),
        rho: Dual::variable(x0[6], 6),
        factor_weights: w_d,
        factor_mean_reversions: g_d,
        initial_factors: y0_d,
    };
    let cf5_d = QrhMatrixRiccatiModel::try_new(&sp5_d)
        .unwrap()
        .try_ln_char_func(Complex::from_f64(z5.re, z5.im), Dual::variable(x0[7], 7))
        .unwrap();
    let cf5_0 = eval_f64(x0);
    assert!((cf5_d.re.val - cf5_0.re).abs() < 1e-13);
    assert!((cf5_d.im.val - cf5_0.im).abs() < 1e-13);
    let h = 1e-6;
    for lane in 0..11 {
        let (mut xp, mut xm) = (x0, x0);
        xp[lane] += h;
        xm[lane] -= h;
        let fd = (eval_f64(xp) - eval_f64(xm)) / (2.0 * h);
        assert!(
            (cf5_d.re.d[lane] - fd.re).abs() < 1e-7 * (1.0 + fd.re.abs()),
            "n=5 dynamic adjoint Re lane {lane}: ad={} fd={}",
            cf5_d.re.d[lane],
            fd.re
        );
        assert!(
            (cf5_d.im.d[lane] - fd.im).abs() < 1e-7 * (1.0 + fd.im.abs()),
            "n=5 dynamic adjoint Im lane {lane}: ad={} fd={}",
            cf5_d.im.d[lane],
            fd.im
        );
    }
}

#[test]
fn geometric_lift_survives_close_grid_edges_and_nearly_half_hurst() {
    for (hurst, ratio) in [(0.1, 1_f64.next_up()), (0.5_f64.next_down(), 2.)] {
        let grid = QrhMatrixRiccatiSpec::with_rough_lift(
            0.3, 0.1, 0.01, 1., 0., 0.5, -0.7, hurst, 4, ratio,
        )
        .unwrap();
        assert_eq!(grid.rho, -0.7);
        // Equal bin masses in both limits. At H=1/2 rates become
        // logarithmic means of the geometric interval endpoints.
        for (i, (&w, &g)) in grid
            .factor_weights
            .iter()
            .zip(&grid.factor_mean_reversions)
            .enumerate()
        {
            assert!((w - 0.25).abs() < 5e-16);
            let expected = ratio.powi(i as i32 - 2) * (ratio - 1.) / ratio.ln();
            assert!((g / expected - 1.).abs() < 1e-14);
        }
    }
}

#[test]
fn fast_factors_contribute_to_the_entire_vix_window() {
    let w = 30. / 365.;
    for gamma in [10., 1e3, 1e4, 1e5] {
        let spec = QrhMatrixRiccatiSpec::<f64> {
            a: 1.,
            b: 0.1,
            c: 0.003,
            lambda: 0.5,
            eta: 0.2,
            theta0: 0.,
            factor_weights: vec![1.],
            factor_mean_reversions: vec![gamma],
            initial_factors: vec![0.4],
            ..Default::default()
        };
        let m = QrhMatrixRiccatiModel::try_new(&spec).unwrap();
        let (a, b, c) = m.vix2_quadratic_coefficients(w).unwrap();
        // Scalar Gaussian OU mean and variance integrated analytically.
        let k = gamma + 0.5;
        let d = |x: f64| -(-x).exp_m1() / x;
        let q = d(2. * k * w);
        assert!((a - (0.013 + 0.01 / (2. * k) * (1. - q))).abs() < 1e-13);
        assert!((b[0] / (-0.2 * d(k * w)) - 1.).abs() < 2e-10);
        assert!((c[0] / q - 1.).abs() < 2e-10);
    }
}

#[test]
fn zero_expiry_preserves_the_generator_and_rejects_nonfinite_outputs() {
    use ql_models::ComplexUnitLogCharFunc;
    let c = Dual2::<1>::from_value;
    let t = Dual2::variable(0., 0);
    let spec = QrhMatrixRiccatiSpec {
        a: c(1.),
        b: c(0.),
        c: c(0.01),
        lambda: c(1.),
        eta: c(0.4),
        factor_weights: vec![c(1.)],
        factor_mean_reversions: vec![c(2.)],
        initial_factors: vec![c(0.5)],
        ..Default::default()
    };
    let m = QrhMatrixRiccatiModel::try_new(&spec).unwrap();
    let (means, cov) = m.factor_gaussian_moments(t).unwrap();
    assert!((means[0].d1[0] + 1.5).abs() < 1e-14);
    assert!((means[0].d2[0][0] - 4.5).abs() < 1e-14);
    assert!((cov[0].d1[0] - 0.16).abs() < 1e-14);
    assert!((cov[0].d2[0][0] + 0.96).abs() < 1e-14);
    let cf = m.try_ln_char_func(Complex::from_f64(0.5, 0.), t).unwrap();
    assert!((cf.re.d1[0] + 0.125 * 0.26).abs() < 1e-15);
    assert!((cf.im.d1[0] + 0.25 * 0.26).abs() < 1e-15);
    assert!((m.log_return_cumulants_8(t)[1].d1[0] - 0.26).abs() < 1e-14);
    let bad = QrhMatrixRiccatiSpec::<f64> {
        a: f64::MAX,
        b: 100.,
        ..Default::default()
    };
    assert!(try_price_qrh_matrix_riccati_spx(&bad, 100., &[100.], 0., 0., 0., true, None).is_err());
}

#[test]
fn vix_quadratic_pricing_is_homogeneous_in_volatility_units() {
    let price = |s: f64| {
        let spec = QrhMatrixRiccatiSpec::<f64> {
            a: s * s,
            b: 0.,
            c: 0.,
            lambda: 1.,
            eta: 0.4,
            factor_weights: vec![1.],
            factor_mean_reversions: vec![2.],
            initial_factors: vec![0.],
            ..Default::default()
        };
        try_price_qrh_matrix_riccati_vix(&spec, 0.5, 30. / 365., &[s * 0.2], 1.).unwrap()
    };
    let base = price(1.);
    assert!(base.call_prices[0] > 0.);
    for s in [1e-8, 1e8] {
        let v = price(s);
        assert!((v.vix_future / s - base.vix_future).abs() < 1e-11);
        assert!((v.call_prices[0] / s - base.call_prices[0]).abs() < 1e-11);
        assert!((v.put_prices[0] / s - base.put_prices[0]).abs() < 1e-11);
        assert!((v.implied_vols[0] - base.implied_vols[0]).abs() < 1e-10);
    }
}

#[test]
fn black_limit_resolves_carry_below_the_spot_rounding_unit() {
    let spec = QrhMatrixRiccatiSpec::<f64> {
        a: 0.,
        c: 0.,
        ..Default::default()
    };
    let p =
        try_price_qrh_matrix_riccati_spx(&spec, 1e16, &[1e16], 1e-18, 0., 1., true, None).unwrap();
    assert!((p.option_prices[0] - 0.01).abs() < 1e-16);
    assert_eq!(p.implied_vols[0], 0.);
}

#[test]
fn vix_window_preserves_cross_terms_for_slow_and_fast_factors() {
    let spec = QrhMatrixRiccatiSpec::<f64> {
        a: 1.,
        b: 0.1,
        c: 0.003,
        lambda: 0.,
        factor_weights: vec![0.4, 0.6],
        factor_mean_reversions: vec![0.4, 10000.],
        ..Default::default()
    };
    let w = 30. / 365.;
    let m = QrhMatrixRiccatiModel::try_new(&spec).unwrap();
    let (a, b, g) = m.vix2_quadratic_coefficients(w).unwrap();
    let avg = |k: f64| -(-k * w).exp_m1() / (k * w);
    assert!((a - 0.013).abs() < 1e-14);
    for i in 0..2 {
        assert!((b[i] / (-0.2 * m.weights[i] * avg(m.gammas[i])) - 1.).abs() < 1e-10);
        for j in 0..2 {
            let expected = m.weights[i] * m.weights[j] * avg(m.gammas[i] + m.gammas[j]);
            assert!((g[2 * i + j] / expected - 1.).abs() < 1e-10);
        }
    }
}

#[test]
fn vix_options_match_direct_gaussian_integration_and_wing_bounds() {
    // Conditional integration over independent standard normals, splitting
    // the inner integral at the two roots of W(x) = K².
    let price = |n: usize, eta: f64| {
        let spec = QrhMatrixRiccatiSpec::<f64> {
            a: 1.,
            b: 0.2,
            c: 0.,
            lambda: 1.,
            eta,
            factor_weights: vec![1. / n as f64; n],
            factor_mean_reversions: vec![2., 5.][..n].to_vec(),
            initial_factors: vec![0.; n],
            ..Default::default()
        };
        try_price_qrh_matrix_riccati_vix(
            &spec,
            0.5,
            30. / 365.,
            &[0.1, 0.2, 0.21, 0.7, 1., 2., 1e10],
            1.,
        )
        .unwrap()
    };
    for (n, eta, atm, wing) in [
        (1, 1e-5, 1.4070281196e-6, 0.),
        (2, 1e-5, 1.1502453853136372e-6, 0.),
        (1, 0.4, 0.06146220333894743, 7.924815081722217e-6),
        (2, 0.4, 0.051020698862855915, 2.2077479846393733e-7),
    ] {
        let v = price(n, eta);
        assert!(
            v.call_prices.windows(2).all(|p| p[1] <= p[0] + 1e-16),
            "{:?}",
            v.call_prices
        );
        assert!(
            (v.call_prices[1] - atm).abs() < 2e-12,
            "{:?}",
            v.call_prices
        );
        assert!(
            (v.call_prices[3] - wing).abs() < 1e-13,
            "{:?}",
            v.call_prices
        );
        for ((&k, &call), &put) in v.strikes.iter().zip(&v.call_prices).zip(&v.put_prices) {
            assert!((call - put - (v.vix_future - k)).abs() <= 2e-14 * k);
            assert!(0. <= call && call <= v.vix_future && 0. <= put && put <= k);
        }
    }
}

#[test]
fn vix_at_zero_expiry_retains_conditional_gaussian_risk() {
    type D = Dual2<1>;
    let c = D::from_value;
    let spec = QrhMatrixRiccatiSpec {
        a: c(1.),
        b: c(0.2),
        c: c(0.01),
        lambda: c(1.),
        eta: c(0.4),
        factor_weights: vec![c(1.)],
        factor_mean_reversions: vec![c(2.)],
        initial_factors: vec![c(0.)],
        ..Default::default()
    };
    let w = 30. / 365.;
    let m = QrhMatrixRiccatiModel::try_new(&spec).unwrap();
    let (a, b, g) = m.vix2_quadratic_coefficients(w).unwrap();
    let (a, b, g) = (a.val, b[0].val, g[0].val);
    let r =
        try_price_qrh_matrix_riccati_vix(&spec, D::variable(0., 0), w, &[c(0.1)], c(1.)).unwrap();
    // Y has zero mean and variance v = .16(1-exp(-6t))/6. Expand
    // sqrt(a + b Y + g Y²) through E[Y⁴] = 3v².
    let slope = g / (2. * a.sqrt()) - b * b / (8. * a.powf(1.5));
    let curvature = 6.
        * (-g * g / (8. * a.powf(1.5)) + 3. * b * b * g / (16. * a.powf(2.5))
            - 5. * b.powi(4) / (128. * a.powf(3.5)));
    assert!((r.vix2_mean.d1[0] - 0.16 * g).abs() < 1e-14);
    assert!((r.vix2_variance.d1[0] - 0.16 * b * b).abs() < 1e-14);
    assert!((r.vix_future.d1[0] - 0.16 * slope).abs() < 1e-14);
    assert!((r.vix_future.d2[0][0] - (0.16 * 0.16 * curvature - 0.96 * slope)).abs() < 1e-13);
    assert_eq!(r.call_prices[0].d1, r.vix_future.d1);
}

#[test]
fn vix_future_resolves_a_small_positive_variance_floor() {
    let spec = QrhMatrixRiccatiSpec::<f64> {
        a: 1.,
        b: 0.,
        c: 0.,
        lambda: 1.,
        eta: 1.,
        factor_weights: vec![1.],
        factor_mean_reversions: vec![2.],
        initial_factors: vec![0.],
        ..Default::default()
    };
    // W = c + s² Z², Z standard normal. With x=c/(4s²), the mean
    // of sqrt(W) is c exp(x) (K0(x)+K1(x)) / (2s sqrt(2 pi)).
    for (w, expected) in [
        (1e-10, 0.3175227924582398),
        (1e-6, 0.3175261170242139),
        (1e-4, 0.3177398903585793),
        (1e-3, 0.3191167799276889),
    ] {
        let r = try_price_qrh_matrix_riccati_vix(&spec, 0.5, w, &[0.3], 1.).unwrap();
        assert!(
            (r.vix_future - expected).abs() < 5e-14,
            "{w} {:?}",
            r.vix_future
        );
    }
}

#[test]
fn vix_centers_the_observation_before_squaring() {
    // With no drift and no diffusion, a constant state exactly at b
    // leaves only the variance floor, however small compared to b².
    for (b, x, c) in [(0.2, 0.2, 1e-20), (1e8, 1e8 + 0.001, 0.)] {
        let spec = QrhMatrixRiccatiSpec::<f64> {
            a: 1.,
            b,
            c,
            lambda: 0.,
            eta: 0.,
            factor_weights: vec![1.],
            factor_mean_reversions: vec![0.],
            initial_factors: vec![x],
            ..Default::default()
        };
        let r = try_price_qrh_matrix_riccati_vix(&spec, 0.5, 30. / 365., &[1e-11], 1.).unwrap();
        assert_eq!(r.vix_future, ((x - b) * (x - b) + c).sqrt());
    }
}

#[test]
fn nearly_deterministic_vix_keeps_the_jensen_bound() {
    let spec = QrhMatrixRiccatiSpec::<f64> {
        a: 1.,
        b: 0.2,
        c: 0.,
        lambda: 1.,
        eta: 1e-8,
        factor_weights: vec![1.],
        factor_mean_reversions: vec![0.1],
        initial_factors: vec![0.],
        ..Default::default()
    };
    let r = try_price_qrh_matrix_riccati_vix(&spec, 0.5, 30. / 365., &[0.2], 1.).unwrap();
    assert!(r.vix_future <= r.vix2_mean.sqrt() + 2e-16);
    assert!(r.call_prices[0] > 0.);
}

#[test]
fn stiff_gaussian_limit_matches_spx_transform_and_time_cumulants() {
    use ql_models::ComplexUnitLogCharFunc;
    for speed in [1e8, 1e18] {
        let spec = QrhMatrixRiccatiSpec::<f64> {
            a: 1.,
            b: 0.1,
            c: 0.003,
            lambda: 0.,
            eta: 0.,
            factor_weights: vec![1.],
            factor_mean_reversions: vec![speed],
            initial_factors: vec![0.3],
            ..Default::default()
        };
        let m = QrhMatrixRiccatiModel::try_new(&spec).unwrap();
        // Integrate (.3 exp(-speed t) - .1)² + .003 from 0 to 1.
        let v = 0.013 - 0.06 / speed + 0.09 / (2. * speed);
        let k = m.log_return_cumulants_8(1.);
        assert!(
            (k[0] + v * 0.5).abs() < 2e-15 && (k[1] - v).abs() < 2e-15,
            "{speed} {k:?}"
        );
        assert_eq!(&k[2..], &[0.; 6]);
        let cf = m.try_ln_char_func(Complex::one(), 1.).unwrap();
        assert!((cf.re + v * 0.5).abs() < 2e-15 && (cf.im + v * 0.5).abs() < 2e-15);
    }
}

#[test]
fn coincident_factor_rates_preserve_vix_curvature_as_they_separate() {
    fn price<T: Real>(w: f64, x: T) -> [T; 2] {
        let c = T::from_f64;
        let spec = QrhMatrixRiccatiSpec {
            a: c(1.),
            b: c(0.2),
            c: c(0.01),
            lambda: c(1.),
            eta: c(0.4),
            factor_weights: vec![c(w), c(1. - w)],
            factor_mean_reversions: vec![c(2.) + x, c(2.) - x],
            initial_factors: vec![c(0.), c(0.)],
            ..Default::default()
        };
        let r =
            try_price_qrh_matrix_riccati_vix(&spec, c(0.5), 30. / 365., &[c(0.2)], c(1.)).unwrap();
        [r.vix_future, r.call_prices[0]]
    }
    let h = 0.001;
    for w in [0.2, 0.5, 0.8] {
        let ad = price(w, Dual2::<1>::variable(0., 0));
        let p = price(w, h);
        let m = price(w, -h);
        for i in 0..2 {
            let fd = (p[i] + m[i] - 2. * ad[i].val) / (h * h);
            assert!(
                (ad[i].d2[0][0] - fd).abs() < 2e-8,
                "{w} {i} {fd} {:?}",
                ad[i]
            );
        }
    }
}

#[test]
fn distant_vix_calls_retain_the_gaussian_tail() {
    // Direct standard-normal tail integration after shifting each
    // semi-infinite interval to its quadratic exercise boundary.
    let spec = QrhMatrixRiccatiSpec::<f64> {
        a: 1.,
        b: 0.2,
        c: 0.,
        lambda: 1.,
        eta: 0.4,
        factor_weights: vec![1.],
        factor_mean_reversions: vec![2.],
        initial_factors: vec![0.],
        ..Default::default()
    };
    let v = try_price_qrh_matrix_riccati_vix(&spec, 0.5, 30. / 365., &[1., 2., 4.], 1.).unwrap();
    let expected = [
        2.0169404488615343e-10,
        2.505200064983211e-39,
        1.4217205286131703e-161,
    ];
    for (&c, reference) in v.call_prices.iter().zip(expected) {
        assert!((c / reference - 1.).abs() < 1e-10, "{c:e} {reference:e}");
    }
}

#[test]
fn vix_puts_resolve_the_lower_tail_and_respect_the_innovation_floor() {
    let price = |n: usize, eta: f64| {
        let spec = QrhMatrixRiccatiSpec::<f64> {
            a: 1.,
            b: 0.2,
            c: 0.,
            lambda: 1.,
            eta,
            factor_weights: vec![1. / n as f64; n],
            factor_mean_reversions: vec![2., 5.][..n].to_vec(),
            initial_factors: vec![0.; n],
            ..Default::default()
        };
        try_price_qrh_matrix_riccati_vix(&spec, 0.5, 30. / 365., &[0.01, 0.05, 0.1, 0.17], 1.)
            .unwrap()
    };
    for n in [1, 2] {
        let r = price(n, 0.4);
        assert_eq!(&r.put_prices[..2], &[0., 0.]);
        assert_eq!(&r.implied_vols[..2], &[0., 0.]);
    }
    // Normal integration over the two exercise roots, centered on
    // the endpoint nearest the Gaussian mean.
    let r = price(1, 0.01);
    assert!((r.put_prices[2] / 5.159614385901e-182 - 1.).abs() < 1e-10);
    assert!((r.put_prices[3] / 3.421874747080e-21 - 1.).abs() < 1e-10);
}
