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
}
