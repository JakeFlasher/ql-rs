use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_models::{
    ControlVariateAdMode, ForwardVarianceCurve, RbergomiTurboConfig, RbergomiTurboError,
    TurboRoughBergomiParams, try_price_rbergomi_turbo, try_price_rbergomi_turbo_strip,
    try_volterra_far_field_direct_convolve, try_volterra_far_field_fft_convolve,
};
use ql_vol::black_scholes_price;

fn fd_central(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x + h) - f(x - h)) / (2.0 * h)
}

fn fd_second(f: impl Fn(f64) -> f64, x: f64, h: f64) -> f64 {
    (f(x + h) - 2.0 * f(x) + f(x - h)) / (h * h)
}

#[test]
fn forward_variance_curve_construction_bootstrap_and_exact_integrals() {
    // 1. Flat curve
    let flat = ForwardVarianceCurve::flat(0.045_f64).unwrap();
    assert!(flat.knot_times().is_empty());
    assert_eq!(flat.forward_variances(), &[0.045]);
    assert!((flat.value_at(0.0).unwrap() - 0.045).abs() < 1e-15);
    assert!((flat.value_at(3.5).unwrap() - 0.045).abs() < 1e-15);
    assert!((flat.integrated_variance(2.25).unwrap() - 0.045 * 2.25).abs() < 1e-15);

    // 2. Piecewise-constant curve bootstrapped from an observed variance swap term structure
    let maturities = [0.25, 0.60, 1.0, 2.0];
    let var_swaps = [0.032, 0.040, 0.048, 0.055];
    let curve =
        ForwardVarianceCurve::try_from_variance_swap_curve(&maturities, &var_swaps).unwrap();
    for (&t, &vs) in maturities.iter().zip(var_swaps.iter()) {
        let exact_int = curve.integrated_variance(t).unwrap();
        assert!(
            (exact_int - vs * t).abs() < 1e-14,
            "variance swap mismatch at T={t}: got {exact_int}, expected {}",
            vs * t
        );
    }

    // 3. Step averages sum exactly to integrated_variance even when knots misalign with grid
    let expiry = 1.37;
    let n_steps = 37;
    let avg = curve.step_average_variances(expiry, n_steps).unwrap();
    let dt = expiry / (n_steps as f64);
    let step_sum: f64 = avg.iter().sum::<f64>() * dt;
    let exact = curve.integrated_variance(expiry).unwrap();
    assert!(
        (step_sum - exact).abs() < 1e-14,
        "step_sum={step_sum}, exact={exact}"
    );

    // 4. Calendar arbitrage (decreasing total variance) must be rejected
    let arb = ForwardVarianceCurve::try_from_variance_swap_curve(&[0.5, 1.0], &[0.08, 0.03]);
    assert!(matches!(arb, Err(RbergomiTurboError::InvalidCurve(_))));

    // 5. Non-increasing knots, non-positive levels, length mismatch, NaN rejected
    assert!(ForwardVarianceCurve::flat(0.0_f64).is_err());
    assert!(ForwardVarianceCurve::flat(-0.04_f64).is_err());
    assert!(ForwardVarianceCurve::flat(f64::NAN).is_err());
    assert!(ForwardVarianceCurve::<f64>::try_piecewise(vec![], vec![]).is_err());
    assert!(ForwardVarianceCurve::try_piecewise(vec![0.5, 0.5], vec![0.04, 0.05]).is_err());
    assert!(ForwardVarianceCurve::try_piecewise(vec![0.5, 0.3], vec![0.04, 0.05]).is_err());
    assert!(ForwardVarianceCurve::try_piecewise(vec![0.0, 0.5], vec![0.04, 0.05]).is_err());
    assert!(ForwardVarianceCurve::try_piecewise(vec![0.5], vec![0.04, 0.05]).is_err());
    assert!(ForwardVarianceCurve::try_piecewise(vec![0.5], vec![-0.01]).is_err());
}

#[test]
fn eta_zero_exact_black_scholes_recovery_piecewise_xi0() {
    // Non-flat piecewise curve whose knots deliberately misalign with the time grid
    let curve =
        ForwardVarianceCurve::try_piecewise(vec![0.17, 0.53, 1.11], vec![0.025, 0.062, 0.038])
            .unwrap();
    let spot = 100.0;
    let expiry = 1.0;
    let rate = 0.035;
    let div_yield = 0.012;
    let strikes = [75.0, 90.0, 100.0, 110.0, 130.0];

    let total_var = curve.integrated_variance(expiry).unwrap();
    let bs_sigma = (total_var / expiry).sqrt();

    for &rho in &[-0.85, 0.0, 0.55, -1.0] {
        for &is_call in &[true, false] {
            let params = TurboRoughBergomiParams {
                xi0_curve: curve.clone(),
                eta: 0.0,
                rho,
                hurst: 0.09,
            };
            let cfg = RbergomiTurboConfig {
                n_steps: 32,
                n_paths: 512,
                seed: 777,
                ad_mode: ControlVariateAdMode::DifferentiableAlpha,
                compute_implied_vols: true,
            };
            let res = try_price_rbergomi_turbo_strip(
                spot, &strikes, expiry, rate, div_yield, &params, is_call, &cfg,
            )
            .unwrap();

            assert!(
                (res.sample_mean_integrated_variance - total_var).abs() < 1e-14,
                "exact deterministic integrated variance failed at eta=0"
            );
            for (i, &k) in strikes.iter().enumerate() {
                let bs = black_scholes_price(spot, k, bs_sigma, expiry, rate, div_yield, is_call);
                assert!(
                    (res.prices[i] - bs).abs() < 1e-12,
                    "eta=0 BS recovery failed (rho={rho}, call={is_call}, K={k}): got {}, bs={bs}, diff={}",
                    res.prices[i],
                    (res.prices[i] - bs).abs()
                );
                if let Some(iv) = res.implied_vols[i] {
                    assert!(
                        (iv - bs_sigma).abs() < 1e-11,
                        "eta=0 IV recovery failed (rho={rho}, call={is_call}, K={k}): got {iv}, bs={bs_sigma}"
                    );
                }
            }
        }
    }

    // Even with minimal n_paths = 2 (1 antithetic pair), fixed-weight CV recovers BS to < 1e-12!
    let params = TurboRoughBergomiParams {
        xi0_curve: curve,
        eta: 0.0,
        rho: -0.7,
        hurst: 0.12,
    };
    let min_cfg = RbergomiTurboConfig {
        n_steps: 16,
        n_paths: 2,
        seed: 19,
        ..RbergomiTurboConfig::default()
    };
    let res = try_price_rbergomi_turbo(
        spot, 100.0, expiry, rate, div_yield, &params, true, &min_cfg,
    )
    .unwrap();
    let bs = black_scholes_price(spot, 100.0, bs_sigma, expiry, rate, div_yield, true);
    assert!((res.price - bs).abs() < 1e-12);
}

#[test]
fn volterra_fft_convolution_exact_parity_vs_direct_sum_and_ad() {
    // Test multiple non-power-of-two and power-of-two sizes
    for &n in &[2usize, 7, 32, 65, 128] {
        let shocks: Vec<f64> = (0..n)
            .map(|i| (i as f64 + 1.3).sin() * 1.73 - (i as f64 * 0.41).cos() * 0.91)
            .collect();

        for &h in &[0.04, 0.10, 0.25, 0.45] {
            let fft = try_volterra_far_field_fft_convolve(h, &shocks).unwrap();
            let direct = try_volterra_far_field_direct_convolve(h, &shocks).unwrap();
            assert_eq!(fft.len(), n);
            assert_eq!(direct.len(), n);
            for i in 0..n {
                assert!(
                    (fft[i] - direct[i]).abs() < 1e-12,
                    "FFT vs direct mismatch at n={n}, H={h}, i={i}: fft={}, direct={}",
                    fft[i],
                    direct[i]
                );
            }
        }
    }

    // AD parity in Dual<1>, Dual2<1>, and TapeVar for Hurst H!
    let n = 45;
    let shocks: Vec<f64> = (0..n)
        .map(|i| (i as f64 * 0.73 + 0.2).sin() * 1.4)
        .collect();
    let h0 = 0.12;

    let fft_d2 = try_volterra_far_field_fft_convolve(Dual2::<1>::variable(h0, 0), &shocks).unwrap();
    let dir_d2 =
        try_volterra_far_field_direct_convolve(Dual2::<1>::variable(h0, 0), &shocks).unwrap();
    for i in 0..n {
        assert!((fft_d2[i].val - dir_d2[i].val).abs() < 1e-12);
        assert!((fft_d2[i].d1[0] - dir_d2[i].d1[0]).abs() < 1e-11);
        assert!((fft_d2[i].d2[0][0] - dir_d2[i].d2[0][0]).abs() < 1e-10);
    }

    // TapeVar reverse-mode parity against Dual2 first derivative
    let guard = TapeScope::guard();
    let h_tv = TapeScope::with_active(|t| t.input(h0));
    let fft_tv = try_volterra_far_field_fft_convolve(h_tv, &shocks).unwrap();
    let sum_tv = fft_tv.iter().copied().fold(TapeVar::zero(), |a, b| a + b);
    let mut tape = guard.stop().unwrap();
    let adj = tape.gradient_from(sum_tv);
    let grad_h = adj.gradient(h_tv);
    tape.clear();
    let expected_d1: f64 = dir_d2.iter().map(|x| x.d1[0]).sum();
    assert!((grad_h - expected_d1).abs() < 1e-11);
}

#[test]
fn exact_variance_expectation_and_martingale_across_hurst_and_piecewise_xi0() {
    let curve =
        ForwardVarianceCurve::try_piecewise(vec![0.25, 0.65, 1.20], vec![0.030, 0.055, 0.042])
            .unwrap();
    let spot = 100.0;
    let expiry = 1.0;
    let rate = 0.04;
    let div_yield = 0.015;
    let target_var = curve.integrated_variance(expiry).unwrap();
    let target_fwd = spot * ((rate - div_yield) * expiry).exp();

    for &hurst in &[0.07, 0.12, 0.30] {
        let params = TurboRoughBergomiParams {
            xi0_curve: curve.clone(),
            eta: 1.5,
            rho: -0.75,
            hurst,
        };
        let cfg = RbergomiTurboConfig {
            n_steps: 64,
            n_paths: 8_192,
            seed: 2026 + (hurst * 1000.0) as u64,
            ad_mode: ControlVariateAdMode::DifferentiableAlpha,
            compute_implied_vols: true,
        };
        let res = try_price_rbergomi_turbo_strip(
            spot,
            &[85.0, 100.0, 115.0],
            expiry,
            rate,
            div_yield,
            &params,
            true,
            &cfg,
        )
        .unwrap();

        assert!((res.target_integrated_variance - target_var).abs() < 1e-15);
        assert!((res.forward - target_fwd).abs() < 1e-13);

        // E[I_T] == \int_0^T \xi_0(s) ds within 3.5 MC SE
        let var_z = (res.sample_mean_integrated_variance - target_var).abs()
            / res.integrated_variance_se.max(1e-15);
        assert!(
            var_z < 3.5,
            "H={hurst}: variance expectation z-score too large: z={var_z}, mean={}, target={target_var}, se={}",
            res.sample_mean_integrated_variance,
            res.integrated_variance_se
        );

        // E[S_T^\parallel] == F within 3.5 MC SE
        let spot_z =
            (res.sample_mean_parallel_spot - target_fwd).abs() / res.parallel_spot_se.max(1e-15);
        assert!(
            spot_z < 3.5,
            "H={hurst}: martingale spot z-score too large: z={spot_z}, mean={}, fwd={target_fwd}, se={}",
            res.sample_mean_parallel_spot,
            res.parallel_spot_se
        );

        // Put-call parity check at every strike using identical seed
        let res_put = try_price_rbergomi_turbo_strip(
            spot,
            &[85.0, 100.0, 115.0],
            expiry,
            rate,
            div_yield,
            &params,
            false,
            &cfg,
        )
        .unwrap();
        for (i, &k) in [85.0, 100.0, 115.0].iter().enumerate() {
            let pcp_err =
                ((res.prices[i] - res_put.prices[i]) - res.discount * (res.forward - k)).abs();
            // Turbocharged call and put use independent cross-fitted CV weights, so PCP holds
            // to within a tiny fraction of combined SE (and exact in expectation).
            let comb_se = (res.standard_errors[i].powi(2) + res_put.standard_errors[i].powi(2))
                .sqrt()
                .max(1e-12);
            assert!(
                pcp_err < 3.5 * comb_se + 1e-10,
                "H={hurst}, K={k}: put-call parity mismatch {pcp_err} vs se {comb_se}"
            );
        }
    }
}

#[test]
fn turbocharged_unbiasedness_variance_reduction_and_rough_atm_skew_power_law() {
    // 1. Unbiasedness & variance reduction vs naive conditional BS across strikes
    let curve = ForwardVarianceCurve::try_piecewise(vec![0.3, 1.0], vec![0.035, 0.050]).unwrap();
    let params = TurboRoughBergomiParams {
        xi0_curve: curve,
        eta: 1.6,
        rho: -0.85,
        hurst: 0.08,
    };
    let strikes = [80.0, 90.0, 100.0, 110.0, 120.0];
    let cfg = RbergomiTurboConfig {
        n_steps: 64,
        n_paths: 8_192,
        seed: 31415,
        ad_mode: ControlVariateAdMode::DifferentiableAlpha,
        compute_implied_vols: true,
    };
    let res = try_price_rbergomi_turbo_strip(100.0, &strikes, 1.0, 0.02, 0.0, &params, true, &cfg)
        .unwrap();

    for (i, &k) in strikes.iter().enumerate() {
        // Turbo and naive conditional BS agree within combined MC SE (unbiasedness).
        let diff = (res.prices[i] - res.naive_cond_bs_prices[i]).abs();
        let bound = 3.5 * res.naive_standard_errors[i].max(res.standard_errors[i]) + 1e-12;
        assert!(
            diff < bound,
            "K={k}: turbo={} vs naive={} differ by {diff} > {bound}",
            res.prices[i],
            res.naive_cond_bs_prices[i]
        );
        // Strong variance reduction across the entire strike strip (even deep 20% OTM calls)
        assert!(
            res.variance_reduction_ratios[i] > 3.0,
            "K={k}: expected strong variance reduction (>3x), got {:.2}x (se={}, naive_se={})",
            res.variance_reduction_ratios[i],
            res.standard_errors[i],
            res.naive_standard_errors[i]
        );
        assert!(res.implied_vols[i].is_some());
    }
    // Deep ITM / ATM see massive variance reduction (>30x ITM, >15x ATM) on top of antithetic cond-BS
    assert!(
        res.variance_reduction_ratios[0] > 30.0 && res.variance_reduction_ratios[2] > 15.0,
        "expected >30x ITM and >15x ATM VRR, got {:?}",
        res.variance_reduction_ratios
    );

    // Also verify variance reduction in uncorrelated regime (rho = 0) via variance-swap control I_T - \bar{V}
    let params_rho0 = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::flat(0.04).unwrap(),
        eta: 1.2,
        rho: 0.0,
        hurst: 0.12,
    };
    let res_rho0 =
        try_price_rbergomi_turbo(100.0, 100.0, 1.0, 0.0, 0.0, &params_rho0, true, &cfg).unwrap();
    assert!(
        res_rho0.variance_reduction_ratio > 5.0,
        "rho=0 variance-swap CV should reduce variance strongly, got {:.2}x",
        res_rho0.variance_reduction_ratio
    );

    // 2. Rough ATM skew power-law blow-up: |\psi(T)| \propto T^{H - 0.5} as T \downarrow 0
    let h_skew = 0.07;
    let expected_slope = h_skew - 0.5; // -0.43
    let skew_params = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::flat(0.04).unwrap(),
        eta: 1.5,
        rho: -0.8,
        hurst: h_skew,
    };
    let skew_cfg = RbergomiTurboConfig {
        n_steps: 64,
        n_paths: 4_096,
        seed: 9001,
        ad_mode: ControlVariateAdMode::DifferentiableAlpha,
        compute_implied_vols: true,
    };
    let expiries = [0.02, 0.05, 0.10, 0.25, 0.50];
    let mut log_t = Vec::new();
    let mut log_abs_skew = Vec::new();
    let mut prev_abs_skew = f64::INFINITY;
    for &t in &expiries {
        // Choose log-moneyness step proportional to \sqrt{T} so strikes stay near ATM across scales.
        let dk = 0.03 * t.sqrt();
        let k_lo = 100.0 * (-dk).exp();
        let k_hi = 100.0 * dk.exp();
        let out = try_price_rbergomi_turbo_strip(
            100.0,
            &[k_lo, k_hi],
            t,
            0.0,
            0.0,
            &skew_params,
            true,
            &skew_cfg,
        )
        .unwrap();
        let iv_lo = out.implied_vols[0].unwrap();
        let iv_hi = out.implied_vols[1].unwrap();
        let skew = (iv_hi - iv_lo) / (2.0 * dk);
        assert!(skew < 0.0, "negative rho must induce negative ATM skew");
        let abs_skew = skew.abs();
        assert!(
            abs_skew < prev_abs_skew,
            "ATM skew magnitude must blow up strictly as T decreases: T={t}, |psi|={abs_skew}, prev={prev_abs_skew}"
        );
        prev_abs_skew = abs_skew;
        log_t.push(t.ln());
        log_abs_skew.push(abs_skew.ln());
    }
    // Linear regression slope of ln|\psi(T)| vs ln(T)
    let m = log_t.len() as f64;
    let mean_x = log_t.iter().sum::<f64>() / m;
    let mean_y = log_abs_skew.iter().sum::<f64>() / m;
    let cov: f64 = log_t
        .iter()
        .zip(log_abs_skew.iter())
        .map(|(x, y)| (x - mean_x) * (y - mean_y))
        .sum();
    let var: f64 = log_t.iter().map(|x| (x - mean_x).powi(2)).sum();
    let empirical_slope = cov / var;
    assert!(
        (empirical_slope - expected_slope).abs() < 0.08,
        "rough ATM skew power-law slope mismatch: empirical={empirical_slope:.4}, expected={expected_slope:.4}"
    );
}

#[test]
fn full_ad_sensitivity_parity_dual_dual2_tapevar_for_hurst_eta_rho_spot_and_xi_buckets() {
    let spot0 = 100.0;
    let strike0 = 96.0;
    let expiry0 = 0.75;
    let rate0 = 0.03;
    let div0 = 0.01;
    let knots = vec![0.25, 0.55, 1.0];
    let xi0 = [0.032, 0.048, 0.040];
    let eta0 = 1.1;
    let rho0 = -0.72;
    let hurst0 = 0.14;

    let cfg = RbergomiTurboConfig {
        n_steps: 24,
        n_paths: 128,
        seed: 12345,
        ad_mode: ControlVariateAdMode::DifferentiableAlpha,
        compute_implied_vols: true,
    };

    let eval_f64 = |s: f64, eta: f64, rho: f64, h: f64, xi: [f64; 3]| -> (f64, f64) {
        let curve = ForwardVarianceCurve::try_piecewise(knots.clone(), xi.to_vec()).unwrap();
        let params = TurboRoughBergomiParams {
            xi0_curve: curve,
            eta,
            rho,
            hurst: h,
        };
        let out = try_price_rbergomi_turbo(s, strike0, expiry0, rate0, div0, &params, true, &cfg)
            .unwrap();
        (out.price, out.implied_vol.unwrap())
    };

    // Central FD reference for every parameter (both price AND IFT implied vol!)
    let h_s = 1e-4;
    let h_p = 1e-5;
    let fd_price = [
        fd_central(|x| eval_f64(x, eta0, rho0, hurst0, xi0).0, spot0, h_s),
        fd_central(|x| eval_f64(spot0, x, rho0, hurst0, xi0).0, eta0, h_p),
        fd_central(|x| eval_f64(spot0, eta0, x, hurst0, xi0).0, rho0, h_p),
        fd_central(|x| eval_f64(spot0, eta0, rho0, x, xi0).0, hurst0, h_p),
        fd_central(
            |x| eval_f64(spot0, eta0, rho0, hurst0, [x, xi0[1], xi0[2]]).0,
            xi0[0],
            h_p,
        ),
        fd_central(
            |x| eval_f64(spot0, eta0, rho0, hurst0, [xi0[0], x, xi0[2]]).0,
            xi0[1],
            h_p,
        ),
        fd_central(
            |x| eval_f64(spot0, eta0, rho0, hurst0, [xi0[0], xi0[1], x]).0,
            xi0[2],
            h_p,
        ),
    ];
    let fd_iv = [
        fd_central(|x| eval_f64(x, eta0, rho0, hurst0, xi0).1, spot0, h_s),
        fd_central(|x| eval_f64(spot0, x, rho0, hurst0, xi0).1, eta0, h_p),
        fd_central(|x| eval_f64(spot0, eta0, x, hurst0, xi0).1, rho0, h_p),
        fd_central(|x| eval_f64(spot0, eta0, rho0, x, xi0).1, hurst0, h_p),
        fd_central(
            |x| eval_f64(spot0, eta0, rho0, hurst0, [x, xi0[1], xi0[2]]).1,
            xi0[0],
            h_p,
        ),
        fd_central(
            |x| eval_f64(spot0, eta0, rho0, hurst0, [xi0[0], x, xi0[2]]).1,
            xi0[1],
            h_p,
        ),
        fd_central(
            |x| eval_f64(spot0, eta0, rho0, hurst0, [xi0[0], xi0[1], x]).1,
            xi0[2],
            h_p,
        ),
    ];

    // 1. Forward-mode Dual<7> across all 7 parameters simultaneously
    let s_d = Dual::<7>::variable(spot0, 0);
    let eta_d = Dual::<7>::variable(eta0, 1);
    let rho_d = Dual::<7>::variable(rho0, 2);
    let h_d = Dual::<7>::variable(hurst0, 3);
    let xi_d = vec![
        Dual::<7>::variable(xi0[0], 4),
        Dual::<7>::variable(xi0[1], 5),
        Dual::<7>::variable(xi0[2], 6),
    ];
    let params_d = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::try_piecewise(knots.clone(), xi_d).unwrap(),
        eta: eta_d,
        rho: rho_d,
        hurst: h_d,
    };
    let out_d = try_price_rbergomi_turbo(
        s_d,
        Dual::from_f64(strike0),
        Dual::from_f64(expiry0),
        Dual::from_f64(rate0),
        Dual::from_f64(div0),
        &params_d,
        true,
        &cfg,
    )
    .unwrap();
    let iv_d = out_d.implied_vol.unwrap();
    for idx in 0..7 {
        let tol_p = 1e-6 * (1.0 + fd_price[idx].abs());
        let tol_iv = 1e-6 * (1.0 + fd_iv[idx].abs());
        assert!(
            (out_d.price.d[idx] - fd_price[idx]).abs() < tol_p,
            "Dual price deriv[{idx}] mismatch: ad={}, fd={}",
            out_d.price.d[idx],
            fd_price[idx]
        );
        assert!(
            (iv_d.d[idx] - fd_iv[idx]).abs() < tol_iv,
            "Dual IV deriv[{idx}] mismatch: ad={}, fd={}",
            iv_d.d[idx],
            fd_iv[idx]
        );
    }

    // 2. Second-order Dual2<2> for (Hurst H, eta) — first & second derivatives + mixed cross-partial!
    let fd_hh = fd_second(|x| eval_f64(spot0, eta0, rho0, x, xi0).0, hurst0, 1e-4);
    let fd_ee = fd_second(|x| eval_f64(spot0, x, rho0, hurst0, xi0).0, eta0, 1e-4);
    let fd_he = (eval_f64(spot0, eta0 + 1e-4, rho0, hurst0 + 1e-4, xi0).0
        - eval_f64(spot0, eta0 + 1e-4, rho0, hurst0 - 1e-4, xi0).0
        - eval_f64(spot0, eta0 - 1e-4, rho0, hurst0 + 1e-4, xi0).0
        + eval_f64(spot0, eta0 - 1e-4, rho0, hurst0 - 1e-4, xi0).0)
        / (4.0 * 1e-8);

    let params_d2 = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::try_piecewise(
            knots.clone(),
            xi0.iter().map(|&v| Dual2::<2>::from_f64(v)).collect(),
        )
        .unwrap(),
        eta: Dual2::<2>::variable(eta0, 1),
        rho: Dual2::<2>::from_f64(rho0),
        hurst: Dual2::<2>::variable(hurst0, 0),
    };
    let out_d2 = try_price_rbergomi_turbo(
        Dual2::from_f64(spot0),
        Dual2::from_f64(strike0),
        Dual2::from_f64(expiry0),
        Dual2::from_f64(rate0),
        Dual2::from_f64(div0),
        &params_d2,
        true,
        &cfg,
    )
    .unwrap();
    assert!((out_d2.price.d1[0] - fd_price[3]).abs() < 1e-6 * (1.0 + fd_price[3].abs()));
    assert!((out_d2.price.d1[1] - fd_price[1]).abs() < 1e-6 * (1.0 + fd_price[1].abs()));
    assert!(
        (out_d2.price.d2[0][0] - fd_hh).abs() < 1e-4 * (1.0 + fd_hh.abs()),
        "d2P/dH^2 mismatch: ad={}, fd={fd_hh}",
        out_d2.price.d2[0][0]
    );
    assert!(
        (out_d2.price.d2[1][1] - fd_ee).abs() < 1e-4 * (1.0 + fd_ee.abs()),
        "d2P/deta^2 mismatch: ad={}, fd={fd_ee}",
        out_d2.price.d2[1][1]
    );
    assert!(
        (out_d2.price.d2[0][1] - fd_he).abs() < 1e-4 * (1.0 + fd_he.abs()),
        "d2P/dHdeta mismatch: ad={}, fd={fd_he}",
        out_d2.price.d2[0][1]
    );

    // 3. Reverse-mode TapeVar across all 7 inputs simultaneously (price + IFT implied vol)
    {
        let guard = TapeScope::guard();
        let [s_t, eta_t, rho_t, h_t, xi0_t, xi1_t, xi2_t] = TapeScope::with_active(|t| {
            [
                t.input(spot0),
                t.input(eta0),
                t.input(rho0),
                t.input(hurst0),
                t.input(xi0[0]),
                t.input(xi0[1]),
                t.input(xi0[2]),
            ]
        });
        let params_t = TurboRoughBergomiParams {
            xi0_curve: ForwardVarianceCurve::try_piecewise(
                knots.clone(),
                vec![xi0_t, xi1_t, xi2_t],
            )
            .unwrap(),
            eta: eta_t,
            rho: rho_t,
            hurst: h_t,
        };
        let out_t = try_price_rbergomi_turbo(
            s_t,
            TapeVar::from_f64(strike0),
            TapeVar::from_f64(expiry0),
            TapeVar::from_f64(rate0),
            TapeVar::from_f64(div0),
            &params_t,
            true,
            &cfg,
        )
        .unwrap();
        let iv_t = out_t.implied_vol.unwrap();
        let vars = [s_t, eta_t, rho_t, h_t, xi0_t, xi1_t, xi2_t];
        let mut tape = guard.stop().unwrap();
        let adj_p = tape.gradient_from(out_t.price);
        for idx in 0..7 {
            let g = adj_p.gradient(vars[idx]);
            assert!(
                (g - out_d.price.d[idx]).abs() < 1e-10 * (1.0 + out_d.price.d[idx].abs()),
                "TapeVar vs Dual price grad[{idx}] mismatch: tv={g}, dual={}",
                out_d.price.d[idx]
            );
        }
        let adj_iv = tape.gradient_from(iv_t);
        for idx in 0..7 {
            let g = adj_iv.gradient(vars[idx]);
            assert!(
                (g - iv_d.d[idx]).abs() < 1e-10 * (1.0 + iv_d.d[idx].abs()),
                "TapeVar vs Dual IV grad[{idx}] mismatch: tv={g}, dual={}",
                iv_d.d[idx]
            );
        }
        tape.clear();
    }

    // 4. FrozenAlpha AD mode: verify finite, unbiased gradient matching TapeVar vs Dual identically
    let frozen_cfg = RbergomiTurboConfig {
        ad_mode: ControlVariateAdMode::FrozenAlpha,
        ..cfg
    };
    let out_frozen_d = try_price_rbergomi_turbo(
        s_d,
        Dual::from_f64(strike0),
        Dual::from_f64(expiry0),
        Dual::from_f64(rate0),
        Dual::from_f64(div0),
        &params_d,
        true,
        &frozen_cfg,
    )
    .unwrap();
    {
        let guard = TapeScope::guard();
        let [s_t, eta_t, rho_t, h_t, xi0_t, xi1_t, xi2_t] = TapeScope::with_active(|t| {
            [
                t.input(spot0),
                t.input(eta0),
                t.input(rho0),
                t.input(hurst0),
                t.input(xi0[0]),
                t.input(xi0[1]),
                t.input(xi0[2]),
            ]
        });
        let params_t = TurboRoughBergomiParams {
            xi0_curve: ForwardVarianceCurve::try_piecewise(knots, vec![xi0_t, xi1_t, xi2_t])
                .unwrap(),
            eta: eta_t,
            rho: rho_t,
            hurst: h_t,
        };
        let out_t = try_price_rbergomi_turbo(
            s_t,
            TapeVar::from_f64(strike0),
            TapeVar::from_f64(expiry0),
            TapeVar::from_f64(rate0),
            TapeVar::from_f64(div0),
            &params_t,
            true,
            &frozen_cfg,
        )
        .unwrap();
        let vars = [s_t, eta_t, rho_t, h_t, xi0_t, xi1_t, xi2_t];
        let mut tape = guard.stop().unwrap();
        let adj = tape.gradient_from(out_t.price);
        for idx in 0..7 {
            let g = adj.gradient(vars[idx]);
            assert!(
                (g - out_frozen_d.price.d[idx]).abs()
                    < 1e-10 * (1.0 + out_frozen_d.price.d[idx].abs()),
                "FrozenAlpha TapeVar vs Dual mismatch[{idx}]"
            );
        }
        tape.clear();
    }
}

#[test]
fn edge_cases_validation_nonfinite_lanes_and_tape_rollback() {
    // 1. Expiry == 0 exact intrinsic payoff + AD delta
    let params_d = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::flat(Dual::<1>::from_f64(0.04)).unwrap(),
        eta: Dual::from_f64(1.4),
        rho: Dual::from_f64(-0.7),
        hurst: Dual::from_f64(0.10),
    };
    let cfg = RbergomiTurboConfig::default();
    let zero_t = try_price_rbergomi_turbo_strip(
        Dual::<1>::variable(105.0, 0),
        &[Dual::from_f64(100.0), Dual::from_f64(110.0)],
        Dual::from_f64(0.0),
        Dual::from_f64(0.05),
        Dual::from_f64(0.0),
        &params_d,
        true,
        &cfg,
    )
    .unwrap();
    assert!((zero_t.prices[0].val - 5.0).abs() < 1e-15);
    assert!((zero_t.prices[0].d[0] - 1.0).abs() < 1e-15);
    assert!((zero_t.prices[1].val - 0.0).abs() < 1e-15);
    assert!(zero_t.implied_vols[0].is_none());
    assert!(zero_t.implied_vols[1].is_none());

    // 2. Non-finite derivative lane rejection in Dual
    let bad_lane = Dual::<1> {
        val: 0.10,
        d: [f64::NAN],
    };
    let bad_params = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::flat(Dual::from_f64(0.04)).unwrap(),
        eta: Dual::from_f64(1.0),
        rho: Dual::from_f64(-0.7),
        hurst: bad_lane,
    };
    assert!(
        try_price_rbergomi_turbo(
            Dual::from_f64(100.0),
            Dual::from_f64(100.0),
            Dual::from_f64(1.0),
            Dual::from_f64(0.02),
            Dual::from_f64(0.0),
            &bad_params,
            true,
            &cfg,
        )
        .is_err()
    );

    // 3. Boundary validation errors
    let ok_params = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::flat(0.04_f64).unwrap(),
        eta: 1.0,
        rho: -0.7,
        hurst: 0.1,
    };
    assert!(try_price_rbergomi_turbo(0.0, 100.0, 1.0, 0.0, 0.0, &ok_params, true, &cfg).is_err());
    assert!(try_price_rbergomi_turbo(100.0, -5.0, 1.0, 0.0, 0.0, &ok_params, true, &cfg).is_err());
    assert!(
        try_price_rbergomi_turbo(100.0, 100.0, -0.1, 0.0, 0.0, &ok_params, true, &cfg).is_err()
    );
    assert!(
        try_price_rbergomi_turbo_strip(100.0, &[], 1.0, 0.0, 0.0, &ok_params, true, &cfg).is_err()
    );
    assert!(
        try_price_rbergomi_turbo(
            100.0,
            100.0,
            1.0,
            0.0,
            0.0,
            &TurboRoughBergomiParams {
                hurst: 0.5,
                ..ok_params.clone()
            },
            true,
            &cfg
        )
        .is_err()
    );
    assert!(
        try_price_rbergomi_turbo(
            100.0,
            100.0,
            1.0,
            0.0,
            0.0,
            &TurboRoughBergomiParams {
                hurst: 0.0,
                ..ok_params.clone()
            },
            true,
            &cfg
        )
        .is_err()
    );
    assert!(
        try_price_rbergomi_turbo(
            100.0,
            100.0,
            1.0,
            0.0,
            0.0,
            &TurboRoughBergomiParams {
                rho: -1.01,
                ..ok_params.clone()
            },
            true,
            &cfg
        )
        .is_err()
    );
    assert!(
        try_price_rbergomi_turbo(
            100.0,
            100.0,
            1.0,
            0.0,
            0.0,
            &TurboRoughBergomiParams {
                eta: -0.1,
                ..ok_params.clone()
            },
            true,
            &cfg
        )
        .is_err()
    );
    let price = |expiry, n_steps, n_paths| {
        let edge = RbergomiTurboConfig {
            n_steps,
            n_paths,
            ..cfg
        };
        try_price_rbergomi_turbo(100.0, 100.0, expiry, 0.0, 0.0, &ok_params, true, &edge)
    };
    for (expiry, steps, paths) in [
        (1., 1, cfg.n_paths),
        (1., cfg.n_steps, 1),
        (0., 2, usize::MAX),
        (1., 2, usize::MAX - 1),
        (1., usize::MAX - 1, 2),
    ] {
        assert!(matches!(
            price(expiry, steps, paths),
            Err(RbergomiTurboError::InvalidInput(_))
        ));
    }
    // At expiry only the rounded path count must fit. No simulation buffers are needed.
    assert_eq!(
        price(0., 2, usize::MAX - 2).unwrap().effective_paths,
        usize::MAX - 1
    );
    assert!(matches!(
        ok_params.xi0_curve.step_average_variances(1., usize::MAX),
        Err(RbergomiTurboError::InvalidInput(_))
    ));
    #[cfg(target_pointer_width = "64")]
    {
        let mut edge = RbergomiTurboConfig {
            n_steps: u32::MAX as usize + 1,
            ..cfg
        };
        edge.validate().unwrap();
        edge.n_steps += 1;
        assert!(matches!(
            edge.validate(),
            Err(RbergomiTurboError::InvalidInput(_))
        ));
    }

    // 4. TapeScope::rollback_on_err zero-leak verification across error paths
    {
        let _guard = TapeScope::guard();
        let [s_t, v1, v2, h_t] = TapeScope::with_active(|t| {
            [t.input(100.0), t.input(0.08), t.input(0.02), t.input(0.1)]
        });
        let before = TapeScope::with_active(|t| t.len());

        // (a) Bootstrap fails at bucket 2 AFTER bucket 1 allocates tape ops
        assert!(
            ForwardVarianceCurve::try_from_variance_swap_curve(&[0.5, 1.0], &[v1, v2]).is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // (b) Strip pricing fails on invalid second strike / invalid config
        let ok_t = TurboRoughBergomiParams {
            xi0_curve: ForwardVarianceCurve::flat(v1).unwrap(),
            eta: TapeVar::from_f64(1.0),
            rho: TapeVar::from_f64(-0.7),
            hurst: h_t,
        };
        let before_price = TapeScope::with_active(|t| t.len());
        assert!(
            try_price_rbergomi_turbo_strip(
                s_t,
                &[TapeVar::from_f64(100.0), TapeVar::from_f64(-10.0)],
                TapeVar::from_f64(1.0),
                TapeVar::from_f64(0.02),
                TapeVar::from_f64(0.0),
                &ok_t,
                true,
                &cfg,
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before_price);

        // (c) Volterra FFT fails on non-finite shock after checking hurst
        assert!(try_volterra_far_field_fft_convolve(h_t, &[1.0, f64::NAN]).is_err());
        assert_eq!(TapeScope::with_active(|t| t.len()), before_price);
    }

    // 5. Extreme boundary regimes: H near 0 and 0.5, |rho| == 1 with eta > 0, n_steps == 2,
    //    odd n_paths (fixed-CV n_paths = 3, 7 and 1-CV n_paths = 20)
    for &h in &[0.005, 0.495] {
        for &rho in &[-1.0, 1.0] {
            let p = TurboRoughBergomiParams {
                xi0_curve: ForwardVarianceCurve::flat(0.04_f64).unwrap(),
                eta: 1.2,
                rho,
                hurst: h,
            };
            for &(n_paths, expected_eff) in &[(3usize, 4usize), (7, 8), (20, 20)] {
                let edge_cfg = RbergomiTurboConfig {
                    n_steps: 2,
                    n_paths,
                    seed: 88,
                    ad_mode: ControlVariateAdMode::DifferentiableAlpha,
                    compute_implied_vols: false,
                };
                let out =
                    try_price_rbergomi_turbo(100.0, 100.0, 0.5, 0.02, 0.0, &p, true, &edge_cfg)
                        .unwrap();
                assert_eq!(out.effective_paths, expected_eff);
                assert!(out.price.is_finite() && out.price >= 0.0);
                assert!(out.implied_vol.is_none());
            }
        }
    }

    // 6. End-to-end AD from observed variance-swap term structure through bootstrap & pricing
    let mats = [0.25, 0.75, 1.50];
    let vs0 = [0.030, 0.042, 0.050];
    let ad_cfg = RbergomiTurboConfig {
        n_steps: 20,
        n_paths: 96,
        seed: 555,
        ad_mode: ControlVariateAdMode::DifferentiableAlpha,
        compute_implied_vols: true,
    };
    let eval_vs = |vs: [f64; 3]| -> f64 {
        let c = ForwardVarianceCurve::try_from_variance_swap_curve(&mats, &vs).unwrap();
        let p = TurboRoughBergomiParams {
            xi0_curve: c,
            eta: 1.0,
            rho: -0.7,
            hurst: 0.12,
        };
        try_price_rbergomi_turbo(100.0, 98.0, 1.0, 0.02, 0.0, &p, true, &ad_cfg)
            .unwrap()
            .price
    };
    let fd_vs = [
        fd_central(|x| eval_vs([x, vs0[1], vs0[2]]), vs0[0], 1e-5),
        fd_central(|x| eval_vs([vs0[0], x, vs0[2]]), vs0[1], 1e-5),
        fd_central(|x| eval_vs([vs0[0], vs0[1], x]), vs0[2], 1e-5),
    ];
    let guard = TapeScope::guard();
    let [v0_t, v1_t, v2_t] =
        TapeScope::with_active(|t| [t.input(vs0[0]), t.input(vs0[1]), t.input(vs0[2])]);
    let c_t =
        ForwardVarianceCurve::try_from_variance_swap_curve(&mats, &[v0_t, v1_t, v2_t]).unwrap();
    let p_t = TurboRoughBergomiParams {
        xi0_curve: c_t,
        eta: TapeVar::from_f64(1.0),
        rho: TapeVar::from_f64(-0.7),
        hurst: TapeVar::from_f64(0.12),
    };
    let out_vs = try_price_rbergomi_turbo(
        TapeVar::from_f64(100.0),
        TapeVar::from_f64(98.0),
        TapeVar::from_f64(1.0),
        TapeVar::from_f64(0.02),
        TapeVar::from_f64(0.0),
        &p_t,
        true,
        &ad_cfg,
    )
    .unwrap();
    let mut tape = guard.stop().unwrap();
    let adj = tape.gradient_from(out_vs.price);
    for (idx, &v) in [v0_t, v1_t, v2_t].iter().enumerate() {
        let g = adj.gradient(v);
        assert!(
            (g - fd_vs[idx]).abs() < 1e-6 * (1.0 + fd_vs[idx].abs()),
            "variance-swap bucket[{idx}] AD mismatch: tv={g}, fd={}",
            fd_vs[idx]
        );
    }
    tape.clear();

    // 7. Grid-aligned interior knots must preserve exact AD expiry (Theta) telescoping.
    let aligned_curve = ForwardVarianceCurve::try_piecewise(
        vec![0.25, 0.50, 1.50],
        vec![
            Dual::<1>::from_f64(0.02),
            Dual::<1>::from_f64(0.04),
            Dual::<1>::from_f64(0.09),
        ],
    )
    .unwrap();
    let aligned_params = TurboRoughBergomiParams {
        xi0_curve: aligned_curve,
        eta: Dual::from_f64(0.0),
        rho: Dual::from_f64(-0.7),
        hurst: Dual::from_f64(0.10),
    };
    let aligned_cfg = RbergomiTurboConfig {
        n_steps: 64,
        n_paths: 64,
        seed: 707,
        ad_mode: ControlVariateAdMode::DifferentiableAlpha,
        compute_implied_vols: false,
    };
    let t_var = Dual::<1>::variable(1.0, 0);
    let aligned_out = try_price_rbergomi_turbo(
        Dual::from_f64(100.0),
        Dual::from_f64(100.0),
        t_var,
        Dual::from_f64(0.0),
        Dual::from_f64(0.0),
        &aligned_params,
        true,
        &aligned_cfg,
    )
    .unwrap();
    let exact_theta = {
        let v_bar_d = Dual::<1>::variable(1.0, 0) * 0.09 - 0.03;
        let sigma_d = (v_bar_d / Dual::<1>::variable(1.0, 0)).sqrt();
        black_scholes_price(
            Dual::from_f64(100.0),
            Dual::from_f64(100.0),
            sigma_d,
            Dual::variable(1.0, 0),
            Dual::from_f64(0.0),
            Dual::from_f64(0.0),
            true,
        )
        .d[0]
    };
    assert!(
        (aligned_out.price.d[0] - exact_theta).abs() < 1e-10,
        "aligned-knot AD Theta mismatch: got {}, exact {exact_theta}",
        aligned_out.price.d[0]
    );

    // 8. Smooth C^infty ridge CV weights: small |rho| and small eta have bounded, FD-accurate
    //    Dual2 derivatives and zero primal jump across rho = 0 in both AD modes.
    for ad_mode in [
        ControlVariateAdMode::DifferentiableAlpha,
        ControlVariateAdMode::FrozenAlpha,
    ] {
        let reg_cfg = RbergomiTurboConfig {
            n_steps: 32,
            n_paths: 128,
            seed: 808,
            ad_mode,
            compute_implied_vols: false,
        };
        for &rho0 in &[0.0, 1e-6, 1e-3] {
            let p_d2 = TurboRoughBergomiParams {
                xi0_curve: ForwardVarianceCurve::flat(Dual2::<1>::from_f64(0.04)).unwrap(),
                eta: Dual2::from_f64(1.2),
                rho: Dual2::variable(rho0, 0),
                hurst: Dual2::from_f64(0.10),
            };
            let out_d2 = try_price_rbergomi_turbo(
                Dual2::from_f64(100.0),
                Dual2::from_f64(100.0),
                Dual2::from_f64(1.0),
                Dual2::from_f64(0.0),
                Dual2::from_f64(0.0),
                &p_d2,
                true,
                &reg_cfg,
            )
            .unwrap();
            assert!(out_d2.price.all_lanes_finite());
            assert!(
                out_d2.price.d1[0].abs() < 50.0 && out_d2.price.d2[0][0].abs() < 200.0,
                "unbounded small-rho AD ({ad_mode:?}, rho={rho0}): d1={}, d2={}",
                out_d2.price.d1[0],
                out_d2.price.d2[0][0]
            );
            if matches!(ad_mode, ControlVariateAdMode::DifferentiableAlpha) {
                let fd_rho = fd_central(
                    |r| {
                        let pf = TurboRoughBergomiParams {
                            xi0_curve: ForwardVarianceCurve::flat(0.04).unwrap(),
                            eta: 1.2,
                            rho: r,
                            hurst: 0.10,
                        };
                        try_price_rbergomi_turbo(100.0, 100.0, 1.0, 0.0, 0.0, &pf, true, &reg_cfg)
                            .unwrap()
                            .price
                    },
                    rho0,
                    1e-5,
                );
                assert!(
                    (out_d2.price.d1[0] - fd_rho).abs() < 1e-4 * (1.0 + fd_rho.abs()),
                    "small-rho dP/drho mismatch at rho={rho0}: d2={}, fd={fd_rho}",
                    out_d2.price.d1[0]
                );
            }
        }
        for &eta0 in &[0.0, 1e-6] {
            let p_d2 = TurboRoughBergomiParams {
                xi0_curve: ForwardVarianceCurve::flat(Dual2::<1>::from_f64(0.04)).unwrap(),
                eta: Dual2::variable(eta0, 0),
                rho: Dual2::from_f64(-0.7),
                hurst: Dual2::from_f64(0.10),
            };
            let out_d2 = try_price_rbergomi_turbo(
                Dual2::from_f64(100.0),
                Dual2::from_f64(100.0),
                Dual2::from_f64(1.0),
                Dual2::from_f64(0.0),
                Dual2::from_f64(0.0),
                &p_d2,
                true,
                &reg_cfg,
            )
            .unwrap();
            assert!(out_d2.price.all_lanes_finite());
            assert!(
                out_d2.price.d1[0].abs() < 50.0 && out_d2.price.d2[0][0].abs() < 200.0,
                "unbounded small-eta AD ({ad_mode:?}, eta={eta0}): d1={}, d2={}",
                out_d2.price.d1[0],
                out_d2.price.d2[0][0]
            );
        }
    }

    // 9. Overflowing finite inputs (rate = 800, eta = 200) must return Err and roll back tape.
    let guard_ovf = TapeScope::guard();
    let spot_ovf = TapeScope::with_active(|t| t.input(100.0));
    let len_before_ovf = TapeScope::with_active(|t| t.len());
    let p_ovf_rate = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::flat(TapeVar::from_f64(0.04)).unwrap(),
        eta: TapeVar::from_f64(1.0),
        rho: TapeVar::from_f64(-0.7),
        hurst: TapeVar::from_f64(0.10),
    };
    assert!(
        try_price_rbergomi_turbo(
            spot_ovf,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(800.0),
            TapeVar::from_f64(0.0),
            &p_ovf_rate,
            true,
            &ad_cfg,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before_ovf);
    let p_ovf_eta = TurboRoughBergomiParams {
        eta: TapeVar::from_f64(1e200),
        ..p_ovf_rate
    };
    assert!(
        try_price_rbergomi_turbo(
            spot_ovf,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(1.0),
            TapeVar::from_f64(0.0),
            TapeVar::from_f64(0.0),
            &p_ovf_eta,
            true,
            &ad_cfg,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), len_before_ovf);
    if let Some(mut t) = guard_ovf.stop() {
        t.clear();
    }
}

#[test]
fn blp_projection_matches_cell_integrals_and_three_step_compensation() {
    // BLP Proposition 2.8 gives the L2 projection as the cell mean.
    let mut impulse = [0.; 33];
    impulse[0] = 1.;
    for h in [0.01_f64, 0.1, 0.49] {
        let u = Dual::<1>::variable(h, 0);
        let direct = try_volterra_far_field_direct_convolve(u, &impulse).unwrap();
        let fft = try_volterra_far_field_fft_convolve(u, &impulse).unwrap();
        for k in 2..impulse.len() {
            let weight = |h: f64| {
                let b = h + 0.5;
                (2. * h).sqrt() * ((k as f64).powf(b) - ((k - 1) as f64).powf(b)) / b
            };
            for v in [direct[k], fft[k]] {
                assert!((v.val - weight(h)).abs() < 2e-14);
                assert!((v.d[0] - fd_central(weight, h, 1e-6)).abs() < 2e-8);
            }
        }
    }

    // One antithetic pair with rho=0 makes the parallel spot deterministic.
    // The third variance uses the variance of the projected kernel, not t^(2H).
    let h = 0.1_f64;
    let c = (2. * h).sqrt() / (0.5 + h);
    let s = (1. - c * c).sqrt();
    let w = c * (2_f64.powf(h + 0.5) - 1.);
    let rng = ql_math::PhiloxRng::new(42);
    let a = rng.normal4(0, 0);
    let b = rng.normal4(0, 1);
    let e = 1.9 * (1. / 3_f64).powf(h);
    let v = |sign: f64| {
        let y1 = sign * e * (c * a[0] + s * a[1]);
        let y2 = sign * e * (c * b[0] + s * b[1] + w * a[0]);
        0.04 / 3. * (1. + (y1 - 0.5 * e * e).exp() + (y2 - 0.5 * e * e * (1. + w * w)).exp())
    };
    let p = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::flat(0.04).unwrap(),
        eta: 1.9,
        rho: 0.,
        hurst: h,
    };
    let cfg = RbergomiTurboConfig {
        n_steps: 3,
        n_paths: 2,
        seed: 42,
        ..Default::default()
    };
    let out = try_price_rbergomi_turbo(1., 1., 1., 0., 0., &p, true, &cfg).unwrap();
    assert!((out.sample_mean_integrated_variance - 0.5 * (v(1.) + v(-1.))).abs() < 1e-14);
}

#[test]
fn turbo_control_variates_and_diagnostics_are_independent_of_currency_units() {
    let p = TurboRoughBergomiParams {
        xi0_curve: ForwardVarianceCurve::flat(0.04).unwrap(),
        eta: 1.9,
        rho: -0.8,
        hurst: 0.1,
    };
    let cfg = RbergomiTurboConfig {
        n_steps: 32,
        n_paths: 256,
        ..Default::default()
    };
    let price = |s| try_price_rbergomi_turbo(s, s, 1., 0., 0., &p, true, &cfg).unwrap();
    let r = price(1.);
    for s in [1e-15, 1e-170, 1e170] {
        let v = price(s);
        assert!((v.price / s - r.price).abs() < 1e-13);
        assert!((v.standard_error / s - r.standard_error).abs() < 1e-13);
        assert!((v.parallel_spot_se / s - r.parallel_spot_se).abs() < 1e-13);
        assert!((v.variance_reduction_ratio - r.variance_reduction_ratio).abs() < 1e-10);
        assert!((v.implied_vol.unwrap() - r.implied_vol.unwrap()).abs() < 1e-12);
    }
}

#[test]
fn checked_curve_and_volterra_overflow_roll_back_tape() {
    let _guard = TapeScope::guard();
    let c = TapeVar::from_f64;
    let h = TapeScope::with_active(|t| t.input(0.4));
    let xi = ForwardVarianceCurve::flat(c(1e308)).unwrap();
    let t = TapeScope::with_active(|t| t.input(2.));
    let before = TapeScope::with_active(|t| t.len());
    assert!(xi.integrated_variance(t).is_err());
    assert!(try_volterra_far_field_fft_convolve(h, &[1e308; 8]).is_err());
    assert!(try_volterra_far_field_direct_convolve(h, &[1e308; 8]).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let curve = ForwardVarianceCurve::try_piecewise(vec![0.1], vec![1e308]).unwrap();
    for x in curve.step_average_variances(4., 2).unwrap() {
        assert_eq!(x, 1e308);
    }
}

#[test]
fn variance_swap_bootstrap_keeps_adjacent_bucket_value_and_shared_risk() {
    let time = [1., 1_f64.next_up()];
    let flat = Dual2::<1>::variable(0.04, 0);
    let curve = ForwardVarianceCurve::try_from_variance_swap_curve(&time, &[flat, flat]).unwrap();
    assert_eq!(curve.forward_variances().len(), 2);
    for rate in curve.forward_variances() {
        assert_eq!(rate.into_parts(), flat.into_parts());
    }

    // The total variance difference is positive but smaller than half a
    // rounding unit of either product. One rate ulp divided by dt is 1/32.
    let lower = 0.04_f64.next_down();
    let curve = ForwardVarianceCurve::try_from_variance_swap_curve(&time, &[0.04, lower]).unwrap();
    assert_eq!(curve.forward_variances()[1], lower - 1. / 32.);
    let invalid =
        ForwardVarianceCurve::try_from_variance_swap_curve(&time, &[0.04, lower.next_down()]);
    assert!(matches!(invalid, Err(RbergomiTurboError::InvalidCurve(_))));
}

#[test]
fn turbo_conditional_black_preserves_sub_ulp_carry_and_forward_spreads() {
    type D = Dual2<1>;
    let c = D::from_value;
    let cfg = RbergomiTurboConfig {
        n_steps: 4,
        n_paths: 64,
        seed: 42,
        compute_implied_vols: true,
        ..Default::default()
    };
    let spot = c(1e16);
    let growth = D::variable(1., 0) * 1e-18;
    for rho in [-0.8, 0., 1.] {
        let p = TurboRoughBergomiParams {
            xi0_curve: ForwardVarianceCurve::flat(c(1e-36)).unwrap(),
            eta: c(0.),
            rho: c(rho),
            hurst: c(0.1),
        };
        for call in [false, true] {
            let z =
                try_price_rbergomi_turbo(spot, spot, c(1.), growth, c(0.), &p, call, &cfg).unwrap();
            let exact = black_scholes_price(spot, spot, c(1e-18), c(1.), growth, c(0.), call);
            for (a, b) in [
                (z.price.val, exact.val),
                (z.price.d1[0], exact.d1[0]),
                (z.price.d2[0][0], exact.d2[0][0]),
            ] {
                assert!((a - b).abs() < 2e-14, "{rho} {a} vs {b}");
            }
            if rho == 0. {
                assert!((z.naive_cond_bs_price.val - exact.val).abs() < 2e-14);
            }
            let implied = z.implied_vol.unwrap();
            assert!(
                (implied.val / 1e-18 - 1.).abs() < 2e-12 && implied.d1[0].abs() < 1e-30,
                "{implied:?}"
            );
        }
    }
}

#[test]
fn turbo_piecewise_averages_keep_the_right_expiry_derivative_at_interior_grid_knots() {
    let c = Dual2::<1>::from_value;
    let curve = ForwardVarianceCurve::try_piecewise(vec![0.5, 1.], vec![c(0.02), c(0.06)]).unwrap();
    let t = Dual2::variable(1., 0);
    let a = curve.step_average_variances(t, 2).unwrap();
    assert!((a[0].d1[0] - 0.04).abs() < 1e-15);
    assert!((a[0].d2[0][0] + 0.08).abs() < 1e-15);
    assert!(a[1].d1[0].abs() < 1e-15 && a[1].d2[0][0].abs() < 1e-15);
    let tiny = curve.step_average_variances(c(1e-320), 7).unwrap();
    assert!(tiny.iter().all(|z| (z.val - 0.02).abs() < 1e-15));
}
