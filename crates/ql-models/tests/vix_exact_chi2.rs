use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_models::{
    BatesParams, HestonParams, heston_bates_vix_future_and_option_price,
    try_heston_bates_cir_vix_exact_moments, try_price_heston_bates_vix_exact_chi2,
};
use ql_vol::{implied_black_vol, implied_normal_vol};

#[test]
fn exact_chi2_vix_recovers_cir_moments_jensen_parity_and_upward_smile() {
    let cases = [
        // Feller satisfied (2*kappa*theta / sigma_v^2 = 1.6 > 1)
        (
            "feller_ok",
            BatesParams {
                heston: HestonParams {
                    v0: 0.04,
                    kappa: 2.0,
                    theta: 0.05,
                    sigma_v: 0.35,
                    rho: -0.7,
                },
                lambda: 0.0,
                mu_j: 0.0,
                sigma_j: 0.0,
            },
            0.25,
            false,
        ),
        // Feller strongly violated (2*kappa*theta / sigma_v^2 = 0.25 < 1) + Bates jumps!
        (
            "feller_violated_bates",
            BatesParams {
                heston: HestonParams {
                    v0: 0.035,
                    kappa: 1.5,
                    theta: 0.04,
                    sigma_v: 0.692_820_323,
                    rho: -0.75,
                },
                lambda: 0.4,
                mu_j: -0.08,
                sigma_j: 0.15,
            },
            0.50,
            false,
        ),
        // Jump-dominated Bates regime where b = theta*(1-a) + 2*lambda*(kappa_J - mu_J) creates
        // a genuine upward Black76 VIX smile on K in (sqrt(b), sqrt(2*b))!
        (
            "bates_upward_black_vix_smile",
            BatesParams {
                heston: HestonParams {
                    v0: 0.03,
                    kappa: 2.5,
                    theta: 0.035,
                    sigma_v: 0.40,
                    rho: -0.75,
                },
                lambda: 1.5,
                mu_j: -0.15,
                sigma_j: 0.22,
            },
            0.25,
            true,
        ),
        // Very short expiry (large noncentrality mu >> 40 -> tests Hankel asymptotic branch!)
        (
            "short_expiry_large_mu",
            BatesParams {
                heston: HestonParams {
                    v0: 0.04,
                    kappa: 2.0,
                    theta: 0.04,
                    sigma_v: 0.25,
                    rho: -0.6,
                },
                lambda: 0.1,
                mu_j: -0.05,
                sigma_j: 0.10,
            },
            0.04,
            false,
        ),
        // Near-zero mean reversion kappa -> 0
        (
            "tiny_kappa",
            BatesParams {
                heston: HestonParams {
                    v0: 0.04,
                    kappa: 1e-6,
                    theta: 0.05,
                    sigma_v: 0.30,
                    rho: -0.5,
                },
                lambda: 0.0,
                mu_j: 0.0,
                sigma_j: 0.0,
            },
            0.25,
            false,
        ),
    ];

    let vix_window = 30.0 / 365.0;
    let df = 0.99;

    for (label, p, t, expect_upward_black_smile) in cases {
        let (mean_v, var_v, mean_vix2) =
            try_heston_bates_cir_vix_exact_moments(&p, t, vix_window).unwrap();

        // Exact cancellation-free analytical CIR mean & variance.
        let k = p.heston.kappa;
        let e_kt = (-k * t).exp();
        let dr_kt = if k * t < 1e-7 {
            1.0 - 0.5 * k * t + (k * t) * (k * t) / 6.0
        } else {
            (1.0 - e_kt) / (k * t)
        };
        let ref_mean_v = p.heston.v0 * e_kt + p.heston.theta * (1.0 - e_kt);
        let ref_var_v = p.heston.sigma_v
            * p.heston.sigma_v
            * t
            * dr_kt
            * (p.heston.v0 * e_kt + 0.5 * p.heston.theta * (k * t) * dr_kt);
        assert!(
            (mean_v - ref_mean_v).abs() < 1e-11 * (1.0 + ref_mean_v),
            "{label} E[v_T]: got={mean_v} vs ref={ref_mean_v}"
        );
        assert!(
            (var_v - ref_var_v).abs() < 1e-10 * (1.0 + ref_var_v),
            "{label} Var(v_T): got={var_v} vs ref={ref_var_v}"
        );

        // Put-call parity & strict Jensen inequality across strikes.
        let strikes = if expect_upward_black_smile {
            [0.325, 0.34, 0.355, 0.375, 0.40, 0.43]
        } else {
            [0.05, 0.14, 0.18, 0.22, 0.28, 0.36]
        };
        let mut black_ivs = Vec::new();
        let mut normal_ivs = Vec::new();
        let mut fut_ref: Option<f64> = None;
        for &strike in &strikes {
            let val = try_price_heston_bates_vix_exact_chi2(&p, t, vix_window, strike, df).unwrap();
            if let Some(f0) = fut_ref {
                assert!((val.vix_future - f0).abs() < 1e-15);
            } else {
                fut_ref = Some(val.vix_future);
            }
            // Strict Jensen inequality: E[VIX_T] < sqrt(E[VIX_T^2]).
            assert!(
                val.vix_future < mean_vix2.sqrt() - 1e-6,
                "{label} Jensen failed: fut={} vs sqrt(E[VIX^2])={}",
                val.vix_future,
                mean_vix2.sqrt()
            );
            // Exact put-call parity.
            let parity = df * (val.vix_future - strike);
            assert!(
                ((val.call_price - val.put_price) - parity).abs() < 1e-13,
                "{label} K={strike} parity failed"
            );
            let use_call = strike >= val.vix_future;
            let otm_undisc = (if use_call {
                val.call_price
            } else {
                val.put_price
            }) / df;
            if otm_undisc > 1e-8 {
                let biv =
                    implied_black_vol(val.vix_future, strike, t, otm_undisc, use_call).unwrap();
                let niv =
                    implied_normal_vol(val.vix_future, strike, t, otm_undisc, use_call).unwrap();
                black_ivs.push((strike, biv));
                normal_ivs.push((strike, niv));
            }
        }
        // Normal (Bachelier) VIX smile is strictly upward-sloping whenever b > 0 (since
        // local absolute vol sqrt(a)*sigma_v/2 * sqrt(1 - b/X^2) is strictly increasing in X).
        if normal_ivs.len() >= 3 && p.heston.kappa > 1e-3 {
            let first = normal_ivs.first().unwrap().1;
            let last = normal_ivs.last().unwrap().1;
            assert!(
                last > first + 1e-4,
                "{label} expected upward Normal VIX smile, got normal_ivs={normal_ivs:?}"
            );
        }
        // In the Bates jump-floor regime, Black76 VIX implied vol is genuinely upward-sloping!
        if expect_upward_black_smile {
            assert!(black_ivs.len() >= 3);
            let first = black_ivs.first().unwrap().1;
            let last = black_ivs.last().unwrap().1;
            assert!(
                last > first + 5e-3,
                "{label} expected upward Black76 VIX smile, got black_ivs={black_ivs:?}"
            );
        }
    }

    // Legacy compatibility helper still works identically.
    let p_leg = cases[0].1;
    let legacy = heston_bates_vix_future_and_option_price(&p_leg, 0.25, vix_window, 0.20, df);
    assert!(legacy.vix_future > 0.0 && legacy.call_price > 0.0 && legacy.put_price > 0.0);
}

#[test]
fn exact_chi2_vix_ad_parity_dual_dual2_tapevar_and_rollback() {
    let base_p = |v0: f64, sigma_v: f64| BatesParams {
        heston: HestonParams {
            v0,
            kappa: 1.8,
            theta: 0.045,
            sigma_v,
            rho: -0.7,
        },
        lambda: 0.3,
        mu_j: -0.06,
        sigma_j: 0.12,
    };

    let v0_0 = 0.04_f64;
    let sig_0 = 0.55_f64; // Feller violated (2*1.8*0.045 / 0.55^2 = 0.535 < 1)!
    let t_0 = 0.35_f64;
    let vix_w = 30.0 / 365.0;
    let df_0 = 0.985_f64;

    // Test both OTM put (K = 0.17 < future) and OTM call (K = 0.26 > future).
    for &k_0 in &[0.17_f64, 0.26_f64] {
        let h = 1e-5_f64;
        let eval = |v0: f64, sv: f64, k: f64| {
            let v = try_price_heston_bates_vix_exact_chi2(&base_p(v0, sv), t_0, vix_w, k, df_0)
                .unwrap();
            (v.vix_future, v.call_price, v.put_price)
        };
        let (f0, c0, p0) = eval(v0_0, sig_0, k_0);
        let (f_vp, c_vp, _) = eval(v0_0 + h, sig_0, k_0);
        let (f_vm, c_vm, _) = eval(v0_0 - h, sig_0, k_0);
        let (f_sp, c_sp, _) = eval(v0_0, sig_0 + h, k_0);
        let (f_sm, c_sm, _) = eval(v0_0, sig_0 - h, k_0);
        let (_, c_kp, p_kp) = eval(v0_0, sig_0, k_0 + h);
        let (_, c_km, p_km) = eval(v0_0, sig_0, k_0 - h);

        let b_d2 = BatesParams {
            heston: HestonParams {
                v0: Dual2::<3>::variable(v0_0, 0),
                kappa: Dual2::from_value(1.8),
                theta: Dual2::from_value(0.045),
                sigma_v: Dual2::variable(sig_0, 1),
                rho: Dual2::from_value(-0.7),
            },
            lambda: Dual2::from_value(0.3),
            mu_j: Dual2::from_value(-0.06),
            sigma_j: Dual2::from_value(0.12),
        };
        let res_d2 = try_price_heston_bates_vix_exact_chi2(
            &b_d2,
            Dual2::from_value(t_0),
            vix_w,
            Dual2::variable(k_0, 2),
            Dual2::from_value(df_0),
        )
        .unwrap();

        let fd_f_v = (f_vp - f_vm) / (2.0 * h);
        let fd_f_vv = (f_vp - 2.0 * f0 + f_vm) / (h * h);
        let fd_f_s = (f_sp - f_sm) / (2.0 * h);
        let fd_c_v = (c_vp - c_vm) / (2.0 * h);
        let fd_c_s = (c_sp - c_sm) / (2.0 * h);
        let fd_c_k = (c_kp - c_km) / (2.0 * h);
        let fd_c_kk = (c_kp - 2.0 * c0 + c_km) / (h * h);
        let fd_p_k = (p_kp - p_km) / (2.0 * h);
        let fd_p_kk = (p_kp - 2.0 * p0 + p_km) / (h * h);

        assert!((res_d2.vix_future.d1[0] - fd_f_v).abs() < 1e-6 * (1.0 + fd_f_v.abs()));
        assert!((res_d2.vix_future.d2[0][0] - fd_f_vv).abs() < 1e-3 * (1.0 + fd_f_vv.abs()));
        assert!((res_d2.vix_future.d1[1] - fd_f_s).abs() < 1e-6 * (1.0 + fd_f_s.abs()));
        assert!((res_d2.call_price.d1[0] - fd_c_v).abs() < 1e-6 * (1.0 + fd_c_v.abs()));
        assert!((res_d2.call_price.d1[1] - fd_c_s).abs() < 1e-6 * (1.0 + fd_c_s.abs()));
        assert!((res_d2.call_price.d1[2] - fd_c_k).abs() < 1e-6 * (1.0 + fd_c_k.abs()));
        assert!((res_d2.call_price.d2[2][2] - fd_c_kk).abs() < 1e-3 * (1.0 + fd_c_kk.abs()));
        assert!((res_d2.put_price.d1[2] - fd_p_k).abs() < 1e-6 * (1.0 + fd_p_k.abs()));
        assert!((res_d2.put_price.d2[2][2] - fd_p_kk).abs() < 1e-3 * (1.0 + fd_p_kk.abs()));

        // Dual<1> check.
        let b_d1 = BatesParams {
            heston: HestonParams {
                v0: Dual::<1>::variable(v0_0, 0),
                kappa: Dual::from_value(1.8),
                theta: Dual::from_value(0.045),
                sigma_v: Dual::from_value(sig_0),
                rho: Dual::from_value(-0.7),
            },
            lambda: Dual::from_value(0.3),
            mu_j: Dual::from_value(-0.06),
            sigma_j: Dual::from_value(0.12),
        };
        let res_d1 = try_price_heston_bates_vix_exact_chi2(
            &b_d1,
            Dual::from_value(t_0),
            vix_w,
            Dual::from_value(k_0),
            Dual::from_value(df_0),
        )
        .unwrap();
        assert!((res_d1.call_price.d[0] - res_d2.call_price.d1[0]).abs() < 1e-12);

        // TapeVar reverse-AD check.
        let guard = TapeScope::guard_with_capacity(512_000);
        let v0_tv = TapeScope::with_active(|t| t.input(v0_0));
        let sv_tv = TapeScope::with_active(|t| t.input(sig_0));
        let k_tv = TapeScope::with_active(|t| t.input(k_0));
        let b_tv = BatesParams {
            heston: HestonParams {
                v0: v0_tv,
                kappa: TapeVar::from_f64(1.8),
                theta: TapeVar::from_f64(0.045),
                sigma_v: sv_tv,
                rho: TapeVar::from_f64(-0.7),
            },
            lambda: TapeVar::from_f64(0.3),
            mu_j: TapeVar::from_f64(-0.06),
            sigma_j: TapeVar::from_f64(0.12),
        };
        let res_tv = try_price_heston_bates_vix_exact_chi2(
            &b_tv,
            TapeVar::from_f64(t_0),
            vix_w,
            k_tv,
            TapeVar::from_f64(df_0),
        )
        .unwrap();
        let adj = TapeScope::gradient_from(res_tv.call_price);
        assert!((adj.gradient(v0_tv) - res_d2.call_price.d1[0]).abs() < 1e-11);
        assert!((adj.gradient(sv_tv) - res_d2.call_price.d1[1]).abs() < 1e-11);
        assert!((adj.gradient(k_tv) - res_d2.call_price.d1[2]).abs() < 1e-11);

        // TapeScope::rollback_on_err zero-leak verification on invalid inputs.
        let before = TapeScope::with_active(|t| t.len());
        assert!(
            try_price_heston_bates_vix_exact_chi2(
                &b_tv,
                TapeVar::from_f64(-0.1),
                vix_w,
                k_tv,
                TapeVar::from_f64(df_0),
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        assert!(
            try_price_heston_bates_vix_exact_chi2(
                &b_tv,
                TapeVar::from_f64(t_0),
                vix_w,
                TapeVar::from_f64(f64::NAN),
                TapeVar::from_f64(df_0),
            )
            .is_err()
        );
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
        drop(guard.stop());
    }
}

#[test]
fn exact_chi2_vix_matches_exact_poisson_gamma_mc_and_absorbing_barrier() {
    // Independent exact CIR non-central chi^2 sampler: Y = Gamma(alpha + Poisson(mu), 1).
    struct SplitMix64(u64);
    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn next_u01(&mut self) -> f64 {
            ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
        }
        fn next_normal(&mut self) -> f64 {
            let u1 = self.next_u01();
            let u2 = self.next_u01();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        }
        fn next_poisson(&mut self, mu: f64) -> usize {
            let l = (-mu).exp();
            let mut k = 0usize;
            let mut p = 1.0;
            loop {
                p *= self.next_u01();
                if p <= l {
                    return k;
                }
                k += 1;
            }
        }
        fn next_gamma(&mut self, shape: f64) -> f64 {
            if shape <= 0.0 {
                return 0.0;
            }
            if shape < 1.0 {
                let u = self.next_u01();
                return self.next_gamma(shape + 1.0) * u.powf(1.0 / shape);
            }
            let d = shape - 1.0 / 3.0;
            let c = 1.0 / (9.0 * d).sqrt();
            loop {
                let x = self.next_normal();
                let v = 1.0 + c * x;
                if v <= 0.0 {
                    continue;
                }
                let v3 = v * v * v;
                let u = self.next_u01();
                if u < 1.0 - 0.0331 * (x * x) * (x * x)
                    || u.ln() < 0.5 * x * x + d * (1.0 - v3 + v3.ln())
                {
                    return d * v3;
                }
            }
        }
    }

    // Test both Feller-violated Bates (alpha = 0.25) and absorbing-zero CIR (theta = 0 => alpha = 0).
    let cases = [
        (
            "feller_violated",
            BatesParams {
                heston: HestonParams {
                    v0: 0.04,
                    kappa: 1.5,
                    theta: 0.04,
                    sigma_v: 0.692_820_323,
                    rho: -0.7,
                },
                lambda: 0.3,
                mu_j: -0.08,
                sigma_j: 0.14,
            },
            0.22_f64,
        ),
        (
            "absorbing_alpha0",
            BatesParams {
                heston: HestonParams {
                    v0: 0.04,
                    kappa: 1.5,
                    theta: 0.0,
                    sigma_v: 0.55,
                    rho: -0.7,
                },
                lambda: 0.2,
                mu_j: -0.05,
                sigma_j: 0.12,
            },
            0.16_f64,
        ),
    ];

    let t = 0.5_f64;
    let w = 30.0 / 365.0;
    let df = 0.98_f64;
    for (idx, (label, p, strike)) in cases.iter().enumerate() {
        let exact = try_price_heston_bates_vix_exact_chi2(p, t, w, *strike, df).unwrap();
        let k = p.heston.kappa;
        let a = (1.0 - (-k * w).exp()) / (k * w);
        let kj = (p.mu_j + 0.5 * p.sigma_j * p.sigma_j).exp() - 1.0;
        let b = p.heston.theta * (1.0 - a) + 2.0 * p.lambda * (kj - p.mu_j);
        let sig2 = p.heston.sigma_v * p.heston.sigma_v;
        let c_t = 2.0 * k / (sig2 * (1.0 - (-k * t).exp()));
        let alpha = 2.0 * k * p.heston.theta / sig2;
        let mu = c_t * p.heston.v0 * (-k * t).exp();

        let n_mc = 80_000usize;
        let mut rng = SplitMix64(9001 + idx as u64);
        let (mut f_s, mut f_s2, mut c_s, mut c_s2) = (0.0, 0.0, 0.0, 0.0);
        for _ in 0..n_mc {
            let n = rng.next_poisson(mu);
            let y = rng.next_gamma(alpha + n as f64);
            let vt = y / c_t;
            let vix = (a * vt + b).sqrt();
            let call = df * (vix - *strike).max(0.0);
            f_s += vix;
            f_s2 += vix * vix;
            c_s += call;
            c_s2 += call * call;
        }
        let m = n_mc as f64;
        let f_mc = f_s / m;
        let f_se = ((f_s2 / m - f_mc * f_mc).max(0.0) / m).sqrt();
        let c_mc = c_s / m;
        let c_se = ((c_s2 / m - c_mc * c_mc).max(0.0) / m).sqrt();
        assert!(
            (exact.vix_future - f_mc).abs() <= 3.0 * f_se,
            "{label} future: exact={}, mc={f_mc}, se={f_se}",
            exact.vix_future
        );
        assert!(
            (exact.call_price - c_mc).abs() <= 3.0 * c_se,
            "{label} call: exact={}, mc={c_mc}, se={c_se}",
            exact.call_price
        );
    }
}

#[test]
fn exact_chi2_vix_preserves_unit_mass_for_small_positive_feller_alpha_and_smooth_zero_limit() {
    // Small positive Feller parameter alpha = 2*kappa*theta/sigma_v^2 = 0.004444.
    let p_small_alpha = BatesParams {
        heston: HestonParams {
            v0: 0.04,
            kappa: 0.25,
            theta: 0.02,
            sigma_v: 1.50,
            rho: -0.7,
        },
        lambda: 0.5,
        mu_j: -0.10,
        sigma_j: 0.15,
    };
    let (ev, varv, _) =
        try_heston_bates_cir_vix_exact_moments(&p_small_alpha, 0.50, 30.0 / 365.0).unwrap();
    let e_exact = 0.02 + (0.04 - 0.02) * (-0.25_f64 * 0.50).exp();
    assert!(
        (ev - e_exact).abs() < 1e-10,
        "E[v_T] mismatch: {ev} vs {e_exact}"
    );
    assert!(varv > 0.0);

    let rep = try_price_heston_bates_vix_exact_chi2(&p_small_alpha, 0.50, 30.0 / 365.0, 0.11, 1.0)
        .unwrap();
    // VIX_T >= sqrt(b) > 0.1236 almost surely, so VIX future > 0.16 and put at K = 0.11 is 0.
    assert!(
        (rep.vix_future - 0.162225).abs() < 5e-4,
        "small-alpha vix_future={}",
        rep.vix_future
    );
    assert_eq!(rep.put_price, 0.0);
    assert!((rep.call_price - (rep.vix_future - 0.11)).abs() < 1e-12);

    // Continuity as kappa -> 0^+ (alpha -> 0^+): tiny kappa must match kappa = 0 smoothly.
    let make_tiny = |kappa: f64| BatesParams {
        heston: HestonParams {
            v0: 0.04,
            kappa,
            theta: 0.05,
            sigma_v: 0.30,
            rho: -0.7,
        },
        lambda: 0.0,
        mu_j: 0.0,
        sigma_j: 0.0,
    };
    let r_zero =
        try_price_heston_bates_vix_exact_chi2(&make_tiny(0.0), 0.25, 30.0 / 365.0, 0.14, 0.99)
            .unwrap();
    let r_tiny =
        try_price_heston_bates_vix_exact_chi2(&make_tiny(1e-6), 0.25, 30.0 / 365.0, 0.14, 0.99)
            .unwrap();
    assert!(
        (r_tiny.put_price - r_zero.put_price).abs() < 1e-5,
        "alpha->0^+ put discontinuity: tiny={} vs zero={}",
        r_tiny.put_price,
        r_zero.put_price
    );
    assert!((r_tiny.vix_future - r_zero.vix_future).abs() < 1e-5);
}
