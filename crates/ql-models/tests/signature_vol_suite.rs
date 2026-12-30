use nalgebra::DMatrix;
use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_math::PhiloxRng;
use ql_math::quadrature::gauss_legendre;
use ql_models::*;

fn rel_err(got: f64, expected: f64) -> f64 {
    (got - expected).abs() / expected.abs().max(1.0)
}

/// 4th-order Richardson-extrapolated central finite difference of $f(w) = \ln \phi(-i w)$
/// at $w = 0$ giving exact 4th cumulant $c_4 = f^{(4)}(0)$ ($O(h^6)$ truncation error).
fn fd_fourth_cumulant(f: impl Fn(f64) -> f64, h: f64) -> f64 {
    // 7-point O(h^4) central stencil for f^(4)(0):
    // (-f(3h) + 12f(2h) - 39f(h) + 56f(0) - 39f(-h) + 12f(-2h) - f(-3h)) / (6 h^4)
    let f0 = f(0.0);
    let s1 = f(h) + f(-h);
    let s2 = f(2.0 * h) + f(-2.0 * h);
    let s3 = f(3.0 * h) + f(-3.0 * h);
    (-s3 + 12.0 * s2 - 39.0 * s1 + 56.0 * f0) / (6.0 * h.powi(4))
}

// ============================================================================
// Part 1: Deferred Closure A7 (cos.rs exact 4th cumulant c4)
// ============================================================================

#[test]
fn a7_exact_fourth_cumulant_matches_fourth_order_central_fd_heston_bates_double_heston() {
    let heston_cases = [
        // Standard regime (kappa * T >= 0.1)
        (
            HestonParams {
                v0: 0.04,
                kappa: 1.8,
                theta: 0.05,
                sigma_v: 0.65,
                rho: -0.75,
            },
            1.25,
            3e-2,
        ),
        // Short-T fat-tailed regime (kappa * T < 0.1, |sigma_v| > 1e-3)
        (
            HestonParams {
                v0: 0.04,
                kappa: 1.5,
                theta: 0.04,
                sigma_v: 2.5,
                rho: -0.85,
            },
            0.02,
            4e-2,
        ),
        // Zero mean-reversion boundary (kappa = 0)
        (
            HestonParams {
                v0: 0.05,
                kappa: 0.0,
                theta: 0.06,
                sigma_v: 0.55,
                rho: -0.60,
            },
            0.50,
            3e-2,
        ),
        // Black-Scholes zero vol-of-vol limit (sigma_v = 0)
        (
            HestonParams {
                v0: 0.04,
                kappa: 2.0,
                theta: 0.06,
                sigma_v: 0.0,
                rho: -0.7,
            },
            0.80,
            3e-2,
        ),
    ];

    for (h, expiry, step) in heston_cases {
        let c4_exact = h.log_return_cumulants_8(expiry)[3];
        let c4_fd = fd_fourth_cumulant(
            |w| {
                h.ln_char_func_unit_forward(Complex::new(0.0, -w), expiry)
                    .re
            },
            step,
        );
        if h.sigma_v == 0.0 {
            assert!(
                c4_exact.abs() < 1e-14 && c4_fd.abs() < 1e-10,
                "BS limit c4 should vanish: exact={c4_exact}, fd={c4_fd}"
            );
        } else {
            assert!(
                rel_err(c4_exact, c4_fd) < 1e-8,
                "Heston c4 mismatch (T={expiry}, kappa={}): exact={c4_exact:.12e} vs fd={c4_fd:.12e}",
                h.kappa
            );
        }
    }

    // Bates exact c4 = Heston c4 + lambda * T * (mu^4 + 6*mu^2*sig^2 + 3*sig^4)
    let bates = BatesParams {
        heston: HestonParams {
            v0: 0.04,
            kappa: 2.0,
            theta: 0.05,
            sigma_v: 0.7,
            rho: -0.7,
        },
        lambda: 3.0,
        mu_j: -0.15,
        sigma_j: 0.35,
    };
    let t_bates = 0.05;
    let c4_bates_poly = bates.log_return_cumulants_8(t_bates)[3];
    let mu2 = bates.mu_j * bates.mu_j;
    let sig2 = bates.sigma_j * bates.sigma_j;
    let c4_bates_formula = bates.heston.log_return_cumulants_8(t_bates)[3]
        + bates.lambda * (mu2 * mu2 + 6.0 * mu2 * sig2 + 3.0 * sig2 * sig2) * t_bates;
    let c4_bates_fd = fd_fourth_cumulant(
        |w| {
            bates
                .ln_char_func_unit_forward(Complex::new(0.0, -w), t_bates)
                .re
        },
        2e-2,
    );
    assert!(
        rel_err(c4_bates_formula, c4_bates_poly) < 1e-14,
        "Bates closed formula vs poly9: {c4_bates_formula} vs {c4_bates_poly}"
    );
    assert!(
        rel_err(c4_bates_formula, c4_bates_fd) < 1e-8,
        "Bates c4 vs 4th-order FD: {c4_bates_formula} vs {c4_bates_fd}"
    );

    // DoubleHeston exact c4 = c4(factor1) + c4(factor2)
    let dh = DoubleHestonParams {
        factor1: HestonParams {
            v0: 0.03,
            kappa: 2.2,
            theta: 0.035,
            sigma_v: 1.4,
            rho: -0.80,
        },
        factor2: HestonParams {
            v0: 0.02,
            kappa: 0.4,
            theta: 0.025,
            sigma_v: 0.85,
            rho: -0.45,
        },
    };
    let t_dh = 0.25;
    let c4_dh_exact = dh.log_return_cumulants_8(t_dh)[3];
    let c4_dh_fd = fd_fourth_cumulant(
        |w| dh.ln_char_func_unit_forward(Complex::new(0.0, -w), t_dh).re,
        1.5e-2,
    );
    assert!(
        rel_err(c4_dh_exact, c4_dh_fd) < 1e-8,
        "DoubleHeston c4 vs 4th-order FD: {c4_dh_exact} vs {c4_dh_fd}"
    );
}

#[test]
fn a7_fat_tailed_short_t_heston_bates_double_heston_cos_matches_contour_and_certified_cos() {
    let spot = 100.0;
    let rate = 0.03;
    let div = 0.01;
    let contour_cfg = OptimalContourConfig::default();
    let cert_cfg = CertifiedCosConfig {
        max_terms: 16_384,
        ..CertifiedCosConfig::default()
    };
    let engine = CosHestonEngine {
        n_terms: 1024,
        l_trunc: 12.0,
    };

    // 1. Fat-tailed short-T Heston (T = 0.02, sigma_v = 2.5, rho = -0.85)
    let h_fat = HestonParams {
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma_v: 2.5,
        rho: -0.85,
    };
    let t_h = 0.02;
    let strikes_h = [88.0, 94.0, 100.0, 106.0, 112.0];
    for is_call in [true, false] {
        let contour = try_price_optimal_contour_strip(
            &h_fat,
            spot,
            &strikes_h,
            rate,
            div,
            t_h,
            is_call,
            &contour_cfg,
        )
        .unwrap();
        let (certified, _) = try_certified_cos_price_strip(
            &h_fat, spot, &strikes_h, rate, div, t_h, is_call, &cert_cfg,
        )
        .unwrap();
        let cos_strip = engine.price_strikes(&h_fat, spot, rate, div, t_h, &strikes_h, is_call);
        for (i, &k) in strikes_h.iter().enumerate() {
            let cos_single = engine.price(&h_fat, spot, k, rate, div, t_h, is_call);
            assert!(
                (cos_single - contour[i]).abs() < 1e-6,
                "Fat short-T Heston K={k} call={is_call}: cos={cos_single} vs contour={}",
                contour[i]
            );
            assert!(
                (cos_strip[i] - contour[i]).abs() < 1e-6,
                "Fat short-T Heston strip K={k} call={is_call}: strip={} vs contour={}",
                cos_strip[i],
                contour[i]
            );
            assert!(
                (cos_single - certified[i]).abs() < 1e-6,
                "Fat short-T Heston K={k} call={is_call}: cos={cos_single} vs cert={}",
                certified[i]
            );
        }
    }

    // 2. Fat-tailed short-T Bates (T = 0.05, lambda = 3.0, sigma_j = 0.35)
    let b_fat = BatesParams {
        heston: HestonParams {
            v0: 0.04,
            kappa: 2.0,
            theta: 0.04,
            sigma_v: 0.8,
            rho: -0.7,
        },
        lambda: 3.0,
        mu_j: -0.15,
        sigma_j: 0.35,
    };
    let t_b = 0.05;
    let strikes_b = [75.0, 90.0, 100.0, 110.0, 125.0];
    for is_call in [true, false] {
        let contour = try_price_optimal_contour_strip(
            &b_fat,
            spot,
            &strikes_b,
            rate,
            div,
            t_b,
            is_call,
            &contour_cfg,
        )
        .unwrap();
        let (certified, _) = try_certified_cos_price_strip(
            &b_fat, spot, &strikes_b, rate, div, t_b, is_call, &cert_cfg,
        )
        .unwrap();
        let cos_strip =
            engine.price_bates_strikes(&b_fat, spot, rate, div, t_b, &strikes_b, is_call);
        for (i, &k) in strikes_b.iter().enumerate() {
            let cos_single = engine.price_bates(&b_fat, spot, k, rate, div, t_b, is_call);
            assert!(
                (cos_single - contour[i]).abs() < 1e-6,
                "Fat short-T Bates K={k} call={is_call}: cos={cos_single} vs contour={}",
                contour[i]
            );
            assert!(
                (cos_strip[i] - contour[i]).abs() < 1e-6,
                "Fat short-T Bates strip K={k} call={is_call}: strip={} vs contour={}",
                cos_strip[i],
                contour[i]
            );
            assert!(
                (cos_single - certified[i]).abs() < 1e-6,
                "Fat short-T Bates K={k} call={is_call}: cos={cos_single} vs cert={}",
                certified[i]
            );
        }
    }

    // 3. Fat-tailed short-T DoubleHeston
    let dh_fat = DoubleHestonParams {
        factor1: HestonParams {
            v0: 0.025,
            kappa: 1.8,
            theta: 0.025,
            sigma_v: 2.2,
            rho: -0.85,
        },
        factor2: HestonParams {
            v0: 0.015,
            kappa: 0.9,
            theta: 0.020,
            sigma_v: 1.6,
            rho: -0.55,
        },
    };
    for is_call in [true, false] {
        let contour = try_price_optimal_contour_strip(
            &dh_fat,
            spot,
            &strikes_h,
            rate,
            div,
            t_h,
            is_call,
            &contour_cfg,
        )
        .unwrap();
        let cos_strip = double_heston_cos_strip_prices(
            spot, &strikes_h, t_h, rate, div, &dh_fat, 512, 12.0, is_call,
        );
        for (i, &k) in strikes_h.iter().enumerate() {
            let cos_single =
                double_heston_cos_price(spot, k, t_h, rate, div, &dh_fat, 512, 12.0, is_call);
            assert!(
                (cos_single - contour[i]).abs() < 1e-6,
                "Fat short-T DoubleHeston K={k} call={is_call}: cos={cos_single} vs contour={}",
                contour[i]
            );
            assert!(
                (cos_strip[i] - contour[i]).abs() < 1e-6,
                "Fat short-T DoubleHeston strip K={k}: strip={} vs contour={}",
                cos_strip[i],
                contour[i]
            );
        }
    }
}

#[test]
fn a7_black_scholes_limit_smooth_ad_dual_dual2_tapevar_and_kappa_zero() {
    let engine = CosHestonEngine {
        n_terms: 1024,
        l_trunc: 12.0,
    };
    let spot0 = 100.0;
    let strike0 = 105.0;
    let v0_0 = 0.04;
    let rate0 = 0.03;
    let div0 = 0.01;
    let expiry0 = 0.75;
    let rho0 = -0.65;

    for &kappa0 in &[2.0_f64, 0.0_f64] {
        // Exact BS price match at sigma_v = 0, lambda = 0 (with theta = v0 so integrated var = v0 * T)
        let bs =
            ql_vol::black_scholes_price(spot0, strike0, v0_0.sqrt(), expiry0, rate0, div0, true);
        let h_bs = HestonParams {
            v0: v0_0,
            kappa: kappa0,
            theta: v0_0,
            sigma_v: 0.0,
            rho: rho0,
        };
        let p_h = engine.price(&h_bs, spot0, strike0, rate0, div0, expiry0, true);
        let b_bs = BatesParams {
            heston: h_bs,
            lambda: 0.0,
            mu_j: -0.1,
            sigma_j: 0.2,
        };
        let p_b = engine.price_bates(&b_bs, spot0, strike0, rate0, div0, expiry0, true);
        let dh_bs = DoubleHestonParams {
            factor1: HestonParams {
                v0: 0.5 * v0_0,
                kappa: kappa0,
                theta: 0.5 * v0_0,
                sigma_v: 0.0,
                rho: rho0,
            },
            factor2: HestonParams {
                v0: 0.5 * v0_0,
                kappa: kappa0,
                theta: 0.5 * v0_0,
                sigma_v: 0.0,
                rho: -0.3,
            },
        };
        let p_dh = double_heston_cos_price(
            spot0, strike0, expiry0, rate0, div0, &dh_bs, 160, 12.0, true,
        );
        assert!((p_h - bs).abs() < 1e-11, "kappa={kappa0}: {p_h} vs {bs}");
        assert!((p_b - bs).abs() < 1e-11, "kappa={kappa0}: {p_b} vs {bs}");
        assert!((p_dh - bs).abs() < 1e-11, "kappa={kappa0}: {p_dh} vs {bs}");

        // Smooth AD across Dual<4>, Dual2<4>, and TapeVar wrt (sigma_v, v0, spot, strike) at sigma_v = 0!
        let eval_f64 = |sv: f64, v0: f64, s: f64, k: f64| -> f64 {
            let p = HestonParams {
                v0,
                kappa: kappa0,
                theta: v0_0,
                sigma_v: sv,
                rho: rho0,
            };
            engine.price(&p, s, k, rate0, div0, expiry0, true)
        };

        let sv_d1 = Dual::<4>::variable(0.0, 0);
        let v0_d1 = Dual::<4>::variable(v0_0, 1);
        let s_d1 = Dual::<4>::variable(spot0, 2);
        let k_d1 = Dual::<4>::variable(strike0, 3);
        let p_d1 = engine.price(
            &HestonParams {
                v0: v0_d1,
                kappa: Dual::from_value(kappa0),
                theta: Dual::from_value(v0_0),
                sigma_v: sv_d1,
                rho: Dual::from_value(rho0),
            },
            s_d1,
            k_d1,
            Dual::from_value(rate0),
            Dual::from_value(div0),
            Dual::from_value(expiry0),
            true,
        );
        assert!(
            p_d1.all_lanes_finite(),
            "Dual<4> lanes must be finite at sigma_v=0"
        );

        let sv_d2 = Dual2::<4>::variable(0.0, 0);
        let v0_d2 = Dual2::<4>::variable(v0_0, 1);
        let s_d2 = Dual2::<4>::variable(spot0, 2);
        let k_d2 = Dual2::<4>::variable(strike0, 3);
        let p_d2 = engine.price(
            &HestonParams {
                v0: v0_d2,
                kappa: Dual2::from_value(kappa0),
                theta: Dual2::from_value(v0_0),
                sigma_v: sv_d2,
                rho: Dual2::from_value(rho0),
            },
            s_d2,
            k_d2,
            Dual2::from_value(rate0),
            Dual2::from_value(div0),
            Dual2::from_value(expiry0),
            true,
        );
        assert!(
            p_d2.all_lanes_finite(),
            "Dual2<4> lanes must be finite at sigma_v=0"
        );

        let guard = TapeScope::guard();
        let [sv_tv, v0_tv, s_tv, k_tv] = TapeScope::with_active(|t| {
            [
                t.input(0.0),
                t.input(v0_0),
                t.input(spot0),
                t.input(strike0),
            ]
        });
        let p_tv = engine.price(
            &HestonParams {
                v0: v0_tv,
                kappa: TapeVar::from_f64(kappa0),
                theta: TapeVar::from_f64(v0_0),
                sigma_v: sv_tv,
                rho: TapeVar::from_f64(rho0),
            },
            s_tv,
            k_tv,
            TapeVar::from_f64(rate0),
            TapeVar::from_f64(div0),
            TapeVar::from_f64(expiry0),
            true,
        );
        let mut tape = guard.stop().unwrap();
        let adj = tape.gradient_from(p_tv);
        let tv_grad = [
            adj.gradient(sv_tv),
            adj.gradient(v0_tv),
            adj.gradient(s_tv),
            adj.gradient(k_tv),
        ];
        tape.clear();

        // Compare Dual<4>, Dual2<4>, TapeVar, and central FD
        let hs = [1e-4, 1e-5, 1e-3, 1e-3];
        let fd_d1 = [
            (eval_f64(hs[0], v0_0, spot0, strike0) - eval_f64(-hs[0], v0_0, spot0, strike0))
                / (2.0 * hs[0]),
            (eval_f64(0.0, v0_0 + hs[1], spot0, strike0)
                - eval_f64(0.0, v0_0 - hs[1], spot0, strike0))
                / (2.0 * hs[1]),
            (eval_f64(0.0, v0_0, spot0 + hs[2], strike0)
                - eval_f64(0.0, v0_0, spot0 - hs[2], strike0))
                / (2.0 * hs[2]),
            (eval_f64(0.0, v0_0, spot0, strike0 + hs[3])
                - eval_f64(0.0, v0_0, spot0, strike0 - hs[3]))
                / (2.0 * hs[3]),
        ];
        let f0 = eval_f64(0.0, v0_0, spot0, strike0);
        let fd_d2_diag = [
            (eval_f64(hs[0], v0_0, spot0, strike0) - 2.0 * f0
                + eval_f64(-hs[0], v0_0, spot0, strike0))
                / (hs[0] * hs[0]),
            (eval_f64(0.0, v0_0 + hs[1], spot0, strike0) - 2.0 * f0
                + eval_f64(0.0, v0_0 - hs[1], spot0, strike0))
                / (hs[1] * hs[1]),
            (eval_f64(0.0, v0_0, spot0 + hs[2], strike0) - 2.0 * f0
                + eval_f64(0.0, v0_0, spot0 - hs[2], strike0))
                / (hs[2] * hs[2]),
            (eval_f64(0.0, v0_0, spot0, strike0 + hs[3]) - 2.0 * f0
                + eval_f64(0.0, v0_0, spot0, strike0 - hs[3]))
                / (hs[3] * hs[3]),
        ];

        for i in 0..4 {
            assert!(
                (p_d1.d[i] - p_d2.d1[i]).abs() < 1e-12,
                "kappa={kappa0} i={i}: Dual vs Dual2 d1"
            );
            assert!(
                (tv_grad[i] - p_d1.d[i]).abs() < 1e-11,
                "kappa={kappa0} i={i}: TapeVar={} vs Dual={}",
                tv_grad[i],
                p_d1.d[i]
            );
            assert!(
                rel_err(p_d1.d[i], fd_d1[i]) < 1e-6,
                "kappa={kappa0} i={i}: d1={} vs fd={}",
                p_d1.d[i],
                fd_d1[i]
            );
            assert!(
                rel_err(p_d2.d2[i][i], fd_d2_diag[i]) < 1e-4,
                "kappa={kappa0} i={i}: d2={} vs fd={}",
                p_d2.d2[i][i],
                fd_d2_diag[i]
            );
        }
    }
}

// ============================================================================
// Part 2: SOTA Direction B4 (signature_vol.rs)
// ============================================================================

#[test]
fn b4_word_algebra_fawcett_brownian_oracle_and_propagators_with_ad() {
    // Word counts and round-trip enumeration
    assert_eq!(
        (0..=6).map(signature_word_count).collect::<Vec<_>>(),
        vec![1, 3, 7, 15, 31, 63, 127]
    );
    for idx in 0..signature_word_count(6) {
        let w = index_to_word(idx);
        assert_eq!(word_to_index(&w).unwrap(), idx);
    }
    assert_eq!(index_to_word(usize::MAX), vec![1; usize::BITS as usize]);
    assert!(matches!(
        shuffle_product_words(usize::MAX, 0),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert_eq!(
        [0, 2, 4, 6]
            .into_iter()
            .map(poly_sig_basis_dim)
            .collect::<Vec<_>>(),
        vec![1, 11, 57, 247]
    );

    // Multi-step signature satisfies exact shuffle identity for all pairs up to level 3
    let steps = [(0.15, -0.22), (0.20, 0.31), (0.12, -0.09), (0.25, 0.44)];
    let mut sig = vec![0.0_f64; signature_word_count(6)];
    sig[0] = 1.0;
    for &(dt, dx) in &steps {
        let inc = step_signature(dt, dx, 6).unwrap();
        sig = chen_multiply(&sig, &inc, 6).unwrap();
    }
    for a in 0..signature_word_count(3) {
        for b in a..signature_word_count(3) {
            let lhs = sig[a] * sig[b];
            let terms = shuffle_product_words(a, b).unwrap();
            let rhs: f64 = terms.iter().map(|&(w, c)| c * sig[w]).sum();
            assert!(
                (lhs - rhs).abs() < 1e-13,
                "shuffle identity failed for ({a}, {b}): lhs={lhs} vs rhs={rhs}"
            );
        }
    }

    // 1. Brownian expected signature oracle (lambda = 0) vs Fawcett exp_tensor up to degree 6 (127 words)
    let t_bm = 0.75;
    let eta_bm = 1.35;
    let fawcett = expected_brownian_signature(t_bm, eta_bm, 6).unwrap();
    let (e_bm, _) = ou_signature_time_averaged_propagator(0.0, eta_bm, t_bm, 6).unwrap();
    let basis6 = poly_sig_basis(6).unwrap();
    assert_eq!(basis6.len(), 247);
    for (row_idx, elem) in basis6.iter().enumerate() {
        if elem.power_m == 0 {
            let got = e_bm[(row_idx, 0)];
            let expected = fawcett[elem.word_index];
            assert!(
                (got - expected).abs() < 1e-14,
                "Fawcett mismatch at word {:?}: got={got} vs expected={expected}",
                index_to_word(elem.word_index)
            );
        }
    }

    // 2. Exact parity of E(Delta) vs ql_math::expm_real AND Phi_1(Delta) vs 16-pt Gauss-Legendre
    let gl16 = gauss_legendre(16);
    let delta = 1.0 / 12.0;
    let eta = 1.25;
    for &lambda in &[0.0_f64, 0.5, 5.0, 25.0] {
        // Generator lower-triangularity check
        let a_mat = build_ou_poly_sig_generator(lambda, eta, 4).unwrap();
        let k4 = a_mat.nrows();
        assert_eq!(k4, 57);
        for i in 0..k4 {
            assert!(a_mat[(i, i)] <= 0.0);
            for j in (i + 1)..k4 {
                assert_eq!(a_mat[(i, j)], 0.0);
            }
        }

        let e_expm = ou_signature_propagator_expm(lambda, eta, delta, 4).unwrap();
        let (e_ss, phi1_ss) = ou_signature_time_averaged_propagator(lambda, eta, delta, 4).unwrap();
        let max_e_diff = (&e_ss - &e_expm).abs().max();
        assert!(
            max_e_diff < 1e-14,
            "lambda={lambda}: E(Delta) vs expm_real max diff = {max_e_diff:.3e}"
        );

        let mut phi1_gl = DMatrix::<f64>::zeros(k4, k4);
        for (&gx, &gw) in gl16.nodes().iter().zip(gl16.weights().iter()) {
            let s = 0.5 * delta * (gx + 1.0);
            let e_s = ou_signature_propagator_expm(lambda, eta, s, 4).unwrap();
            phi1_gl += e_s * (0.5 * gw);
        }
        let max_phi_diff = (&phi1_ss - &phi1_gl).abs().max();
        assert!(
            max_phi_diff < 1e-14,
            "lambda={lambda}: Phi_1(Delta) vs 16-pt GL max diff = {max_phi_diff:.3e}"
        );

        // Degree 6 (K = 247) integral identity: A * Phi_1(Delta) == (E(Delta) - I) / Delta
        let a6 = build_ou_poly_sig_generator(lambda, eta, 6).unwrap();
        let (e6, phi1_6) = ou_signature_time_averaged_propagator(lambda, eta, delta, 6).unwrap();
        let eye6 = DMatrix::<f64>::identity(247, 247);
        let lhs6 = &a6 * &phi1_6;
        let rhs6 = (&e6 - &eye6) / delta;
        let err6 = (&lhs6 - &rhs6).abs().max();
        assert!(
            err6 < 1e-12,
            "lambda={lambda} degree 6: ||A Phi_1 - (E-I)/Delta|| = {err6:.3e}"
        );
    }

    // 3. Smooth Dual, Dual2, and TapeVar AD through Phi_1 at lambda = 0 and lambda = 3.0
    for &lam0 in &[0.0_f64, 3.0_f64] {
        let eta0 = 1.2;
        let del0 = 0.25;
        let probe = |l: f64, e: f64, d: f64| -> f64 {
            let (_, p1) = ou_signature_time_averaged_propagator(l, e, d, 2).unwrap();
            p1[(10, 0)] + p1[(9, 1)] + p1[(6, 4)]
        };
        let (_, p1_d2) = ou_signature_time_averaged_propagator(
            Dual2::<3>::variable(lam0, 0),
            Dual2::<3>::variable(eta0, 1),
            Dual2::<3>::variable(del0, 2),
            2,
        )
        .unwrap();
        let val_d2 = p1_d2[(10, 0)] + p1_d2[(9, 1)] + p1_d2[(6, 4)];
        assert!(val_d2.all_lanes_finite());

        let guard = TapeScope::guard();
        let [l_tv, e_tv, d_tv] =
            TapeScope::with_active(|t| [t.input(lam0), t.input(eta0), t.input(del0)]);
        let (_, p1_tv) = ou_signature_time_averaged_propagator(l_tv, e_tv, d_tv, 2).unwrap();
        let out_tv = p1_tv[(10, 0)] + p1_tv[(9, 1)] + p1_tv[(6, 4)];
        let mut tape = guard.stop().unwrap();
        let adj = tape.gradient_from(out_tv);
        let g_tv = [adj.gradient(l_tv), adj.gradient(e_tv), adj.gradient(d_tv)];
        tape.clear();

        let h = 1e-5;
        let fd_eta = (probe(lam0, eta0 + h, del0) - probe(lam0, eta0 - h, del0)) / (2.0 * h);
        let fd_del = (probe(lam0, eta0, del0 + h) - probe(lam0, eta0, del0 - h)) / (2.0 * h);
        assert!((val_d2.d1[1] - fd_eta).abs() < 1e-8);
        assert!((val_d2.d1[2] - fd_del).abs() < 1e-8);
        for i in 0..3 {
            assert!((g_tv[i] - val_d2.d1[i]).abs() < 1e-11);
        }
        if lam0 > 0.0 {
            let fd_lam = (probe(lam0 + h, eta0, del0) - probe(lam0 - h, eta0, del0)) / (2.0 * h);
            assert!((val_d2.d1[0] - fd_lam).abs() < 1e-8);
        }
    }
}

#[test]
fn b4_stein_stein_closed_form_oracle_and_black_scholes_exact_spx() {
    let c0 = 0.18;
    let c1 = 0.25;
    let eta = 0.85;
    let rho = -0.70;
    let delta = 1.0 / 12.0;

    // 1. Exact pointwise VIX^2(x) match against analytical Stein-Stein OU integral across lambda
    for &lambda in &[0.0_f64, 2.0, 12.0] {
        let pure = PureOuPolynomialVolModel {
            coeffs: vec![c0, c1],
            lambda,
            eta,
            rho,
        };
        let ell = pure.to_signature_ell(1).unwrap();
        let (_, phi1) = ou_signature_time_averaged_propagator(lambda, eta, delta, 2).unwrap();

        let phi_1 = if lambda == 0.0 {
            1.0
        } else {
            (1.0 - (-lambda * delta).exp()) / (lambda * delta)
        };
        let phi_2 = if lambda == 0.0 {
            1.0
        } else {
            (1.0 - (-2.0 * lambda * delta).exp()) / (2.0 * lambda * delta)
        };
        let var_avg = if lambda == 0.0 {
            0.5 * eta * eta * delta
        } else {
            (eta * eta / (2.0 * lambda)) * (1.0 - phi_2)
        };

        for &x in &[-1.5_f64, -0.3, 0.0, 0.7, 2.1] {
            let analytic =
                c0 * c0 + c1 * c1 * var_avg + 2.0 * c0 * c1 * phi_1 * x + c1 * c1 * phi_2 * x * x;
            let got_pure = pure.vix2_at_state(x, delta).unwrap();
            assert!(
                (got_pure - analytic).abs() < 1e-13,
                "lambda={lambda}, x={x}: pure={got_pure} vs analytic={analytic}"
            );

            // Construct a group-like signature ending at (t=0.5, X_T = x)
            let sig_2n = step_signature(0.5, x, 2).unwrap();
            let q = vix2_quadratic_form_matrix(&sig_2n, x, &phi1, 1).unwrap();
            let mut got_sig = 0.0;
            for a in 0..3 {
                for b in 0..3 {
                    got_sig += ell[a] * q[(a, b)] * ell[b];
                }
            }
            assert!(
                (got_sig - analytic).abs() < 1e-13,
                "lambda={lambda}, x={x}: sig_q={got_sig} vs analytic={analytic}"
            );
        }
    }

    // 2. Exact Black-Scholes SPX price match at ell = (sigma_0, 0, 0), rho = 0 (< 1e-12)
    let sigma0 = 0.22;
    let spot = 100.0;
    let rate = 0.03;
    let div = 0.01;
    let expiry = 0.5;
    let strikes = [85.0, 95.0, 100.0, 105.0, 115.0];
    let bank_bs = SignaturePathBank::try_simulate_uniform(2.0, 0.8, expiry, 20, 64, 1, 7).unwrap();
    let bs_model = SignatureVolModel {
        ell: vec![sigma0, 0.0, 0.0],
        rho: 0.0,
        lambda: 2.0,
        eta: 0.8,
        level: 1,
    };
    let spx_bs =
        try_price_spx_strip(&bs_model, &bank_bs, spot, rate, div, expiry, &strikes).unwrap();
    for (i, &k) in strikes.iter().enumerate() {
        let exact_c = ql_vol::black_scholes_price(spot, k, sigma0, expiry, rate, div, true);
        let exact_p = ql_vol::black_scholes_price(spot, k, sigma0, expiry, rate, div, false);
        assert!(
            (spx_bs.call_prices[i] - exact_c).abs() < 1e-12,
            "BS call K={k}: got={} vs exact={exact_c}",
            spx_bs.call_prices[i]
        );
        assert!(
            (spx_bs.put_prices[i] - exact_p).abs() < 1e-12,
            "BS put K={k}: got={} vs exact={exact_p}",
            spx_bs.put_prices[i]
        );
    }

    // 3. Stein-Stein MC VIX & SPX agreement within 3 SEs
    let lambda = 2.5;
    let pure = PureOuPolynomialVolModel {
        coeffs: vec![c0, c1],
        lambda,
        eta,
        rho,
    };
    let vix_strikes = [0.16, 0.20, 0.24, 0.28];
    let df = (-rate * expiry).exp();
    let gh_vix = pure
        .try_price_vix_strip_gauss_hermite(expiry, delta, &vix_strikes, df, 1.0, 0.0)
        .unwrap();

    let n_paths = 4096;
    let n_steps = 50;
    let bank =
        SignaturePathBank::try_simulate_uniform(lambda, eta, expiry, n_steps, n_paths, 1, 42)
            .unwrap();
    let sig_model = SignatureVolModel {
        ell: pure.to_signature_ell(1).unwrap(),
        rho,
        lambda,
        eta,
        level: 1,
    };
    let mc_vix =
        try_price_vix_strip(&sig_model, &bank, expiry, delta, &vix_strikes, df, 1.0, 0.0).unwrap();
    assert!(
        (mc_vix.vix_future - gh_vix.vix_future).abs() < 3e-3,
        "VIX future MC={} vs GH={}",
        mc_vix.vix_future,
        gh_vix.vix_future
    );
    for i in 0..vix_strikes.len() {
        assert!(
            (mc_vix.call_prices[i] - gh_vix.call_prices[i]).abs() < 3e-3,
            "VIX call K={}: MC={} vs GH={}",
            vix_strikes[i],
            mc_vix.call_prices[i],
            gh_vix.call_prices[i]
        );
        assert!(
            (mc_vix.put_prices[i] - gh_vix.put_prices[i]).abs() < 3e-3,
            "VIX put K={}: MC={} vs GH={}",
            vix_strikes[i],
            mc_vix.put_prices[i],
            gh_vix.put_prices[i]
        );
    }

    // Compare Romano-Touzi SPX prices against independent brute-force Stein-Stein MC
    let spx_rt = try_price_spx_strip(&sig_model, &bank, spot, rate, div, expiry, &strikes).unwrap();
    let mc_paths = 16_384usize;
    let mc_steps = 50usize;
    let dt = expiry / (mc_steps as f64);
    let sqrt_dt = dt.sqrt();
    let decay = (-lambda * dt).exp();
    let var_xi = eta * eta * (1.0 - (-2.0 * lambda * dt).exp()) / (2.0 * lambda);
    let cov_xi = eta * (1.0 - decay) / lambda;
    let c1_ou = cov_xi / sqrt_dt;
    let c2_ou = (var_xi - c1_ou * c1_ou).max(0.0).sqrt();
    let rho_perp = (1.0 - rho * rho).sqrt();
    let rng = PhiloxRng::new(999);

    let mut mc_sum = vec![0.0_f64; strikes.len()];
    let mut mc_sq = vec![0.0_f64; strikes.len()];
    for pair in 0..(mc_paths / 2) {
        let mut x_pos = 0.0;
        let mut x_neg = 0.0;
        let mut log_s_pos = spot.ln();
        let mut log_s_neg = spot.ln();
        for step in 0..mc_steps {
            let z = rng.normal4(pair as u64, step as u32);
            let dw1 = sqrt_dt * z[0];
            let dw_perp = sqrt_dt * z[2];
            let xi = c1_ou * z[0] + c2_ou * z[1];

            let sig_p = c0 + c1 * x_pos;
            log_s_pos +=
                (rate - div - 0.5 * sig_p * sig_p) * dt + sig_p * (rho * dw1 + rho_perp * dw_perp);
            x_pos = decay * x_pos + xi;

            let sig_n = c0 + c1 * x_neg;
            log_s_neg += (rate - div - 0.5 * sig_n * sig_n) * dt
                + sig_n * (rho * (-dw1) + rho_perp * (-dw_perp));
            x_neg = decay * x_neg - xi;
        }
        let s_p = log_s_pos.exp();
        let s_n = log_s_neg.exp();
        for (i, &k) in strikes.iter().enumerate() {
            let pay = 0.5 * df * ((s_p - k).max(0.0) + (s_n - k).max(0.0));
            mc_sum[i] += pay;
            mc_sq[i] += pay * pay;
        }
    }
    let m_pairs = (mc_paths / 2) as f64;
    for (i, &k) in strikes.iter().enumerate() {
        let mean = mc_sum[i] / m_pairs;
        let se = ((mc_sq[i] / m_pairs - mean * mean).max(0.0) / m_pairs).sqrt();
        let tol = 3.5 * (se + spx_rt.call_standard_errors[i]).max(0.02);
        assert!(
            (spx_rt.call_prices[i] - mean).abs() < tol,
            "Stein-Stein SPX K={k}: RT={} vs brute MC={mean} (tol={tol})",
            spx_rt.call_prices[i]
        );
    }
}

#[test]
fn b4_quintic_ou_parity_oracle_degree_5() {
    // Stationary quintic OU where Var(X_u) = 1 - exp(-2*kappa*u) == 1 - O(1e-7) on [T, T+Delta],
    // so the standardized quintic OU in vix.rs matches PureOuPolynomialVolModel directly.
    let kappa = 10.0_f64;
    let nu = (2.0 * kappa).sqrt();
    let xi0 = 0.04;
    let q_params = QuinticOuParams {
        xi0,
        kappa,
        nu,
        rho: -0.75,
        alpha0: 0.80,
        alpha1: 0.30,
        alpha3: 0.025,
        alpha5: 0.002,
    };
    let expiry = 0.75;
    let vix_window = 1.0 / 12.0;
    let df = (-0.03 * expiry).exp();

    // Exact E[P(Z)^2] for standard normal Z via odd/even Gaussian moments (exact up to Z^10)
    // E[Z^{2k}] = (2k-1)!! : 1, 1, 3, 15, 105, 945
    let m2 = 1.0;
    let m4 = 3.0;
    let m6 = 15.0;
    let m8 = 105.0;
    let m10 = 945.0;
    let norm_denom = q_params.alpha0 * q_params.alpha0
        + q_params.alpha1 * q_params.alpha1 * m2
        + 2.0 * q_params.alpha1 * q_params.alpha3 * m4
        + (q_params.alpha3 * q_params.alpha3 + 2.0 * q_params.alpha1 * q_params.alpha5) * m6
        + 2.0 * q_params.alpha3 * q_params.alpha5 * m8
        + q_params.alpha5 * q_params.alpha5 * m10;
    let scale = (xi0 / norm_denom).sqrt();

    let pure_quintic = PureOuPolynomialVolModel {
        coeffs: vec![
            scale * q_params.alpha0,
            scale * q_params.alpha1,
            0.0,
            scale * q_params.alpha3,
            0.0,
            scale * q_params.alpha5,
        ],
        lambda: kappa,
        eta: nu,
        rho: q_params.rho,
    };

    let strikes = [16.0, 18.0, 20.0, 22.0, 25.0];
    let pure_strip = pure_quintic
        .try_price_vix_strip_gauss_hermite(expiry, vix_window, &strikes, df, 100.0, 1e-4)
        .unwrap();
    assert!(pure_strip.min_vix2 > 0.0);

    // Unconditional variance swap strike sqrt(E[VIX_T^2]) == 100 * sqrt(xi0) == 20.0
    assert!(
        (pure_strip.vix_variance_swap_strike - 100.0 * xi0.sqrt()).abs() < 1e-4,
        "Quintic OU variance swap strike = {}",
        pure_strip.vix_variance_swap_strike
    );

    // 1. Direct match against evaluate_quintic_ou_spx_vix on the same 8-pt GH rule (verifying
    //    exact parity of our 11x11 OU monomial propagator Phi_1 against vix.rs's inner expectation)
    const GH8_Z: [f64; 8] = [
        -4.1445471861258945,
        -2.8024858612875416,
        -1.636519042435108,
        -0.5390798113513751,
        0.5390798113513751,
        1.636519042435108,
        2.8024858612875416,
        4.1445471861258945,
    ];
    const GH8_W: [f64; 8] = [
        0.00011261453837536777,
        0.009635220120788266,
        0.11723990766175901,
        0.37301225767907736,
        0.37301225767907736,
        0.11723990766175901,
        0.009635220120788266,
        0.00011261453837536777,
    ];
    let std_x_t = (nu * nu * (1.0 - (-2.0 * kappa * expiry).exp()) / (2.0 * kappa)).sqrt();
    let vix_gh8: Vec<f64> = GH8_Z
        .iter()
        .map(|&z| {
            100.0
                * pure_quintic
                    .vix2_at_state(std_x_t * z, vix_window)
                    .unwrap()
                    .sqrt()
        })
        .collect();
    let fut_gh8: f64 = vix_gh8.iter().zip(GH8_W.iter()).map(|(v, w)| v * w).sum();

    // 2. High-resolution 2000-point midpoint integral oracle verifying 64-pt GH accuracy
    let n_mid = 2000usize;
    let dz = 14.0 / (n_mid as f64);
    let mut fut_ref = 0.0;
    let mut call_ref = vec![0.0_f64; strikes.len()];
    let inv_sqrt_2pi = 1.0 / std::f64::consts::TAU.sqrt();
    for m in 0..n_mid {
        let z = -7.0 + (m as f64 + 0.5) * dz;
        let w = (-0.5 * z * z).exp() * inv_sqrt_2pi * dz;
        let v = 100.0
            * pure_quintic
                .vix2_at_state(std_x_t * z, vix_window)
                .unwrap()
                .sqrt();
        fut_ref += v * w;
        for (i, &k) in strikes.iter().enumerate() {
            let d = v - k;
            call_ref[i] += df * 0.5 * (d + d.hypot(1e-4)) * w;
        }
    }

    assert!(
        (pure_strip.vix_future - fut_ref).abs() < 1e-4,
        "64-pt GH VIX future {} vs 2000-pt ref {fut_ref}",
        pure_strip.vix_future
    );

    for (i, &k) in strikes.iter().enumerate() {
        let ref_qou = evaluate_quintic_ou_spx_vix(&q_params, expiry, vix_window, k, df);
        let call_gh8: f64 = df
            * vix_gh8
                .iter()
                .zip(GH8_W.iter())
                .map(|(&v, &w)| {
                    let d = v - k;
                    0.5 * (d + d.hypot(1e-4)) * w
                })
                .sum::<f64>();
        let put_gh8 = call_gh8 - df * (fut_gh8 - k);

        // Exact parity with vix.rs on the same GH8 outer quadrature (< 5e-4 VIX pts)
        assert!(
            (fut_gh8 - ref_qou.vix_future).abs() < 5e-4,
            "Quintic OU GH8 VIX future: pure={fut_gh8} vs vix.rs={}",
            ref_qou.vix_future
        );
        assert!(
            (call_gh8 - ref_qou.vix_call_price).abs() < 5e-4,
            "Quintic OU GH8 VIX call K={k}: pure={call_gh8} vs vix.rs={}",
            ref_qou.vix_call_price
        );
        assert!(
            (put_gh8 - ref_qou.vix_put_price).abs() < 5e-4,
            "Quintic OU GH8 VIX put K={k}: pure={put_gh8} vs vix.rs={}",
            ref_qou.vix_put_price
        );

        // 64-pt GH VIX future matches vix.rs tightly (< 5e-3) and 2000-pt ref (< 1e-2)
        assert!(
            (pure_strip.vix_future - ref_qou.vix_future).abs() < 5e-3,
            "Quintic OU VIX future: pure={} vs vix.rs={}",
            pure_strip.vix_future,
            ref_qou.vix_future
        );
        assert!(
            (pure_strip.call_prices[i] - call_ref[i]).abs() < 1e-2,
            "Quintic OU 64-pt GH call K={k}: pure={} vs ref={}",
            pure_strip.call_prices[i],
            call_ref[i]
        );
        // Exact VIX put-call parity on PureOuPolynomialVolModel
        let parity_err = (pure_strip.call_prices[i]
            - pure_strip.put_prices[i]
            - df * (pure_strip.vix_future - k))
            .abs();
        assert!(
            parity_err < 1e-12,
            "Quintic OU VIX parity err = {parity_err}"
        );
    }
}

#[test]
fn b4_no_arbitrage_put_call_parity_psd_and_monotonicity_convexity() {
    let spot = 100.0;
    let rate = 0.025;
    let div = 0.01;
    let expiry = 0.5;
    let vix_window = 1.0 / 12.0;
    let df = (-rate * expiry).exp();
    let spx_strikes = [80.0, 90.0, 100.0, 110.0, 120.0];
    let vix_strikes = [0.14, 0.18, 0.22, 0.26, 0.30];

    for level in [2usize, 3usize] {
        let d_n = signature_word_count(level);
        let mut ell = vec![0.0_f64; d_n];
        ell[0] = 0.19; // empty
        ell[1] = 0.04; // 1
        ell[2] = 0.18; // 2
        ell[4] = -0.05; // 12
        ell[5] = 0.03; // 21
        ell[6] = 0.12; // 22
        if level == 3 {
            ell[10] = 0.02; // 122
            ell[14] = 0.03; // 222
        }
        let model = SignatureVolModel {
            ell,
            rho: -0.72,
            lambda: 3.0,
            eta: 0.9,
            level,
        };
        let bank = SignaturePathBank::try_simulate_uniform(
            model.lambda,
            model.eta,
            expiry,
            24,
            128,
            level,
            1234 + level as u64,
        )
        .unwrap();

        // 1. Check symmetry & PSD eigenvalues of Q(omega; T, Delta) on sampled paths
        let (_, phi1) =
            ou_signature_time_averaged_propagator(model.lambda, model.eta, vix_window, 2 * level)
                .unwrap();
        for p in 0..8 {
            let (x_t, sig_2n) = bank.path_sig_2n_at_time(p, expiry).unwrap();
            let q = vix2_quadratic_form_matrix(&sig_2n, x_t, &phi1, level).unwrap();
            assert!((&q - q.transpose()).abs().max() < 1e-15);
            let eig = q.symmetric_eigen();
            let min_ev = eig
                .eigenvalues
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min);
            assert!(
                min_ev >= -1e-11,
                "level={level} path={p}: Q not PSD, min_ev={min_ev:.3e}"
            );
        }

        // 2. SPX exact put-call parity, monotonicity, convexity
        let spx =
            try_price_spx_strip(&model, &bank, spot, rate, div, expiry, &spx_strikes).unwrap();
        for (i, &k) in spx_strikes.iter().enumerate() {
            let parity =
                (spx.call_prices[i] - spx.put_prices[i] - spx.discount_factor * (spx.forward - k))
                    .abs();
            assert!(
                parity < 1e-12,
                "level={level} SPX parity err at K={k}: {parity:.3e}"
            );
        }
        for i in 0..(spx_strikes.len() - 1) {
            assert!(spx.call_prices[i] >= spx.call_prices[i + 1] - 1e-12);
            assert!(spx.put_prices[i] <= spx.put_prices[i + 1] + 1e-12);
        }
        for i in 1..(spx_strikes.len() - 1) {
            let butterfly =
                spx.call_prices[i - 1] - 2.0 * spx.call_prices[i] + spx.call_prices[i + 1];
            assert!(butterfly >= -1e-12, "SPX convexity violated: {butterfly}");
        }

        // 3. VIX exact put-call parity, min_vix2 >= 0, monotonicity, convexity (both eps=0 and eps=1e-4)
        for &eps in &[0.0_f64, 1e-4] {
            let vix = try_price_vix_strip(
                &model,
                &bank,
                expiry,
                vix_window,
                &vix_strikes,
                df,
                1.0,
                eps,
            )
            .unwrap();
            assert!(
                vix.min_vix2 >= -1e-12,
                "level={level} eps={eps}: min_vix2={}",
                vix.min_vix2
            );
            assert!(vix.vix_future <= vix.vix_variance_swap_strike + 1e-12);
            for (i, &k) in vix_strikes.iter().enumerate() {
                let parity =
                    (vix.call_prices[i] - vix.put_prices[i] - df * (vix.vix_future - k)).abs();
                assert!(
                    parity < 1e-12,
                    "level={level} eps={eps} VIX parity err at K={k}: {parity:.3e}"
                );
            }
            for i in 0..(vix_strikes.len() - 1) {
                assert!(vix.call_prices[i] >= vix.call_prices[i + 1] - 1e-12);
                assert!(vix.put_prices[i] <= vix.put_prices[i + 1] + 1e-12);
            }
            for i in 1..(vix_strikes.len() - 1) {
                let butterfly =
                    vix.call_prices[i - 1] - 2.0 * vix.call_prices[i] + vix.call_prices[i + 1];
                assert!(butterfly >= -1e-12, "VIX convexity violated: {butterfly}");
            }
        }
    }
}

#[test]
fn b4_joint_spx_vix_calibration_recovery_and_1st_2nd_order_ift_ad() {
    let spot = 100.0;
    let rate = 0.03;
    let div = 0.01;
    let t1 = 0.25;
    let t2 = 0.50;
    let vix_window = 1.0 / 12.0;
    let lambda = 2.5;
    let eta = 0.9;
    let eps = 2e-3;

    let bank = SignaturePathBank::try_simulate_uniform(lambda, eta, t2, 20, 256, 1, 2025).unwrap();
    let true_model = SignatureVolModel {
        ell: vec![0.18, 0.06, 0.22],
        rho: -0.68,
        lambda,
        eta,
        level: 1,
    };

    // Generate synthetic joint SPX smile + VIX future + VIX call/put quotes
    let spx_strikes_1 = [90.0, 95.0, 100.0, 105.0, 110.0];
    let spx_strikes_2 = [88.0, 96.0, 100.0, 106.0, 114.0];
    let spx1 =
        try_price_spx_strip(&true_model, &bank, spot, rate, div, t1, &spx_strikes_1).unwrap();
    let spx2 =
        try_price_spx_strip(&true_model, &bank, spot, rate, div, t2, &spx_strikes_2).unwrap();

    let vix_strikes = [0.16, 0.20, 0.24, 0.28];
    let df1 = (-rate * t1).exp();
    let df2 = (-rate * t2).exp();
    let vix1 = try_price_vix_strip(
        &true_model,
        &bank,
        t1,
        vix_window,
        &vix_strikes,
        df1,
        1.0,
        eps,
    )
    .unwrap();
    let vix2 = try_price_vix_strip(
        &true_model,
        &bank,
        t2,
        vix_window,
        &vix_strikes,
        df2,
        1.0,
        eps,
    )
    .unwrap();

    let mut spx_quotes = Vec::new();
    for (i, &k) in spx_strikes_1.iter().enumerate() {
        let is_call = k >= spot;
        spx_quotes.push(SpxOptionQuote {
            expiry: t1,
            strike: k,
            is_call,
            market_price: if is_call {
                spx1.call_prices[i]
            } else {
                spx1.put_prices[i]
            },
            weight: 1.0,
        });
    }
    for (i, &k) in spx_strikes_2.iter().enumerate() {
        let is_call = k >= spot;
        spx_quotes.push(SpxOptionQuote {
            expiry: t2,
            strike: k,
            is_call,
            market_price: if is_call {
                spx2.call_prices[i]
            } else {
                spx2.put_prices[i]
            },
            weight: 1.0,
        });
    }
    let vix_fut_quotes = vec![
        VixFutureQuote {
            expiry: t1,
            vix_window,
            market_price: vix1.vix_future,
            weight: 100.0,
        },
        VixFutureQuote {
            expiry: t2,
            vix_window,
            market_price: vix2.vix_future,
            weight: 100.0,
        },
    ];
    let mut vix_opt_quotes = Vec::new();
    for (i, &k) in vix_strikes.iter().enumerate() {
        let is_call = i % 2 == 0;
        vix_opt_quotes.push(VixOptionQuote {
            expiry: t1,
            vix_window,
            strike: k,
            discount_factor: df1,
            is_call,
            market_price: if is_call {
                vix1.call_prices[i]
            } else {
                vix1.put_prices[i]
            },
            weight: 400.0,
        });
        vix_opt_quotes.push(VixOptionQuote {
            expiry: t2,
            vix_window,
            strike: k,
            discount_factor: df2,
            is_call: !is_call,
            market_price: if !is_call {
                vix2.call_prices[i]
            } else {
                vix2.put_prices[i]
            },
            weight: 400.0,
        });
    }

    let init_model = SignatureVolModel {
        ell: vec![0.24, -0.02, 0.14],
        rho: -0.40,
        lambda,
        eta,
        level: 1,
    };
    let cfg_exact = SignatureVolCalibrationConfig {
        calibrate_rho: true,
        ridge_lambda: 0.0,
        ell_prior: None,
        tol: 1e-12,
        max_iter: 100,
        vix_scale: 1.0,
        payoff_smoothing_eps: eps,
    };

    // 1. Exact synthetic ground-truth recovery
    let cal = try_calibrate_signature_vol_joint_ift(
        &init_model,
        &bank,
        spot,
        rate,
        div,
        &spx_quotes,
        &vix_fut_quotes,
        &vix_opt_quotes,
        &cfg_exact,
    )
    .unwrap();
    assert!(cal.rmse < 1e-6, "calibration RMSE = {}", cal.rmse);
    assert!(cal.min_vix2 >= 0.0);
    for a in 0..3 {
        assert!(
            (cal.model.ell[a] - true_model.ell[a]).abs() < 1e-6,
            "ell[{a}] recovery: got={} vs true={}",
            cal.model.ell[a],
            true_model.ell[a]
        );
    }
    assert!(
        (cal.model.rho - true_model.rho).abs() < 1e-6,
        "rho recovery: got={} vs true={}",
        cal.model.rho,
        true_model.rho
    );

    // 2. 1st- and 2nd-order <T: Real> IFT sensitivities (Dual, Dual2, TapeVar) vs central FD
    // Test BOTH at zero residual (ridge=0) AND nonzero residual (perturbed quotes + ridge > 0)!
    let mut spx_noisy = spx_quotes.clone();
    spx_noisy[0].market_price += 0.08;
    spx_noisy[4].market_price -= 0.05;
    let mut vf_noisy = vix_fut_quotes.clone();
    vf_noisy[0].market_price += 0.004;

    let scenarios = [
        (
            "zero_residual",
            spx_quotes.clone(),
            vix_fut_quotes.clone(),
            0.0_f64,
        ),
        ("nonzero_residual_ridge", spx_noisy, vf_noisy, 0.25_f64),
    ];

    for (label, spx_q_base, vf_q_base, ridge) in scenarios {
        let cfg = SignatureVolCalibrationConfig {
            calibrate_rho: true,
            ridge_lambda: ridge,
            ell_prior: Some(vec![0.15, 0.0, 0.15]),
            tol: 1e-12,
            max_iter: 100,
            vix_scale: 1.0,
            payoff_smoothing_eps: eps,
        };

        let solve_f64 = |dq_spx: f64, dq_vf: f64| -> [f64; 4] {
            let mut sq = spx_q_base.clone();
            let mut vfq = vf_q_base.clone();
            sq[2].market_price += dq_spx;
            vfq[0].market_price += dq_vf;
            let res = try_calibrate_signature_vol_joint_ift(
                &init_model,
                &bank,
                spot,
                rate,
                div,
                &sq,
                &vfq,
                &vix_opt_quotes,
                &cfg,
            )
            .unwrap();
            [
                res.model.ell[0],
                res.model.ell[1],
                res.model.ell[2],
                res.model.rho,
            ]
        };

        // Dual2<2>: lane 0 = SPX ATM quote spx_q[2], lane 1 = VIX future quote vf_q[0]
        let lift_d2 = || -> SignatureVolCalibrationResult<Dual2<2>> {
            let init_d2 = SignatureVolModel {
                ell: init_model
                    .ell
                    .iter()
                    .copied()
                    .map(Dual2::from_value)
                    .collect(),
                rho: Dual2::from_value(init_model.rho),
                lambda: Dual2::from_value(lambda),
                eta: Dual2::from_value(eta),
                level: 1,
            };
            let sq_d2: Vec<SpxOptionQuote<Dual2<2>>> = spx_q_base
                .iter()
                .enumerate()
                .map(|(i, q)| SpxOptionQuote {
                    expiry: q.expiry,
                    strike: Dual2::from_value(q.strike),
                    is_call: q.is_call,
                    market_price: if i == 2 {
                        Dual2::<2>::variable(q.market_price, 0)
                    } else {
                        Dual2::from_value(q.market_price)
                    },
                    weight: q.weight,
                })
                .collect();
            let vfq_d2: Vec<VixFutureQuote<Dual2<2>>> = vf_q_base
                .iter()
                .enumerate()
                .map(|(i, q)| VixFutureQuote {
                    expiry: q.expiry,
                    vix_window: q.vix_window,
                    market_price: if i == 0 {
                        Dual2::<2>::variable(q.market_price, 1)
                    } else {
                        Dual2::from_value(q.market_price)
                    },
                    weight: q.weight,
                })
                .collect();
            let voq_d2: Vec<VixOptionQuote<Dual2<2>>> = vix_opt_quotes
                .iter()
                .map(|q| VixOptionQuote {
                    expiry: q.expiry,
                    vix_window: q.vix_window,
                    strike: Dual2::from_value(q.strike),
                    discount_factor: Dual2::from_value(q.discount_factor),
                    is_call: q.is_call,
                    market_price: Dual2::from_value(q.market_price),
                    weight: q.weight,
                })
                .collect();
            try_calibrate_signature_vol_joint_ift(
                &init_d2,
                &bank,
                Dual2::from_value(spot),
                Dual2::from_value(rate),
                Dual2::from_value(div),
                &sq_d2,
                &vfq_d2,
                &voq_d2,
                &cfg,
            )
            .unwrap()
        };
        let res_d2 = lift_d2();
        let params_d2 = [
            res_d2.model.ell[0],
            res_d2.model.ell[1],
            res_d2.model.ell[2],
            res_d2.model.rho,
        ];

        // Dual<2> check
        let init_d1 = SignatureVolModel {
            ell: init_model
                .ell
                .iter()
                .copied()
                .map(Dual::from_value)
                .collect(),
            rho: Dual::from_value(init_model.rho),
            lambda: Dual::from_value(lambda),
            eta: Dual::from_value(eta),
            level: 1,
        };
        let sq_d1: Vec<SpxOptionQuote<Dual<2>>> = spx_q_base
            .iter()
            .enumerate()
            .map(|(i, q)| SpxOptionQuote {
                expiry: q.expiry,
                strike: Dual::from_value(q.strike),
                is_call: q.is_call,
                market_price: if i == 2 {
                    Dual::<2>::variable(q.market_price, 0)
                } else {
                    Dual::from_value(q.market_price)
                },
                weight: q.weight,
            })
            .collect();
        let vfq_d1: Vec<VixFutureQuote<Dual<2>>> = vf_q_base
            .iter()
            .enumerate()
            .map(|(i, q)| VixFutureQuote {
                expiry: q.expiry,
                vix_window: q.vix_window,
                market_price: if i == 0 {
                    Dual::<2>::variable(q.market_price, 1)
                } else {
                    Dual::from_value(q.market_price)
                },
                weight: q.weight,
            })
            .collect();
        let voq_d1: Vec<VixOptionQuote<Dual<2>>> = vix_opt_quotes
            .iter()
            .map(|q| VixOptionQuote {
                expiry: q.expiry,
                vix_window: q.vix_window,
                strike: Dual::from_value(q.strike),
                discount_factor: Dual::from_value(q.discount_factor),
                is_call: q.is_call,
                market_price: Dual::from_value(q.market_price),
                weight: q.weight,
            })
            .collect();
        let res_d1 = try_calibrate_signature_vol_joint_ift(
            &init_d1,
            &bank,
            Dual::from_value(spot),
            Dual::from_value(rate),
            Dual::from_value(div),
            &sq_d1,
            &vfq_d1,
            &voq_d1,
            &cfg,
        )
        .unwrap();
        let params_d1 = [
            res_d1.model.ell[0],
            res_d1.model.ell[1],
            res_d1.model.ell[2],
            res_d1.model.rho,
        ];

        // TapeVar reverse-mode check
        let guard = TapeScope::guard();
        let [q_spx_tv, q_vf_tv] = TapeScope::with_active(|t| {
            [
                t.input(spx_q_base[2].market_price),
                t.input(vf_q_base[0].market_price),
            ]
        });
        let init_tv = SignatureVolModel {
            ell: init_model
                .ell
                .iter()
                .copied()
                .map(TapeVar::from_f64)
                .collect(),
            rho: TapeVar::from_f64(init_model.rho),
            lambda: TapeVar::from_f64(lambda),
            eta: TapeVar::from_f64(eta),
            level: 1,
        };
        let sq_tv: Vec<SpxOptionQuote<TapeVar>> = spx_q_base
            .iter()
            .enumerate()
            .map(|(i, q)| SpxOptionQuote {
                expiry: q.expiry,
                strike: TapeVar::from_f64(q.strike),
                is_call: q.is_call,
                market_price: if i == 2 {
                    q_spx_tv
                } else {
                    TapeVar::from_f64(q.market_price)
                },
                weight: q.weight,
            })
            .collect();
        let vfq_tv: Vec<VixFutureQuote<TapeVar>> = vf_q_base
            .iter()
            .enumerate()
            .map(|(i, q)| VixFutureQuote {
                expiry: q.expiry,
                vix_window: q.vix_window,
                market_price: if i == 0 {
                    q_vf_tv
                } else {
                    TapeVar::from_f64(q.market_price)
                },
                weight: q.weight,
            })
            .collect();
        let voq_tv: Vec<VixOptionQuote<TapeVar>> = vix_opt_quotes
            .iter()
            .map(|q| VixOptionQuote {
                expiry: q.expiry,
                vix_window: q.vix_window,
                strike: TapeVar::from_f64(q.strike),
                discount_factor: TapeVar::from_f64(q.discount_factor),
                is_call: q.is_call,
                market_price: TapeVar::from_f64(q.market_price),
                weight: q.weight,
            })
            .collect();
        let res_tv = try_calibrate_signature_vol_joint_ift(
            &init_tv,
            &bank,
            TapeVar::from_f64(spot),
            TapeVar::from_f64(rate),
            TapeVar::from_f64(div),
            &sq_tv,
            &vfq_tv,
            &voq_tv,
            &cfg,
        )
        .unwrap();
        let tv_targets = [
            res_tv.model.ell[0],
            res_tv.model.ell[1],
            res_tv.model.ell[2],
            res_tv.model.rho,
        ];
        let mut tape = guard.stop().unwrap();
        let mut tv_grads = [[0.0_f64; 2]; 4];
        for p_idx in 0..4 {
            let adj = tape.gradient_from(tv_targets[p_idx]);
            tv_grads[p_idx] = [adj.gradient(q_spx_tv), adj.gradient(q_vf_tv)];
        }
        tape.clear();

        // Central finite differences for 1st, 2nd, and mixed derivatives
        let h_spx = 2e-4;
        let h_vf = 2e-5;
        let p0 = solve_f64(0.0, 0.0);
        let p_sp = solve_f64(h_spx, 0.0);
        let p_sm = solve_f64(-h_spx, 0.0);
        let p_vp = solve_f64(0.0, h_vf);
        let p_vm = solve_f64(0.0, -h_vf);
        let p_pp = solve_f64(h_spx, h_vf);
        let p_pm = solve_f64(h_spx, -h_vf);
        let p_mp = solve_f64(-h_spx, h_vf);
        let p_mm = solve_f64(-h_spx, -h_vf);

        let vf_col = spx_q_base.len(); // column index of vf_q[0] in ift_jacobian_dtheta_dq
        for p_idx in 0..4 {
            let fd_d0 = (p_sp[p_idx] - p_sm[p_idx]) / (2.0 * h_spx);
            let fd_d1 = (p_vp[p_idx] - p_vm[p_idx]) / (2.0 * h_vf);
            let fd_d00 = (p_sp[p_idx] - 2.0 * p0[p_idx] + p_sm[p_idx]) / (h_spx * h_spx);
            let fd_d11 = (p_vp[p_idx] - 2.0 * p0[p_idx] + p_vm[p_idx]) / (h_vf * h_vf);
            let fd_d01 =
                (p_pp[p_idx] - p_pm[p_idx] - p_mp[p_idx] + p_mm[p_idx]) / (4.0 * h_spx * h_vf);

            // Dual<2>, Dual2<2>, TapeVar, and ift_jacobian_dtheta_dq all match!
            assert!((params_d1[p_idx].d[0] - params_d2[p_idx].d1[0]).abs() < 1e-11);
            assert!((params_d1[p_idx].d[1] - params_d2[p_idx].d1[1]).abs() < 1e-11);
            assert!((tv_grads[p_idx][0] - params_d1[p_idx].d[0]).abs() < 1e-10);
            assert!((tv_grads[p_idx][1] - params_d1[p_idx].d[1]).abs() < 1e-10);
            assert!(
                (res_d2.ift_jacobian_dtheta_dq[(p_idx, 2)] - params_d1[p_idx].d[0]).abs() < 1e-10
            );
            assert!(
                (res_d2.ift_jacobian_dtheta_dq[(p_idx, vf_col)] - params_d1[p_idx].d[1]).abs()
                    < 1e-10
            );

            assert!(
                rel_err(params_d2[p_idx].d1[0], fd_d0) < 1e-5,
                "{label} p={p_idx} d/dq_spx: ad={} vs fd={fd_d0}",
                params_d2[p_idx].d1[0]
            );
            assert!(
                rel_err(params_d2[p_idx].d1[1], fd_d1) < 1e-5,
                "{label} p={p_idx} d/dq_vf: ad={} vs fd={fd_d1}",
                params_d2[p_idx].d1[1]
            );
            assert!(
                rel_err(params_d2[p_idx].d2[0][0], fd_d00) < 5e-3,
                "{label} p={p_idx} d2/dq_spx^2: ad={} vs fd={fd_d00}",
                params_d2[p_idx].d2[0][0]
            );
            assert!(
                rel_err(params_d2[p_idx].d2[1][1], fd_d11) < 5e-3,
                "{label} p={p_idx} d2/dq_vf^2: ad={} vs fd={fd_d11}",
                params_d2[p_idx].d2[1][1]
            );
            assert!(
                rel_err(params_d2[p_idx].d2[0][1], fd_d01) < 5e-3,
                "{label} p={p_idx} d2/dq_spx dq_vf: ad={} vs fd={fd_d01}",
                params_d2[p_idx].d2[0][1]
            );
        }
    }
}

#[test]
fn b4_validation_errors_and_tape_scope_rollback_zero_leak() {
    // Domain validation checks
    assert!(matches!(
        word_to_index(&[1, 3]),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        step_signature(0.1, 0.2, 7),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        step_signature(f64::NAN, 0.2, 2),
        Err(SignatureVolError::NonFinite(_))
    ));
    assert!(matches!(
        chen_multiply(&[1.0, 0.1], &[1.0, 0.1, 0.2], 1),
        Err(SignatureVolError::DimensionMismatch)
    ));
    assert!(matches!(
        expected_brownian_signature(-0.1, 1.0, 2),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        expected_brownian_signature(0.5, 0.0, 2),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        ou_signature_propagator_expm(1.0, 1.0, 0.1, 6),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        ou_signature_time_averaged_propagator(-0.1, 1.0, 0.1, 2),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        SignaturePathBank::try_simulate_uniform(1.0, 1.0, 1.0, 10, 1, 1, 0),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        SignaturePathBank::try_simulate_uniform(1.0, 1.0, 1.0, 0, 16, 1, 0),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        SignaturePathBank::try_simulate_uniform(1.0, 1.0, 1.0, 10, 16, 4, 0),
        Err(SignatureVolError::InvalidInput(_))
    ));

    // Active ArenaTape zero-leak checks via TapeScope::rollback_on_err across every fallible API
    let bank = SignaturePathBank::try_simulate_uniform(2.0, 0.8, 0.5, 10, 16, 1, 11).unwrap();
    let guard = TapeScope::guard();
    let [
        spot_tv,
        k_ok_tv,
        k_bad_tv,
        l0_tv,
        l1_tv,
        l2_tv,
        rho_tv,
        lam_tv,
        eta_tv,
        exp_tv,
        win_tv,
        df_tv,
    ] = TapeScope::with_active(|t| {
        [
            t.input(100.0),
            t.input(100.0),
            t.input(-5.0),
            t.input(0.20),
            t.input(0.05),
            t.input(0.15),
            t.input(-0.6),
            t.input(2.0),
            t.input(0.8),
            t.input(0.5),
            t.input(1.0 / 12.0),
            t.input(0.98),
        ]
    });
    let before = TapeScope::with_active(|t| t.len());

    // 1. step_signature error on non-finite input
    assert!(step_signature(exp_tv, TapeVar::from_f64(f64::NAN), 2).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 2. chen_multiply error on dimension mismatch
    assert!(chen_multiply(&[l0_tv, l1_tv], &[l0_tv, l1_tv, l2_tv], 1).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 3. expected_brownian_signature error on non-positive eta
    assert!(expected_brownian_signature(exp_tv, TapeVar::from_f64(0.0), 2).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 4. ou_signature_propagator_expm & time_averaged_propagator error on negative lambda / bad degree
    assert!(ou_signature_propagator_expm(TapeVar::from_f64(-1.0), eta_tv, win_tv, 2).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    assert!(
        ou_signature_time_averaged_propagator(lam_tv, eta_tv, TapeVar::from_f64(0.0), 2).is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before);

    // 5. vix2_quadratic_form_matrix dimension mismatch
    let (_, phi1_tv) = ou_signature_time_averaged_propagator(lam_tv, eta_tv, win_tv, 2).unwrap();
    let before2 = TapeScope::with_active(|t| t.len());
    assert!(vix2_quadratic_form_matrix(&[l0_tv, l1_tv], l2_tv, &phi1_tv, 1).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);

    // 6. PureOuPolynomialVolModel invalid degree / invalid strike / invalid rho
    let bad_pure = PureOuPolynomialVolModel {
        coeffs: vec![l0_tv; MAX_PURE_X_DEGREE + 2],
        lambda: lam_tv,
        eta: eta_tv,
        rho: rho_tv,
    };
    assert!(bad_pure.vix2_polynomial_coeffs(win_tv).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);

    let ok_pure = PureOuPolynomialVolModel {
        coeffs: vec![l0_tv, l1_tv],
        lambda: lam_tv,
        eta: eta_tv,
        rho: rho_tv,
    };
    assert!(
        ok_pure
            .try_price_vix_strip_gauss_hermite(
                exp_tv,
                win_tv,
                &[k_ok_tv, k_bad_tv],
                df_tv,
                1.0,
                0.0
            )
            .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);

    // 7. try_price_spx_strip error on invalid strike / expiry > t_max / |rho| >= 1
    // (Use constant TapeVar::from_f64 for frozen bank parameters lambda, eta, expiry.)
    let ok_model = SignatureVolModel {
        ell: vec![l0_tv, l1_tv, l2_tv],
        rho: rho_tv,
        lambda: TapeVar::from_f64(2.0),
        eta: TapeVar::from_f64(0.8),
        level: 1,
    };
    let exp_const_tv = TapeVar::from_f64(0.5);
    assert!(
        try_price_spx_strip(
            &ok_model,
            &bank,
            spot_tv,
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            exp_const_tv,
            &[k_ok_tv, k_bad_tv],
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);
    assert!(
        try_price_spx_strip(
            &ok_model,
            &bank,
            spot_tv,
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(2.0), // > t_max = 0.5
            &[k_ok_tv],
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);

    // 8. try_price_vix_strip error on negative discount factor / non-positive window
    assert!(
        try_price_vix_strip(
            &ok_model,
            &bank,
            exp_const_tv,
            win_tv,
            &[TapeVar::from_f64(0.2)],
            TapeVar::from_f64(0.0),
            1.0,
            0.0,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);

    // 9. try_calibrate_signature_vol_joint_ift errors (empty quotes, rho without SPX, bad prior len)
    let cfg = SignatureVolCalibrationConfig::default();
    assert!(
        try_calibrate_signature_vol_joint_ift(
            &ok_model,
            &bank,
            spot_tv,
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            &[],
            &[],
            &[],
            &cfg,
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);
    assert!(
        try_calibrate_signature_vol_joint_ift(
            &ok_model,
            &bank,
            spot_tv,
            TapeVar::from_f64(0.03),
            TapeVar::from_f64(0.01),
            &[],
            &[VixFutureQuote {
                expiry: 0.5,
                vix_window: 1.0 / 12.0,
                market_price: TapeVar::from_f64(0.2),
                weight: 1.0,
            }],
            &[],
            &cfg, // calibrate_rho = true with no SPX quotes
        )
        .is_err()
    );
    assert_eq!(TapeScope::with_active(|t| t.len()), before2);

    let mut tape = guard.stop().unwrap();
    tape.clear();
}

#[test]
fn b4_frozen_bank_rejects_active_ou_and_expiry_ad_zero_leak() {
    let bank = SignaturePathBank::try_simulate_uniform(2.0, 0.8, 0.5, 10, 16, 1, 17).unwrap();
    let cfg = SignatureVolCalibrationConfig::default();

    // 1. Dual<1> rejection for active lambda, eta, and expiry across SPX, VIX, and calibration
    let d1_const_model = SignatureVolModel {
        ell: vec![
            Dual::<1>::from_value(0.20),
            Dual::<1>::from_value(0.05),
            Dual::<1>::from_value(0.15),
        ],
        rho: Dual::<1>::from_value(-0.6),
        lambda: Dual::<1>::from_value(2.0),
        eta: Dual::<1>::from_value(0.8),
        level: 1,
    };
    let mut d1_act_lam = d1_const_model.clone();
    d1_act_lam.lambda = Dual::<1>::variable(2.0, 0);
    let mut d1_act_eta = d1_const_model.clone();
    d1_act_eta.eta = Dual::<1>::variable(0.8, 0);

    let spx_q_d1 = vec![SpxOptionQuote {
        expiry: 0.5,
        strike: Dual::<1>::from_value(100.0),
        is_call: true,
        market_price: Dual::<1>::from_value(6.0),
        weight: 1.0,
    }];

    for bad_m in [&d1_act_lam, &d1_act_eta] {
        assert!(matches!(
            try_price_spx_strip(
                bad_m,
                &bank,
                Dual::<1>::from_value(100.0),
                Dual::<1>::from_value(0.03),
                Dual::<1>::from_value(0.01),
                Dual::<1>::from_value(0.5),
                &[Dual::<1>::from_value(100.0)],
            ),
            Err(SignatureVolError::InvalidInput(_))
        ));
        assert!(matches!(
            try_price_vix_strip(
                bad_m,
                &bank,
                Dual::<1>::from_value(0.5),
                Dual::<1>::from_value(1.0 / 12.0),
                &[Dual::<1>::from_value(0.2)],
                Dual::<1>::from_value(0.98),
                1.0,
                1e-4,
            ),
            Err(SignatureVolError::InvalidInput(_))
        ));
        assert!(matches!(
            try_calibrate_signature_vol_joint_ift(
                bad_m,
                &bank,
                Dual::<1>::from_value(100.0),
                Dual::<1>::from_value(0.03),
                Dual::<1>::from_value(0.01),
                &spx_q_d1,
                &[],
                &[],
                &cfg,
            ),
            Err(SignatureVolError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        try_price_spx_strip(
            &d1_const_model,
            &bank,
            Dual::<1>::from_value(100.0),
            Dual::<1>::from_value(0.03),
            Dual::<1>::from_value(0.01),
            Dual::<1>::variable(0.5, 0),
            &[Dual::<1>::from_value(100.0)],
        ),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_vix_strip(
            &d1_const_model,
            &bank,
            Dual::<1>::variable(0.5, 0),
            Dual::<1>::from_value(1.0 / 12.0),
            &[Dual::<1>::from_value(0.2)],
            Dual::<1>::from_value(0.98),
            1.0,
            1e-4,
        ),
        Err(SignatureVolError::InvalidInput(_))
    ));

    // 2. Dual2<1> rejection (including pure 2nd-order lane only!)
    let mut d2_act_lam = SignatureVolModel {
        ell: vec![
            Dual2::<1>::from_value(0.20),
            Dual2::<1>::from_value(0.05),
            Dual2::<1>::from_value(0.15),
        ],
        rho: Dual2::<1>::from_value(-0.6),
        lambda: Dual2::<1>::variable(2.0, 0),
        eta: Dual2::<1>::from_value(0.8),
        level: 1,
    };
    assert!(matches!(
        try_price_spx_strip(
            &d2_act_lam,
            &bank,
            Dual2::<1>::from_value(100.0),
            Dual2::<1>::from_value(0.03),
            Dual2::<1>::from_value(0.01),
            Dual2::<1>::from_value(0.5),
            &[Dual2::<1>::from_value(100.0)],
        ),
        Err(SignatureVolError::InvalidInput(_))
    ));
    d2_act_lam.lambda = Dual2::<1>::from_value(2.0);
    d2_act_lam.eta = Dual2::<1>::variable(0.8, 0);
    assert!(matches!(
        try_price_vix_strip(
            &d2_act_lam,
            &bank,
            Dual2::<1>::from_value(0.5),
            Dual2::<1>::from_value(1.0 / 12.0),
            &[Dual2::<1>::from_value(0.2)],
            Dual2::<1>::from_value(0.98),
            1.0,
            1e-4,
        ),
        Err(SignatureVolError::InvalidInput(_))
    ));
    d2_act_lam.eta = Dual2::<1>::from_value(0.8);
    assert!(matches!(
        try_price_spx_strip(
            &d2_act_lam,
            &bank,
            Dual2::<1>::from_value(100.0),
            Dual2::<1>::from_value(0.03),
            Dual2::<1>::from_value(0.01),
            Dual2::<1>::variable(0.5, 0),
            &[Dual2::<1>::from_value(100.0)],
        ),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        try_price_vix_strip(
            &d2_act_lam,
            &bank,
            Dual2::<1>::variable(0.5, 0),
            Dual2::<1>::from_value(1.0 / 12.0),
            &[Dual2::<1>::from_value(0.2)],
            Dual2::<1>::from_value(0.98),
            1.0,
            1e-4,
        ),
        Err(SignatureVolError::InvalidInput(_))
    ));

    // 3. Valid AD wrt (ell, rho, spot, rate, div, strikes, vix_window, df) succeeds cleanly
    let d1_valid_ad = SignatureVolModel {
        ell: vec![
            Dual::<1>::variable(0.20, 0),
            Dual::<1>::from_value(0.05),
            Dual::<1>::from_value(0.15),
        ],
        rho: Dual::<1>::from_value(-0.6),
        lambda: Dual::<1>::from_value(2.0),
        eta: Dual::<1>::from_value(0.8),
        level: 1,
    };
    let spx_ok = try_price_spx_strip(
        &d1_valid_ad,
        &bank,
        Dual::<1>::from_value(100.0),
        Dual::<1>::from_value(0.03),
        Dual::<1>::from_value(0.01),
        Dual::<1>::from_value(0.5),
        &[Dual::<1>::from_value(100.0)],
    )
    .unwrap();
    assert!(spx_ok.call_prices[0].d[0].is_finite() && spx_ok.call_prices[0].d[0] > 0.0);
    let vix_ok = try_price_vix_strip(
        &d1_valid_ad,
        &bank,
        Dual::<1>::from_value(0.5),
        Dual::<1>::variable(1.0 / 12.0, 0),
        &[Dual::<1>::from_value(0.2)],
        Dual::<1>::from_value(0.98),
        1.0,
        1e-4,
    )
    .unwrap();
    assert!(vix_ok.vix_future.d[0].is_finite());

    // 4. TapeVar 1st- and 2nd-order TapeScope zero-leak checks on active lambda, eta, expiry
    for second_order in [false, true] {
        let guard = if second_order {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        let [lam_tv, eta_tv, exp_tv, spot_tv, l0_tv] = TapeScope::with_active(|t| {
            [
                t.input(2.0),
                t.input(0.8),
                t.input(0.5),
                t.input(100.0),
                t.input(0.2),
            ]
        });
        let before = TapeScope::with_active(|t| t.len());

        let base_tv = SignatureVolModel {
            ell: vec![l0_tv, TapeVar::from_f64(0.05), TapeVar::from_f64(0.15)],
            rho: TapeVar::from_f64(-0.6),
            lambda: TapeVar::from_f64(2.0),
            eta: TapeVar::from_f64(0.8),
            level: 1,
        };
        let mut act_lam = base_tv.clone();
        act_lam.lambda = lam_tv;
        let mut act_eta = base_tv.clone();
        act_eta.eta = eta_tv;

        let spx_q_tv = vec![SpxOptionQuote {
            expiry: 0.5,
            strike: TapeVar::from_f64(100.0),
            is_call: true,
            market_price: TapeVar::from_f64(6.0),
            weight: 1.0,
        }];

        for bad_m in [&act_lam, &act_eta] {
            assert!(matches!(
                try_price_spx_strip(
                    bad_m,
                    &bank,
                    spot_tv,
                    TapeVar::from_f64(0.03),
                    TapeVar::from_f64(0.01),
                    TapeVar::from_f64(0.5),
                    &[TapeVar::from_f64(100.0)],
                ),
                Err(SignatureVolError::InvalidInput(_))
            ));
            assert_eq!(TapeScope::with_active(|t| t.len()), before);

            assert!(matches!(
                try_price_vix_strip(
                    bad_m,
                    &bank,
                    TapeVar::from_f64(0.5),
                    TapeVar::from_f64(1.0 / 12.0),
                    &[TapeVar::from_f64(0.2)],
                    TapeVar::from_f64(0.98),
                    1.0,
                    1e-4,
                ),
                Err(SignatureVolError::InvalidInput(_))
            ));
            assert_eq!(TapeScope::with_active(|t| t.len()), before);

            assert!(matches!(
                try_calibrate_signature_vol_joint_ift(
                    bad_m,
                    &bank,
                    spot_tv,
                    TapeVar::from_f64(0.03),
                    TapeVar::from_f64(0.01),
                    &spx_q_tv,
                    &[],
                    &[],
                    &cfg,
                ),
                Err(SignatureVolError::InvalidInput(_))
            ));
            assert_eq!(TapeScope::with_active(|t| t.len()), before);
        }

        assert!(matches!(
            try_price_spx_strip(
                &base_tv,
                &bank,
                spot_tv,
                TapeVar::from_f64(0.03),
                TapeVar::from_f64(0.01),
                exp_tv,
                &[TapeVar::from_f64(100.0)],
            ),
            Err(SignatureVolError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        assert!(matches!(
            try_price_vix_strip(
                &base_tv,
                &bank,
                exp_tv,
                TapeVar::from_f64(1.0 / 12.0),
                &[TapeVar::from_f64(0.2)],
                TapeVar::from_f64(0.98),
                1.0,
                1e-4,
            ),
            Err(SignatureVolError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let mut tape = guard.stop().unwrap();
        tape.clear();
    }
}

#[test]
fn b4_shifted_logsumexp_extreme_vol_and_unattainable_quotes() {
    let bank = SignaturePathBank::try_simulate_uniform(2.0, 0.8, 0.5, 20, 64, 1, 2026).unwrap();

    // (a) Extreme constant vol ell = [120, 0, 0], rho = -0.9, T = 0.5 (max_eta ~ -2700)
    //     must return Ok with exact BS price 100 * exp(-0.01 * 0.5) = 99.5012479...
    let spot = 100.0;
    let rate = 0.03;
    let div = 0.01;
    let expiry = 0.5;
    let strike = 100.0;
    let extreme_model = SignatureVolModel {
        ell: vec![120.0, 0.0, 0.0],
        rho: -0.9,
        lambda: 2.0,
        eta: 0.8,
        level: 1,
    };
    let spx =
        try_price_spx_strip(&extreme_model, &bank, spot, rate, div, expiry, &[strike]).unwrap();
    let expected_bs = ql_vol::black_scholes_price(spot, strike, 120.0, expiry, rate, div, true);
    assert!(
        (spx.call_prices[0] - expected_bs).abs() < 1e-10,
        "extreme vol BS price mismatch: got {} vs expected {expected_bs}",
        spx.call_prices[0]
    );
    assert!((spx.call_prices[0] - 99.50124791926823).abs() < 1e-10);
    assert!(spx.raw_effective_forward_mean.is_finite());
    assert!(
        (spx.call_prices[0] - spx.put_prices[0] - spx.discount_factor * (spx.forward - strike))
            .abs()
            < 1e-12
    );

    // Verify AD wrt spot & ell[0] stays finite and exact at extreme vol
    let extreme_d2 = SignatureVolModel {
        ell: vec![
            Dual2::<2>::variable(120.0, 1),
            Dual2::<2>::from_value(0.0),
            Dual2::<2>::from_value(0.0),
        ],
        rho: Dual2::<2>::from_value(-0.9),
        lambda: Dual2::<2>::from_value(2.0),
        eta: Dual2::<2>::from_value(0.8),
        level: 1,
    };
    let spx_d2 = try_price_spx_strip(
        &extreme_d2,
        &bank,
        Dual2::<2>::variable(spot, 0),
        Dual2::<2>::from_value(rate),
        Dual2::<2>::from_value(div),
        Dual2::<2>::from_value(expiry),
        &[Dual2::<2>::from_value(strike)],
    )
    .unwrap();
    assert!(spx_d2.call_prices[0].all_lanes_finite());
    assert!(spx_d2.raw_effective_forward_mean.all_lanes_finite());
    assert!((spx_d2.call_prices[0].d1[0] - (-div * expiry).exp()).abs() < 1e-10);

    // (b) Distorted/unattainable quotes (market_price = 500.0 on spot = 100.0) must NOT hit
    //     0.0 * inf = NaN (NonFiniteEvaluation) inside Levenberg-Marquardt.
    let init = SignatureVolModel {
        ell: vec![0.25, 0.0, 0.0],
        rho: -0.5,
        lambda: 2.0,
        eta: 0.8,
        level: 1,
    };
    let distorted_spx = vec![
        SpxOptionQuote {
            expiry: 0.5,
            strike: 90.0,
            is_call: true,
            market_price: 500.0,
            weight: 1.0,
        },
        SpxOptionQuote {
            expiry: 0.5,
            strike: 100.0,
            is_call: true,
            market_price: 500.0,
            weight: 1.0,
        },
        SpxOptionQuote {
            expiry: 0.5,
            strike: 110.0,
            is_call: true,
            market_price: 500.0,
            weight: 1.0,
        },
    ];
    let distorted_vix = vec![VixFutureQuote {
        expiry: 0.5,
        vix_window: 1.0 / 12.0,
        market_price: 0.25,
        weight: 1.0,
    }];
    let cfg = SignatureVolCalibrationConfig {
        ridge_lambda: 1e-3,
        ..Default::default()
    };
    let res = try_calibrate_signature_vol_joint_ift(
        &init,
        &bank,
        spot,
        rate,
        div,
        &distorted_spx,
        &distorted_vix,
        &[],
        &cfg,
    );
    match res {
        Ok(cal) => {
            assert!(cal.model.ell.iter().all(|v| v.is_finite()));
            assert!(cal.model.rho.is_finite());
        }
        Err(SignatureVolError::CalibrationFailed(msg)) => {
            assert!(
                !msg.contains("NonFiniteEvaluation"),
                "LM must not hit 0*inf=NaN NonFiniteEvaluation: {msg}"
            );
        }
        Err(other) => panic!("unexpected error for distorted quotes: {other:?}"),
    }
}

#[test]
fn b4_joint_calibration_warm_start_square_singular_and_neg_price() {
    let lambda = 2.5;
    let eta = 0.85;
    let spot = 100.0;
    let rate = 0.03;
    let div = 0.01;
    let t_exp = 0.5;
    let vix_window = 1.0 / 12.0;
    let bank = SignaturePathBank::try_simulate_uniform(lambda, eta, t_exp, 16, 128, 1, 77).unwrap();

    let true_model = SignatureVolModel {
        ell: vec![0.20, 0.06, 0.14],
        rho: -0.65,
        lambda,
        eta,
        level: 1,
    };
    let strikes = [90.0, 100.0, 110.0, 120.0];
    let spx_true =
        try_price_spx_strip(&true_model, &bank, spot, rate, div, t_exp, &strikes).unwrap();
    let df_vix = (-rate * t_exp).exp();
    let vix_true = try_price_vix_strip(
        &true_model,
        &bank,
        t_exp,
        vix_window,
        &[0.18, 0.24],
        df_vix,
        1.0,
        1e-4,
    )
    .unwrap();

    let spx_quotes_4: Vec<SpxOptionQuote<f64>> = strikes
        .iter()
        .enumerate()
        .map(|(i, &k)| SpxOptionQuote {
            expiry: t_exp,
            strike: k,
            is_call: true,
            market_price: spx_true.call_prices[i],
            weight: 1.0,
        })
        .collect();
    let vf_quotes = vec![VixFutureQuote {
        expiry: t_exp,
        vix_window,
        market_price: vix_true.vix_future,
        weight: 25.0,
    }];

    // (a1) Zero-initialized ell = [0, 0, 0] with ridge_lambda = 0.0 must warm-start & recover truth
    let zero_init = SignatureVolModel {
        ell: vec![0.0, 0.0, 0.0],
        rho: -0.3,
        lambda,
        eta,
        level: 1,
    };
    let cal_zero_unreg = try_calibrate_signature_vol_joint_ift(
        &zero_init,
        &bank,
        spot,
        rate,
        div,
        &spx_quotes_4,
        &vf_quotes,
        &[],
        &SignatureVolCalibrationConfig {
            calibrate_rho: true,
            ridge_lambda: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(cal_zero_unreg.grad_norm < 1e-10);
    assert!(cal_zero_unreg.rmse < 1e-10);
    for a in 0..3 {
        assert!((cal_zero_unreg.model.ell[a] - true_model.ell[a]).abs() < 1e-7);
    }
    assert!((cal_zero_unreg.model.rho - true_model.rho).abs() < 1e-7);

    // (a2) Zero-initialized ell = [0, 0, 0] with ridge_lambda = 1e-3, calibrate_rho = false,
    //      ell_prior = None must NOT stick at uncalibrated [0, 0, 0]
    let zero_init_fixed_rho = SignatureVolModel {
        ell: vec![0.0, 0.0, 0.0],
        rho: true_model.rho,
        lambda,
        eta,
        level: 1,
    };
    let cal_zero_ridge = try_calibrate_signature_vol_joint_ift(
        &zero_init_fixed_rho,
        &bank,
        spot,
        rate,
        div,
        &spx_quotes_4,
        &vf_quotes,
        &[],
        &SignatureVolCalibrationConfig {
            calibrate_rho: false,
            ridge_lambda: 1e-3,
            ell_prior: None,
            ..Default::default()
        },
    )
    .unwrap();
    let ell_norm = cal_zero_ridge
        .model
        .ell
        .iter()
        .map(|v| v * v)
        .sum::<f64>()
        .sqrt();
    assert!(
        ell_norm > 0.15,
        "zero-init with ridge must calibrate away from 0, got {:?}",
        cal_zero_ridge.model.ell
    );
    assert!(cal_zero_ridge.rmse < 0.05);
    assert!(cal_zero_ridge.grad_norm < 1e-10);

    // (b) Square m_quotes == p_dim (3 SPX + 1 VIX future = 4 quotes, p_dim = 4, ridge = 0.0)
    //     with noisy (nonzero-residual) quotes must converge to grad_norm < 1e-10!
    let spx_noisy_3 = vec![
        SpxOptionQuote {
            expiry: t_exp,
            strike: 90.0,
            is_call: true,
            market_price: spx_true.call_prices[0] + 0.08,
            weight: 1.0,
        },
        SpxOptionQuote {
            expiry: t_exp,
            strike: 100.0,
            is_call: true,
            market_price: spx_true.call_prices[1] - 0.06,
            weight: 1.0,
        },
        SpxOptionQuote {
            expiry: t_exp,
            strike: 110.0,
            is_call: true,
            market_price: spx_true.call_prices[2] + 0.05,
            weight: 1.0,
        },
    ];
    let vf_noisy_1 = vec![VixFutureQuote {
        expiry: t_exp,
        vix_window,
        market_price: vix_true.vix_future + 0.004,
        weight: 25.0,
    }];
    let init_sq = SignatureVolModel {
        ell: vec![0.18, 0.02, 0.10],
        rho: -0.5,
        lambda,
        eta,
        level: 1,
    };
    let cal_sq = try_calibrate_signature_vol_joint_ift(
        &init_sq,
        &bank,
        spot,
        rate,
        div,
        &spx_noisy_3,
        &vf_noisy_1,
        &[],
        &SignatureVolCalibrationConfig {
            calibrate_rho: true,
            ridge_lambda: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    assert!(
        cal_sq.grad_norm < 1e-10,
        "square noisy calibration grad_norm={} >= 1e-10",
        cal_sq.grad_norm
    );
    assert!(cal_sq.hessian_condition_number.is_finite() && cal_sq.hessian_condition_number < 1e12);
    // Verify Dual<1> IFT derivative matches primal ift_jacobian_dtheta_dq on square noisy system
    let init_sq_d1 = SignatureVolModel {
        ell: init_sq
            .ell
            .iter()
            .copied()
            .map(Dual::<1>::from_value)
            .collect(),
        rho: Dual::<1>::from_value(init_sq.rho),
        lambda: Dual::<1>::from_value(lambda),
        eta: Dual::<1>::from_value(eta),
        level: 1,
    };
    let spx_sq_d1: Vec<SpxOptionQuote<Dual<1>>> = spx_noisy_3
        .iter()
        .enumerate()
        .map(|(i, q)| SpxOptionQuote {
            expiry: q.expiry,
            strike: Dual::<1>::from_value(q.strike),
            is_call: q.is_call,
            market_price: if i == 1 {
                Dual::<1>::variable(q.market_price, 0)
            } else {
                Dual::<1>::from_value(q.market_price)
            },
            weight: q.weight,
        })
        .collect();
    let vf_sq_d1: Vec<VixFutureQuote<Dual<1>>> = vf_noisy_1
        .iter()
        .map(|q| VixFutureQuote {
            expiry: q.expiry,
            vix_window: q.vix_window,
            market_price: Dual::<1>::from_value(q.market_price),
            weight: q.weight,
        })
        .collect();
    let cal_sq_d1 = try_calibrate_signature_vol_joint_ift(
        &init_sq_d1,
        &bank,
        Dual::<1>::from_value(spot),
        Dual::<1>::from_value(rate),
        Dual::<1>::from_value(div),
        &spx_sq_d1,
        &vf_sq_d1,
        &[],
        &SignatureVolCalibrationConfig {
            calibrate_rho: true,
            ridge_lambda: 0.0,
            ..Default::default()
        },
    )
    .unwrap();
    for a in 0..3 {
        assert!(
            (cal_sq_d1.model.ell[a].d[0] - cal_sq.ift_jacobian_dtheta_dq[(a, 1)]).abs() < 1e-10
        );
    }
    assert!((cal_sq_d1.model.rho.d[0] - cal_sq.ift_jacobian_dtheta_dq[(3, 1)]).abs() < 1e-10);

    // (c) Rank-deficient singular Hessian (5 duplicate SPX quotes, ridge = 0) must return
    //     Err(CalibrationFailed) with 0 leaked ops on 1st- and 2nd-order TapeScope
    for second_order in [false, true] {
        let guard = if second_order {
            TapeScope::guard_with_hessian()
        } else {
            TapeScope::guard()
        };
        let [spot_tv, mkt_tv] =
            TapeScope::with_active(|t| [t.input(spot), t.input(spx_true.call_prices[1])]);
        let before = TapeScope::with_active(|t| t.len());
        let init_tv = SignatureVolModel {
            ell: vec![
                TapeVar::from_f64(0.20),
                TapeVar::from_f64(0.05),
                TapeVar::from_f64(0.10),
            ],
            rho: TapeVar::from_f64(-0.5),
            lambda: TapeVar::from_f64(lambda),
            eta: TapeVar::from_f64(eta),
            level: 1,
        };
        let dup_spx = vec![
            SpxOptionQuote {
                expiry: t_exp,
                strike: TapeVar::from_f64(100.0),
                is_call: true,
                market_price: mkt_tv,
                weight: 1.0,
            };
            5
        ];
        assert!(matches!(
            try_calibrate_signature_vol_joint_ift(
                &init_tv,
                &bank,
                spot_tv,
                TapeVar::from_f64(rate),
                TapeVar::from_f64(div),
                &dup_spx,
                &[],
                &[],
                &SignatureVolCalibrationConfig {
                    calibrate_rho: true,
                    ridge_lambda: 0.0,
                    ..Default::default()
                },
            ),
            Err(SignatureVolError::CalibrationFailed(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        // (d) Negative market prices must return Err(InvalidInput) with 0 leaked ops
        let neg_spx = vec![SpxOptionQuote {
            expiry: t_exp,
            strike: TapeVar::from_f64(100.0),
            is_call: true,
            market_price: TapeVar::from_f64(-2.0),
            weight: 1.0,
        }];
        assert!(matches!(
            try_calibrate_signature_vol_joint_ift(
                &init_tv,
                &bank,
                spot_tv,
                TapeVar::from_f64(rate),
                TapeVar::from_f64(div),
                &neg_spx,
                &[],
                &[],
                &SignatureVolCalibrationConfig {
                    ridge_lambda: 1e-2,
                    ..Default::default()
                },
            ),
            Err(SignatureVolError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let neg_vf = vec![VixFutureQuote {
            expiry: t_exp,
            vix_window,
            market_price: TapeVar::from_f64(-0.1),
            weight: 1.0,
        }];
        assert!(matches!(
            try_calibrate_signature_vol_joint_ift(
                &init_tv,
                &bank,
                spot_tv,
                TapeVar::from_f64(rate),
                TapeVar::from_f64(div),
                &[],
                &neg_vf,
                &[],
                &SignatureVolCalibrationConfig {
                    calibrate_rho: false,
                    ridge_lambda: 1e-2,
                    ..Default::default()
                },
            ),
            Err(SignatureVolError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let neg_vo = vec![VixOptionQuote {
            expiry: t_exp,
            vix_window,
            strike: TapeVar::from_f64(0.20),
            discount_factor: TapeVar::from_f64(df_vix),
            is_call: true,
            market_price: TapeVar::from_f64(-0.05),
            weight: 1.0,
        }];
        assert!(matches!(
            try_calibrate_signature_vol_joint_ift(
                &init_tv,
                &bank,
                spot_tv,
                TapeVar::from_f64(rate),
                TapeVar::from_f64(div),
                &[],
                &[],
                &neg_vo,
                &SignatureVolCalibrationConfig {
                    calibrate_rho: false,
                    ridge_lambda: 1e-2,
                    ..Default::default()
                },
            ),
            Err(SignatureVolError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        let mut tape = guard.stop().unwrap();
        tape.clear();
    }
}

#[test]
fn spx_pair_errors_scale_in_cash_and_constant_paths_retain_carry() {
    let bank =
        SignaturePathBank::try_simulate_on_grid(1., 1., vec![0., 0.5, 1.], 16, 1, 77).unwrap();
    let mut model = SignatureVolModel {
        ell: vec![0.2, 0.04, 0.15],
        rho: -0.75,
        lambda: 1.,
        eta: 1.,
        level: 1,
    };
    let price = |s| try_price_spx_strip(&model, &bank, s, 0.03, 0.01, 1., &[s]).unwrap();
    let unit = price(1.);
    assert!(unit.call_standard_errors[0] > 0.);
    for scale in [1e-200, 1e200] {
        let p = price(scale);
        for (x, y) in [
            (p.call_prices[0], unit.call_prices[0]),
            (p.put_prices[0], unit.put_prices[0]),
            (p.call_standard_errors[0], unit.call_standard_errors[0]),
            (p.put_standard_errors[0], unit.put_standard_errors[0]),
        ] {
            assert!((x / scale / y - 1.).abs() < 1e-10, "{scale:e} {x:e} {y:e}");
        }
    }
    model.rho = 0.;
    model.ell = vec![1e-18, 0., 0.];
    let p = try_price_spx_strip(&model, &bank, 1e18, 1e-18, 0., 1., &[1e18]).unwrap();
    assert!((p.call_prices[0] - 1.083_315_470_587_686_4).abs() < 1e-14);
    assert!((p.call_prices[0] - p.put_prices[0] - 1.).abs() < 1e-14);
    assert_eq!(p.call_standard_errors, [0.]);
    assert_eq!(p.put_standard_errors, [0.]);
    assert!(try_price_spx_strip(&model, &bank, 1., 0., 0., 2., &[1.]).is_err());
}

#[test]
fn smoothed_vix_payoffs_keep_the_smaller_tail_and_its_sensitivities() {
    let c = Dual2::<1>::from_value;
    let model = PureOuPolynomialVolModel {
        coeffs: vec![Dual2::variable(0.2, 0)],
        rho: c(0.),
        lambda: c(1.),
        eta: c(1.),
    };
    let p = model
        .try_price_vix_strip_gauss_hermite(c(1.), c(0.1), &[c(120.)], c(1.), 100., 1e-8)
        .unwrap();
    // Smoothed positive part at -100 is eps²/(4*100) to this precision.
    let call = p.call_prices[0];
    for (got, expected) in [
        (call.val, 2.5e-19),
        (call.d1[0], 2.5e-19),
        (call.d2[0][0], 5e-19),
    ] {
        assert!(
            (got / expected - 1.).abs() < 1e-12,
            "{got:e} vs {expected:e}"
        );
    }
}

#[test]
fn spx_constant_vol_preserves_tiny_black_prices_and_derivatives() {
    type D = Dual2<1>;
    let c = D::from_value;
    let bank = SignaturePathBank::try_simulate_on_grid(1., 1., vec![0., 1.], 4, 0, 77).unwrap();
    let (spot, t, z, rate) = (c(100.), c(0.5), c(0.), c(0.03));
    for vol in [1e-8, 1e-12, -1e-13, 1e-200, 0.] {
        let sigma = D::variable(vol, 0);
        let model = SignatureVolModel {
            ell: vec![sigma],
            rho: z,
            lambda: c(1.),
            eta: c(1.),
            level: 0,
        };
        let price = try_price_spx_strip(&model, &bank, spot, rate, rate, t, &[spot]).unwrap();
        let exact = ql_vol::black_scholes_price(spot, spot, sigma.abs(), t, rate, rate, true);
        for value in [price.call_prices[0], price.put_prices[0]] {
            assert_eq!(value.val, exact.val);
            assert_eq!(value.d1, exact.d1);
            assert_eq!(value.d2, exact.d2);
        }
    }
}

#[test]
fn spx_calibration_keeps_tiny_vol_and_distinct_expiries() {
    type D = Dual2<1>;
    let c = D::from_value;
    let (spot, z) = (c(49.), c(0.));
    let sigma = 1e-13;
    let model = SignatureVolModel {
        ell: vec![c(sigma)],
        rho: z,
        lambda: c(1.),
        eta: c(1.),
        level: 0,
    };
    // Multiplication by the rounded reciprocal of 98 would move an ATM forward by one ulp.
    let bank = SignaturePathBank::try_simulate_on_grid(1., 1., vec![0., 1.], 98, 0, 77).unwrap();
    let config = SignatureVolCalibrationConfig {
        calibrate_rho: false,
        ..Default::default()
    };
    let quote = |expiry: f64| SpxOptionQuote {
        expiry,
        strike: spot,
        is_call: true,
        market_price: D::variable(49. * sigma * (expiry / std::f64::consts::TAU).sqrt(), 0),
        weight: 1.,
    };
    let fit = try_calibrate_signature_vol_joint_ift(
        &model,
        &bank,
        spot,
        z,
        z,
        &[quote(0.5)],
        &[],
        &[],
        &config,
    )
    .unwrap();
    let vega = 49. * (0.5 / std::f64::consts::TAU).sqrt();
    assert!((fit.model.ell[0].val / sigma - 1.).abs() < 1e-13);
    assert!((fit.model.ell[0].d1[0] * vega - 1.).abs() < 1e-13);
    assert!((fit.ift_jacobian_dtheta_dq[(0, 0)] * vega - 1.).abs() < 1e-13);
    let pv = try_price_spx_strip(&fit.model, &bank, spot, z, z, c(0.5), &[spot]).unwrap();
    assert_eq!(pv.raw_effective_forward_mean.val, spot.val);
    assert!((pv.call_prices[0].val / quote(0.5).market_price.val - 1.).abs() < 1e-13);

    let tiny = SignaturePathBank::try_simulate_on_grid(1., 1., vec![0., 1e-14], 4, 0, 77).unwrap();
    assert!(tiny.path_sig_2n_at_time(0, 9e-13).is_err());
    assert!(matches!(
        try_calibrate_signature_vol_joint_ift(
            &model,
            &tiny,
            spot,
            z,
            z,
            &[quote(1e-14), quote(9e-13)],
            &[],
            &[],
            &config,
        ),
        Err(SignatureVolError::InvalidInput(_))
    ));
}

#[test]
fn off_grid_expiry_uses_the_same_ou_transition_as_a_shorter_last_step() {
    let expiry = 0.43;
    for lambda in [0.0, 1.7] {
        let simulate = |end| {
            SignaturePathBank::try_simulate_on_grid(lambda, 0.8, vec![0.0, 0.2, end], 16, 1, 41)
                .unwrap()
        };
        let bank = simulate(1.0);
        let shorter = simulate(expiry);
        let model = SignatureVolModel {
            ell: vec![0.20, 0.04, 0.15],
            rho: -0.75,
            lambda,
            eta: 0.8,
            level: 1,
        };
        let spx = |b| try_price_spx_strip(&model, b, 100.0, 0.03, 0.01, expiry, &[100.0]).unwrap();
        let vix = |b| try_price_vix_strip(&model, b, expiry, 0.1, &[0.2], 0.99, 1.0, 0.0).unwrap();
        assert_eq!(spx(&bank), spx(&shorter));
        assert_eq!(vix(&bank), vix(&shorter));
        for path in 0..bank.n_paths {
            let (x, sig) = bank.path_sig_2n_at_time(path, expiry).unwrap();
            assert_eq!(x, shorter.path_state_at_step(path, 2));
            assert_eq!(&sig[..3], shorter.path_sig_n_at_step(path, 2));
            let (at_node, _) = bank.path_sig_2n_at_time(path, 0.2_f64.next_up()).unwrap();
            assert_eq!(at_node, bank.path_state_at_step(path, 1));
        }
    }
}

#[test]
fn signature_bank_rejects_changed_factor_units_and_stale_paths() {
    let model = SignatureVolModel {
        ell: vec![0., 0., 1e17],
        lambda: 0.,
        eta: 1e-17,
        level: 1,
        rho: 0.,
    };
    let mut bank = SignaturePathBank::try_simulate_uniform(0., 1e-12, 1., 10, 32, 1, 42).unwrap();
    let price = |b: &SignaturePathBank| try_price_vix_strip(&model, b, 1., 0.1, &[], 1., 1., 0.);
    assert!(matches!(
        price(&bank),
        Err(SignatureVolError::InvalidInput(_))
    ));
    bank.eta = model.eta;
    assert!(matches!(
        price(&bank),
        Err(SignatureVolError::InvalidInput(_))
    ));
    let mut bank =
        SignaturePathBank::try_simulate_uniform(0., model.eta, 1., 10, 32, 1, 42).unwrap();
    assert!(price(&bank).is_ok());
    bank.time_grid[1] = 0.15;
    assert!(bank.path_sig_2n_at_time(0, 0.12).is_err());
    bank.time_grid[1] = 0.1;
    bank.seed += 1;
    assert!(bank.path_sig_2n_at_time(0, 0.12).is_err());
}

#[test]
fn signature_bank_rejects_unrepresentable_or_inconsistent_path_counts() {
    for (steps, paths) in [(usize::MAX, 2), (1, usize::MAX - 1)] {
        assert!(
            SignaturePathBank::try_simulate_uniform(1.0, 0.8, 1.0, steps, paths, 1, 0).is_err()
        );
    }
    let mut bank = SignaturePathBank::try_simulate_uniform(1.0, 0.8, 1.0, 1, 2, 1, 0).unwrap();
    bank.n_paths = 4;
    assert!(bank.path_sig_2n_at_time(2, 0.5).is_err());
}

#[test]
fn b4_even_n_paths_and_paired_antithetic_standard_errors() {
    // Odd n_paths must be rejected to preserve exact antithetic symmetry
    assert!(matches!(
        SignaturePathBank::try_simulate_uniform(2.0, 0.8, 0.5, 10, 3, 1, 1),
        Err(SignatureVolError::InvalidInput(_))
    ));
    assert!(matches!(
        SignaturePathBank::try_simulate_on_grid(2.0, 0.8, vec![0.0, 0.25, 0.5], 5, 1, 1),
        Err(SignatureVolError::InvalidInput(_))
    ));

    // Even n_paths = 2 (K = 1 pair) succeeds with exact antithetic symmetry and unpaired fallback SE
    let bank2 = SignaturePathBank::try_simulate_uniform(2.0, 0.8, 0.5, 10, 2, 1, 9).unwrap();
    let x_sum = bank2.path_state_at_step(0, 10) + bank2.path_state_at_step(1, 10);
    assert!(x_sum.abs() < 1e-14, "antithetic symmetry broken: {x_sum}");
    let model = SignatureVolModel {
        ell: vec![0.18, 0.0, 0.25],
        rho: -0.7,
        lambda: 2.0,
        eta: 0.8,
        level: 1,
    };
    let res2 = try_price_spx_strip(
        &model,
        &bank2,
        100.0,
        0.03,
        0.01,
        0.5,
        &[80.0, 100.0, 120.0],
    )
    .unwrap();
    for j in 0..3 {
        assert!(res2.call_standard_errors[j].is_finite() && res2.call_standard_errors[j] >= 0.0);
        assert!(res2.put_standard_errors[j].is_finite() && res2.put_standard_errors[j] >= 0.0);
        assert!(
            (res2.call_standard_errors[j] - res2.put_standard_errors[j]).abs() < 1e-12,
            "K=1 call/put SE parity broken at j={j}: {} vs {}",
            res2.call_standard_errors[j],
            res2.put_standard_errors[j]
        );
    }

    // Paired antithetic delta-method SE across 200 seeds (N = 128, Stein-Stein ITM/ATM/OTM)
    // matches empirical MC SD and preserves exact call/put SE parity.
    let n_seeds = 200usize;
    let test_strikes = [80.0, 100.0, 120.0];
    let mut prices = [
        Vec::with_capacity(n_seeds),
        Vec::with_capacity(n_seeds),
        Vec::with_capacity(n_seeds),
    ];
    let mut ses = [
        Vec::with_capacity(n_seeds),
        Vec::with_capacity(n_seeds),
        Vec::with_capacity(n_seeds),
    ];
    for s in 0..n_seeds {
        let bank =
            SignaturePathBank::try_simulate_uniform(2.0, 0.8, 0.5, 12, 128, 1, 10_000 + s as u64)
                .unwrap();
        let sum_x: f64 = (0..128).map(|p| bank.path_state_at_step(p, 12)).sum();
        assert!(sum_x.abs() < 1e-12);
        let res =
            try_price_spx_strip(&model, &bank, 100.0, 0.03, 0.01, 0.5, &test_strikes).unwrap();
        for j in 0..3 {
            assert!(
                (res.call_standard_errors[j] - res.put_standard_errors[j]).abs() < 1e-12,
                "call/put SE parity violated at strike {}: {} vs {}",
                test_strikes[j],
                res.call_standard_errors[j],
                res.put_standard_errors[j]
            );
            prices[j].push(res.call_prices[j]);
            ses[j].push(res.call_standard_errors[j]);
        }
    }
    for j in 0..3 {
        let mean_p = prices[j].iter().sum::<f64>() / (n_seeds as f64);
        let emp_var =
            prices[j].iter().map(|&p| (p - mean_p).powi(2)).sum::<f64>() / ((n_seeds - 1) as f64);
        let emp_sd = emp_var.sqrt();
        let mean_se = ses[j].iter().sum::<f64>() / (n_seeds as f64);
        let ratio = mean_se / emp_sd;
        assert!(
            (0.85..=1.15).contains(&ratio),
            "paired antithetic SE ratio out of unbiased range at K={}: mean_se={mean_se:.5}, emp_sd={emp_sd:.5}, ratio={ratio:.3}",
            test_strikes[j]
        );
    }
}

#[test]
fn b4_smooth_tiny_vix2_floor_derivatives() {
    let lambda = 2.0;
    let eta = 0.8;
    let expiry = 0.5;
    let vix_window = 1.0 / 12.0;
    let df = 0.985;
    let bank = SignaturePathBank::try_simulate_uniform(lambda, eta, expiry, 10, 32, 1, 55).unwrap();

    // 1. At ell = [0, 0, 0] (vix2 == 0): Dual<1>, Dual2<1>, and TapeVar remain completely finite
    let zero_sig_d2 = SignatureVolModel {
        ell: vec![
            Dual2::<1>::variable(0.0, 0),
            Dual2::<1>::from_value(0.0),
            Dual2::<1>::from_value(0.0),
        ],
        rho: Dual2::<1>::from_value(-0.5),
        lambda: Dual2::<1>::from_value(lambda),
        eta: Dual2::<1>::from_value(eta),
        level: 1,
    };
    let vix_zero_sig = try_price_vix_strip(
        &zero_sig_d2,
        &bank,
        Dual2::<1>::from_value(expiry),
        Dual2::<1>::from_value(vix_window),
        &[Dual2::<1>::from_value(0.20)],
        Dual2::<1>::from_value(df),
        1.0,
        1e-4,
    )
    .unwrap();
    assert!(vix_zero_sig.vix_future.all_lanes_finite());
    assert!(vix_zero_sig.vix_variance_swap_strike.all_lanes_finite());

    let zero_pure_d2 = PureOuPolynomialVolModel {
        coeffs: vec![Dual2::<1>::variable(0.0, 0), Dual2::<1>::from_value(0.0)],
        lambda: Dual2::<1>::from_value(lambda),
        eta: Dual2::<1>::from_value(eta),
        rho: Dual2::<1>::from_value(-0.5),
    };
    let vix_zero_pure = zero_pure_d2
        .try_price_vix_strip_gauss_hermite(
            Dual2::<1>::from_value(expiry),
            Dual2::<1>::from_value(vix_window),
            &[Dual2::<1>::from_value(0.20)],
            Dual2::<1>::from_value(df),
            1.0,
            1e-4,
        )
        .unwrap();
    assert!(vix_zero_pure.vix_future.all_lanes_finite());
    assert!(vix_zero_pure.vix_variance_swap_strike.all_lanes_finite());

    // 2. At ell = [1e-13, 0, 0] (vix2 = 1e-26 < 1e-24): d(vix_future)/d(ell_0) smoothly
    //    recovers 1.0 (instead of hard-zeroing to 0.0) on both path-bank and Gauss-Hermite pricers!
    let tiny = 1e-13;
    let tiny_sig_d1 = SignatureVolModel {
        ell: vec![
            Dual::<1>::variable(tiny, 0),
            Dual::<1>::from_value(0.0),
            Dual::<1>::from_value(0.0),
        ],
        rho: Dual::<1>::from_value(-0.5),
        lambda: Dual::<1>::from_value(lambda),
        eta: Dual::<1>::from_value(eta),
        level: 1,
    };
    let vix_tiny_sig = try_price_vix_strip(
        &tiny_sig_d1,
        &bank,
        Dual::<1>::from_value(expiry),
        Dual::<1>::from_value(vix_window),
        &[Dual::<1>::from_value(0.20)],
        Dual::<1>::from_value(df),
        1.0,
        1e-4,
    )
    .unwrap();
    assert!(
        (vix_tiny_sig.vix_future.d[0] - 1.0).abs() < 1e-3,
        "tiny vix2 d(vix_future)/d(ell_0) expected ~1.0, got {}",
        vix_tiny_sig.vix_future.d[0]
    );
    assert!(
        (vix_tiny_sig.vix_variance_swap_strike.d[0] - 1.0).abs() < 1e-3,
        "tiny vix2 d(vix_var_swap)/d(ell_0) expected ~1.0, got {}",
        vix_tiny_sig.vix_variance_swap_strike.d[0]
    );

    let tiny_pure_d1 = PureOuPolynomialVolModel {
        coeffs: vec![Dual::<1>::variable(tiny, 0), Dual::<1>::from_value(0.0)],
        lambda: Dual::<1>::from_value(lambda),
        eta: Dual::<1>::from_value(eta),
        rho: Dual::<1>::from_value(-0.5),
    };
    let vix_tiny_pure = tiny_pure_d1
        .try_price_vix_strip_gauss_hermite(
            Dual::<1>::from_value(expiry),
            Dual::<1>::from_value(vix_window),
            &[Dual::<1>::from_value(0.20)],
            Dual::<1>::from_value(df),
            1.0,
            1e-4,
        )
        .unwrap();
    assert!(
        (vix_tiny_pure.vix_future.d[0] - 1.0).abs() < 1e-3,
        "GH tiny vix2 d(vix_future)/d(c_0) expected ~1.0, got {}",
        vix_tiny_pure.vix_future.d[0]
    );
    assert!(
        (vix_tiny_pure.vix_variance_swap_strike.d[0] - 1.0).abs() < 1e-3,
        "GH tiny vix2 d(vix_var_swap)/d(c_0) expected ~1.0, got {}",
        vix_tiny_pure.vix_variance_swap_strike.d[0]
    );
}

#[test]
fn pure_ou_vix_invariant_under_factor_rescaling() {
    type D = Dual2<1>;
    let c = D::from_value;
    let price = |scale| {
        let model = PureOuPolynomialVolModel {
            coeffs: vec![c(0.), c(1. / scale)],
            lambda: c(0.),
            eta: D::variable(1., 0) * scale,
            rho: c(0.),
        };
        model
            .try_price_vix_strip_gauss_hermite(c(1.), c(0.1), &[c(0.8)], c(0.99), 1., 0.)
            .unwrap()
    };
    let base = price(1.);
    for scale in [1e-200, 1e-17, 1e10, 1e156] {
        let rescaled = price(scale);
        // sigma = x / scale and X_t = scale * W_t imply E[VIX²] = T + delta/2.
        let k = rescaled.vix_variance_swap_strike;
        assert!((k.val - 1.05_f64.sqrt()).abs() < 1e-13, "{k:?}");
        assert!((k.d1[0] - k.val).abs() < 1e-13 && k.d2[0][0].abs() < 1e-13);
        for (a, b) in [
            (base.vix_future, rescaled.vix_future),
            (base.call_prices[0], rescaled.call_prices[0]),
            (base.put_prices[0], rescaled.put_prices[0]),
        ] {
            let err = a - b;
            assert!(
                err.val.abs() < 1e-13 && err.d1[0].abs() < 1e-13 && err.d2[0][0].abs() < 1e-13,
                "{err:?}"
            );
        }
    }
    let large = PureOuPolynomialVolModel {
        coeffs: vec![0., 1e-10],
        lambda: 1.5,
        eta: 1e10,
        rho: 0.,
    };
    let unit = PureOuPolynomialVolModel {
        coeffs: vec![0., 1.],
        eta: 1.,
        ..large
    };
    let expected = unit.vix2_at_state(0.8, 0.1).unwrap();
    assert!((large.vix2_at_state(8e9, 0.1).unwrap() - expected).abs() < 1e-13);
}

#[test]
fn pure_ou_vix_rejects_nonfinite_outputs_and_preserves_tape() {
    let _guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1e155));
    let before = TapeScope::with_active(|t| t.len());
    let c = TapeVar::from_f64;
    let m = PureOuPolynomialVolModel {
        coeffs: vec![x],
        lambda: c(1.),
        eta: c(1.),
        rho: c(0.),
    };
    assert!(matches!(
        m.vix2_polynomial_coeffs(c(0.1)),
        Err(SignatureVolError::NonFinite(_))
    ));
    assert!(matches!(
        m.vix2_at_state(c(1.), c(0.1)),
        Err(SignatureVolError::NonFinite(_))
    ));
    let m = PureOuPolynomialVolModel {
        coeffs: vec![c(0.), c(0.), c(1e308)],
        ..m
    };
    assert!(matches!(
        m.to_signature_ell(2),
        Err(SignatureVolError::NonFinite(_))
    ));
    let m = PureOuPolynomialVolModel {
        coeffs: vec![c(2.)],
        ..m
    };
    assert!(matches!(
        m.try_price_vix_strip_gauss_hermite(c(1.), c(0.1), &[], c(1.), 1e308, 0.),
        Err(SignatureVolError::NonFinite(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
}

#[test]
fn signature_vix_variance_average_avoids_premature_overflow() {
    let bank = SignaturePathBank::try_simulate_uniform(1., 1., 1., 10, 32, 1, 42).unwrap();
    let m = SignatureVolModel {
        ell: vec![1e154, 0., 0.],
        lambda: 1.,
        eta: 1.,
        level: 1,
        rho: 0.,
    };
    let r = try_price_vix_strip(&m, &bank, 1., 0.1, &[], 1., 100., 0.).unwrap();
    assert!(rel_err(r.vix_variance_swap_strike, 1e156) < 1e-14, "{r:?}");
}

#[test]
fn signature_counts_and_checked_outputs_are_total_at_machine_limits() {
    let n = usize::BITS as usize;
    assert_eq!(signature_word_count(n - 1), usize::MAX);
    assert_eq!(poly_sig_basis_dim(n - 2), usize::MAX - n);
    assert_eq!(signature_word_count(usize::MAX), usize::MAX);
    assert_eq!(poly_sig_basis_dim(usize::MAX), usize::MAX);
}

#[test]
fn rejected_signature_outputs_restore_the_active_tape() {
    let _guard = TapeScope::guard_with_hessian();
    let x = TapeScope::with_active(|t| t.input(1e200));
    let c = TapeVar::from_f64;
    let before = TapeScope::with_active(|t| t.len());
    let a = [c(1.), c(0.), x, c(0.), c(0.), c(0.), c(0.)];
    assert!(matches!(
        step_signature(c(1.), x, 2),
        Err(SignatureVolError::NonFinite(_))
    ));
    assert!(matches!(
        chen_multiply(&a, &a, 2),
        Err(SignatureVolError::NonFinite(_))
    ));
    assert!(matches!(
        expected_brownian_signature(c(1.), x, 2),
        Err(SignatureVolError::NonFinite(_))
    ));
    assert!(matches!(
        build_ou_poly_sig_generator(c(0.), x, 2),
        Err(SignatureVolError::NonFinite(_))
    ));
    let phi = DMatrix::from_element(11, 11, c(1.));
    assert!(matches!(
        vix2_quadratic_form_matrix(&a, x, &phi, 1),
        Err(SignatureVolError::NonFinite(_))
    ));
    assert_eq!(TapeScope::with_active(|t| t.len()), before);
    let huge_slope = Dual::<1>::variable(1., 0) * 1e308 - 1e308 + 1.;
    assert!(matches!(
        step_signature(huge_slope, Dual::from_value(4.), 2),
        Err(SignatureVolError::NonFinite(_))
    ));
}

#[test]
fn brownian_signature_scales_the_variance_before_tensor_powers() {
    let c = Dual2::<1>::from_value;
    let t = 1e-200;
    let eta = Dual2::variable(1., 0) * 1e100;
    let sig = expected_brownian_signature(c(t), eta, 6).unwrap();
    // E[X_t^6] / 6! = (η² t)³ / 48, and e₁ ⊗ e₂₂ has coefficient η² t²/4.
    let x6 = sig[word_to_index(&[2; 6]).unwrap()];
    assert!((x6.val - 1. / 48.).abs() < 1e-15);
    assert!((x6.d1[0] - 1. / 8.).abs() < 1e-15);
    assert!((x6.d2[0][0] - 5. / 8.).abs() < 2e-15);
    for w in [[1, 2, 2], [2, 2, 1]] {
        assert!((sig[word_to_index(&w).unwrap()].val / t - 0.25).abs() < 1e-15);
    }
    let sig = step_signature(1e50, -1e-190, 6).unwrap();
    for w in [[2, 2, 1, 1, 1, 1], [1, 1, 1, 1, 2, 2]] {
        assert!((sig[word_to_index(&w).unwrap()] / 1e-180 * 720. - 1_f64).abs() < 1e-14);
    }
}

#[test]
fn pointwise_polynomial_variance_keeps_state_units_and_small_root_width() {
    let c = Dual2::<1>::from_value;
    for eta in [1e-200, 1., 1e200] {
        let model = PureOuPolynomialVolModel {
            coeffs: vec![c(0.), c(1. / eta)],
            lambda: c(0.),
            eta: c(eta),
            rho: c(0.),
        };
        let v = model
            .vix2_at_state(Dual2::variable(0.8, 0) * eta, c(0.1))
            .unwrap();
        assert!((v.val - 0.69).abs() < 1e-15);
        assert!((v.d1[0] - 1.6).abs() < 1e-15 && (v.d2[0][0] - 2.).abs() < 1e-15);
    }
    for h in [1e-12, 1e-24, 1e-100, 1e-200] {
        let model = PureOuPolynomialVolModel {
            coeffs: vec![c(0.2), c(0.1)],
            lambda: c(0.),
            eta: c(0.5),
            rho: c(0.),
        };
        // At the root, σ_{t+u}=.05 W_u and the conditional average is .05² h/2.
        let v = model.vix2_at_state(Dual2::variable(-2., 0), c(h)).unwrap();
        assert!((v.val / h - 0.00125).abs() < 2e-17, "{v:?}");
        assert!(v.d1[0].abs() < 1e-15 && (v.d2[0][0] - 0.02).abs() < 1e-15);
    }
}

#[test]
fn frozen_signature_bank_factor_units_preserve_off_grid_prices_and_mixed_risk() {
    type D = Dual2<2>;
    let c = D::from_value;
    let price = |eta: f64, level| {
        let bank = SignaturePathBank::try_simulate_on_grid(
            0.3,
            eta,
            vec![0., 0.15, 0.4, 0.7, 1.],
            16,
            level,
            31,
        )
        .unwrap();
        let mut ell = vec![c(0.); signature_word_count(level)];
        ell[0] = D::variable(0.2, 0);
        ell[2] = D::variable(0.1, 1) / eta;
        if level >= 2 {
            ell[6] = c(0.03 / eta.powi(2));
        }
        if level >= 3 {
            ell[14] = c(0.005 / eta.powi(3));
        }
        let m = SignatureVolModel {
            ell,
            rho: c(-0.4),
            lambda: c(0.3),
            eta: c(eta),
            level,
        };
        let spx = try_price_spx_strip(&m, &bank, c(1.), c(0.02), c(0.), c(0.8), &[c(1.)]).unwrap();
        let vix =
            try_price_vix_strip(&m, &bank, c(0.8), c(0.1), &[c(0.21)], c(0.98), 1., 0.005).unwrap();
        [
            spx.call_prices[0],
            spx.put_prices[0],
            spx.raw_effective_forward_mean,
            c(spx.call_standard_errors[0]),
            vix.vix_future,
            vix.call_prices[0],
            vix.vix_variance_swap_strike,
        ]
    };
    for (level, scale) in [(1, 1e200), (2, 1e100), (3, 1e75)] {
        let reference = price(1., level);
        for eta in [scale, 1. / scale] {
            for (p, q) in price(eta, level).into_iter().zip(reference) {
                let err = p - q;
                assert!(
                    err.val.abs() < 5e-14
                        && err.d1.iter().all(|v| v.abs() < 2e-13)
                        && err.d2.iter().flatten().all(|v| v.abs() < 2e-11),
                    "{eta} {level} {err:?}"
                );
            }
        }
    }
}

#[test]
fn normalized_bank_calibration_keeps_the_physical_ridge_and_quote_jacobian() {
    let c = Dual::<3>::from_value;
    let eta = 2048.;
    let bank = SignaturePathBank::try_simulate_uniform(0.3, eta, 1., 4, 16, 1, 7001).unwrap();
    let prior = vec![0.2, 0.01, 0.07 / eta];
    let model = SignatureVolModel {
        ell: prior
            .iter()
            .enumerate()
            .map(|(i, &a)| Dual::variable(a, i))
            .collect(),
        rho: c(-0.4),
        lambda: c(0.3),
        eta: c(eta),
        level: 1,
    };
    let price = try_price_vix_strip(&model, &bank, c(0.8), c(0.1), &[], c(1.), 1., 0.)
        .unwrap()
        .vix_future;
    let quote = VixFutureQuote {
        expiry: 0.8,
        vix_window: 0.1,
        market_price: Dual::variable(price.val, 0),
        weight: 0.8,
    };
    let config = SignatureVolCalibrationConfig {
        calibrate_rho: false,
        ridge_lambda: 0.04,
        ell_prior: Some(prior),
        ..Default::default()
    };
    let fit = try_calibrate_signature_vol_joint_ift(
        &model,
        &bank,
        c(1.),
        c(0.),
        c(0.),
        &[],
        &[quote],
        &[],
        &config,
    )
    .unwrap();
    assert!(fit.objective.val < 1e-22, "{:?}", fit.objective);
    // At an exact fit to the prior, H=μI+w JᵀJ, hence H⁻¹ wJᵀ=wJᵀ/(μ+wJJᵀ).
    let denom = config.ridge_lambda + quote.weight * price.d.iter().map(|v| v * v).sum::<f64>();
    for i in 0..3 {
        let expected = quote.weight * price.d[i] / denom;
        assert!((fit.model.ell[i].d[0] - expected).abs() < 2e-10);
        assert!((fit.ift_jacobian_dtheta_dq[(i, 0)] - expected).abs() < 2e-10);
    }
}

#[test]
fn conditional_spx_retains_tiny_individual_forward_gaps_in_pricing_and_calibration() {
    type D = Dual2<1>;
    let c = D::from_value;
    let seed = 715;
    let paths = 16;
    let bank = SignaturePathBank::try_simulate_uniform(0., 1., 1., 1, paths, 0, seed).unwrap();
    let rho = -0.6_f64;
    let rate = 0.8;
    let residual = (1. - rho * rho).sqrt();
    // In the small-vol limit each path has a Bachelier call with shift
    // r + ρ z and residual width √(1−ρ²), both in units of volatility.
    let mut oracle = [0.; 3];
    for pair in 0..paths / 2 {
        let z = PhiloxRng::new(seed).normal4(pair as u64, 0)[0];
        for shock in [z, -z] {
            let drift = rho * shock;
            let d = (rate + drift) / residual;
            oracle[0] += ((rate + drift) * d.norm_cdf() + residual * d.norm_pdf()) / paths as f64;
            oracle[1] += (drift * d.norm_cdf() + residual * d.norm_pdf()) / paths as f64;
            oracle[2] += rate * rate * d.norm_pdf() / (residual * paths as f64);
        }
    }
    let h = 1e-20;
    let model = SignatureVolModel {
        ell: vec![D::variable(1., 0) * h],
        rho: c(rho),
        lambda: c(0.),
        eta: c(1.),
        level: 0,
    };
    let price =
        try_price_spx_strip(&model, &bank, c(1.), c(rate * h), c(0.), c(1.), &[c(1.)]).unwrap();
    let call = price.call_prices[0] / h;
    for (x, y) in [call.val, call.d1[0], call.d2[0][0]]
        .into_iter()
        .zip(oracle)
    {
        assert!((x - y).abs() < 2e-13, "{x} vs {y}");
    }
    assert!((call.val - price.put_prices[0].val / h - rate).abs() < 1e-14);

    let fit = try_calibrate_signature_vol_joint_ift(
        &model,
        &bank,
        c(1.),
        c(rate * h),
        c(0.),
        &[SpxOptionQuote {
            expiry: 1.,
            strike: c(1.),
            is_call: true,
            market_price: D::variable(oracle[0], 0) * h,
            weight: 1.,
        }],
        &[],
        &[],
        &SignatureVolCalibrationConfig {
            calibrate_rho: false,
            ..Default::default()
        },
    )
    .unwrap();
    let sigma = fit.model.ell[0] / h;
    assert!((fit.spx_model_prices[0].val / h - oracle[0]).abs() < 2e-13);
    assert!((sigma.d1[0] * oracle[1] - 1.).abs() < 1e-12);
    assert!((sigma.d2[0][0] * oracle[1].powi(3) + oracle[2]).abs() < 2e-11);
}

#[test]
fn short_clock_ou_operators_preserve_finite_diffusion_without_squaring_first() {
    let c = Dual2::<1>::from_value;
    for (eta, h) in [(1e155, 1e-310), (1e160, 1e-320)] {
        let factor = Dual2::variable(1., 0) * eta;
        let width = (h * eta) * eta;
        let e = ou_signature_propagator_expm(c(0.), factor, c(h), 2).unwrap();
        let (p, avg) = ou_signature_time_averaged_propagator(c(0.), factor, c(h), 2).unwrap();
        for (z, want) in [
            (e[(10, 0)], 0.5 * width),
            (p[(10, 0)], 0.5 * width),
            (avg[(10, 0)], 0.25 * width),
        ] {
            assert!((z.val - want).abs() < 1e-14);
            assert!((z.d1[0] - 2. * want).abs() < 2e-14 && (z.d2[0][0] - 2. * want).abs() < 2e-14);
        }
        let model = PureOuPolynomialVolModel {
            coeffs: vec![c(0.), c(1.)],
            lambda: c(0.),
            eta: factor,
            rho: c(0.),
        };
        let coeff = model.vix2_polynomial_coeffs(c(h)).unwrap();
        assert!((coeff[0].val - 0.5 * width).abs() < 2e-15 && (coeff[2].val - 1.).abs() < 2e-15);
        let strip = model
            .try_price_vix_strip_gauss_hermite(c(h), c(h), &[], c(1.), 1., 0.)
            .unwrap();
        let k = strip.vix_variance_swap_strike;
        assert!((k.val - (1.5 * width).sqrt()).abs() < 2e-14);
        assert!((k.d1[0] - k.val).abs() < 1e-14 && k.d2[0][0].abs() < 2e-14);
    }
}

#[test]
fn stochastic_signature_prices_keep_extreme_but_finite_cash_and_carry() {
    let bank = SignaturePathBank::try_simulate_uniform(0., 1., 1., 4, 64, 1, 1).unwrap();
    let model = SignatureVolModel {
        level: 1,
        ell: vec![0.2, 0.01, 0.05],
        lambda: 0.,
        eta: 1.,
        rho: -0.6,
    };
    let unit = try_price_spx_strip(&model, &bank, 1., 0., 0., 1., &[1.]).unwrap();
    for (spot, r) in [(1e307, 0_f64), (1e-180, 400.), (1e180, -400.)] {
        let prepaid = spot * r.exp();
        let forward = prepaid / (-r).exp();
        let p = try_price_spx_strip(&model, &bank, spot, r, -r, 1., &[forward]).unwrap();
        assert!((p.forward / forward - 1.).abs() < 1e-13);
        assert!(
            (p.raw_effective_forward_mean / forward - unit.raw_effective_forward_mean).abs()
                < 1e-13
        );
        for (scaled, base) in [
            (p.call_prices[0], unit.call_prices[0]),
            (p.put_prices[0], unit.put_prices[0]),
            (p.call_standard_errors[0], unit.call_standard_errors[0]),
            (p.put_standard_errors[0], unit.put_standard_errors[0]),
        ] {
            assert!(
                (scaled / prepaid - base).abs() < 1e-13,
                "{scaled} {prepaid} {base}"
            );
        }
    }
}
