mod common;

use common::{assert_close, fd2_first, fd2_second_diag};
use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_vol::{
    CarrMadanError, CarrMadanMarginalProbability, CarrMadanSurface, CarrMadanVolQuoteKind,
    KlsSabrError, KlsSabrGridConfig, KlsSabrParams, KlsSabrPdeDensity, bachelier_price,
    black76_undiscounted, normal_sabr_vol,
};

// ============================================================================
// 1. Coordinate Transforms & Smooth Singular Limits (beta in [0,1], F->F0, nu->0)
// ============================================================================

#[test]
fn kls_coordinate_transforms_roundtrip_and_ad_smooth_at_singular_limits() {
    let shift = 0.03;
    let f0 = -0.005;
    let alpha = 0.08;
    let rho = -0.35;

    // 1. Primal round-trips across beta = 0, interior, near-1, beta = 1, and nu = 0 / tiny / large.
    for &beta in &[0.0, 0.25, 0.5, 0.9999, 1.0] {
        for &nu in &[0.0, 1e-8, 0.45, 1.1] {
            let pde = KlsSabrPdeDensity::try_new(
                KlsSabrParams {
                    forward: f0,
                    expiry: 1.0,
                    alpha,
                    beta,
                    rho,
                    nu,
                    shift,
                },
                KlsSabrGridConfig {
                    z_steps: 42,
                    t_steps: 10,
                    n_std_dev: 4.5,
                },
            )
            .unwrap();

            for &k in &[-0.025, -0.01, f0, f0 + 1e-10, 0.0, 0.02, 0.08] {
                let y = pde.y_of_f(k);
                let f_rt = pde.f_of_y(y);
                assert_close(
                    f_rt,
                    k,
                    1e-12 * (1.0 + k.abs()),
                    &format!("f_of_y(y_of_f) beta={beta} nu={nu} k={k}"),
                );

                let z = pde.z_of_y(y);
                let y_rt = pde.y_of_z(z);
                assert_close(
                    y_rt,
                    y,
                    1e-12 * (1.0 + y.abs()),
                    &format!("y_of_z(z_of_y) beta={beta} nu={nu} k={k}"),
                );

                let zf = pde.z_of_f(k);
                let fz = pde.f_of_z(zf);
                assert_close(
                    fz,
                    k,
                    1e-12 * (1.0 + k.abs()),
                    &format!("f_of_z(z_of_f) beta={beta} nu={nu} k={k}"),
                );
            }
            assert_close(pde.z_of_f(f0), 0.0, 1e-15, "z(F0) == 0");
            assert_close(pde.f_of_z(0.0), f0, 1e-15, "F(0) == F0");
        }
    }

    // 2. Active Dual2 lanes right at singular limits: F = F0, nu = 0, beta = 0, and beta = 1.
    for &(beta0, nu0, k0) in &[
        (0.0, 0.0, f0),
        (1.0, 0.0, f0),
        (1.0, 0.0, 0.015),
        (0.5, 0.0, f0),
        (0.0, 0.5, f0),
        (1.0, 0.5, f0),
    ] {
        // Variables: [k, nu, beta]
        let k_d2 = Dual2::<3>::variable(k0, 0);
        let nu_d2 = Dual2::<3>::variable(nu0, 1);
        let beta_d2 = Dual2::<3>::variable(beta0, 2);

        let pde_d2 = KlsSabrPdeDensity::try_new(
            KlsSabrParams {
                forward: Dual2::from_f64(f0),
                expiry: Dual2::from_f64(1.0),
                alpha: Dual2::from_f64(alpha),
                beta: beta_d2,
                rho: Dual2::from_f64(rho),
                nu: nu_d2,
                shift: Dual2::from_f64(shift),
            },
            KlsSabrGridConfig {
                z_steps: 32,
                t_steps: 8,
                n_std_dev: 4.0,
            },
        )
        .unwrap();

        let z_jet = pde_d2.z_of_f(k_d2);
        assert!(
            z_jet.all_lanes_finite(),
            "z_of_f Dual2 hit non-finite lane at beta={beta0}, nu={nu0}, k={k0}: {z_jet:?}"
        );
        // Exact analytical dz/dK at K = F0: (F0 + s)^(-beta) / alpha.
        if (k0 - f0).abs() < 1e-15 {
            let expected_dz_dk = (f0 + shift).powf(-beta0) / alpha;
            assert_close(
                z_jet.d1[0],
                expected_dz_dk,
                1e-13,
                &format!("dz/dK at F0 (beta={beta0}, nu={nu0})"),
            );
        }

        // Check nu right-derivative at nu = 0 and beta one-sided derivative at beta = 0 or 1.
        let eval_z = |k: f64, nu: f64, beta: f64| -> f64 {
            KlsSabrPdeDensity::try_new(
                KlsSabrParams {
                    forward: f0,
                    expiry: 1.0,
                    alpha,
                    beta,
                    rho,
                    nu,
                    shift,
                },
                KlsSabrGridConfig {
                    z_steps: 24,
                    t_steps: 4,
                    n_std_dev: 4.0,
                },
            )
            .unwrap()
            .z_of_f(k)
        };
        let eps = 1e-6;
        let dz_dk_fd = fd2_first(|k| eval_z(k, nu0, beta0), k0, eps);
        assert_close(
            z_jet.d1[0],
            dz_dk_fd,
            1e-6 * (1.0 + dz_dk_fd.abs()),
            &format!("dz/dK vs FD (beta={beta0}, nu={nu0}, k={k0})"),
        );
        if nu0 == 0.0 {
            let dz_dnu_fd = (-3.0 * eval_z(k0, 0.0, beta0) + 4.0 * eval_z(k0, eps, beta0)
                - eval_z(k0, 2.0 * eps, beta0))
                / (2.0 * eps);
            assert_close(
                z_jet.d1[1],
                dz_dnu_fd,
                1e-6 * (1.0 + dz_dnu_fd.abs()),
                &format!("dz/dnu right-deriv at nu=0 (beta={beta0}, k={k0})"),
            );
        }
        let dz_dbeta_fd = if beta0 == 0.0 {
            (-3.0 * eval_z(k0, nu0, 0.0) + 4.0 * eval_z(k0, nu0, eps) - eval_z(k0, nu0, 2.0 * eps))
                / (2.0 * eps)
        } else if beta0 == 1.0 {
            (3.0 * eval_z(k0, nu0, 1.0) - 4.0 * eval_z(k0, nu0, 1.0 - eps)
                + eval_z(k0, nu0, 1.0 - 2.0 * eps))
                / (2.0 * eps)
        } else {
            fd2_first(|b| eval_z(k0, nu0, b), beta0, eps)
        };
        assert_close(
            z_jet.d1[2],
            dz_dbeta_fd,
            1e-6 * (1.0 + dz_dbeta_fd.abs()),
            &format!("dz/dbeta vs FD (beta={beta0}, nu={nu0}, k={k0})"),
        );
    }
}

// ============================================================================
// 2. Exact Analytical Limits (nu = 0: Shifted Black-76, Bachelier, CEV)
// ============================================================================

#[test]
fn kls_matches_exact_black76_bachelier_and_cev_absorption_at_nu_zero() {
    let cfg = KlsSabrGridConfig {
        z_steps: 202,
        t_steps: 60,
        n_std_dev: 6.0,
    };

    // 2a. Shifted Black-76 (beta = 1, nu = 0, negative strikes allowed via shift = 0.02).
    let f0_blk = 0.01;
    let s_blk = 0.02;
    let sigma_blk = 0.35;
    let tau_blk = 1.5;
    let disc = 0.94;
    let pde_blk = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: f0_blk,
            expiry: tau_blk,
            alpha: sigma_blk,
            beta: 1.0,
            rho: 0.0,
            nu: 0.0,
            shift: s_blk,
        },
        cfg,
    )
    .unwrap();
    assert_close(pde_blk.total_probability(), 1.0, 1e-12, "Black total mass");
    assert_close(
        pde_blk.numerical_forward(),
        f0_blk,
        1e-12,
        "Black martingale",
    );
    for &k in &[-0.01, -0.005, 0.0, 0.01, 0.02, 0.04, 0.06] {
        let exact_call =
            disc * black76_undiscounted(f0_blk + s_blk, k + s_blk, sigma_blk, tau_blk, true);
        let kls_call = pde_blk.call_price(k, disc);
        let kls_put = pde_blk.put_price(k, disc);
        assert_close(
            kls_call,
            exact_call,
            2.5e-5,
            &format!("Shifted Black-76 call k={k}"),
        );
        assert_close(
            kls_call - kls_put,
            disc * (f0_blk - k),
            1e-12,
            "Shifted Black put-call parity",
        );
        let iv = pde_blk.implied_shifted_black_vol(k).unwrap();
        assert_close(
            iv,
            sigma_blk,
            2e-3,
            &format!("Shifted Black implied vol flat at k={k}"),
        );
    }

    // 2b. Bachelier normal model (beta = 0, nu = 0, large shift so boundary absorption is negligible).
    let f0_norm = 0.02;
    let s_norm = 0.12;
    let sigma_n = 0.012;
    let tau_norm = 1.0;
    let pde_norm = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: f0_norm,
            expiry: tau_norm,
            alpha: sigma_n,
            beta: 0.0,
            rho: 0.0,
            nu: 0.0,
            shift: s_norm,
        },
        cfg,
    )
    .unwrap();
    assert_close(
        pde_norm.total_probability(),
        1.0,
        1e-12,
        "Bachelier total mass",
    );
    assert_close(
        pde_norm.numerical_forward(),
        f0_norm,
        1e-12,
        "Bachelier martingale",
    );
    for &k in &[-0.01, 0.0, 0.01, 0.02, 0.03, 0.05] {
        let exact_call = bachelier_price(f0_norm, k, sigma_n, tau_norm, disc, true);
        assert_close(
            pde_norm.call_price(k, disc),
            exact_call,
            1e-5,
            &format!("Bachelier call k={k}"),
        );
        let iv_n = pde_norm.implied_bachelier_vol(k).unwrap();
        assert_close(
            iv_n,
            sigma_n,
            5e-4,
            &format!("Bachelier implied vol flat at k={k}"),
        );
    }

    // 2c. Exact CEV zero-strike absorption probability (beta = 0.5, nu = 0): P_L = exp(-2*F0 / (alpha^2 * tau)).
    let f_cev = 0.02;
    let alpha_cev = 0.15;
    let tau_cev = 2.0;
    let pde_cev = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: f_cev,
            expiry: tau_cev,
            alpha: alpha_cev,
            beta: 0.5,
            rho: 0.0,
            nu: 0.0,
            shift: 0.0,
        },
        cfg,
    )
    .unwrap();
    let exact_abs = (-2.0 * f_cev / (alpha_cev * alpha_cev * tau_cev)).exp();
    let (pl, pr) = pde_cev.boundary_probs();
    assert_close(
        pl,
        exact_abs,
        2e-3,
        "CEV zero-strike absorption vs exact exp(-2F/(alpha^2*tau))",
    );
    assert!((0.0..1e-6).contains(&pr));
    assert_close(pde_cev.total_probability(), 1.0, 1e-12, "CEV total mass");
    assert_close(pde_cev.numerical_forward(), f_cev, 1e-12, "CEV martingale");
}

// ============================================================================
// 3. Benign Short-Dated Agreement with Hagan SABR & Shifted Negative Strikes
// ============================================================================

#[test]
fn kls_agrees_with_hagan_sabr_in_benign_short_dated_and_shifted_regimes() {
    let cfg = KlsSabrGridConfig {
        z_steps: 182,
        t_steps: 50,
        n_std_dev: 5.5,
    };

    // 3a. Classic benign Doust (2012) Fig. 3 / QuantLib benchmark.
    let f0 = 0.0488;
    let tau = 1.0;
    let alpha = 0.026;
    let beta = 0.5;
    let nu = 0.4;
    let rho = -0.1;
    let pde = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: f0,
            expiry: tau,
            alpha,
            beta,
            rho,
            nu,
            shift: 0.0,
        },
        cfg,
    )
    .unwrap();

    assert_close(pde.total_probability(), 1.0, 1e-12, "Benign total mass");
    assert_close(pde.numerical_forward(), f0, 1e-10, "Benign martingale");
    assert!(pde.probability_masses().iter().all(|&q| q >= 0.0));
    let (pl, pr) = pde.boundary_probs();
    assert!(pl >= 0.0 && pr >= 0.0);

    let mut strikes = Vec::new();
    let mut kls_calls = Vec::new();
    for i in 1..=60 {
        let k = 0.01 + i as f64 * 0.002;
        let hagan_nv = normal_sabr_vol(f0, k, tau, alpha, beta, rho, nu);
        let hagan_call = bachelier_price(f0, k, hagan_nv, tau, 1.0, true);
        let kls_call = pde.call_price(k, 1.0);
        let kls_put = pde.put_price(k, 1.0);
        assert!(
            (kls_call - hagan_call).abs() < 3e-5,
            "Benign KLS vs Hagan mismatch at k={k}: kls={kls_call}, hagan={hagan_call}"
        );
        assert_close(kls_call - kls_put, f0 - k, 1e-12, "Benign put-call parity");
        strikes.push(k);
        kls_calls.push(kls_call);
    }
    let cm = CarrMadanMarginalProbability::from_call_prices(
        strikes,
        f0,
        tau,
        kls_calls,
        CarrMadanVolQuoteKind::lognormal(),
    )
    .unwrap();
    assert!(
        cm.arbitrage_free(),
        "Benign KLS smile must be arbitrage-free"
    );

    // 3b. Shifted negative-rate benign SABR (F0 = -0.005, shift = 0.03, strikes down to -0.025).
    let f_neg = -0.005;
    let shift = 0.03;
    let alpha_s = 0.06;
    let beta_s = 0.5;
    let nu_s = 0.35;
    let rho_s = -0.25;
    let disc = 0.985;
    let pde_s = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: f_neg,
            expiry: 1.0,
            alpha: alpha_s,
            beta: beta_s,
            rho: rho_s,
            nu: nu_s,
            shift,
        },
        cfg,
    )
    .unwrap();
    assert!(pde_s.f_min() >= -shift - 1e-15);
    assert_close(pde_s.total_probability(), 1.0, 1e-12, "Shifted total mass");
    assert_close(
        pde_s.numerical_forward(),
        f_neg,
        1e-10,
        "Shifted martingale",
    );

    for &k in &[-0.024, -0.015, -0.005, 0.0, 0.005, 0.015, 0.03] {
        let hagan_nv = normal_sabr_vol(f_neg + shift, k + shift, 1.0, alpha_s, beta_s, rho_s, nu_s);
        let hagan_call = bachelier_price(f_neg, k, hagan_nv, 1.0, disc, true);
        let kls_call = pde_s.call_price(k, disc);
        let kls_put = pde_s.put_price(k, disc);
        assert!(
            (kls_call - hagan_call).abs() < 4e-5,
            "Shifted benign KLS vs Hagan at k={k}: kls={kls_call}, hagan={hagan_call}"
        );
        assert_close(
            kls_call - kls_put,
            disc * (f_neg - k),
            1e-12,
            "Shifted negative-strike put-call parity",
        );

        let iv_blk = pde_s.implied_shifted_black_vol(k).unwrap();
        let iv_bach = pde_s.implied_bachelier_vol(k).unwrap();
        assert!(iv_blk > 0.0 && iv_blk.is_finite());
        assert!(iv_bach > 0.0 && iv_bach.is_finite());
        let repriced_blk = disc * black76_undiscounted(f_neg + shift, k + shift, iv_blk, 1.0, true);
        let repriced_bach = bachelier_price(f_neg, k, iv_bach, 1.0, disc, true);
        assert_close(repriced_blk, kls_call, 1e-11, "Shifted Black IV repricing");
        assert_close(repriced_bach, kls_call, 1e-11, "Bachelier IV repricing");
    }
}

// ============================================================================
// 4. Stressed Long-Dated High-nu Regimes (Hagan Fails, KLS Arbitrage-Free!)
// ============================================================================

#[test]
fn kls_guarantees_nonnegative_arbitrage_free_density_in_stressed_long_dated_high_nu_regimes() {
    // Prompt stressed regime: beta = 0.2, nu = 1.1, rho = -0.75, tau = 10.0
    // (both unshifted positive rate and shifted negative-strike rate, plus stressed beta = 1.0).
    let stressed_cases = [
        (0.03, 0.05, 0.2, 1.1, -0.75, 10.0, 0.0, 0.82),
        (0.005, 0.05, 0.2, 1.1, -0.75, 10.0, 0.025, 0.85),
        (0.03, 0.25, 1.0, 1.1, -0.75, 10.0, 0.0, 0.80),
    ];

    for &(f0, alpha, beta, nu, rho, tau, shift, disc) in &stressed_cases {
        // Confirm Hagan asymptotic formula fails with negative butterfly density for the beta=0.2 cases.
        let test_strikes: Vec<f64> = (1..=80).map(|i| -shift + (i as f64) * 0.0015).collect();
        if beta < 0.5 {
            let hagan_calls: Vec<f64> = test_strikes
                .iter()
                .map(|&k| {
                    let nv = normal_sabr_vol(f0 + shift, k + shift, tau, alpha, beta, rho, nu);
                    bachelier_price(f0, k, nv, tau, 1.0, true)
                })
                .collect();
            let cm_hagan = CarrMadanMarginalProbability::from_call_prices(
                test_strikes.clone(),
                f0,
                tau,
                hagan_calls,
                CarrMadanVolQuoteKind::ShiftedLognormal { shift },
            )
            .unwrap();
            assert!(
                !cm_hagan.arbitrage_free()
                    && cm_hagan.butterfly_arbitrage().iter().any(|&flag| flag),
                "Hagan formula must show butterfly arbitrage in stressed regime beta={beta}, nu={nu}, rho={rho}, tau={tau}"
            );
            assert!(
                cm_hagan.density().iter().any(|&q| q < -1e-4),
                "Hagan discrete density must go strictly negative in stressed regime"
            );
        }

        // Now build KlsSabrPdeDensity and verify ALL four PDE conservation & arbitrage invariants.
        let pde = KlsSabrPdeDensity::try_new(
            KlsSabrParams {
                forward: f0,
                expiry: tau,
                alpha,
                beta,
                rho,
                nu,
                shift,
            },
            KlsSabrGridConfig {
                z_steps: 142,
                t_steps: 50,
                n_std_dev: 5.0,
            },
        )
        .unwrap();

        let (pl, pr) = pde.boundary_probs();
        assert!(pl >= 0.0 && pr >= 0.0, "boundary probs must be >= 0");
        assert!(
            pde.f_min() >= -shift - 1e-15,
            "f_min={} must be >= -shift={}",
            pde.f_min(),
            -shift
        );
        assert!(
            pde.probability_masses()
                .iter()
                .all(|&q| q >= 0.0 && q.is_finite()),
            "all interior probability masses must be non-negative and finite"
        );
        let mass_sum: f64 = pde.probability_masses().iter().sum::<f64>() + pl + pr;
        assert_close(
            mass_sum,
            1.0,
            1e-12,
            &format!("total probability conservation beta={beta} shift={shift}"),
        );
        let fwd_sum: f64 = pde
            .grid_strikes()
            .iter()
            .zip(pde.probability_masses())
            .map(|(&fk, &qk)| fk * qk)
            .sum::<f64>()
            + pde.f_min() * pl
            + pde.f_max() * pr;
        assert_close(
            fwd_sum,
            f0,
            1e-10,
            &format!("discrete martingale forward conservation beta={beta} shift={shift}"),
        );

        // Verify put-call parity, monotone digital, non-negative density, and Carr-Madan arbitrage-freedom.
        let mut kls_calls = Vec::with_capacity(test_strikes.len());
        let mut prev_dig = 1.0 + 1e-12;
        for &k in &test_strikes {
            let c_undisc = pde.call_price(k, 1.0);
            let c = pde.call_price(k, disc);
            let p = pde.put_price(k, disc);
            let dig = pde.digital_call_price(k, 1.0);
            let dens = pde.density(k);

            assert_close(
                c - p,
                disc * (f0 - k),
                1e-12,
                &format!("stressed put-call parity beta={beta} k={k}"),
            );
            assert!(
                dig >= -1e-14 && dig <= prev_dig + 1e-12,
                "digital call must be non-increasing: prev={prev_dig}, cur={dig} at k={k}"
            );
            assert!(
                dens >= 0.0 && dens.is_finite(),
                "continuous density must be non-negative at k={k}"
            );
            prev_dig = dig;
            kls_calls.push(c_undisc);
        }

        let cm_kls = CarrMadanMarginalProbability::from_call_prices(
            test_strikes,
            f0,
            tau,
            kls_calls,
            CarrMadanVolQuoteKind::ShiftedLognormal { shift },
        )
        .unwrap();
        assert!(
            cm_kls.arbitrage_free(),
            "KLS PDE smile must be strictly Carr-Madan arbitrage-free: {}",
            cm_kls.arbitrage_summary()
        );
        assert!(cm_kls.call_spread_arbitrage().iter().all(|&f| !f));
        assert!(cm_kls.butterfly_arbitrage().iter().all(|&f| !f));
        assert_close(
            cm_kls.density().iter().sum::<f64>(),
            1.0,
            1e-12,
            "Carr-Madan discrete probabilities sum to 1",
        );

        // Verify strict monotonicity and exact CDF inversion of inverse_cdf(prob).
        let mut prev_q = pde.f_min() - 1.0;
        for step in 0..=100 {
            let prob = step as f64 / 100.0;
            let q = pde.inverse_cdf(prob);
            assert!(
                q >= prev_q - 1e-14 && q >= pde.f_min() - 1e-14 && q <= pde.f_max() + 1e-14,
                "inverse_cdf not monotone at p={prob}: prev={prev_q}, q={q}"
            );
            if prob > pl + 1e-3 && prob < 1.0 - pr - 1e-3 {
                let cdf_roundtrip = 1.0 - pde.digital_call_price(q, 1.0);
                assert_close(
                    cdf_roundtrip,
                    prob,
                    1e-11,
                    &format!("CDF(inverse_cdf(p)) == p at p={prob}"),
                );
            }
            prev_q = q;
        }
    }
}

// ============================================================================
// 5. AD Greeks (Dual, Dual2, ArenaTape/TapeVar) & Err Zero-Tape-Leak Checks
// ============================================================================

#[test]
fn kls_ad_greeks_dual_dual2_and_tape_match_central_fd() {
    let cfg = KlsSabrGridConfig {
        z_steps: 52,
        t_steps: 18,
        n_std_dev: 4.5,
    };
    let f0 = 0.025;
    let alpha0 = 0.055;
    let rho0 = -0.35;
    let nu0 = 0.45;
    let beta0 = 0.5;
    let tau0 = 2.0;
    let shift0 = 0.02;
    let disc0 = 0.93;

    // Test both ATM (K == F0, verifying smooth linear cell density with zero ATM kink!) and OTM strikes.
    for &strike in &[f0, 0.01, -0.005, 0.045] {
        let eval_call = |p: [f64; 4]| -> f64 {
            KlsSabrPdeDensity::try_new(
                KlsSabrParams {
                    forward: p[0],
                    expiry: tau0,
                    alpha: p[1],
                    beta: beta0,
                    rho: p[2],
                    nu: p[3],
                    shift: shift0,
                },
                cfg,
            )
            .unwrap()
            .call_price(strike, disc0)
        };
        let base = [f0, alpha0, rho0, nu0];

        // 5a. Forward Dual<4>
        let p_d1 = [
            Dual::<4>::variable(f0, 0),
            Dual::<4>::variable(alpha0, 1),
            Dual::<4>::variable(rho0, 2),
            Dual::<4>::variable(nu0, 3),
        ];
        let pde_d1 = KlsSabrPdeDensity::try_new(
            KlsSabrParams {
                forward: p_d1[0],
                expiry: Dual::from_f64(tau0),
                alpha: p_d1[1],
                beta: Dual::from_f64(beta0),
                rho: p_d1[2],
                nu: p_d1[3],
                shift: Dual::from_f64(shift0),
            },
            cfg,
        )
        .unwrap();
        let c_d1 = pde_d1.call_price(Dual::from_f64(strike), Dual::from_f64(disc0));

        // 5b. Forward Dual2<4>
        let p_d2 = [
            Dual2::<4>::variable(f0, 0),
            Dual2::<4>::variable(alpha0, 1),
            Dual2::<4>::variable(rho0, 2),
            Dual2::<4>::variable(nu0, 3),
        ];
        let pde_d2 = KlsSabrPdeDensity::try_new(
            KlsSabrParams {
                forward: p_d2[0],
                expiry: Dual2::from_f64(tau0),
                alpha: p_d2[1],
                beta: Dual2::from_f64(beta0),
                rho: p_d2[2],
                nu: p_d2[3],
                shift: Dual2::from_f64(shift0),
            },
            cfg,
        )
        .unwrap();
        let c_d2 = pde_d2.call_price(Dual2::from_f64(strike), Dual2::from_f64(disc0));

        // 5c. Reverse ArenaTape / TapeVar
        let (tape_val, tape_grad) = {
            let _guard = TapeScope::guard();
            let vars = TapeScope::with_active(|t| {
                [t.input(f0), t.input(alpha0), t.input(rho0), t.input(nu0)]
            });
            let pde_tv = KlsSabrPdeDensity::try_new(
                KlsSabrParams {
                    forward: vars[0],
                    expiry: TapeVar::from_f64(tau0),
                    alpha: vars[1],
                    beta: TapeVar::from_f64(beta0),
                    rho: vars[2],
                    nu: vars[3],
                    shift: TapeVar::from_f64(shift0),
                },
                cfg,
            )
            .unwrap();
            let c_tv = pde_tv.call_price(TapeVar::from_f64(strike), TapeVar::from_f64(disc0));
            let grad = TapeScope::gradient_from(c_tv);
            let out = (
                c_tv.val(),
                [
                    grad.gradient(vars[0]),
                    grad.gradient(vars[1]),
                    grad.gradient(vars[2]),
                    grad.gradient(vars[3]),
                ],
            );
            TapeScope::with_active(|t| t.clear());
            out
        };

        let primal = eval_call(base);
        assert_close(c_d1.val(), primal, 1e-14, "Dual primal");
        assert_close(c_d2.val(), primal, 1e-14, "Dual2 primal");
        assert_close(tape_val, primal, 1e-14, "TapeVar primal");

        let fd_steps = [1e-6, 1e-6, 1e-5, 1e-5];
        for i in 0..4 {
            let h = fd_steps[i];
            let g_fd = fd2_first(
                |x| {
                    let mut p = base;
                    p[i] = x;
                    eval_call(p)
                },
                base[i],
                h,
            );
            let tol1 = 5e-6 * (1.0 + g_fd.abs());
            assert_close(
                c_d1.d[i],
                g_fd,
                tol1,
                &format!("Dual dC/dp[{i}] vs FD at strike={strike}"),
            );
            assert_close(
                c_d2.d1[i],
                g_fd,
                tol1,
                &format!("Dual2 dC/dp[{i}] vs FD at strike={strike}"),
            );
            assert_close(
                tape_grad[i],
                g_fd,
                tol1,
                &format!("TapeVar dC/dp[{i}] vs FD at strike={strike}"),
            );
            assert_close(
                tape_grad[i],
                c_d1.d[i],
                1e-11 * (1.0 + c_d1.d[i].abs()),
                &format!("TapeVar == Dual exact parity for p[{i}] at strike={strike}"),
            );

            // Second diagonal derivatives via Dual2 vs central FD.
            let h2 = 1e-4;
            let d2_fd = fd2_second_diag(
                |x| {
                    let mut p = base;
                    p[i] = x;
                    eval_call(p)
                },
                base[i],
                h2,
            );
            assert_close(
                c_d2.d2[i][i],
                d2_fd,
                5e-4 * (1.0 + d2_fd.abs()),
                &format!("Dual2 d2C/dp[{i}]^2 vs FD at strike={strike}"),
            );
        }

        // Also check IFT-lifted implied shifted Black vol & Bachelier vol sensitivities via Dual<4>.
        let iv_blk_d1 = pde_d1
            .implied_shifted_black_vol(Dual::from_f64(strike))
            .unwrap();
        let iv_bach_d1 = pde_d1
            .implied_bachelier_vol(Dual::from_f64(strike))
            .unwrap();
        let eval_iv_blk = |p: [f64; 4]| -> f64 {
            KlsSabrPdeDensity::try_new(
                KlsSabrParams {
                    forward: p[0],
                    expiry: tau0,
                    alpha: p[1],
                    beta: beta0,
                    rho: p[2],
                    nu: p[3],
                    shift: shift0,
                },
                cfg,
            )
            .unwrap()
            .implied_shifted_black_vol(strike)
            .unwrap()
        };
        let eval_iv_bach = |p: [f64; 4]| -> f64 {
            KlsSabrPdeDensity::try_new(
                KlsSabrParams {
                    forward: p[0],
                    expiry: tau0,
                    alpha: p[1],
                    beta: beta0,
                    rho: p[2],
                    nu: p[3],
                    shift: shift0,
                },
                cfg,
            )
            .unwrap()
            .implied_bachelier_vol(strike)
            .unwrap()
        };
        for i in 0..4 {
            let h = fd_steps[i];
            let g_blk_fd = fd2_first(
                |x| {
                    let mut p = base;
                    p[i] = x;
                    eval_iv_blk(p)
                },
                base[i],
                h,
            );
            let g_bach_fd = fd2_first(
                |x| {
                    let mut p = base;
                    p[i] = x;
                    eval_iv_bach(p)
                },
                base[i],
                h,
            );
            assert_close(
                iv_blk_d1.d[i],
                g_blk_fd,
                5e-5 * (1.0 + g_blk_fd.abs()),
                &format!("Dual d(iv_blk)/dp[{i}] at strike={strike}"),
            );
            assert_close(
                iv_bach_d1.d[i],
                g_bach_fd,
                5e-5 * (1.0 + g_bach_fd.abs()),
                &format!("Dual d(iv_bach)/dp[{i}] at strike={strike}"),
            );
        }
    }
}

#[test]
fn kls_err_paths_preserve_zero_tape_leak_and_clear_cleanly() {
    let _guard = TapeScope::guard();
    let cfg = KlsSabrGridConfig {
        z_steps: 32,
        t_steps: 8,
        n_std_dev: 4.0,
    };

    let (f, tau, alpha, beta, rho, nu, shift) = TapeScope::with_active(|t| {
        (
            t.input(0.03),
            t.input(1.0),
            t.input(0.05),
            t.input(0.5),
            t.input(-0.3),
            t.input(0.4),
            t.input(0.02),
        )
    });
    let len_after_inputs = TapeScope::with_active(|t| t.len());

    // 1. Parameter & grid validation errors must leave zero leaked ops on the active ArenaTape.
    let bad_params_cases = [
        KlsSabrParams {
            forward: TapeVar::from_f64(-0.02),
            expiry: tau,
            alpha,
            beta,
            rho,
            nu,
            shift, // forward + shift == 0
        },
        KlsSabrParams {
            forward: f,
            expiry: TapeVar::from_f64(0.0),
            alpha,
            beta,
            rho,
            nu,
            shift,
        },
        KlsSabrParams {
            forward: f,
            expiry: tau,
            alpha: TapeVar::from_f64(-0.01),
            beta,
            rho,
            nu,
            shift,
        },
        KlsSabrParams {
            forward: f,
            expiry: tau,
            alpha,
            beta: TapeVar::from_f64(1.05),
            rho,
            nu,
            shift,
        },
        KlsSabrParams {
            forward: f,
            expiry: tau,
            alpha,
            beta,
            rho: TapeVar::from_f64(1.0),
            nu,
            shift,
        },
        KlsSabrParams {
            forward: f,
            expiry: tau,
            alpha,
            beta,
            rho,
            nu: TapeVar::from_f64(-0.1),
            shift,
        },
        KlsSabrParams {
            forward: TapeVar::from_f64(f64::NAN),
            expiry: tau,
            alpha,
            beta,
            rho,
            nu,
            shift,
        },
    ];
    for params in bad_params_cases {
        assert!(matches!(
            KlsSabrPdeDensity::try_new(params, cfg),
            Err(KlsSabrError::InvalidInput(_))
        ));
        assert_eq!(
            TapeScope::with_active(|t| t.len()),
            len_after_inputs,
            "try_new Err leaked tape ops"
        );
    }

    let valid_params = KlsSabrParams {
        forward: f,
        expiry: tau,
        alpha,
        beta,
        rho,
        nu,
        shift,
    };
    for bad_cfg in [
        KlsSabrGridConfig {
            z_steps: 4,
            t_steps: 10,
            n_std_dev: 5.0,
        },
        KlsSabrGridConfig {
            z_steps: 32,
            t_steps: 0,
            n_std_dev: 5.0,
        },
        KlsSabrGridConfig {
            z_steps: 32,
            t_steps: 10,
            n_std_dev: -1.0,
        },
    ] {
        assert!(matches!(
            KlsSabrPdeDensity::try_new(valid_params, bad_cfg),
            Err(KlsSabrError::InvalidInput(_))
        ));
        assert_eq!(
            TapeScope::with_active(|t| t.len()),
            len_after_inputs,
            "try_new bad grid config leaked tape ops"
        );
    }

    // 2. Build a valid PDE on the tape, then trigger Err inside implied_shifted_black_vol
    //    AFTER intermediate TapeVar ops (f_shifted = fwd + shift, k_shifted = strike + shift).
    let pde = KlsSabrPdeDensity::try_new(valid_params, cfg).unwrap();
    let bad_strike = TapeScope::with_active(|t| t.input(-0.025)); // -0.025 + 0.02 = -0.005 <= 0!
    let len_before_iv_err = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        pde.implied_shifted_black_vol(bad_strike),
        Err(KlsSabrError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before_iv_err,
        "implied_shifted_black_vol Err must roll back intermediate tape ops"
    );

    assert!(matches!(
        pde.implied_bachelier_vol(TapeVar::from_f64(f64::NAN)),
        Err(KlsSabrError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        len_before_iv_err,
        "implied_bachelier_vol Err must roll back intermediate tape ops"
    );

    // 3. Explicit tape.clear() leaves zero residual state.
    TapeScope::with_active(|t| {
        t.clear();
        assert!(t.is_empty());
        assert_eq!(t.len(), 0);
    });
}

// ============================================================================
// 6. Carr–Madan Marginal Probability & Surface Arbitrage Checkers
// ============================================================================

#[test]
fn carr_madan_marginal_detects_call_spread_and_butterfly_violations_and_normal_quotes() {
    let fwd = 0.04;
    let expiry = 1.5;
    let strikes = vec![0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08];

    // 6a. Clean shifted-lognormal vols -> arbitrage-free with probabilities summing to 1.
    let clean_vols = vec![0.35; strikes.len()];
    let cm_clean = CarrMadanMarginalProbability::from_implied_vols(
        strikes.clone(),
        fwd,
        expiry,
        &clean_vols,
        CarrMadanVolQuoteKind::ShiftedLognormal { shift: 0.02 },
    )
    .unwrap();
    assert!(cm_clean.arbitrage_free());
    assert!(cm_clean.call_spread_arbitrage().iter().all(|&b| !b));
    assert!(cm_clean.butterfly_arbitrage().iter().all(|&b| !b));
    assert!(cm_clean.density().iter().all(|&q| q >= 0.0));
    assert_close(
        cm_clean.density().iter().sum::<f64>(),
        1.0,
        1e-14,
        "density sum",
    );
    assert_eq!(cm_clean.arbitrage_summary(), ".......");

    // 6b. Clean normal (Bachelier) smile with negative strikes -> arbitrage-free.
    let neg_strikes = vec![-0.03, -0.015, 0.0, 0.015, 0.03, 0.05];
    let normal_vols = vec![0.012; neg_strikes.len()];
    let cm_norm = CarrMadanMarginalProbability::from_implied_vols(
        neg_strikes,
        0.005,
        2.0,
        &normal_vols,
        CarrMadanVolQuoteKind::Normal,
    )
    .unwrap();
    assert!(cm_norm.arbitrage_free());
    assert!(cm_norm.density().iter().all(|&q| q >= 0.0));
    assert_close(
        cm_norm.density().iter().sum::<f64>(),
        1.0,
        1e-14,
        "normal density sum",
    );

    // 6c. Synthetic butterfly violation (bump middle call above secant chord, keeping call-spread slopes in (-1, 0)).
    let mut butterfly_calls = cm_clean.call_prices().to_vec();
    butterfly_calls[3] += 0.0015;
    let cm_bfly = CarrMadanMarginalProbability::from_call_prices(
        strikes.clone(),
        fwd,
        expiry,
        butterfly_calls,
        CarrMadanVolQuoteKind::ShiftedLognormal { shift: 0.02 },
    )
    .unwrap();
    assert!(!cm_bfly.arbitrage_free());
    assert!(cm_bfly.butterfly_arbitrage()[3]);
    assert!(cm_bfly.density().iter().any(|&q| q < 0.0));
    assert_close(
        cm_bfly.density().iter().sum::<f64>(),
        1.0,
        1e-14,
        "even violated density telescopes identically to 1",
    );

    // 6d. Synthetic call-spread violation: non-decreasing call price (d_j > 0) and too-steep slope (d_j < -1).
    let mut cs_up = cm_clean.call_prices().to_vec();
    cs_up[5] = cs_up[4] + 0.002;
    let cm_cs_up = CarrMadanMarginalProbability::from_call_prices(
        strikes.clone(),
        fwd,
        expiry,
        cs_up,
        CarrMadanVolQuoteKind::ShiftedLognormal { shift: 0.02 },
    )
    .unwrap();
    assert!(!cm_cs_up.arbitrage_free());
    assert!(cm_cs_up.call_spread_arbitrage()[4] && cm_cs_up.call_spread_arbitrage()[5]);

    let mut cs_steep = cm_clean.call_prices().to_vec();
    cs_steep[0] = cs_steep[1] + 1.2 * (strikes[1] - strikes[0]);
    let cm_cs_steep = CarrMadanMarginalProbability::from_call_prices(
        strikes.clone(),
        fwd,
        expiry,
        cs_steep,
        CarrMadanVolQuoteKind::ShiftedLognormal { shift: 0.02 },
    )
    .unwrap();
    assert!(!cm_cs_steep.arbitrage_free());
    assert!(cm_cs_steep.call_spread_arbitrage()[0] && cm_cs_steep.call_spread_arbitrage()[1]);

    // 6e. Validation guards.
    assert!(matches!(
        CarrMadanMarginalProbability::from_call_prices(
            vec![0.02, 0.02],
            fwd,
            expiry,
            vec![0.02, 0.02],
            CarrMadanVolQuoteKind::lognormal(),
        ),
        Err(CarrMadanError::InvalidInput(_))
    ));
    assert!(matches!(
        CarrMadanMarginalProbability::from_implied_vols(
            vec![0.01, 0.02],
            fwd,
            0.0,
            &[0.2, 0.2],
            CarrMadanVolQuoteKind::lognormal(),
        ),
        Err(CarrMadanError::InvalidInput(_))
    ));
}

#[test]
fn carr_madan_surface_validates_kls_surface_and_flags_butterfly_and_calendar_violations() {
    let expiries = vec![0.5, 1.0, 2.0, 5.0];
    let shift = 0.03;
    // Varying forward curve across maturities (testing forward-moneyness rays m = (K + s)/(F(T) + s)!).
    let forwards = vec![0.015, 0.020, 0.028, 0.035];
    let moneyness = vec![0.5, 0.7, 0.85, 1.0, 1.15, 1.35, 1.6, 2.0];

    // 1. Build a time-homogeneous shifted-lognormal KLS surface (beta = 1 ensures scale-invariant
    //    normalized call prices C(T, K(m)) / (F(T) + s) are strictly increasing in T!).
    let cfg = KlsSabrGridConfig {
        z_steps: 102,
        t_steps: 35,
        n_std_dev: 5.0,
    };
    let mut call_matrix = Vec::with_capacity(expiries.len());
    let mut vol_matrix = Vec::with_capacity(expiries.len());
    for (&tau, &fwd) in expiries.iter().zip(&forwards) {
        let pde = KlsSabrPdeDensity::try_new(
            KlsSabrParams {
                forward: fwd,
                expiry: tau,
                alpha: 0.30,
                beta: 1.0,
                rho: -0.45,
                nu: 0.55,
                shift,
            },
            cfg,
        )
        .unwrap();
        let mut row_calls = Vec::with_capacity(moneyness.len());
        let mut row_vols = Vec::with_capacity(moneyness.len());
        for &m in &moneyness {
            let k = m * (fwd + shift) - shift;
            row_calls.push(pde.call_price(k, 1.0));
            row_vols.push(pde.implied_shifted_black_vol(k).unwrap());
        }
        call_matrix.push(row_calls);
        vol_matrix.push(row_vols);
    }

    let surf_calls = CarrMadanSurface::from_moneyness_call_prices(
        expiries.clone(),
        forwards.clone(),
        moneyness.clone(),
        call_matrix.clone(),
        CarrMadanVolQuoteKind::ShiftedLognormal { shift },
    )
    .unwrap();
    assert!(
        surf_calls.surface_arbitrage_free(),
        "KLS surface must be arbitrage-free:\n{}",
        surf_calls.arbitrage_summary()
    );
    assert!(!surf_calls.has_calendar_arbitrage());
    assert_eq!(surf_calls.slices().len(), expiries.len());
    assert!(surf_calls.slices().iter().all(|s| s.arbitrage_free()));

    let surf_vols = CarrMadanSurface::from_moneyness_implied_vols(
        expiries.clone(),
        forwards.clone(),
        moneyness.clone(),
        &vol_matrix,
        CarrMadanVolQuoteKind::ShiftedLognormal { shift },
    )
    .unwrap();
    assert!(
        surf_vols.surface_arbitrage_free(),
        "KLS implied-vol surface must be arbitrage-free:\n{}",
        surf_vols.arbitrage_summary()
    );

    // 2. Also test common absolute strike grid with KLS constant forward (beta = 0.2 stressed!).
    let common_strikes: Vec<f64> = (1..=14).map(|i| -0.02 + i as f64 * 0.007).collect();
    let const_fwds = vec![0.02; expiries.len()];
    let mut stressed_kls_calls = Vec::with_capacity(expiries.len());
    for &tau in &expiries {
        let pde = KlsSabrPdeDensity::try_new(
            KlsSabrParams {
                forward: 0.02,
                expiry: tau,
                alpha: 0.045,
                beta: 0.2,
                rho: -0.65,
                nu: 0.95,
                shift,
            },
            cfg,
        )
        .unwrap();
        stressed_kls_calls.push(
            common_strikes
                .iter()
                .map(|&k| pde.call_price(k, 1.0))
                .collect(),
        );
    }
    let surf_stressed_kls = CarrMadanSurface::from_call_prices(
        expiries.clone(),
        const_fwds,
        common_strikes.clone(),
        stressed_kls_calls,
        CarrMadanVolQuoteKind::ShiftedLognormal { shift },
    )
    .unwrap();
    assert!(
        surf_stressed_kls.surface_arbitrage_free(),
        "Stressed multi-maturity KLS surface must be completely arbitrage-free:\n{}",
        surf_stressed_kls.arbitrage_summary()
    );

    // 3. Synthetic butterfly-violating surface (valid calendar, broken butterfly on maturity index 1).
    let mut bfly_calls = call_matrix.clone();
    bfly_calls[1][3] += 0.0025;
    let surf_bfly = CarrMadanSurface::from_moneyness_call_prices(
        expiries.clone(),
        forwards.clone(),
        moneyness.clone(),
        bfly_calls,
        CarrMadanVolQuoteKind::ShiftedLognormal { shift },
    )
    .unwrap();
    assert!(!surf_bfly.surface_arbitrage_free());
    assert!(!surf_bfly.slices()[1].arbitrage_free());
    assert!(surf_bfly.butterfly_arbitrage_flags()[1][3]);
    assert!(surf_bfly.slices()[0].arbitrage_free());

    // 4. Synthetic calendar-violating surface: EVERY single maturity slice is strictly arbitrage-free
    //    (flat shifted-Black smile per maturity), but T_2 has lower total variance than T_1!
    let cal_vols = vec![
        vec![0.32; moneyness.len()], // T = 0.5, total var = 0.0512
        vec![0.40; moneyness.len()], // T = 1.0, total var = 0.1600
        vec![0.24; moneyness.len()], // T = 2.0, total var = 0.1152 < 0.1600 -> calendar arb!
        vec![0.30; moneyness.len()], // T = 5.0, total var = 0.4500
    ];
    let surf_cal = CarrMadanSurface::from_moneyness_implied_vols(
        expiries.clone(),
        forwards.clone(),
        moneyness.clone(),
        &cal_vols,
        CarrMadanVolQuoteKind::ShiftedLognormal { shift },
    )
    .unwrap();
    assert!(
        surf_cal.slices().iter().all(|s| s.arbitrage_free()),
        "each individual slice is arbitrage-free"
    );
    assert!(surf_cal.has_calendar_arbitrage());
    assert!(!surf_cal.surface_arbitrage_free());
    assert!(surf_cal.calendar_arbitrage_flags()[1].iter().all(|&f| f));
    assert!(surf_cal.calendar_arbitrage_flags()[2].iter().all(|&f| f));
    assert!(surf_cal.calendar_arbitrage_flags()[0].iter().all(|&f| !f));
    assert!(surf_cal.calendar_arbitrage_flags()[3].iter().all(|&f| !f));
    assert!(surf_cal.arbitrage_summary().contains('4'));

    // 5. Normal (Bachelier) surface calendar violation along additive forward-moneyness rays K - F(T).
    let norm_m = vec![-0.02, -0.01, 0.0, 0.01, 0.02];
    let norm_vols_cal_bad = vec![
        vec![0.015; norm_m.len()], // T = 0.5, total var = 1.125e-4
        vec![0.008; norm_m.len()], // T = 1.0, total var = 6.4e-5 < 1.125e-4 -> calendar arb!
    ];
    let surf_norm_bad = CarrMadanSurface::from_moneyness_implied_vols(
        vec![0.5, 1.0],
        vec![0.01, 0.018],
        norm_m,
        &norm_vols_cal_bad,
        CarrMadanVolQuoteKind::Normal,
    )
    .unwrap();
    assert!(surf_norm_bad.slices().iter().all(|s| s.arbitrage_free()));
    assert!(surf_norm_bad.has_calendar_arbitrage());
    assert!(!surf_norm_bad.surface_arbitrage_free());

    // 6. Common-strike surface with varying forwards still catches calendar arbitrage via ray interpolation.
    let abs_strikes = vec![0.0, 0.01, 0.02, 0.03, 0.04, 0.05];
    let surf_abs_bad = CarrMadanSurface::from_implied_vols(
        vec![0.5, 1.0],
        vec![0.02, 0.025],
        abs_strikes,
        &[vec![0.45; 6], vec![0.20; 6]],
        CarrMadanVolQuoteKind::ShiftedLognormal { shift },
    )
    .unwrap();
    assert!(surf_abs_bad.slices().iter().all(|s| s.arbitrage_free()));
    assert!(surf_abs_bad.has_calendar_arbitrage());
    assert!(!surf_abs_bad.surface_arbitrage_free());

    // 7. Surface input validation errors (non-increasing expiries, mismatched rows).
    assert!(matches!(
        CarrMadanSurface::from_call_prices(
            vec![1.0, 0.5],
            vec![0.02, 0.02],
            common_strikes,
            vec![vec![0.01; 14], vec![0.01; 14]],
            CarrMadanVolQuoteKind::ShiftedLognormal { shift },
        ),
        Err(CarrMadanError::InvalidInput(_))
    ));
}

#[test]
fn kls_grid_resolution_stress_and_boundary_beta_nu_ad_limits() {
    // 1. Verify mass/martingale/positivity conservation across extreme (z_steps, t_steps) ratios,
    //    including t_steps = 1 with fine z_steps = 202 and absorbing normal SABR (beta = 0, shift = 0).
    let stress_params = [
        KlsSabrParams {
            forward: 0.03,
            expiry: 10.0,
            alpha: 0.05,
            beta: 0.2,
            rho: -0.75,
            nu: 1.1,
            shift: 0.0,
        },
        KlsSabrParams {
            forward: 0.03,
            expiry: 2.0,
            alpha: 0.02,
            beta: 0.0,
            rho: -0.4,
            nu: 0.6,
            shift: 0.0,
        },
        KlsSabrParams {
            forward: 0.001,
            expiry: 5.0,
            alpha: 0.05,
            beta: 0.2,
            rho: -0.75,
            nu: 1.1,
            shift: 0.0, // forward very close to absorbing boundary 0!
        },
    ];
    for params in stress_params {
        for &(z_steps, t_steps) in &[(22, 1), (102, 2), (202, 5), (202, 40)] {
            let pde = KlsSabrPdeDensity::try_new(
                params,
                KlsSabrGridConfig {
                    z_steps,
                    t_steps,
                    n_std_dev: 5.0,
                },
            )
            .unwrap();
            let (pl, pr) = pde.boundary_probs();
            assert!(pl >= 0.0 && pr >= 0.0);
            assert!(pde.probability_masses().iter().all(|&q| q >= 0.0));
            assert_close(
                pde.total_probability(),
                1.0,
                1e-12,
                &format!(
                    "mass conservation beta={} z={z_steps} t={t_steps}",
                    params.beta
                ),
            );
            assert_close(
                pde.numerical_forward(),
                params.forward,
                1e-10,
                &format!(
                    "martingale conservation beta={} z={z_steps} t={t_steps}",
                    params.beta
                ),
            );
        }
    }

    // 2. Verify AD call_price sensitivities on the symmetric (-z_sym) branch AND right at nu = 0, beta = 1.
    let cfg = KlsSabrGridConfig {
        z_steps: 42,
        t_steps: 14,
        n_std_dev: 4.5,
    };
    let f0 = 0.04;
    let alpha0 = 0.25;
    let rho0 = -0.3;
    let nu0 = 0.0;
    let tau0 = 0.5;
    let strike = 0.045;

    let p_d1 = [
        Dual::<4>::variable(f0, 0),
        Dual::<4>::variable(alpha0, 1),
        Dual::<4>::variable(rho0, 2),
        Dual::<4>::variable(nu0, 3),
    ];
    let pde_d1 = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: p_d1[0],
            expiry: Dual::from_f64(tau0),
            alpha: p_d1[1],
            beta: Dual::from_f64(1.0),
            rho: p_d1[2],
            nu: p_d1[3],
            shift: Dual::from_f64(0.0),
        },
        cfg,
    )
    .unwrap();
    let c_d1 = pde_d1.call_price(Dual::from_f64(strike), Dual::from_f64(1.0));
    assert!(
        c_d1.all_lanes_finite(),
        "nu=0, beta=1 AD lanes must be finite"
    );

    let eval_p = |f: f64, a: f64, r: f64, n: f64| -> f64 {
        KlsSabrPdeDensity::try_new(
            KlsSabrParams {
                forward: f,
                expiry: tau0,
                alpha: a,
                beta: 1.0,
                rho: r,
                nu: n,
                shift: 0.0,
            },
            cfg,
        )
        .unwrap()
        .call_price(strike, 1.0)
    };
    let eps = 1e-6;
    assert_close(
        c_d1.d[0],
        fd2_first(|f| eval_p(f, alpha0, rho0, nu0), f0, eps),
        5e-6,
        "nu=0 beta=1 dC/dF",
    );
    assert_close(
        c_d1.d[1],
        fd2_first(|a| eval_p(f0, a, rho0, nu0), alpha0, eps),
        5e-6,
        "nu=0 beta=1 dC/dalpha",
    );
    // Right-sided 2nd-order FD for dC/dnu at nu = 0:
    let dnu_fd = (-3.0 * eval_p(f0, alpha0, rho0, 0.0) + 4.0 * eval_p(f0, alpha0, rho0, eps)
        - eval_p(f0, alpha0, rho0, 2.0 * eps))
        / (2.0 * eps);
    assert_close(
        c_d1.d[3],
        dnu_fd,
        5e-6 * (1.0 + dnu_fd.abs()),
        "nu=0 beta=1 right dC/dnu",
    );

    // Boundary F = -shift at beta = 1.0 (with Dual beta lane and nu = 0) produces -inf without NaN lanes.
    let p_b1 = KlsSabrParams {
        forward: Dual::<1>::from_f64(0.03),
        expiry: Dual::<1>::one(),
        alpha: Dual::<1>::from_f64(0.20),
        beta: Dual::<1>::variable(1.0, 0),
        rho: Dual::<1>::zero(),
        nu: Dual::<1>::zero(),
        shift: Dual::<1>::from_f64(0.02),
    };
    let pde_b1 = KlsSabrPdeDensity::try_new(p_b1, cfg).unwrap();
    let y_bd = pde_b1.y_of_f(Dual::<1>::from_f64(-0.02));
    let z_bd = pde_b1.z_of_f(Dual::<1>::from_f64(-0.02));
    assert!(y_bd.val() == f64::NEG_INFINITY && !y_bd.d[0].is_nan());
    assert!(z_bd.val() == f64::NEG_INFINITY && !z_bd.d[0].is_nan());
}

#[test]
fn carr_madan_surface_generic_real_prices_implied_local_vols_and_rollback() {
    // 1. Flat shifted-lognormal surface with varying forwards verifies exact implied vol
    //    and Dupire local vol recovery along forward-moneyness rays.
    let shift = 0.03;
    let flat_vol = 0.30;
    let fine_m: Vec<f64> = (0..=40).map(|i| 0.5 + 0.025 * i as f64).collect();
    let flat_exp = vec![0.5, 1.0, 1.5, 2.0];
    let flat_fwd = vec![0.015, 0.020, 0.025, 0.030];
    let flat_vols = vec![vec![flat_vol; fine_m.len()]; flat_exp.len()];
    let flat_surf = CarrMadanSurface::from_moneyness_implied_vols(
        flat_exp,
        flat_fwd,
        fine_m,
        &flat_vols,
        CarrMadanVolQuoteKind::shifted_lognormal(shift),
    )
    .unwrap();
    assert!(flat_surf.surface_arbitrage_free());
    let iv_mid = flat_surf.implied_vol(1.25, 0.0225).unwrap();
    let lv_mid = flat_surf.local_vol(1.25, 0.0225).unwrap();
    assert_close(iv_mid, flat_vol, 3e-3, "flat shifted-lognormal implied_vol");
    assert_close(lv_mid, flat_vol, 5e-3, "flat shifted-lognormal local_vol");

    // 2. Shifted-lognormal skewed surface: verify Dual<6> and TapeVar sensitivities of
    //    surface call_price, implied_vol, and local_vol w.r.t.
    //    [0]=vol quote[1][4], [1]=strike[4], [2]=expiry[1], [3]=forward[1], [4]=query_k, [5]=query_t.
    let base_exp = vec![0.5, 1.0, 2.0];
    let base_fwd = vec![0.020, 0.025, 0.032];
    let base_strikes = vec![
        -0.010, 0.000, 0.010, 0.018, 0.026, 0.034, 0.044, 0.056, 0.070,
    ];
    let base_vols: Vec<Vec<f64>> = base_exp
        .iter()
        .zip(&base_fwd)
        .enumerate()
        .map(|(ti, (_, &f))| {
            let lvl = 0.28 + 0.02 * (ti as f64);
            base_strikes
                .iter()
                .map(|&k| lvl - 0.35 * (k - f) + 1.2 * (k - f) * (k - f))
                .collect()
        })
        .collect();

    let vq0 = base_vols[1][4];
    let sk0 = base_strikes[4];
    let te0 = base_exp[1];
    let fw0 = base_fwd[1];
    let qk0 = 0.030;
    let qt0 = 1.35;

    let eval_f64 = |vq: f64, sk: f64, te: f64, fw: f64, qk: f64, qt: f64| -> (f64, f64, f64) {
        let mut ex = base_exp.clone();
        let mut fwds = base_fwd.clone();
        let mut ks = base_strikes.clone();
        let mut vs = base_vols.clone();
        ex[1] = te;
        fwds[1] = fw;
        ks[4] = sk;
        vs[1][4] = vq;
        let s = CarrMadanSurface::from_implied_vols(
            ex,
            fwds,
            ks,
            &vs,
            CarrMadanVolQuoteKind::shifted_lognormal(shift),
        )
        .unwrap();
        assert!(s.surface_arbitrage_free());
        (
            s.call_price(qt, qk).unwrap(),
            s.implied_vol(qt, qk).unwrap(),
            s.local_vol(qt, qk).unwrap(),
        )
    };

    // Dual<6>
    let mut ex_d: Vec<Dual<6>> = base_exp.iter().map(|&x| Dual::from_f64(x)).collect();
    let mut fw_d: Vec<Dual<6>> = base_fwd.iter().map(|&x| Dual::from_f64(x)).collect();
    let mut ks_d: Vec<Dual<6>> = base_strikes.iter().map(|&x| Dual::from_f64(x)).collect();
    let mut vs_d: Vec<Vec<Dual<6>>> = base_vols
        .iter()
        .map(|row| row.iter().map(|&x| Dual::from_f64(x)).collect())
        .collect();
    vs_d[1][4] = Dual::variable(vq0, 0);
    ks_d[4] = Dual::variable(sk0, 1);
    ex_d[1] = Dual::variable(te0, 2);
    fw_d[1] = Dual::variable(fw0, 3);
    let qk_d = Dual::variable(qk0, 4);
    let qt_d = Dual::variable(qt0, 5);
    let surf_d = CarrMadanSurface::from_implied_vols(
        ex_d,
        fw_d,
        ks_d,
        &vs_d,
        CarrMadanVolQuoteKind::shifted_lognormal(shift),
    )
    .unwrap();
    let c_d = surf_d.call_price(qt_d, qk_d).unwrap();
    let iv_d = surf_d.implied_vol(qt_d, qk_d).unwrap();
    let lv_d = surf_d.local_vol(qt_d, qk_d).unwrap();

    // Central finite differences
    let hs = [1e-6, 1e-6, 1e-6, 1e-6, 1e-6, 1e-6];
    let mut fd_c = [0.0; 6];
    let mut fd_iv = [0.0; 6];
    let mut fd_lv = [0.0; 6];
    let p0 = [vq0, sk0, te0, fw0, qk0, qt0];
    for lane in 0..6 {
        let mut pp = p0;
        let mut pm = p0;
        pp[lane] += hs[lane];
        pm[lane] -= hs[lane];
        let (cp, ivp, lvp) = eval_f64(pp[0], pp[1], pp[2], pp[3], pp[4], pp[5]);
        let (cm, ivm, lvm) = eval_f64(pm[0], pm[1], pm[2], pm[3], pm[4], pm[5]);
        fd_c[lane] = (cp - cm) / (2.0 * hs[lane]);
        fd_iv[lane] = (ivp - ivm) / (2.0 * hs[lane]);
        fd_lv[lane] = (lvp - lvm) / (2.0 * hs[lane]);
    }
    for lane in 0..6 {
        assert_close(
            c_d.d[lane],
            fd_c[lane],
            1e-6 * (1.0 + fd_c[lane].abs()),
            &format!("Dual call_price lane {lane}"),
        );
        assert_close(
            iv_d.d[lane],
            fd_iv[lane],
            1e-5 * (1.0 + fd_iv[lane].abs()),
            &format!("Dual implied_vol lane {lane}"),
        );
        assert_close(
            lv_d.d[lane],
            fd_lv[lane],
            1e-5 * (1.0 + fd_lv[lane].abs()),
            &format!("Dual local_vol lane {lane}"),
        );
    }

    // Reverse-mode TapeVar parity with Dual<6>
    let guard = TapeScope::guard();
    let (tv_vq, tv_sk, tv_te, tv_fw, tv_qk, tv_qt) = TapeScope::with_active(|t| {
        (
            t.input(vq0),
            t.input(sk0),
            t.input(te0),
            t.input(fw0),
            t.input(qk0),
            t.input(qt0),
        )
    });
    let mut ex_t: Vec<TapeVar<f64>> = base_exp.iter().map(|&x| TapeVar::from_f64(x)).collect();
    let mut fw_t: Vec<TapeVar<f64>> = base_fwd.iter().map(|&x| TapeVar::from_f64(x)).collect();
    let mut ks_t: Vec<TapeVar<f64>> = base_strikes.iter().map(|&x| TapeVar::from_f64(x)).collect();
    let mut vs_t: Vec<Vec<TapeVar<f64>>> = base_vols
        .iter()
        .map(|row| row.iter().map(|&x| TapeVar::from_f64(x)).collect())
        .collect();
    vs_t[1][4] = tv_vq;
    ks_t[4] = tv_sk;
    ex_t[1] = tv_te;
    fw_t[1] = tv_fw;
    let surf_t = CarrMadanSurface::from_implied_vols(
        ex_t.clone(),
        fw_t.clone(),
        ks_t.clone(),
        &vs_t,
        CarrMadanVolQuoteKind::shifted_lognormal(shift),
    )
    .unwrap();
    let c_t = surf_t.call_price(tv_qt, tv_qk).unwrap();
    let iv_t = surf_t.implied_vol(tv_qt, tv_qk).unwrap();
    let lv_t = surf_t.local_vol(tv_qt, tv_qk).unwrap();

    let adj_c = TapeScope::gradient_from(c_t);
    let adj_iv = TapeScope::gradient_from(iv_t);
    let adj_lv = TapeScope::gradient_from(lv_t);
    let vars = [tv_vq, tv_sk, tv_te, tv_fw, tv_qk, tv_qt];
    for (lane, &v) in vars.iter().enumerate() {
        assert_close(
            adj_c.gradient(v),
            c_d.d[lane],
            1e-11 * (1.0 + c_d.d[lane].abs()),
            &format!("TapeVar vs Dual call_price lane {lane}"),
        );
        assert_close(
            adj_iv.gradient(v),
            iv_d.d[lane],
            1e-10 * (1.0 + iv_d.d[lane].abs()),
            &format!("TapeVar vs Dual implied_vol lane {lane}"),
        );
        assert_close(
            adj_lv.gradient(v),
            lv_d.d[lane],
            1e-10 * (1.0 + lv_d.d[lane].abs()),
            &format!("TapeVar vs Dual local_vol lane {lane}"),
        );
    }

    // 3. Normal (Bachelier) surface with negative strikes: verify Dual<4> & TapeVar vs central FD.
    let norm_exp = vec![0.5, 1.5];
    let norm_fwd = vec![0.005, 0.010];
    let norm_strikes = vec![-0.025, -0.015, -0.005, 0.005, 0.015, 0.025, 0.035];
    let norm_vols = vec![
        vec![0.014, 0.0135, 0.013, 0.013, 0.0135, 0.014, 0.0145],
        vec![0.0155, 0.015, 0.0145, 0.0145, 0.015, 0.0155, 0.016],
    ];
    let nv0 = norm_vols[0][3];
    let nk0 = norm_strikes[3];
    let nqk0 = 0.008;
    let nqt0 = 1.0;
    let eval_norm = |nv: f64, nk: f64, qk: f64, qt: f64| -> (f64, f64, f64) {
        let mut ks = norm_strikes.clone();
        let mut vs = norm_vols.clone();
        ks[3] = nk;
        vs[0][3] = nv;
        let s = CarrMadanSurface::from_implied_vols(
            norm_exp.clone(),
            norm_fwd.clone(),
            ks,
            &vs,
            CarrMadanVolQuoteKind::Normal,
        )
        .unwrap();
        (
            s.call_price(qt, qk).unwrap(),
            s.implied_vol(qt, qk).unwrap(),
            s.local_vol(qt, qk).unwrap(),
        )
    };
    let mut nks_d: Vec<Dual<4>> = norm_strikes.iter().map(|&x| Dual::from_f64(x)).collect();
    let mut nvs_d: Vec<Vec<Dual<4>>> = norm_vols
        .iter()
        .map(|r| r.iter().map(|&x| Dual::from_f64(x)).collect())
        .collect();
    nvs_d[0][3] = Dual::variable(nv0, 0);
    nks_d[3] = Dual::variable(nk0, 1);
    let nsurf_d = CarrMadanSurface::from_implied_vols(
        norm_exp.iter().map(|&x| Dual::from_f64(x)).collect(),
        norm_fwd.iter().map(|&x| Dual::from_f64(x)).collect(),
        nks_d,
        &nvs_d,
        CarrMadanVolQuoteKind::Normal,
    )
    .unwrap();
    let nc_d = nsurf_d
        .call_price(Dual::variable(nqt0, 3), Dual::variable(nqk0, 2))
        .unwrap();
    let niv_d = nsurf_d
        .implied_vol(Dual::variable(nqt0, 3), Dual::variable(nqk0, 2))
        .unwrap();
    let nlv_d = nsurf_d
        .local_vol(Dual::variable(nqt0, 3), Dual::variable(nqk0, 2))
        .unwrap();
    let np0 = [nv0, nk0, nqk0, nqt0];
    for lane in 0..4 {
        let mut pp = np0;
        let mut pm = np0;
        pp[lane] += 1e-6;
        pm[lane] -= 1e-6;
        let (cp, ivp, lvp) = eval_norm(pp[0], pp[1], pp[2], pp[3]);
        let (cm, ivm, lvm) = eval_norm(pm[0], pm[1], pm[2], pm[3]);
        let fc = (cp - cm) / 2e-6;
        let fiv = (ivp - ivm) / 2e-6;
        let flv = (lvp - lvm) / 2e-6;
        assert_close(
            nc_d.d[lane],
            fc,
            1e-6 * (1.0 + fc.abs()),
            &format!("Normal call_price lane {lane}"),
        );
        assert_close(
            niv_d.d[lane],
            fiv,
            1e-5 * (1.0 + fiv.abs()),
            &format!("Normal implied_vol lane {lane}"),
        );
        assert_close(
            nlv_d.d[lane],
            flv,
            1e-5 * (1.0 + flv.abs()),
            &format!("Normal local_vol lane {lane}"),
        );
    }

    // 4. TapeScope::rollback_on_err on CarrMadanSurface error paths.
    let snap = TapeScope::with_active(|t| t.len());
    // Fail on second slice after first slice recorded Black-76 ops:
    let mut bad_vs = vs_t;
    bad_vs[1][0] = TapeVar::from_f64(-0.1);
    assert!(matches!(
        CarrMadanSurface::from_implied_vols(
            ex_t,
            fw_t,
            ks_t,
            &bad_vs,
            CarrMadanVolQuoteKind::shifted_lognormal(shift),
        ),
        Err(CarrMadanError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "CarrMadanSurface::from_implied_vols Err leaked tape ops"
    );

    // Fail on local_vol expiry > max expiry after forward interpolation ops:
    assert!(matches!(
        surf_t.local_vol(TapeVar::from_f64(5.0), tv_qk),
        Err(CarrMadanError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "CarrMadanSurface::local_vol Err leaked tape ops"
    );

    // Fail on implied_vol with shifted strike <= 0:
    assert!(matches!(
        surf_t.implied_vol(tv_qt, TapeVar::from_f64(-shift)),
        Err(CarrMadanError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "CarrMadanSurface::implied_vol Err leaked tape ops"
    );
    // 5. Short-end (T <= T_0) and single-slice Dupire local_vol must remain bounded
    //    (no O(T^{-1/2}) blow-up as T -> 0+) and recover flat vol cleanly for both
    //    ShiftedLognormal and Normal surfaces.
    let flat_vol_ln = 0.30;
    let k_short: Vec<f64> = (0..41).map(|i| 40.0 + 3.0 * i as f64).collect();
    let single_ln = CarrMadanSurface::from_implied_vols(
        vec![0.5],
        vec![100.0],
        k_short.clone(),
        &[vec![flat_vol_ln; k_short.len()]],
        CarrMadanVolQuoteKind::shifted_lognormal(0.0),
    )
    .unwrap();
    for &t_q in &[1e-6, 0.005, 0.05, 0.25, 0.5] {
        for &k_q in &[80.0, 100.0, 120.0] {
            let lv = single_ln.local_vol(t_q, k_q).unwrap();
            assert_close(
                lv,
                flat_vol_ln,
                5e-3,
                &format!("short-end ShiftedLognormal local_vol(T={t_q}, K={k_q})"),
            );
        }
    }
    let flat_vol_norm = 0.0080;
    let k_short_n: Vec<f64> = (-20..=20).map(|i| 0.02 + 0.0015 * i as f64).collect();
    let single_norm = CarrMadanSurface::from_implied_vols(
        vec![0.5],
        vec![0.02],
        k_short_n.clone(),
        &[vec![flat_vol_norm; k_short_n.len()]],
        CarrMadanVolQuoteKind::Normal,
    )
    .unwrap();
    for &t_q in &[1e-6, 0.05, 0.5] {
        let lv = single_norm.local_vol(t_q, 0.02).unwrap();
        assert_close(
            lv,
            flat_vol_norm,
            2e-4,
            &format!("short-end Normal local_vol(T={t_q})"),
        );
    }
    drop(guard);
}

#[test]
fn carr_madan_checks_both_sets_of_calendar_knots() {
    // At m = 0.5 the early chord is worth 0.125 and the later knot only 0.05.
    // The later chord lies above the early quotes at both shared early rays.
    let surface = CarrMadanSurface::from_call_prices(
        vec![1., 2.],
        vec![1., 1.5],
        vec![0., 1., 2.],
        vec![vec![1.05, 0.20, 0.05], vec![1.55, 0.63, 0.05]],
        CarrMadanVolQuoteKind::Normal,
    )
    .unwrap();
    assert!(surface.slices().iter().all(|s| s.arbitrage_free()));
    assert!(surface.call_price(1., 1.5).unwrap() > surface.call_price(2., 2.).unwrap());
    assert!(surface.has_calendar_arbitrage());
    assert_eq!(surface.arbitrage_summary(), ".44\n..4\n");

    // The same issue occurs in shifted units. Scaling the levels cannot
    // change the diagnostics, including when both forwards are tiny.
    for scale in [1., 1e-20] {
        let shifted = CarrMadanSurface::from_call_prices(
            vec![1., 2.],
            vec![scale, scale * 1.25],
            vec![0., scale, scale * 2.],
            vec![
                vec![scale, 0.25 * scale, 0.05 * scale],
                vec![1.25 * scale, 0.55 * scale, 0.05 * scale],
            ],
            CarrMadanVolQuoteKind::lognormal(),
        )
        .unwrap();
        assert!(shifted.slices().iter().all(|s| s.arbitrage_free()));
        assert!(shifted.has_calendar_arbitrage());
    }
}

#[test]
fn carr_madan_rejects_nonfinite_arithmetic_and_restores_tape() {
    let _guard = TapeScope::guard();
    let f = TapeScope::with_active(|t| t.input(1.));
    let c = TapeVar::from_f64;
    let mark = TapeScope::with_active(|t| t.len());
    let bad = CarrMadanMarginalProbability::from_call_prices(
        vec![c(0.), c(f64::from_bits(1))],
        f,
        c(1.),
        vec![f, c(0.)],
        CarrMadanVolQuoteKind::Normal,
    );
    assert!(bad.is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), mark);
    let slice = CarrMadanMarginalProbability::from_call_prices(
        vec![0., 1.],
        0.,
        1.,
        vec![f64::MAX, 0.],
        CarrMadanVolQuoteKind::Normal,
    )
    .unwrap();
    assert!(slice.call_price(-f64::MAX).is_err());
    let bad = CarrMadanMarginalProbability::from_call_prices(
        vec![0., 1.],
        f64::MAX,
        1.,
        vec![1., 0.],
        CarrMadanVolQuoteKind::shifted_lognormal(f64::MAX),
    );
    assert!(bad.is_err());
}

#[test]
fn carr_madan_spots_intrinsic_and_upper_bound_violations_in_forward_units() {
    for f in [1., 1e-20] {
        let s = CarrMadanMarginalProbability::from_call_prices(
            vec![0., f],
            f,
            1.,
            vec![1.25 * f, f],
            CarrMadanVolQuoteKind::lognormal(),
        )
        .unwrap();
        assert!(!s.arbitrage_free());
        assert!(s.call_spread_arbitrage()[0]);
    }
    let s = CarrMadanMarginalProbability::from_call_prices(
        vec![1., 2.],
        1.,
        1.,
        vec![0.1, -0.05],
        CarrMadanVolQuoteKind::lognormal(),
    )
    .unwrap();
    assert!(s.implied_vol(2.).is_err());
}

#[test]
fn kls_correlation_limit_preserves_the_small_exponential_wing() {
    for rho in [1. - f64::EPSILON, -1. + f64::EPSILON] {
        let pde = KlsSabrPdeDensity::new(KlsSabrParams {
            forward: 1.,
            expiry: 1.,
            alpha: 0.15,
            beta: 0.5,
            nu: 1.,
            rho,
            shift: 0.,
        })
        .unwrap();
        for z in [18., 35., 50.] {
            let z = -rho.signum() * z;
            let y = 0.075 * ((1. + rho) * z.exp_m1() - (1. - rho) * (-z).exp_m1());
            assert!((pde.y_of_z(z) / y - 1.).abs() < 1e-14);
            assert!((pde.z_of_y(y) - z).abs() < 1e-7);
        }
    }
}

#[test]
fn kls_stiff_grid_conserves_probability_and_mean() {
    let pde = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: 1.,
            expiry: 5.,
            alpha: 2.,
            beta: 0.,
            nu: 5.,
            rho: 0.5,
            shift: 0.,
        },
        KlsSabrGridConfig {
            z_steps: 28,
            t_steps: 3,
            n_std_dev: 5.,
        },
    )
    .unwrap();
    assert!((pde.total_probability() - 1.).abs() < 1e-11);
    assert!((pde.numerical_forward() - 1.).abs() < 1e-10);
    assert!(pde.probability_masses().iter().all(|&q| q >= 0.));
}

#[test]
fn carr_madan_rejects_a_flat_positive_tail_but_permits_zero_calls() {
    // A free vertical spread forces zero mass above the lower strike.
    for c in [0., 0.1] {
        let s = CarrMadanMarginalProbability::from_call_prices(
            vec![1., 2., 3.],
            1.,
            1.,
            vec![0.2, c, c],
            CarrMadanVolQuoteKind::lognormal(),
        )
        .unwrap();
        assert_eq!(s.arbitrage_free(), c == 0.);
    }
}

#[test]
fn kls_oversized_grids_and_overflowing_shifts_fail_before_work() {
    for cfg in [
        KlsSabrGridConfig {
            z_steps: usize::MAX,
            ..Default::default()
        },
        KlsSabrGridConfig {
            t_steps: usize::MAX,
            ..Default::default()
        },
    ] {
        assert!(cfg.validate().is_err());
    }
    let params = KlsSabrParams {
        forward: f64::MAX,
        expiry: 1.,
        alpha: 0.15,
        beta: 0.5,
        nu: 1.,
        rho: 0.,
        shift: f64::MAX,
    };
    assert!(params.validate().is_err());
}

#[test]
fn carr_madan_preserves_small_terminal_quotes_and_extrapolates_to_intrinsic() {
    let calls = CarrMadanMarginalProbability::from_call_prices(
        vec![1., 2., 3.],
        1.,
        1.,
        vec![0.4, 0.1, 1e-50],
        CarrMadanVolQuoteKind::lognormal(),
    )
    .unwrap();
    assert_eq!(calls.call_price(3.).unwrap(), 1e-50);
    let iv = calls.implied_vol(3.).unwrap();
    assert!((black76_undiscounted(1., 3., iv, 1., true) / 1e-50 - 1.).abs() < 1e-10);

    let normal = |prices| {
        CarrMadanMarginalProbability::from_call_prices(
            vec![-1., 0., 1.],
            0.,
            1.,
            prices,
            CarrMadanVolQuoteKind::normal(),
        )
        .unwrap()
    };
    let put = normal(vec![1.125, 0.25, 0.125]);
    assert!(put.arbitrage_free());
    assert_eq!(put.call_price(-3.).unwrap(), 3.);
    // The first two calls imply equal, positive puts at distinct strikes.
    assert!(!normal(vec![1.125, 0.125, 0.05]).arbitrage_free());
}

#[test]
fn kls_tail_at_the_lower_boundary_excludes_only_its_atom() {
    let pde = KlsSabrPdeDensity::new(KlsSabrParams {
        forward: 1.,
        expiry: 1.,
        alpha: 1e9,
        beta: 0.,
        nu: 0.,
        rho: 0.,
        shift: 0.,
    })
    .unwrap();
    let expected = pde.probability_masses().iter().sum::<f64>() + pde.boundary_probs().1;
    assert!((pde.digital_call_price(pde.f_min(), 1.) / expected - 1.).abs() < 1e-13);
}

#[test]
fn kls_stiff_trial_preserves_reverse_and_forward_sensitivities() {
    fn price<T: Real>(alpha: T) -> T {
        let c = T::from_f64;
        let pde = KlsSabrPdeDensity::try_new(
            KlsSabrParams {
                forward: c(1.),
                expiry: c(5.),
                alpha,
                beta: c(0.),
                nu: c(5.),
                rho: c(0.5),
                shift: c(0.),
            },
            KlsSabrGridConfig {
                z_steps: 28,
                t_steps: 3,
                n_std_dev: 5.,
            },
        )
        .unwrap();
        pde.call_price(c(1.25), c(1.))
    }
    let ad = price(Dual2::<1>::variable(2., 0));
    let h = 1e-4;
    assert!((ad.d1[0] - (price(2. + h) - price(2. - h)) / (2. * h)).abs() < 1e-8);
    assert!(
        (ad.d2[0][0] - (price(2. + h) - 2. * price(2.) + price(2. - h)) / (h * h)).abs() < 1e-6
    );
    let _guard = TapeScope::guard();
    let a = TapeScope::with_active(|t| t.input(2.));
    let rev = TapeScope::gradient_from(price(a));
    assert!((rev.gradient(a) - ad.d1[0]).abs() < 1e-12);
}

#[test]
fn displaced_spreads_preserve_the_cash_gap_and_the_forward_cap() {
    let calls = CarrMadanMarginalProbability::from_implied_vols(
        vec![0.75, 1., 1.25],
        1.,
        1.,
        &[0.; 3],
        CarrMadanVolQuoteKind::shifted_lognormal(1e16),
    )
    .unwrap();
    assert_eq!(calls.call_prices(), &[0.25, 0., 0.]);
    let invalid = CarrMadanMarginalProbability::from_call_prices(
        vec![1e12, 2e12],
        1.,
        1.,
        vec![1.1, 1.],
        CarrMadanVolQuoteKind::lognormal(),
    )
    .unwrap();
    assert!(!invalid.arbitrage_free());
}

#[test]
fn kls_inverse_preserves_small_survival_probabilities_and_quantile_risk() {
    type J = Dual2<1>;
    let c = J::from_value;
    let pde = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: c(1.),
            expiry: c(1.),
            alpha: c(0.2),
            beta: c(1.),
            rho: c(0.),
            nu: c(0.),
            shift: c(0.),
        },
        KlsSabrGridConfig {
            z_steps: 102,
            t_steps: 60,
            n_std_dev: 12.,
        },
    )
    .unwrap();
    assert!(pde.boundary_probs().1.val < f64::EPSILON * 0.5);
    for p in [0.12, 0.78, 1. - 1e-10, 1. - 1e-14, 1_f64.next_down()] {
        let q = pde.inverse_cdf(J::variable(p, 0));
        assert!(q.val < pde.f_max().val);
        let digital = pde.digital_call_price(q, c(1.));
        assert_close(digital.val / (1. - p), 1., 1e-11, "survival");
        assert_close(digital.d1[0], -1., 1e-11, "inverse CDF slope");
        assert_close(
            pde.density(q).val * q.d1[0],
            1.,
            1e-11,
            "density times quantile derivative",
        );
    }
}

#[test]
fn kls_lower_atom_vanilla_delta_matches_the_strict_digital() {
    type J = Dual2<1>;
    let c = J::from_value;
    let pde = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: c(-0.01),
            expiry: c(2.),
            alpha: c(0.15),
            beta: c(0.5),
            rho: c(0.),
            nu: c(0.),
            shift: c(0.03),
        },
        KlsSabrGridConfig {
            z_steps: 42,
            t_steps: 12,
            n_std_dev: 5.,
        },
    )
    .unwrap();
    let k = J::variable(pde.f_min().val, 0);
    let atom = pde.boundary_probs().0.val;
    let call = pde.call_price(k, c(1.));
    let put = pde.put_price(k, c(1.));
    assert!(atom > 0.3);
    assert_close(
        call.d1[0],
        -pde.digital_call_price(k, c(1.)).val,
        1e-13,
        "strike right derivative",
    );
    assert_close(put.d1[0], atom, 1e-13, "inclusive put");
    assert_close(call.d1[0] - put.d1[0], -1., 1e-13, "parity slope");
    let h = 1e-8;
    let right = (-3. * call.val + 4. * pde.call_price(c(k.val + h), c(1.)).val
        - pde.call_price(c(k.val + 2. * h), c(1.)).val)
        / (2. * h);
    assert_close(right, call.d1[0], 2e-8, "one-sided slope");
}

#[test]
fn shifted_surface_keeps_distinct_strikes_even_when_shifted_levels_round_together() {
    let kind = CarrMadanVolQuoteKind::shifted_lognormal(1e16);
    let s = CarrMadanSurface::from_implied_vols(
        vec![1., 2.],
        vec![0., 0.],
        vec![-0.25, 0., 0.25],
        &[vec![1e-16; 3], vec![1e-16; 3]],
        kind,
    )
    .unwrap();
    for (i, k) in [-0.25, 0., 0.25].into_iter().enumerate() {
        let prices: Vec<_> = s.slices().iter().map(|row| row.call_prices()[i]).collect();
        for row in s.slices() {
            assert_close(
                row.implied_vol(k).unwrap() * 1e16,
                1.,
                1e-13,
                "marginal inverse",
            );
            assert_close(
                s.implied_vol(row.expiry(), k).unwrap() * 1e16,
                1.,
                1e-13,
                "surface inverse",
            );
        }
        assert_close(
            s.call_price(1.5, k).unwrap(),
            (prices[0] + prices[1]) * 0.5,
            1e-14,
            "ray interpolation",
        );
        assert_close(
            s.call_price(0.5, k).unwrap(),
            (prices[0] + (-k).max(0.)) * 0.5,
            1e-14,
            "short-end mixture",
        );
    }
}

#[test]
fn kls_quantile_stays_monotone_between_the_two_tails() {
    let pde = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: 1.,
            expiry: 1.,
            alpha: 0.2,
            beta: 1.,
            nu: 0.,
            rho: 0.,
            shift: 0.,
        },
        KlsSabrGridConfig {
            n_std_dev: 9.,
            z_steps: 202,
            t_steps: 200,
        },
    )
    .unwrap();
    let left = pde.inverse_cdf(0.5);
    assert!(pde.inverse_cdf(0.5_f64.next_up()) >= left);
}

#[test]
fn carr_madan_checks_the_first_spread_even_below_a_tiny_strike() {
    for k in [1e-10, 1e-12, 1e-14] {
        let fit = |c| {
            CarrMadanMarginalProbability::from_call_prices(
                vec![k, 1., 2.],
                1.,
                1.,
                vec![c, 0.125, 0.],
                CarrMadanVolQuoteKind::lognormal(),
            )
            .unwrap()
        };
        let valid = fit(1. - k);
        assert!(valid.arbitrage_free());
        assert_eq!(valid.call_price(k * 0.5).unwrap(), 1. - k * 0.5);
        // First slope -1/4, second about -7/8: an arbitrage at the first interior knot.
        assert!(!fit(1. - k * 0.25).arbitrage_free());
    }
}

#[test]
fn carr_madan_normal_dupire_preserves_the_volatility_unit() {
    let price = |scale| {
        let strikes = vec![-0.2 * scale, 0., 0.2 * scale];
        let vols = vec![0.4 * scale; 3];
        let mat = CarrMadanSurface::from_implied_vols(
            vec![1.],
            vec![0.],
            strikes,
            &[vols],
            CarrMadanVolQuoteKind::normal(),
        )
        .unwrap();
        mat.local_vol(1., 0.).unwrap() / scale
    };
    for scale in [1e-180, 1e180] {
        assert_close(price(scale), price(1.), 1e-13, "normal volatility");
    }
}

#[test]
fn kls_survival_is_conditioned_on_the_small_continuous_tail_after_absorption() {
    let law = KlsSabrPdeDensity::try_new(
        KlsSabrParams {
            forward: 1.,
            expiry: 5.,
            alpha: 1.,
            beta: 0.6,
            nu: 5.,
            rho: 0.95,
            shift: 0.,
        },
        KlsSabrGridConfig {
            z_steps: 28,
            t_steps: 3,
            n_std_dev: 5.,
        },
    )
    .unwrap();
    let (left, right) = law.boundary_probs();
    assert!(left > 0.999999);
    for p in [1. - 2.4e-9, 1. - 2.2e-9, 1. - 2e-9] {
        assert!(p > left && 1. - p > right);
        let x = law.inverse_cdf(p);
        assert_close(
            law.digital_call_price(x, 1.) / (1. - p),
            1.,
            1e-12,
            "small tail after absorption",
        );
    }
}
