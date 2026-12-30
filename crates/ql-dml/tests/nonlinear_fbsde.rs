//! Comprehensive independent verification suite for the High-Dimensional Coupled
//! $(Y_t, Z_t)$ Nonlinear & Doubly-Reflected FBSDE Engine (`crates/ql-dml/src/nonlinear_fbsde/`).

use ql_ad::{Dual, Dual2, Real, SimdTapeScope, TapeScope, TapeVar};
use ql_dml::nonlinear_fbsde::*;
use ql_math::sample_moments::AntitheticStats;

#[test]
fn ou_transition_preserves_the_brownian_limit_and_fast_reversion_noise() {
    let paths = |k, mean, vol, dt| {
        let ou = ForwardSdeSpec::ou_equicorrelated(1, 1.0, k, mean, vol, 0.0);
        simulate_fbsde_paths(&ou, dt, 1, 2, true, 115).unwrap()
    };
    let free = paths(0.0, 0.0, 0.2, 1.0);
    assert_eq!(free.states, paths(0.0, 1e200, 0.2, 1.0).states);
    let weak = paths(1e-200, 1e200, 0.2, 1.0);
    let center = |p: &SimulatedFbsdePaths| p.states[1][0][0].midpoint(p.states[1][1][0]);
    assert!((center(&weak) - 2.0).abs() <= 2.0 * f64::EPSILON);
    // Both dimensionless times k Δt are one and both σ √Δt are one.
    let unit = paths(1.0, 0.0, 1.0, 1.0);
    let fast = paths(1e308, 0.0, 1e154, 1e-308);
    for (x, y) in unit.states[1].iter().zip(&fast.states[1]) {
        assert!((x[0] - y[0]).abs() < 1e-14);
    }
}

#[test]
fn backward_regressions_preserve_brownian_hedges_under_state_rescaling() {
    // dX = sigma dW and V = 1 + X/sigma give Z = sigma dV/dX = 1.
    let problem = |sigma: f64| NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::ou_equicorrelated(1, 0., 0., 0., sigma, 0.),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.,
            kappa: 0.,
            upper_expectation: true,
            smoothing_eps: 0.,
        },
        terminal_payoff: FbsdePayoffKind::LinearStateSum {
            constant: 1.,
            weights: vec![1. / sigma],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.,
        n_steps: 4,
    };
    for basis in [
        FbsdeBasisKind::HermitePolynomial { degree: 1 },
        FbsdeBasisKind::ChebyshevPolynomial {
            degree: 3,
            clip_sigma: 3.,
        },
        FbsdeBasisKind::CosineRandomFourier {
            num_features: 4,
            length_scale: None,
            seed: 42,
        },
    ] {
        let fit = |sigma| {
            let p = problem(sigma);
            let model = try_solve_dbdp(
                &p,
                &DbdpConfig {
                    basis,
                    n_paths: 128,
                    ..Default::default()
                },
            )
            .unwrap();
            let (value, z) = model.eval_slice_u_and_z(1, &[sigma]).unwrap();
            let bd = try_solve_bender_denk(
                &p,
                &BenderDenkConfig {
                    basis,
                    n_paths: 128,
                    ..Default::default()
                },
            )
            .unwrap();
            [value, z[0], model.y0, model.z0[0], bd.y0, bd.z0[0]]
        };
        let reference = fit(1.);
        if matches!(basis, FbsdeBasisKind::HermitePolynomial { .. }) {
            // A small ridge penalty remains at every interior date.
            assert!((reference[0] - 2.).abs() < 2e-6);
            assert!((reference[1] - 1.).abs() < 1e-6);
        }
        for sigma in [1e-9, 1e-12, 1e180] {
            for (actual, expected) in fit(sigma).into_iter().zip(reference) {
                assert!(
                    (actual - expected).abs() < 1e-10,
                    "{basis:?}, {sigma}: {actual} vs {expected}"
                );
            }
        }
    }

    // At two sample standard deviations, tanh(20) rounds to 1 but a
    // degree-one Chebyshev policy still has nonzero Brownian exposure.
    let p = problem(1.);
    let cfg = DbdpConfig {
        basis: FbsdeBasisKind::ChebyshevPolynomial {
            degree: 1,
            clip_sigma: 0.1,
        },
        n_paths: 128,
        ..Default::default()
    };
    let mut model = try_solve_dbdp(&p, &cfg).unwrap();
    model.slices[0].theta = vec![0., 1e15];
    let paths = simulate_fbsde_paths(
        &p.forward_sde,
        p.maturity,
        p.n_steps,
        cfg.n_paths,
        true,
        cfg.seed,
    )
    .unwrap();
    let sd = (paths.coords[1].iter().map(|x| x[0] * x[0]).sum::<f64>() / cfg.n_paths as f64).sqrt();
    let expected = 1e15 / (0.1 * sd * 20_f64.cosh().powi(2));
    for sign in [-1., 1.] {
        let (_, z) = model.eval_slice_u_and_z(1, &[sign * 2. * sd]).unwrap();
        assert!((z[0] / expected - 1.).abs() < 1e-12);
    }

    // A positive diffusion can produce a constant observed column at a large
    // offset. The deterministic continuation remains defined with ridge.
    let mut constant = problem(1.);
    constant.forward_sde = ForwardSdeSpec::ou_equicorrelated(1, 1e30, 0., 0., 1., 0.);
    constant.terminal_payoff = FbsdePayoffKind::LinearStateSum {
        constant: 1.,
        weights: vec![0.],
    };
    let config = DbdpConfig {
        n_paths: 16,
        ..Default::default()
    };
    let fit = try_solve_dbdp(&constant, &config).unwrap();
    assert!((fit.y0 - 1.).abs() < 1e-12);
    assert!(fit.z0[0].abs() < 1e-12);
    constant.forward_sde = ForwardSdeSpec::ou_equicorrelated(1, 0., 0., 0., 0., 0.);
    assert!(try_solve_dbdp(&constant, &config).is_err());
}

#[test]
fn cole_hopf_closed_forms_preserve_rescaled_quadratic_terms() {
    // A unit volatility with drift 1/2 gives exactly zero log drift.
    for (weight, gamma, rate) in [(1e200, 1e-200, 0.), (1e-200, 1e200, 0.), (1., 1., 1.1e-8)] {
        let (y, z) = cole_hopf_affine_closed_form(
            &[0.5],
            &[0.],
            &[1.],
            &[vec![1.]],
            1.,
            rate,
            gamma,
            0.,
            &[weight],
        )
        .unwrap();
        let disc = (-rate).exp();
        let discount_integral = if rate == 0.0 {
            1.0
        } else {
            -(-rate).exp_m1() / rate
        };
        let expected = 0.5 * gamma * weight * weight * disc * discount_integral;
        assert!((y / expected - 1.).abs() < 1e-14);
        assert_eq!(z[0], disc * weight);
    }
    let (y, z) = cole_hopf_log_sum_exp_closed_form(
        &[0.5],
        &[0.],
        &[1.],
        &[vec![1.]],
        1.,
        1e200,
        &[1.],
        &[vec![1e-200]],
    )
    .unwrap();
    assert!((y / 5e-201 - 1.).abs() < 1e-14);
    assert_eq!(z[0], 1e-200);
}

#[test]
fn gbm_log_coordinates_survive_unrepresentable_price_ratios() {
    let gbm = ForwardSdeSpec::gbm_equicorrelated(1, 1e-300, 900., 0., 0.2, 0.);
    let paths = simulate_fbsde_paths(&gbm, 1., 1, 2, true, 115).unwrap();
    let payoffs = [
        FbsdePayoffKind::AffineLogSpot {
            constant: 0.0,
            weights: vec![1.0],
            anchor_spots: paths.anchor.clone(),
        },
        FbsdePayoffKind::LogSumExpLogSpot {
            gamma: 1.0,
            weights: vec![1.0],
            loadings: vec![vec![1.0]],
            anchor_spots: paths.anchor.clone(),
        },
    ];
    for (s, x) in paths.states[1].iter().zip(&paths.coords[1]) {
        let mut coord = [0.];
        gbm.state_to_coords_f64(s, &paths.anchor, &mut coord);
        assert!((coord[0] - x[0]).abs() < 1e-12);
        for payoff in &payoffs {
            let v = payoff.eval_real(&[Dual::<1>::variable(s[0], 0)], 0.);
            assert!((v.val - x[0]).abs() < 1e-12);
            assert!((v.d[0] * s[0] - 1.0).abs() < 1e-14);
        }
    }
}

fn rel_err(a: f64, b: f64) -> f64 {
    (a - b).abs() / (1.0 + b.abs())
}

fn l2_norm(v: &[f64]) -> f64 {
    v.iter().map(|x| x * x).sum::<f64>().sqrt()
}

fn l2_diff(a: &[f64], b: &[f64]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y) * (x - y))
        .sum::<f64>()
        .sqrt()
}

/// Independent 1D finite-difference PDE reference solver for Bergman (1995) in log-spot space.
fn bergman_1d_pde_reference(
    payoff: impl Fn(f64) -> f64,
    s0: f64,
    vol: f64,
    maturity: f64,
    rates: (f64, f64),
    grid: (usize, usize),
) -> f64 {
    let ((r_l, r_b), (nx, nt)) = (rates, grid);
    let (x_min, x_max) = (-2.2_f64, 2.2_f64);
    let dx = (x_max - x_min) / (nx as f64);
    let dt = maturity / (nt as f64);
    let mut v: Vec<f64> = (0..=nx)
        .map(|i| payoff(s0 * (x_min + (i as f64) * dx).exp()))
        .collect();
    let mut vn = vec![0.0_f64; nx + 1];
    let half_sig2 = 0.5 * vol * vol;
    for _ in 0..nt {
        for i in 1..nx {
            let vx = (v[i + 1] - v[i - 1]) / (2.0 * dx);
            let vxx = (v[i + 1] - 2.0 * v[i] + v[i - 1]) / (dx * dx);
            let b_cash = v[i] - vx;
            let nl = -r_l * b_cash.max(0.0) + r_b * (-b_cash).max(0.0);
            vn[i] = v[i] + dt * (-half_sig2 * vx + half_sig2 * vxx + nl);
        }
        vn[0] = 2.0 * vn[1] - vn[2];
        vn[nx] = 2.0 * vn[nx - 1] - vn[nx - 2];
        std::mem::swap(&mut v, &mut vn);
    }
    v[nx / 2]
}

// ===========================================================================
// 1. Exact Nonlinear Closed Forms
// ===========================================================================

#[test]
fn test_cole_hopf_quadratic_z_closed_form_d5_and_d10() {
    // (a) d = 5 correlated GBM with genuinely nonlinear Log-Sum-Exp payoff (non-constant Z_t!).
    let d5 = 5;
    let sde5 = ForwardSdeSpec::gbm_equicorrelated(d5, 100.0, 0.03, 0.01, 0.22, 0.35);
    let gamma5 = 0.8;
    let maturity = 0.5;
    let weights_lse = vec![0.4, 0.35, 0.25];
    let loadings5 = vec![
        vec![0.4, 0.3, 0.2, 0.1, 0.0],
        vec![0.0, 0.2, 0.3, 0.3, 0.2],
        vec![0.3, -0.1, 0.2, 0.1, 0.5],
    ];
    let (exact_y0_5, exact_z0_5) = cole_hopf_log_sum_exp_closed_form(
        &vec![0.03; d5],
        &vec![0.01; d5],
        &vec![0.22; d5],
        sde5.corr(),
        maturity,
        gamma5,
        &weights_lse,
        &loadings5,
    )
    .expect("exact Cole-Hopf d=5");

    let prob5 = NonlinearFbsdeProblem {
        forward_sde: sde5.clone(),
        driver: FbsdeDriverSpec::ColeHopfQuadratic {
            rate: 0.0,
            gamma: gamma5,
        },
        terminal_payoff: FbsdePayoffKind::LogSumExpLogSpot {
            gamma: gamma5,
            weights: weights_lse.clone(),
            loadings: loadings5.clone(),
            anchor_spots: vec![100.0; d5],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity,
        n_steps: 20,
    };

    let dbdp5 = try_solve_dbdp(
        &prob5,
        &DbdpConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_paths: 4096,
            ridge_lambda: 1e-6,
            seed: 101,
            ..DbdpConfig::default()
        },
    )
    .expect("DBDP d=5 Cole-Hopf");
    assert!(
        rel_err(dbdp5.y0, exact_y0_5) < 5e-3,
        "d=5 Cole-Hopf DBDP Y0 mismatch: got {}, exact {}",
        dbdp5.y0,
        exact_y0_5
    );
    let z5_rel = l2_diff(&dbdp5.z0, &exact_z0_5) / l2_norm(&exact_z0_5);
    assert!(
        z5_rel < 5e-2,
        "d=5 Cole-Hopf DBDP Z0 mismatch: rel={z5_rel:.4}, got={:?}, exact={:?}",
        dbdp5.z0,
        exact_z0_5
    );

    // Cross-verify with BenderDenk secondary solver.
    let bd5 = try_solve_bender_denk(
        &prob5,
        &BenderDenkConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_paths: 4096,
            ridge_lambda: 1e-6,
            seed: 101,
            ..BenderDenkConfig::default()
        },
    )
    .expect("BenderDenk d=5 Cole-Hopf");
    assert!(
        rel_err(bd5.y0, exact_y0_5) < 8e-3,
        "d=5 Cole-Hopf BD Y0 mismatch: got {}, exact {}",
        bd5.y0,
        exact_y0_5
    );

    // Verify ChebyshevTensorTrain spectral basis on d = 3 nonlinear Cole-Hopf.
    let d3 = 3;
    let sde3 = ForwardSdeSpec::gbm_equicorrelated(d3, 100.0, 0.02, 0.0, 0.20, 0.3);
    let load3 = vec![vec![0.5, 0.3, 0.2], vec![0.1, 0.4, 0.5]];
    let w3 = vec![0.55, 0.45];
    let (exact_y0_3, exact_z0_3) = cole_hopf_log_sum_exp_closed_form(
        &vec![0.02; d3],
        &vec![0.0; d3],
        &vec![0.20; d3],
        sde3.corr(),
        0.5,
        0.7,
        &w3,
        &load3,
    )
    .expect("exact Cole-Hopf d=3");
    let prob3 = NonlinearFbsdeProblem {
        forward_sde: sde3,
        driver: FbsdeDriverSpec::ColeHopfQuadratic {
            rate: 0.0,
            gamma: 0.7,
        },
        terminal_payoff: FbsdePayoffKind::LogSumExpLogSpot {
            gamma: 0.7,
            weights: w3,
            loadings: load3,
            anchor_spots: vec![100.0; d3],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 10,
    };
    let tt3 = try_solve_dbdp(
        &prob3,
        &DbdpConfig {
            basis: FbsdeBasisKind::ChebyshevTensorTrain {
                degree: 4,
                max_rank: 5,
                tolerance: 1e-6,
                domain_sigmas: 4.0,
            },
            n_paths: 2048,
            ridge_lambda: 1e-6,
            seed: 303,
            ..DbdpConfig::default()
        },
    )
    .expect("DBDP TT d=3 Cole-Hopf");
    assert!(tt3.slices.iter().all(|s| s.tensor_train.is_some()));
    assert!(
        rel_err(tt3.y0, exact_y0_3) < 6e-3,
        "d=3 TT Cole-Hopf Y0 mismatch: got {}, exact {}",
        tt3.y0,
        exact_y0_3
    );
    let z3_rel = l2_diff(&tt3.z0, &exact_z0_3) / l2_norm(&exact_z0_3);
    assert!(
        z3_rel < 6e-2,
        "d=3 TT Cole-Hopf Z0 mismatch: rel={z3_rel:.4}, got={:?}, exact={:?}",
        tt3.z0,
        exact_z0_3
    );

    // (b) d = 10 correlated GBM: both affine (r > 0) and nonlinear Log-Sum-Exp (r = 0) with Cosine RFF.
    let d10 = 10;
    let sde10 = ForwardSdeSpec::gbm_equicorrelated(d10, 100.0, 0.04, 0.01, 0.25, 0.30);
    let aff_w: Vec<f64> = (0..d10).map(|i| 0.05 + 0.02 * (i as f64)).collect();
    let (exact_aff_y, exact_aff_z) = cole_hopf_affine_closed_form(
        &vec![0.04; d10],
        &vec![0.01; d10],
        &vec![0.25; d10],
        sde10.corr(),
        0.5,
        0.04,
        0.6,
        1.25,
        &aff_w,
    )
    .expect("exact affine d=10");
    let prob10_aff = NonlinearFbsdeProblem {
        forward_sde: sde10.clone(),
        driver: FbsdeDriverSpec::ColeHopfQuadratic {
            rate: 0.04,
            gamma: 0.6,
        },
        terminal_payoff: FbsdePayoffKind::AffineLogSpot {
            constant: 1.25,
            weights: aff_w,
            anchor_spots: vec![100.0; d10],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 16,
    };
    let dbdp10_aff = try_solve_dbdp(
        &prob10_aff,
        &DbdpConfig {
            basis: FbsdeBasisKind::CosineRandomFourier {
                num_features: 48,
                length_scale: None,
                seed: 777,
            },
            n_paths: 4096,
            ridge_lambda: 1e-6,
            seed: 202,
            ..DbdpConfig::default()
        },
    )
    .expect("DBDP d=10 affine Cole-Hopf");
    assert!(
        rel_err(dbdp10_aff.y0, exact_aff_y) < 3e-3,
        "d=10 affine Cole-Hopf Y0 mismatch: got {}, exact {}",
        dbdp10_aff.y0,
        exact_aff_y
    );
    assert!(
        l2_diff(&dbdp10_aff.z0, &exact_aff_z) / l2_norm(&exact_aff_z) < 3e-2,
        "d=10 affine Cole-Hopf Z0 mismatch"
    );

    let load10 = vec![
        vec![0.2, 0.15, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05, 0.05, 0.1],
        vec![0.05, 0.05, 0.1, 0.1, 0.15, 0.2, 0.1, 0.1, 0.1, 0.05],
    ];
    let w10 = vec![0.6, 0.4];
    let (exact_lse_y10, exact_lse_z10) = cole_hopf_log_sum_exp_closed_form(
        &vec![0.04; d10],
        &vec![0.01; d10],
        &vec![0.25; d10],
        sde10.corr(),
        0.5,
        0.5,
        &w10,
        &load10,
    )
    .expect("exact LSE d=10");
    let prob10_lse = NonlinearFbsdeProblem {
        forward_sde: sde10,
        driver: FbsdeDriverSpec::ColeHopfQuadratic {
            rate: 0.0,
            gamma: 0.5,
        },
        terminal_payoff: FbsdePayoffKind::LogSumExpLogSpot {
            gamma: 0.5,
            weights: w10,
            loadings: load10,
            anchor_spots: vec![100.0; d10],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 16,
    };
    let dbdp10_lse = try_solve_dbdp(
        &prob10_lse,
        &DbdpConfig {
            basis: FbsdeBasisKind::CosineRandomFourier {
                num_features: 64,
                length_scale: None,
                seed: 888,
            },
            n_paths: 4096,
            ridge_lambda: 1e-5,
            seed: 204,
            ..DbdpConfig::default()
        },
    )
    .expect("DBDP d=10 LSE Cole-Hopf");
    assert!(
        rel_err(dbdp10_lse.y0, exact_lse_y10) < 5e-3,
        "d=10 LSE Cole-Hopf Y0 mismatch: got {}, exact {}",
        dbdp10_lse.y0,
        exact_lse_y10
    );
    assert!(
        l2_diff(&dbdp10_lse.z0, &exact_lse_z10) / l2_norm(&exact_lse_z10) < 5e-2,
        "d=10 LSE Cole-Hopf Z0 mismatch"
    );
}

#[test]
fn test_bergman_asymmetric_rates_identities_wedge_and_call_spread() {
    let (s0, k, vol, t_mat, r_l, r_b) = (100.0, 100.0, 0.20, 0.5, 0.01, 0.06);
    let sde = ForwardSdeSpec::gbm_equicorrelated(1, s0, r_l, 0.0, vol, 0.0);
    let driver = FbsdeDriverSpec::Bergman {
        lending_rate: r_l,
        borrowing_rate: r_b,
        ref_rate: r_l,
        smoothing_eps: 0.0,
    };
    let cfg = DbdpConfig {
        basis: FbsdeBasisKind::HermitePolynomial { degree: 4 },
        n_paths: 8192,
        ridge_lambda: 1e-6,
        seed: 55,
        ..DbdpConfig::default()
    };

    // 1. Long Call == V_BS(r_b) and exact Z_0 == sigma * S_0 * Delta_BS(r_b).
    let (bs_call_rb, bs_delta_rb) = fbsde_black_scholes_call_put(s0, k, r_b, 0.0, vol, t_mat, true);
    let (bs_call_rl, _) = fbsde_black_scholes_call_put(s0, k, r_l, 0.0, vol, t_mat, true);
    let long_call_prob = NonlinearFbsdeProblem {
        forward_sde: sde.clone(),
        driver,
        terminal_payoff: FbsdePayoffKind::EuropeanCall {
            strike: k,
            asset_index: 0,
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: t_mat,
        n_steps: 24,
    };
    let long_sol = try_solve_dbdp(&long_call_prob, &cfg).expect("Bergman long call");
    assert!(
        rel_err(long_sol.y0, bs_call_rb) < 1e-2,
        "Bergman long call mismatch: got {}, exact V_BS(r_b)={}",
        long_sol.y0,
        bs_call_rb
    );
    let exact_z0_call = vol * s0 * bs_delta_rb;
    assert!(
        rel_err(long_sol.z0[0], exact_z0_call) < 3e-2,
        "Bergman long call Z0 mismatch: got {}, exact {}",
        long_sol.z0[0],
        exact_z0_call
    );

    // Measure-invariance check: ref_rate = r_b produces the same Y_0.
    let sde_rb = ForwardSdeSpec::gbm_equicorrelated(1, s0, r_b, 0.0, vol, 0.0);
    let long_sol_rb_meas = try_solve_dbdp(
        &NonlinearFbsdeProblem {
            forward_sde: sde_rb,
            driver: FbsdeDriverSpec::Bergman {
                lending_rate: r_l,
                borrowing_rate: r_b,
                ref_rate: r_b,
                smoothing_eps: 0.0,
            },
            ..long_call_prob.clone()
        },
        &cfg,
    )
    .expect("Bergman measure invariance");
    assert!(
        rel_err(long_sol_rb_meas.y0, bs_call_rb) < 1e-2,
        "Bergman measure invariance failed"
    );

    // 2. Short Call == -V_BS(r_l).
    let short_call_prob = NonlinearFbsdeProblem {
        terminal_payoff: FbsdePayoffKind::Scaled {
            scale: -1.0,
            inner: Box::new(FbsdePayoffKind::EuropeanCall {
                strike: k,
                asset_index: 0,
            }),
        },
        ..long_call_prob.clone()
    };
    let short_sol = try_solve_dbdp(&short_call_prob, &cfg).expect("Bergman short call");
    assert!(
        rel_err(short_sol.y0, -bs_call_rl) < 1e-2,
        "Bergman short call mismatch: got {}, exact -V_BS(r_l)={}",
        short_sol.y0,
        -bs_call_rl
    );

    // 3. Strict nonlinear bid-ask wedge Y_0(xi) + Y_0(-xi) > 0.
    let wedge = long_sol.y0 + short_sol.y0;
    let exact_wedge = bs_call_rb - bs_call_rl;
    assert!(
        wedge > 1.0 && rel_err(wedge, exact_wedge) < 3e-2,
        "Bergman nonlinear wedge mismatch: got {wedge}, exact {exact_wedge}"
    );

    // 4. Long Put == V_BS_put(r_l) (since B_t = P_t - S_t Delta_t > 0 always).
    let (bs_put_rl, _) = fbsde_black_scholes_call_put(s0, k, r_l, 0.0, vol, t_mat, false);
    let put_sol = try_solve_dbdp(
        &NonlinearFbsdeProblem {
            terminal_payoff: FbsdePayoffKind::EuropeanPut {
                strike: k,
                asset_index: 0,
            },
            ..long_call_prob.clone()
        },
        &cfg,
    )
    .expect("Bergman long put");
    assert!(
        rel_err(put_sol.y0, bs_put_rl) < 1e-2,
        "Bergman long put mismatch: got {}, exact {}",
        put_sol.y0,
        bs_put_rl
    );

    // 5. Gobet-Lemor-Warin / Bender-Denk 1x2 Call Spread (K1=95, K2=105, T=0.25)
    //    AND 1x1 Call Spread (K1=90, K2=110, T=0.5):
    //    Since f_Bergman = max(f_BS(r_l), f_BS(r_b)) is convex & sublinear:
    //    - Comparison + subadditivity enclosure:
    //      max(V_BS(xi; r_l), V_BS(xi; r_b)) < Y_0(xi) < C_BS(K1, r_b) - ratio * C_BS(K2, r_l).
    //    - Bergman Theorem 2 bid-ask enclosure:
    //      -Y_0(-xi) < min(V_BS(xi; r_l), V_BS(xi; r_b)) <= max(...) < Y_0(xi).
    //    - Independent 1D PDE reference verification!
    let spread_1x2 = FbsdePayoffKind::CallSpread {
        lower_strike: 95.0,
        upper_strike: 105.0,
        short_ratio: 2.0,
        asset_index: 0,
    };
    let prob_1x2 = NonlinearFbsdeProblem {
        forward_sde: sde.clone(),
        driver,
        terminal_payoff: spread_1x2.clone(),
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.25,
        n_steps: 24,
    };
    let sol_1x2 = try_solve_dbdp(&prob_1x2, &cfg).expect("Bergman 1x2 call spread");
    let bd_1x2 = try_solve_bender_denk(
        &prob_1x2,
        &BenderDenkConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 4 },
            n_paths: 8192,
            ridge_lambda: 1e-6,
            seed: 55,
            ..BenderDenkConfig::default()
        },
    )
    .expect("BenderDenk 1x2 call spread");
    let pde_1x2 = bergman_1d_pde_reference(
        |s| (s - 95.0).max(0.0) - 2.0 * (s - 105.0).max(0.0),
        s0,
        vol,
        0.25,
        (r_l, r_b),
        (400, 3000),
    );
    let bs_1x2_rl = fbsde_black_scholes_call_put(s0, 95.0, r_l, 0.0, vol, 0.25, true).0
        - 2.0 * fbsde_black_scholes_call_put(s0, 105.0, r_l, 0.0, vol, 0.25, true).0;
    let bs_1x2_rb = fbsde_black_scholes_call_put(s0, 95.0, r_b, 0.0, vol, 0.25, true).0
        - 2.0 * fbsde_black_scholes_call_put(s0, 105.0, r_b, 0.0, vol, 0.25, true).0;
    let subadd_upper_1x2 = fbsde_black_scholes_call_put(s0, 95.0, r_b, 0.0, vol, 0.25, true).0
        - 2.0 * fbsde_black_scholes_call_put(s0, 105.0, r_l, 0.0, vol, 0.25, true).0;
    let short_1x2 = try_solve_dbdp(
        &NonlinearFbsdeProblem {
            terminal_payoff: FbsdePayoffKind::Scaled {
                scale: -1.0,
                inner: Box::new(spread_1x2),
            },
            ..prob_1x2
        },
        &cfg,
    )
    .expect("Bergman short 1x2 spread");
    let buyer_1x2 = -short_1x2.y0;

    assert!(
        rel_err(sol_1x2.y0, pde_1x2) < 1.5e-2,
        "Bergman 1x2 spread DBDP={} vs PDE={}",
        sol_1x2.y0,
        pde_1x2
    );
    assert!(
        rel_err(bd_1x2.y0, pde_1x2) < 2e-2,
        "Bergman 1x2 spread BD={} vs PDE={}",
        bd_1x2.y0,
        pde_1x2
    );
    assert!(
        sol_1x2.y0 > bs_1x2_rl.max(bs_1x2_rb) && sol_1x2.y0 < subadd_upper_1x2,
        "Bergman 1x2 spread enclosure failed: max_BS={}, Y0={}, subadd_up={}",
        bs_1x2_rl.max(bs_1x2_rb),
        sol_1x2.y0,
        subadd_upper_1x2
    );
    assert!(
        buyer_1x2 < bs_1x2_rb && bs_1x2_rb < bs_1x2_rl && bs_1x2_rl < sol_1x2.y0,
        "Bergman 1x2 bid-ask enclosure failed: buy={buyer_1x2}, V(rb)={bs_1x2_rb}, V(rl)={bs_1x2_rl}, sell={}",
        sol_1x2.y0
    );
}

#[test]
fn test_knightian_drift_ambiguity_monotone_geometric_basket() {
    let d = 5;
    let sde = ForwardSdeSpec::gbm_equicorrelated(d, 100.0, 0.03, 0.01, 0.22, 0.35);
    let weights = vec![1.0 / (d as f64); d];
    let (strike, rate, kappa, maturity) = (100.0, 0.03, 0.15, 0.5);

    let (exact_up, exact_z_up) = knightian_geometric_basket_closed_form(
        sde.initial_state(),
        &vec![0.03; d],
        &vec![0.01; d],
        sde.vols(),
        sde.corr(),
        maturity,
        rate,
        kappa,
        true,
        strike,
        &weights,
        true,
    )
    .expect("exact Knightian upper");
    let (exact_lo, exact_z_lo) = knightian_geometric_basket_closed_form(
        sde.initial_state(),
        &vec![0.03; d],
        &vec![0.01; d],
        sde.vols(),
        sde.corr(),
        maturity,
        rate,
        kappa,
        false,
        strike,
        &weights,
        true,
    )
    .expect("exact Knightian lower");
    let (exact_lin, _) = knightian_geometric_basket_closed_form(
        sde.initial_state(),
        &vec![0.03; d],
        &vec![0.01; d],
        sde.vols(),
        sde.corr(),
        maturity,
        rate,
        0.0,
        true,
        strike,
        &weights,
        true,
    )
    .expect("exact linear geo basket");

    let cfg = DbdpConfig {
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_paths: 6144,
        ridge_lambda: 1e-6,
        seed: 404,
        ..DbdpConfig::default()
    };

    let prob_up = NonlinearFbsdeProblem {
        forward_sde: sde.clone(),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate,
            kappa,
            upper_expectation: true,
            smoothing_eps: 1e-4,
        },
        terminal_payoff: FbsdePayoffKind::GeometricBasketCall {
            strike,
            weights: weights.clone(),
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity,
        n_steps: 20,
    };
    let sol_up = try_solve_dbdp(&prob_up, &cfg).expect("Knightian upper DBDP");
    let bd_up = try_solve_bender_denk(
        &prob_up,
        &BenderDenkConfig {
            basis: cfg.basis,
            n_paths: cfg.n_paths,
            seed: cfg.seed,
            ..BenderDenkConfig::default()
        },
    )
    .expect("Knightian upper BD");

    let prob_lo = NonlinearFbsdeProblem {
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate,
            kappa,
            upper_expectation: false,
            smoothing_eps: 1e-4,
        },
        ..prob_up.clone()
    };
    let sol_lo = try_solve_dbdp(&prob_lo, &cfg).expect("Knightian lower DBDP");

    assert!(
        rel_err(sol_up.y0, exact_up) < 1.5e-2,
        "Knightian upper DBDP={} vs exact={}",
        sol_up.y0,
        exact_up
    );
    assert!(
        rel_err(bd_up.y0, exact_up) < 2e-2,
        "Knightian upper BD={} vs exact={}",
        bd_up.y0,
        exact_up
    );
    assert!(
        rel_err(sol_lo.y0, exact_lo) < 1.5e-2,
        "Knightian lower DBDP={} vs exact={}",
        sol_lo.y0,
        exact_lo
    );
    assert!(
        sol_lo.y0 < exact_lin && exact_lin < sol_up.y0,
        "G-expectation monotonicity violated: lo={}, lin={}, up={}",
        sol_lo.y0,
        exact_lin,
        sol_up.y0
    );
    assert!(
        l2_diff(&sol_up.z0, &exact_z_up) / l2_norm(&exact_z_up) < 6e-2,
        "Knightian upper Z0 mismatch"
    );
    assert!(
        l2_diff(&sol_lo.z0, &exact_z_lo) / l2_norm(&exact_z_lo) < 6e-2,
        "Knightian lower Z0 mismatch"
    );
}

// ===========================================================================
// 2. Primal-Dual Brackets (1D, 5D, 10D), Dynkin Games & DBDP vs BenderDenk
// ===========================================================================

#[test]
fn test_primal_dual_brackets_1d_5d_10d_bergman_and_endogenous_im() {
    let bergman = FbsdeDriverSpec::Bergman {
        lending_rate: 0.01,
        borrowing_rate: 0.06,
        ref_rate: 0.01,
        smoothing_eps: 0.0,
    };
    let xva_im = FbsdeDriverSpec::EndogenousImXva {
        risk_free_rate: 0.03,
        funding_spread_pos: 0.015,
        funding_spread_neg: 0.005,
        counterparty_hazard: 0.02,
        counterparty_recovery: 0.4,
        own_hazard: 0.01,
        own_recovery: 0.4,
        collateral_ratio: 0.5,
        collateral_const: 0.0,
        im_confidence: 0.99,
        mpor: 10.0 / 252.0,
        im_funding_spread: 0.015,
        smoothing_eps: 1e-4,
        convention: FbsdeXvaSignConvention::ValuationAdjustment,
    };
    let pd_cfg = FbsdePrimalDualConfig {
        n_eval_paths: 4096,
        antithetic: true,
        seed: 9999,
        payoff_smoothing_eps: 0.0,
    };

    // --- 1D Bermudan Call (with dividend q=0.05 so early exercise is active!) under Bergman & IM ---
    let sde1 = ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.01, 0.05, 0.25, 0.0);
    let call1 = FbsdePayoffKind::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };
    for (label, driver, sde) in [
        ("1D-Bergman", bergman, sde1.clone()),
        (
            "1D-EndogenousIM",
            xva_im,
            ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.03, 0.05, 0.25, 0.0),
        ),
    ] {
        let prob = NonlinearFbsdeProblem {
            forward_sde: sde,
            driver,
            terminal_payoff: call1.clone(),
            obstacle: FbsdeObstacleSpec::SinglyReflected {
                lower_payoff: call1.clone(),
                exercise_mask: None,
            },
            maturity: 0.5,
            n_steps: 12,
        };
        let sol = try_solve_dbdp(
            &prob,
            &DbdpConfig {
                basis: FbsdeBasisKind::HermitePolynomial { degree: 4 },
                n_paths: 4096,
                seed: 111,
                ..DbdpConfig::default()
            },
        )
        .expect(label);
        let bd = try_solve_bender_denk(
            &prob,
            &BenderDenkConfig {
                basis: FbsdeBasisKind::HermitePolynomial { degree: 4 },
                n_paths: 4096,
                seed: 111,
                ..BenderDenkConfig::default()
            },
        )
        .expect(label);
        let rep = try_certify_fbsde_primal_dual(&prob, &sol, &pd_cfg).expect(label);
        let slack = 3.5 * (rep.lower_bound_std_err + rep.upper_bound_std_err) + 0.05;
        assert!(
            rep.y0_lower_bound <= rep.y0_dbdp + slack && rep.y0_dbdp <= rep.y0_upper_bound + slack,
            "{label}: bracket violated: lo={:.4} (se={:.4}), dbdp={:.4}, up={:.4} (se={:.4})",
            rep.y0_lower_bound,
            rep.lower_bound_std_err,
            rep.y0_dbdp,
            rep.y0_upper_bound,
            rep.upper_bound_std_err
        );
        assert!(
            rep.y0_lower_bound <= rep.y0_upper_bound,
            "{label}: lo > up ({} > {})",
            rep.y0_lower_bound,
            rep.y0_upper_bound
        );
        assert!(
            rep.relative_gap < 0.08,
            "{label}: duality gap too wide: lo={:.4} (se={:.4}), dbdp={:.4}, up={:.4} (se={:.4}), rel_gap={:.4}",
            rep.y0_lower_bound,
            rep.lower_bound_std_err,
            rep.y0_dbdp,
            rep.y0_upper_bound,
            rep.upper_bound_std_err,
            rep.relative_gap
        );
        assert!(
            rel_err(sol.y0, bd.y0) < 2.5e-2,
            "{label}: DBDP={} vs BenderDenk={}",
            sol.y0,
            bd.y0
        );
    }

    // --- d = 5 Bermudan Basket Put under Bergman (with TT & Chebyshev) and Endogenous IM ---
    let w5 = vec![0.2; 5];
    let put5 = FbsdePayoffKind::ArithmeticBasketPut {
        strike: 100.0,
        weights: w5,
    };
    for (label, driver, drift, basis) in [
        (
            "5D-Bergman-Cheb",
            bergman,
            0.01,
            FbsdeBasisKind::ChebyshevPolynomial {
                degree: 2,
                clip_sigma: 3.0,
            },
        ),
        (
            "5D-Bergman-TT",
            bergman,
            0.01,
            FbsdeBasisKind::ChebyshevTensorTrain {
                degree: 3,
                max_rank: 4,
                tolerance: 1e-5,
                domain_sigmas: 3.5,
            },
        ),
        (
            "5D-EndogenousIM",
            xva_im,
            0.03,
            FbsdeBasisKind::ChebyshevPolynomial {
                degree: 2,
                clip_sigma: 3.0,
            },
        ),
    ] {
        let prob = NonlinearFbsdeProblem {
            forward_sde: ForwardSdeSpec::gbm_equicorrelated(5, 100.0, drift, 0.0, 0.22, 0.30),
            driver,
            terminal_payoff: put5.clone(),
            obstacle: FbsdeObstacleSpec::SinglyReflected {
                lower_payoff: put5.clone(),
                exercise_mask: None,
            },
            maturity: 0.5,
            n_steps: 10,
        };
        let sol = try_solve_dbdp(
            &prob,
            &DbdpConfig {
                basis,
                n_paths: 3072,
                ridge_lambda: 1e-5,
                seed: 515,
                ..DbdpConfig::default()
            },
        )
        .expect(label);
        let rep = try_certify_fbsde_primal_dual(&prob, &sol, &pd_cfg).expect(label);
        let slack = 3.5 * (rep.lower_bound_std_err + rep.upper_bound_std_err) + 0.08;
        assert!(
            rep.y0_lower_bound <= rep.y0_dbdp + slack && rep.y0_dbdp <= rep.y0_upper_bound + slack,
            "{label}: bracket violated: lo={:.4}, dbdp={:.4}, up={:.4}",
            rep.y0_lower_bound,
            rep.y0_dbdp,
            rep.y0_upper_bound
        );
        assert!(rep.y0_lower_bound <= rep.y0_upper_bound);
        assert!(
            rep.relative_gap < 0.12,
            "{label}: relative duality gap too wide: {:.4}",
            rep.relative_gap
        );
    }

    // --- d = 10 Bermudan Basket Put under Bergman and Endogenous IM (Cosine RFF) ---
    let w10 = vec![0.1; 10];
    let put10 = FbsdePayoffKind::ArithmeticBasketPut {
        strike: 100.0,
        weights: w10,
    };
    for (label, driver, drift) in [
        ("10D-Bergman", bergman, 0.01),
        ("10D-EndogenousIM", xva_im, 0.03),
    ] {
        let prob = NonlinearFbsdeProblem {
            forward_sde: ForwardSdeSpec::gbm_equicorrelated(10, 100.0, drift, 0.0, 0.22, 0.30),
            driver,
            terminal_payoff: put10.clone(),
            obstacle: FbsdeObstacleSpec::SinglyReflected {
                lower_payoff: put10.clone(),
                exercise_mask: None,
            },
            maturity: 0.5,
            n_steps: 10,
        };
        let sol = try_solve_dbdp(
            &prob,
            &DbdpConfig {
                basis: FbsdeBasisKind::CosineRandomFourier {
                    num_features: 48,
                    length_scale: None,
                    seed: 1010,
                },
                n_paths: 3072,
                ridge_lambda: 1e-5,
                seed: 616,
                ..DbdpConfig::default()
            },
        )
        .expect(label);
        let rep = try_certify_fbsde_primal_dual(&prob, &sol, &pd_cfg).expect(label);
        let slack = 3.5 * (rep.lower_bound_std_err + rep.upper_bound_std_err) + 0.10;
        assert!(
            rep.y0_lower_bound <= rep.y0_dbdp + slack && rep.y0_dbdp <= rep.y0_upper_bound + slack,
            "{label}: bracket violated: lo={:.4}, dbdp={:.4}, up={:.4}",
            rep.y0_lower_bound,
            rep.y0_dbdp,
            rep.y0_upper_bound
        );
        assert!(rep.y0_lower_bound <= rep.y0_upper_bound);
        assert!(
            rep.relative_gap < 0.15,
            "{label}: relative duality gap too wide: {:.4}",
            rep.relative_gap
        );
    }
}

#[test]
fn test_doubly_reflected_dynkin_game_and_convergence_to_bermudan() {
    let sde = ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.01, 0.0, 0.25, 0.0);
    let driver = FbsdeDriverSpec::Bergman {
        lending_rate: 0.01,
        borrowing_rate: 0.06,
        ref_rate: 0.01,
        smoothing_eps: 0.0,
    };
    let lower = FbsdePayoffKind::EuropeanPut {
        strike: 105.0,
        asset_index: 0,
    };
    let cfg = DbdpConfig {
        basis: FbsdeBasisKind::HermitePolynomial { degree: 4 },
        n_paths: 4096,
        ridge_lambda: 1e-6,
        seed: 707,
        ..DbdpConfig::default()
    };

    // Singly-reflected Bermudan put reference.
    let berm_prob = NonlinearFbsdeProblem {
        forward_sde: sde.clone(),
        driver,
        terminal_payoff: lower.clone(),
        obstacle: FbsdeObstacleSpec::SinglyReflected {
            lower_payoff: lower.clone(),
            exercise_mask: None,
        },
        maturity: 0.5,
        n_steps: 12,
    };
    let berm_sol = try_solve_dbdp(&berm_prob, &cfg).expect("Bermudan ref");

    // Israeli / callable-putable Dynkin games with U_t = L_t + delta for increasing delta.
    let mut prev_y0 = 0.0_f64;
    for (idx, delta) in [1.5, 4.0, 1e6].into_iter().enumerate() {
        let upper = FbsdePayoffKind::PlusSpread {
            base: Box::new(lower.clone()),
            spread: delta,
        };
        let dynkin_prob = NonlinearFbsdeProblem {
            obstacle: FbsdeObstacleSpec::DoublyReflected {
                lower_payoff: lower.clone(),
                upper_payoff: upper.clone(),
                exercise_mask: None,
                cancel_mask: None,
            },
            ..berm_prob.clone()
        };
        let sol = try_solve_dbdp(&dynkin_prob, &cfg).expect("Dynkin DBDP");
        let bd = try_solve_bender_denk(
            &dynkin_prob,
            &BenderDenkConfig {
                basis: cfg.basis,
                n_paths: cfg.n_paths,
                seed: cfg.seed,
                ..BenderDenkConfig::default()
            },
        )
        .expect("Dynkin BD");

        let l0 = lower.eval_f64(&[100.0], 0.0);
        let u0 = upper.eval_f64(&[100.0], 0.0);
        assert!(
            sol.y0 >= l0 - 1e-12 && sol.y0 <= u0 + 1e-12,
            "Dynkin obstacle violation: L0={l0}, Y0={}, U0={u0}",
            sol.y0
        );
        assert!(
            rel_err(sol.y0, bd.y0) < 3e-2,
            "Dynkin delta={delta}: DBDP={} vs BD={}",
            sol.y0,
            bd.y0
        );
        if idx > 0 {
            assert!(
                sol.y0 >= prev_y0 - 1e-6,
                "Dynkin game not monotone in upper barrier: prev={prev_y0}, cur={}",
                sol.y0
            );
        }
        if idx == 1 {
            // Compare both estimates for the active doubly-reflected Dynkin game.
            let pd = try_certify_fbsde_primal_dual(
                &dynkin_prob,
                &sol,
                &FbsdePrimalDualConfig {
                    n_eval_paths: 4096,
                    antithetic: true,
                    seed: 8080,
                    payoff_smoothing_eps: 0.0,
                },
            )
            .expect("Dynkin primal-dual");
            let slack = 3.5 * (pd.lower_bound_std_err + pd.upper_bound_std_err) + 0.08;
            assert!(
                pd.y0_lower_bound <= pd.y0_dbdp + slack && pd.y0_dbdp <= pd.y0_upper_bound + slack,
                "Dynkin primal-dual violated: lo={:.4}, dbdp={:.4}, up={:.4}",
                pd.y0_lower_bound,
                pd.y0_dbdp,
                pd.y0_upper_bound
            );
            assert!(pd.mean_cancel_time.is_some());
        }
        if idx == 2 {
            // As U_t -> +inf, DRBSDE must converge identically to singly-reflected Bermudan!
            assert!(
                (sol.y0 - berm_sol.y0).abs() < 1e-10,
                "Dynkin did not converge to Bermudan as U->inf: dr={}, berm={}",
                sol.y0,
                berm_sol.y0
            );
        }
        prev_y0 = sol.y0;
    }
}

// ===========================================================================
// 3. Stepwise IFT (`Dual`, `Dual2`, `TapeVar`) & 8-Lane SIMD AAD (`TapeVar8`)
// ===========================================================================

fn make_ift_spec_bergman<T: ql_ad::Real>(
    s0_0: T,
    s0_1: T,
    vol_0: T,
    rho: T,
    r_l: T,
    r_b: T,
    bermudan: bool,
) -> NonlinearFbsdeIftSpec<T> {
    let payoff = FbsdePayoffKind::ArithmeticBasketCall {
        strike: 100.0,
        weights: vec![0.5, 0.5],
    };
    let obstacle = if bermudan {
        FbsdeObstacleSpec::SinglyReflected {
            lower_payoff: payoff.clone(),
            exercise_mask: None,
        }
    } else {
        FbsdeObstacleSpec::Unreflected
    };
    NonlinearFbsdeIftSpec {
        spots: vec![s0_0, s0_1],
        drifts: vec![r_l, r_l],
        dividends: vec![T::from_f64(0.03), T::from_f64(0.03)],
        vols: vec![vol_0, T::from_f64(0.22)],
        corr: vec![vec![T::one(), rho], vec![rho, T::one()]],
        maturity: T::from_f64(0.5),
        driver: FbsdeDriverReal::Bergman {
            lending_rate: r_l,
            borrowing_rate: r_b,
            ref_rate: r_l,
            smoothing_eps: 0.25,
        },
        terminal_payoff: payoff,
        obstacle,
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_steps: 4,
        n_paths: 256,
        ridge_lambda: 1e-4,
        newton_tol: 1e-12,
        max_newton_iters: 30,
        svd_rel_tol: 1e-12,
        payoff_smoothing_eps: 0.5,
        obstacle_smoothing_eps: if bermudan { 0.5 } else { 0.0 },
        antithetic: true,
        seed: 1234,
    }
}

#[test]
fn test_stepwise_ift_dual_dual2_tapevar_vs_central_fd() {
    let (s0_0, s0_1, vol_0, rho, r_l, r_b) = (100.0, 102.0, 0.20, 0.35, 0.015, 0.065);

    for bermudan in [false, true] {
        // 1. Forward-mode Dual<6> over all 6 inputs simultaneously.
        let dual_spec = make_ift_spec_bergman::<Dual<6>>(
            Dual::variable(s0_0, 0),
            Dual::variable(s0_1, 1),
            Dual::variable(vol_0, 2),
            Dual::variable(rho, 3),
            Dual::variable(r_l, 4),
            Dual::variable(r_b, 5),
            bermudan,
        );
        let dual_rep = try_solve_dbdp_ift(&dual_spec).expect("IFT Dual<6>");

        // 2. Reverse-mode TapeVar on active TapeScope.
        let (tape_val, tape_grads) = {
            let _g = TapeScope::guard();
            let [ts0, ts1, tv0, trho, trl, trb] = TapeScope::with_active(|t| {
                [
                    t.input(s0_0),
                    t.input(s0_1),
                    t.input(vol_0),
                    t.input(rho),
                    t.input(r_l),
                    t.input(r_b),
                ]
            });
            let rep = try_solve_dbdp_ift(&make_ift_spec_bergman::<TapeVar>(
                ts0, ts1, tv0, trho, trl, trb, bermudan,
            ))
            .expect("IFT TapeVar");
            let adj = TapeScope::gradient_from(rep.y0);
            (
                rep.y0.val,
                [
                    adj.gradient(ts0),
                    adj.gradient(ts1),
                    adj.gradient(tv0),
                    adj.gradient(trho),
                    adj.gradient(trl),
                    adj.gradient(trb),
                ],
            )
        };
        assert!((tape_val - dual_rep.y0.val).abs() < 1e-12);
        for k in 0..6 {
            assert!(
                rel_err(tape_grads[k], dual_rep.y0.d[k]) < 1e-9,
                "bermudan={bermudan} param {k}: TapeVar={} vs Dual={}",
                tape_grads[k],
                dual_rep.y0.d[k]
            );
        }

        // 3. Central FD of primal f64 solve for all 6 parameters.
        let hs = [1e-4, 1e-4, 1e-5, 1e-5, 1e-5, 1e-5];
        let base = [s0_0, s0_1, vol_0, rho, r_l, r_b];
        for k in 0..6 {
            let (mut p_hi, mut p_lo) = (base, base);
            p_hi[k] += hs[k];
            p_lo[k] -= hs[k];
            let y_hi = try_solve_dbdp_ift(&make_ift_spec_bergman::<f64>(
                p_hi[0], p_hi[1], p_hi[2], p_hi[3], p_hi[4], p_hi[5], bermudan,
            ))
            .unwrap()
            .y0;
            let y_lo = try_solve_dbdp_ift(&make_ift_spec_bergman::<f64>(
                p_lo[0], p_lo[1], p_lo[2], p_lo[3], p_lo[4], p_lo[5], bermudan,
            ))
            .unwrap()
            .y0;
            let fd = (y_hi - y_lo) / (2.0 * hs[k]);
            assert!(
                rel_err(dual_rep.y0.d[k], fd) < 1e-5,
                "bermudan={bermudan} param {k}: Dual={} vs FD={fd}",
                dual_rep.y0.d[k]
            );
        }

        // 4. Second-order Dual2<2> (S0_0, r_b) vs 2nd-order central FD (Gamma + d2Y/dr_b^2 + cross!).
        let d2_spec = make_ift_spec_bergman::<Dual2<2>>(
            Dual2::variable(s0_0, 0),
            Dual2::from_f64(s0_1),
            Dual2::from_f64(vol_0),
            Dual2::from_f64(rho),
            Dual2::from_f64(r_l),
            Dual2::variable(r_b, 1),
            bermudan,
        );
        let d2_rep = try_solve_dbdp_ift(&d2_spec).expect("IFT Dual2<2>");
        let y0_mid = try_solve_dbdp_ift(&make_ift_spec_bergman::<f64>(
            s0_0, s0_1, vol_0, rho, r_l, r_b, bermudan,
        ))
        .unwrap()
        .y0;
        let h_s = 1e-2;
        let y_sp = try_solve_dbdp_ift(&make_ift_spec_bergman::<f64>(
            s0_0 + h_s,
            s0_1,
            vol_0,
            rho,
            r_l,
            r_b,
            bermudan,
        ))
        .unwrap()
        .y0;
        let y_sm = try_solve_dbdp_ift(&make_ift_spec_bergman::<f64>(
            s0_0 - h_s,
            s0_1,
            vol_0,
            rho,
            r_l,
            r_b,
            bermudan,
        ))
        .unwrap()
        .y0;
        let fd_gamma = (y_sp - 2.0 * y0_mid + y_sm) / (h_s * h_s);
        assert!(
            rel_err(d2_rep.y0.d2[0][0], fd_gamma) < 1e-4,
            "bermudan={bermudan}: Dual2 Gamma={} vs FD={fd_gamma}",
            d2_rep.y0.d2[0][0]
        );
        let h_r = 2e-4;
        let y_pp = try_solve_dbdp_ift(&make_ift_spec_bergman::<f64>(
            s0_0 + h_s,
            s0_1,
            vol_0,
            rho,
            r_l,
            r_b + h_r,
            bermudan,
        ))
        .unwrap()
        .y0;
        let y_pm = try_solve_dbdp_ift(&make_ift_spec_bergman::<f64>(
            s0_0 + h_s,
            s0_1,
            vol_0,
            rho,
            r_l,
            r_b - h_r,
            bermudan,
        ))
        .unwrap()
        .y0;
        let y_mp = try_solve_dbdp_ift(&make_ift_spec_bergman::<f64>(
            s0_0 - h_s,
            s0_1,
            vol_0,
            rho,
            r_l,
            r_b + h_r,
            bermudan,
        ))
        .unwrap()
        .y0;
        let y_mm = try_solve_dbdp_ift(&make_ift_spec_bergman::<f64>(
            s0_0 - h_s,
            s0_1,
            vol_0,
            rho,
            r_l,
            r_b - h_r,
            bermudan,
        ))
        .unwrap()
        .y0;
        let fd_cross = (y_pp - y_pm - y_mp + y_mm) / (4.0 * h_s * h_r);
        assert!(
            rel_err(d2_rep.y0.d2[0][1], fd_cross) < 5e-4,
            "bermudan={bermudan}: Dual2 cross d2Y/(dS0 dr_b)={} vs FD={fd_cross}",
            d2_rep.y0.d2[0][1]
        );
    }

    // 5. Stepwise IFT on EndogenousImXva (s_IM, lambda_C, lambda_B).
    let make_xva_ift = |s_im: Dual<3>, lam_c: Dual<3>, lam_b: Dual<3>| NonlinearFbsdeIftSpec {
        spots: vec![Dual::from_f64(100.0), Dual::from_f64(100.0)],
        drifts: vec![Dual::from_f64(0.03); 2],
        dividends: vec![Dual::from_f64(0.0); 2],
        vols: vec![Dual::from_f64(0.22); 2],
        corr: vec![
            vec![Dual::one(), Dual::from_f64(0.3)],
            vec![Dual::from_f64(0.3), Dual::one()],
        ],
        maturity: Dual::from_f64(0.5),
        driver: FbsdeDriverReal::EndogenousImXva {
            risk_free_rate: Dual::from_f64(0.03),
            funding_spread_pos: Dual::from_f64(0.015),
            funding_spread_neg: Dual::from_f64(0.005),
            counterparty_hazard: lam_c,
            counterparty_recovery: Dual::from_f64(0.4),
            own_hazard: lam_b,
            own_recovery: Dual::from_f64(0.4),
            collateral_ratio: Dual::from_f64(0.4),
            collateral_const: Dual::from_f64(2.0),
            im_confidence: 0.99,
            mpor: Dual::from_f64(10.0 / 252.0),
            im_funding_spread: s_im,
            smoothing_eps: 0.1,
            convention: FbsdeXvaSignConvention::ValuationAdjustment,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketPut {
            strike: 100.0,
            weights: vec![0.5, 0.5],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_steps: 4,
        n_paths: 256,
        ridge_lambda: 1e-4,
        newton_tol: 1e-12,
        max_newton_iters: 30,
        svd_rel_tol: 1e-12,
        payoff_smoothing_eps: 0.5,
        obstacle_smoothing_eps: 0.0,
        antithetic: true,
        seed: 2222,
    };
    let xva_dual = try_solve_dbdp_ift(&make_xva_ift(
        Dual::variable(0.015, 0),
        Dual::variable(0.025, 1),
        Dual::variable(0.010, 2),
    ))
    .expect("XVA IFT Dual<3>");
    let xva_base = [0.015, 0.025, 0.010];
    let h = 1e-5;
    for k in 0..3 {
        let (mut hi, mut lo) = (xva_base, xva_base);
        hi[k] += h;
        lo[k] -= h;
        let y_hi = try_solve_dbdp_ift(&make_xva_ift(
            Dual::from_f64(hi[0]),
            Dual::from_f64(hi[1]),
            Dual::from_f64(hi[2]),
        ))
        .unwrap()
        .y0
        .val;
        let y_lo = try_solve_dbdp_ift(&make_xva_ift(
            Dual::from_f64(lo[0]),
            Dual::from_f64(lo[1]),
            Dual::from_f64(lo[2]),
        ))
        .unwrap()
        .y0
        .val;
        let fd = (y_hi - y_lo) / (2.0 * h);
        assert!(
            rel_err(xva_dual.y0.d[k], fd) < 1e-5,
            "XVA IFT param {k}: Dual={} vs FD={fd}",
            xva_dual.y0.d[k]
        );
    }
}

#[test]
fn test_simd8_aad_frozen_policy_danskin_and_malliavin_ito() {
    let simd_cfg = FbsdeSimd8Config {
        n_eval_paths: 2048,
        antithetic: true,
        seed: 7777,
        payoff_smoothing_eps: 0.05,
        obstacle_smoothing_eps: 0.0,
        implicit_euler_iters: 4,
    };
    let simd_cfg_berm = FbsdeSimd8Config {
        obstacle_smoothing_eps: 0.25,
        ..simd_cfg
    };

    // 1. 3D Bermudan Call under Bergman (r_b > r_l): verify S0, sigma, corr, r_b, r_l + Malliavin/Itô.
    let sde_b = ForwardSdeSpec::gbm_equicorrelated(3, 100.0, 0.01, 0.04, 0.22, 0.35);
    let payoff_b = FbsdePayoffKind::ArithmeticBasketCall {
        strike: 100.0,
        weights: vec![0.4, 0.35, 0.25],
    };
    let prob_b = NonlinearFbsdeProblem {
        forward_sde: sde_b,
        driver: FbsdeDriverSpec::Bergman {
            lending_rate: 0.01,
            borrowing_rate: 0.06,
            ref_rate: 0.01,
            smoothing_eps: 0.05,
        },
        terminal_payoff: payoff_b.clone(),
        obstacle: FbsdeObstacleSpec::SinglyReflected {
            lower_payoff: payoff_b,
            exercise_mask: None,
        },
        maturity: 0.5,
        n_steps: 10,
    };
    let pol_b = try_solve_dbdp(
        &prob_b,
        &DbdpConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_paths: 3072,
            ridge_lambda: 1e-5,
            seed: 313,
            ..DbdpConfig::default()
        },
    )
    .expect("Bergman 3D DBDP");
    // Also verify crisp branchless FrozenPolicyDanskin primal/SIMD8 parity & Malliavin/Itô.
    let rep_b_crisp = try_compute_fbsde_simd8_sensitivities(&prob_b, &pol_b, &simd_cfg)
        .expect("Bergman crisp SIMD8");
    let (primal_y0_crisp, _) = try_eval_fbsde_frozen_policy_primal(&prob_b, &pol_b, &simd_cfg)
        .expect("Bergman crisp primal");
    assert!((rep_b_crisp.eval_y0 - primal_y0_crisp).abs() < 1e-11);
    assert!(
        rep_b_crisp.malliavin_ito_z0_l2_diff / l2_norm(&pol_b.z0) < 0.08,
        "Crisp Malliavin/Itô mismatch: diff={}, z0={:?}",
        rep_b_crisp.malliavin_ito_z0_l2_diff,
        pol_b.z0
    );

    let rep_b = try_compute_fbsde_simd8_sensitivities(&prob_b, &pol_b, &simd_cfg_berm)
        .expect("Bergman SIMD8");
    let (primal_y0_b, _) = try_eval_fbsde_frozen_policy_primal(&prob_b, &pol_b, &simd_cfg_berm)
        .expect("Bergman primal");
    assert!((rep_b.eval_y0 - primal_y0_b).abs() < 1e-11);

    // Non-multiple-of-8 odd path count (tail-lane masking parity vs primal & central FD).
    let odd_cfg = FbsdeSimd8Config {
        n_eval_paths: 13,
        ..simd_cfg_berm
    };
    let rep_odd =
        try_compute_fbsde_simd8_sensitivities(&prob_b, &pol_b, &odd_cfg).expect("Odd-N SIMD8");
    let (primal_odd, _) =
        try_eval_fbsde_frozen_policy_primal(&prob_b, &pol_b, &odd_cfg).expect("Odd-N primal");
    assert!((rep_odd.eval_y0 - primal_odd).abs() < 1e-11);
    let (mut ph_odd, mut pl_odd) = (prob_b.clone(), prob_b.clone());
    if let ForwardSdeSpec::GbmLogNormal { spots, .. } = &mut ph_odd.forward_sde {
        spots[0] += 1e-3;
    }
    if let ForwardSdeSpec::GbmLogNormal { spots, .. } = &mut pl_odd.forward_sde {
        spots[0] -= 1e-3;
    }
    let fd_odd_s0 = (try_eval_fbsde_frozen_policy_primal(&ph_odd, &pol_b, &odd_cfg)
        .unwrap()
        .0
        - try_eval_fbsde_frozen_policy_primal(&pl_odd, &pol_b, &odd_cfg)
            .unwrap()
            .0)
        / 2e-3;
    assert!(
        rel_err(rep_odd.d_spots[0], fd_odd_s0) < 1e-4,
        "Odd-N SIMD8 tail-masking d_spots[0] mismatch: aad={}, fd={fd_odd_s0}",
        rep_odd.d_spots[0]
    );

    // Central FD checks for S0[0], vol[1], corr[0][2], r_b, r_l.
    let fd_bump = |mut p_hi: NonlinearFbsdeProblem, mut p_lo: NonlinearFbsdeProblem, h: f64| {
        let yh = try_eval_fbsde_frozen_policy_primal(&p_hi, &pol_b, &simd_cfg_berm)
            .unwrap()
            .0;
        let yl = try_eval_fbsde_frozen_policy_primal(&p_lo, &pol_b, &simd_cfg_berm)
            .unwrap()
            .0;
        let _ = (&mut p_hi, &mut p_lo);
        (yh - yl) / (2.0 * h)
    };
    // S0[0]
    let (mut ph, mut pl) = (prob_b.clone(), prob_b.clone());
    if let ForwardSdeSpec::GbmLogNormal { spots, .. } = &mut ph.forward_sde {
        spots[0] += 1e-3;
    }
    if let ForwardSdeSpec::GbmLogNormal { spots, .. } = &mut pl.forward_sde {
        spots[0] -= 1e-3;
    }
    assert!(rel_err(rep_b.d_spots[0], fd_bump(ph, pl, 1e-3)) < 1e-4);

    // vol[1]
    let (mut ph, mut pl) = (prob_b.clone(), prob_b.clone());
    if let ForwardSdeSpec::GbmLogNormal { vols, .. } = &mut ph.forward_sde {
        vols[1] += 1e-4;
    }
    if let ForwardSdeSpec::GbmLogNormal { vols, .. } = &mut pl.forward_sde {
        vols[1] -= 1e-4;
    }
    let fd_v1 = fd_bump(ph, pl, 1e-4);
    assert!(
        rel_err(rep_b.d_vols[1], fd_v1) < 1e-4,
        "vol[1] mismatch: aad={}, fd={}",
        rep_b.d_vols[1],
        fd_v1
    );

    // corr[0][2] == corr[2][0]
    let (mut ph, mut pl) = (prob_b.clone(), prob_b.clone());
    if let ForwardSdeSpec::GbmLogNormal { corr, .. } = &mut ph.forward_sde {
        corr[0][2] += 1e-4;
        corr[2][0] += 1e-4;
    }
    if let ForwardSdeSpec::GbmLogNormal { corr, .. } = &mut pl.forward_sde {
        corr[0][2] -= 1e-4;
        corr[2][0] -= 1e-4;
    }
    assert!(rel_err(rep_b.d_corr[0][2], fd_bump(ph, pl, 1e-4)) < 1e-4);

    // r_b and r_l
    let (mut ph, mut pl) = (prob_b.clone(), prob_b.clone());
    if let FbsdeDriverSpec::Bergman { borrowing_rate, .. } = &mut ph.driver {
        *borrowing_rate += 1e-4;
    }
    if let FbsdeDriverSpec::Bergman { borrowing_rate, .. } = &mut pl.driver {
        *borrowing_rate -= 1e-4;
    }
    assert!(rel_err(rep_b.d_r_b, fd_bump(ph, pl, 1e-4)) < 1e-4);

    let (mut ph, mut pl) = (prob_b.clone(), prob_b.clone());
    if let FbsdeDriverSpec::Bergman { lending_rate, .. } = &mut ph.driver {
        *lending_rate += 1e-4;
    }
    if let FbsdeDriverSpec::Bergman { lending_rate, .. } = &mut pl.driver {
        *lending_rate -= 1e-4;
    }
    assert!(rel_err(rep_b.d_r_l, fd_bump(ph, pl, 1e-4)) < 1e-4);

    // t = 0 Malliavin/Itô identity: Sigma_0^T diag(S_0) grad_{S_0} Y_0 ≈ Z_0.
    let z_rel = rep_b.malliavin_ito_z0_l2_diff / l2_norm(&pol_b.z0);
    assert!(
        z_rel < 0.08,
        "Malliavin/Itô Z0 identity mismatch: rel={z_rel:.4}, malliavin={:?}, dbdp={:?}",
        rep_b.z0_from_malliavin_ito,
        pol_b.z0
    );

    // 2. 3D Endogenous IM & Recursive XVA: verify s_IM, lambda_C, lambda_B vs central FD.
    let prob_x = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(3, 100.0, 0.03, 0.0, 0.22, 0.30),
        driver: FbsdeDriverSpec::EndogenousImXva {
            risk_free_rate: 0.03,
            funding_spread_pos: 0.015,
            funding_spread_neg: 0.005,
            counterparty_hazard: 0.025,
            counterparty_recovery: 0.4,
            own_hazard: 0.012,
            own_recovery: 0.4,
            collateral_ratio: 0.4,
            collateral_const: 2.0,
            im_confidence: 0.99,
            mpor: 10.0 / 252.0,
            im_funding_spread: 0.02,
            smoothing_eps: 0.05,
            convention: FbsdeXvaSignConvention::ValuationAdjustment,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketPut {
            strike: 100.0,
            weights: vec![1.0 / 3.0; 3],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 10,
    };
    let pol_x = try_solve_dbdp(
        &prob_x,
        &DbdpConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_paths: 2048,
            seed: 414,
            ..DbdpConfig::default()
        },
    )
    .expect("XVA 3D DBDP");
    let rep_x =
        try_compute_fbsde_simd8_sensitivities(&prob_x, &pol_x, &simd_cfg).expect("XVA SIMD8");
    for (name, aad_val, bump_fn) in [
        (
            "s_im",
            rep_x.d_s_im,
            (|p: &mut NonlinearFbsdeProblem, dh: f64| {
                if let FbsdeDriverSpec::EndogenousImXva {
                    im_funding_spread, ..
                } = &mut p.driver
                {
                    *im_funding_spread += dh;
                }
            }) as fn(&mut NonlinearFbsdeProblem, f64),
        ),
        (
            "lambda_c",
            rep_x.d_lambda_c,
            (|p: &mut NonlinearFbsdeProblem, dh: f64| {
                if let FbsdeDriverSpec::EndogenousImXva {
                    counterparty_hazard,
                    ..
                } = &mut p.driver
                {
                    *counterparty_hazard += dh;
                }
            }) as fn(&mut NonlinearFbsdeProblem, f64),
        ),
        (
            "lambda_b",
            rep_x.d_lambda_b,
            (|p: &mut NonlinearFbsdeProblem, dh: f64| {
                if let FbsdeDriverSpec::EndogenousImXva { own_hazard, .. } = &mut p.driver {
                    *own_hazard += dh;
                }
            }) as fn(&mut NonlinearFbsdeProblem, f64),
        ),
    ] {
        let (mut ph, mut pl) = (prob_x.clone(), prob_x.clone());
        bump_fn(&mut ph, 1e-4);
        bump_fn(&mut pl, -1e-4);
        let fd = (try_eval_fbsde_frozen_policy_primal(&ph, &pol_x, &simd_cfg)
            .unwrap()
            .0
            - try_eval_fbsde_frozen_policy_primal(&pl, &pol_x, &simd_cfg)
                .unwrap()
                .0)
            / 2e-4;
        assert!(
            rel_err(aad_val, fd) < 1e-4,
            "XVA SIMD8 {name}: AAD={aad_val} vs FD={fd}"
        );
    }
    assert!(
        rep_x.d_s_im < 0.0,
        "IM funding cost must reduce risky value"
    );
    assert!(
        rep_x.d_lambda_c < 0.0,
        "Higher counterparty hazard (CVA) must reduce risky value"
    );

    // 3. 3D KnightianAmbiguity: verify d_kappa vs central FD and sign > 0.
    let prob_k = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(3, 100.0, 0.03, 0.0, 0.20, 0.3),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.03,
            kappa: 0.12,
            upper_expectation: true,
            smoothing_eps: 0.05,
        },
        terminal_payoff: FbsdePayoffKind::GeometricBasketCall {
            strike: 100.0,
            weights: vec![1.0 / 3.0; 3],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 10,
    };
    let pol_k = try_solve_dbdp(
        &prob_k,
        &DbdpConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_paths: 2048,
            seed: 515,
            ..DbdpConfig::default()
        },
    )
    .expect("Knightian 3D DBDP");
    let rep_k =
        try_compute_fbsde_simd8_sensitivities(&prob_k, &pol_k, &simd_cfg).expect("Knightian SIMD8");
    let (mut ph, mut pl) = (prob_k.clone(), prob_k.clone());
    if let FbsdeDriverSpec::KnightianAmbiguity { kappa, .. } = &mut ph.driver {
        *kappa += 1e-4;
    }
    if let FbsdeDriverSpec::KnightianAmbiguity { kappa, .. } = &mut pl.driver {
        *kappa -= 1e-4;
    }
    let fd_kappa = (try_eval_fbsde_frozen_policy_primal(&ph, &pol_k, &simd_cfg)
        .unwrap()
        .0
        - try_eval_fbsde_frozen_policy_primal(&pl, &pol_k, &simd_cfg)
            .unwrap()
            .0)
        / 2e-4;
    assert!(
        rel_err(rep_k.d_kappa, fd_kappa) < 1e-4 && rep_k.d_kappa > 0.0,
        "Knightian SIMD8 d_kappa={} vs FD={fd_kappa}",
        rep_k.d_kappa
    );
}

// ===========================================================================
// 4. d = 30 High-Dimensional Stress, OU Process, Error Contracts & Zero Tape Leaks
// ===========================================================================

#[test]
fn test_high_dim_d30_and_ou_forward_sde() {
    // d = 30 correlated GBM with Cosine Random Fourier Features vs exact Cole-Hopf closed form!
    let d30 = 30;
    let sde30 = ForwardSdeSpec::gbm_equicorrelated(d30, 100.0, 0.03, 0.01, 0.20, 0.25);
    let w30: Vec<f64> = (0..d30)
        .map(|i| if i % 2 == 0 { 0.04 } else { 0.02 })
        .collect();
    let (exact_y30, exact_z30) = cole_hopf_affine_closed_form(
        &vec![0.03; d30],
        &vec![0.01; d30],
        &vec![0.20; d30],
        sde30.corr(),
        0.5,
        0.03,
        0.4,
        2.0,
        &w30,
    )
    .expect("exact Cole-Hopf d=30");
    let prob30 = NonlinearFbsdeProblem {
        forward_sde: sde30,
        driver: FbsdeDriverSpec::ColeHopfQuadratic {
            rate: 0.03,
            gamma: 0.4,
        },
        terminal_payoff: FbsdePayoffKind::AffineLogSpot {
            constant: 2.0,
            weights: w30,
            anchor_spots: vec![100.0; d30],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 10,
    };
    let sol30 = try_solve_dbdp(
        &prob30,
        &DbdpConfig {
            basis: FbsdeBasisKind::CosineRandomFourier {
                num_features: 48,
                length_scale: None,
                seed: 3030,
            },
            n_paths: 2048,
            ridge_lambda: 1e-5,
            seed: 3031,
            ..DbdpConfig::default()
        },
    )
    .expect("d=30 DBDP");
    assert!(
        rel_err(sol30.y0, exact_y30) < 5e-3,
        "d=30 Cole-Hopf Y0 mismatch: got {}, exact {}",
        sol30.y0,
        exact_y30
    );
    assert!(
        l2_diff(&sol30.z0, &exact_z30) / l2_norm(&exact_z30) < 6e-2,
        "d=30 Cole-Hopf Z0 mismatch"
    );

    // Ornstein-Uhlenbeck forward SDE: exact linear expectation E[e^{-rT} (c + w^T X_T)]
    // plus OU Bermudan + SIMD8 AAD!
    let (x0, kap, theta, sig, r, t_mat) = (0.5, 1.2, 1.0, 0.3, 0.02, 0.5);
    let ou_sde = ForwardSdeSpec::ou_equicorrelated(2, x0, kap, theta, sig, 0.4);
    let ou_prob = NonlinearFbsdeProblem {
        forward_sde: ou_sde,
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: r,
            kappa: 0.0,
            upper_expectation: true,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::LinearStateSum {
            constant: 0.5,
            weights: vec![0.6, 0.4],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: t_mat,
        n_steps: 12,
    };
    let exact_ou_mean = theta + (x0 - theta) * (-kap * t_mat).exp();
    let exact_ou_y0 = (-r * t_mat).exp() * (0.5 + exact_ou_mean);
    let ou_sol = try_solve_dbdp(
        &ou_prob,
        &DbdpConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_paths: 2048,
            seed: 606,
            ..DbdpConfig::default()
        },
    )
    .expect("OU DBDP");
    assert!(
        rel_err(ou_sol.y0, exact_ou_y0) < 3e-3,
        "OU linear Y0 mismatch: got {}, exact {}",
        ou_sol.y0,
        exact_ou_y0
    );
    let ou_simd = try_compute_fbsde_simd8_sensitivities(
        &ou_prob,
        &ou_sol,
        &FbsdeSimd8Config {
            n_eval_paths: 512,
            ..FbsdeSimd8Config::default()
        },
    )
    .expect("OU SIMD8");
    let exact_dx0 = (-r * t_mat).exp() * (-kap * t_mat).exp();
    assert!(rel_err(ou_simd.d_spots[0], 0.6 * exact_dx0) < 1e-2);
    assert!(rel_err(ou_simd.d_spots[1], 0.4 * exact_dx0) < 1e-2);
}

#[test]
fn test_error_contracts_and_zero_tape_leaks() {
    // 1. Dimension out of bounds (d = 0, d = 31, TT d = 7).
    let bad_sde_0 = ForwardSdeSpec::gbm_equicorrelated(0, 100.0, 0.01, 0.0, 0.2, 0.0);
    assert!(bad_sde_0.validate_and_factor().is_err());
    let bad_sde_31 = ForwardSdeSpec::gbm_equicorrelated(31, 100.0, 0.01, 0.0, 0.2, 0.0);
    assert!(bad_sde_31.validate_and_factor().is_err());
    let tt_bad = FbsdeBasisKind::ChebyshevTensorTrain {
        degree: 3,
        max_rank: 4,
        tolerance: 1e-6,
        domain_sigmas: 3.5,
    };
    assert!(tt_bad.validate(7).is_err());

    // 2. Bergman r_b < r_l rejected.
    let bad_bergman = FbsdeDriverSpec::Bergman {
        lending_rate: 0.05,
        borrowing_rate: 0.02,
        ref_rate: 0.02,
        smoothing_eps: 0.0,
    };
    assert!(bad_bergman.validate().is_err());

    // 3. Non-SPD correlation rejected.
    let non_spd = ForwardSdeSpec::GbmLogNormal {
        spots: vec![100.0, 100.0],
        drifts: vec![0.01, 0.01],
        dividends: vec![0.0, 0.0],
        vols: vec![0.2, 0.2],
        corr: vec![vec![1.0, 1.2], vec![1.2, 1.0]],
    };
    assert!(matches!(
        non_spd.validate_and_factor(),
        Err(NonlinearFbsdeError::NotPositiveDefinite(_))
    ));

    // 4. Doubly-reflected L > U rejected.
    let bad_dynkin = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.01, 0.0, 0.2, 0.0),
        driver: FbsdeDriverSpec::Bergman {
            lending_rate: 0.01,
            borrowing_rate: 0.05,
            ref_rate: 0.01,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::EuropeanPut {
            strike: 100.0,
            asset_index: 0,
        },
        obstacle: FbsdeObstacleSpec::DoublyReflected {
            lower_payoff: FbsdePayoffKind::PlusSpread {
                base: Box::new(FbsdePayoffKind::EuropeanPut {
                    strike: 100.0,
                    asset_index: 0,
                }),
                spread: 5.0,
            },
            upper_payoff: FbsdePayoffKind::EuropeanPut {
                strike: 100.0,
                asset_index: 0,
            },
            exercise_mask: None,
            cancel_mask: None,
        },
        maturity: 0.5,
        n_steps: 4,
    };
    assert!(try_solve_dbdp(&bad_dynkin, &DbdpConfig::default()).is_err());

    // 5. Zero tape leaks on TapeScope when try_solve_dbdp_ift fails mid-way (e.g. non-SPD corr or NaN).
    {
        let _guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(100.0));
        let len_before = TapeScope::with_active(|t| t.len());
        let mut bad_ift = make_ift_spec_bergman::<TapeVar>(
            x,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.2),
            TapeVar::from_f64(1.5), // non-SPD!
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(0.05),
            false,
        );
        assert!(try_solve_dbdp_ift(&bad_ift).is_err());
        let len_after_1 = TapeScope::with_active(|t| t.len());
        assert_eq!(
            len_before, len_after_1,
            "TapeScope leaked ops on non-SPD error"
        );

        // Trigger SVD singular Jacobian rejection via absurd svd_rel_tol = 1e6.
        bad_ift.corr[0][1] = TapeVar::from_f64(0.3);
        bad_ift.corr[1][0] = TapeVar::from_f64(0.3);
        bad_ift.svd_rel_tol = 1e6;
        assert!(matches!(
            try_solve_dbdp_ift(&bad_ift),
            Err(NonlinearFbsdeError::SingularJacobian(_))
        ));
        let len_after_2 = TapeScope::with_active(|t| t.len());
        assert_eq!(
            len_before, len_after_2,
            "TapeScope leaked ops on singular Jacobian"
        );
    }

    // 6. Zero tape leaks on SimdTapeScope when try_compute_fbsde_simd8_sensitivities rejects invalid input.
    {
        let _guard = SimdTapeScope::guard();
        let _x = SimdTapeScope::input_splat(1.0);
        let len_before = SimdTapeScope::with_active(|t| t.len());
        let good_prob = NonlinearFbsdeProblem {
            forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.01, 0.0, 0.2, 0.0),
            driver: FbsdeDriverSpec::Bergman {
                lending_rate: 0.01,
                borrowing_rate: 0.05,
                ref_rate: 0.01,
                smoothing_eps: 0.0,
            },
            terminal_payoff: FbsdePayoffKind::EuropeanCall {
                strike: 100.0,
                asset_index: 0,
            },
            obstacle: FbsdeObstacleSpec::Unreflected,
            maturity: 0.5,
            n_steps: 4,
        };
        let pol = try_solve_dbdp(
            &good_prob,
            &DbdpConfig {
                n_paths: 128,
                ..DbdpConfig::default()
            },
        )
        .unwrap();
        let bad_cfg = FbsdeSimd8Config {
            implicit_euler_iters: 0,
            ..FbsdeSimd8Config::default()
        };
        assert!(try_compute_fbsde_simd8_sensitivities(&good_prob, &pol, &bad_cfg).is_err());
        let len_after = SimdTapeScope::with_active(|t| t.len());
        assert_eq!(len_before, len_after, "SimdTapeScope leaked ops on error");
    }
}

// ===========================================================================
// 5. Unsmoothed Norm Hessians, Obstacle Blending & Solver Edge-Case Tests
// ===========================================================================

#[test]
fn test_ift_unsmoothed_norm_hessian_d2_knightian_and_endogenous_im() {
    // (a1) d = 2 KnightianAmbiguity at smoothing_eps == 0.0:
    // ||z||_2 has exact nonzero Hessian (I/r - zz^T/r^3) for d >= 2, z != 0.
    let make_knightian_ift = |s0_0: f64, vol_0: f64, rho: f64, kappa: f64| NonlinearFbsdeIftSpec {
        spots: vec![s0_0, 102.0],
        drifts: vec![0.03, 0.03],
        dividends: vec![0.01, 0.01],
        vols: vec![vol_0, 0.24],
        corr: vec![vec![1.0, rho], vec![rho, 1.0]],
        maturity: 0.5,
        driver: FbsdeDriverReal::KnightianAmbiguity {
            rate: 0.03,
            kappa,
            upper_expectation: true,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketCall {
            strike: 100.0,
            weights: vec![0.55, 0.45],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_steps: 4,
        n_paths: 256,
        ridge_lambda: 1e-4,
        newton_tol: 1e-12,
        max_newton_iters: 30,
        svd_rel_tol: 1e-12,
        payoff_smoothing_eps: 0.5,
        obstacle_smoothing_eps: 0.0,
        antithetic: true,
        seed: 5151,
    };
    let make_knightian_generic =
        |s0_0: Dual<4>, vol_0: Dual<4>, rho: Dual<4>, kappa: Dual<4>| NonlinearFbsdeIftSpec {
            spots: vec![s0_0, Dual::from_f64(102.0)],
            drifts: vec![Dual::from_f64(0.03); 2],
            dividends: vec![Dual::from_f64(0.01); 2],
            vols: vec![vol_0, Dual::from_f64(0.24)],
            corr: vec![vec![Dual::one(), rho], vec![rho, Dual::one()]],
            maturity: Dual::from_f64(0.5),
            driver: FbsdeDriverReal::KnightianAmbiguity {
                rate: Dual::from_f64(0.03),
                kappa,
                upper_expectation: true,
                smoothing_eps: 0.0,
            },
            terminal_payoff: FbsdePayoffKind::ArithmeticBasketCall {
                strike: 100.0,
                weights: vec![0.55, 0.45],
            },
            obstacle: FbsdeObstacleSpec::Unreflected,
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_steps: 4,
            n_paths: 256,
            ridge_lambda: 1e-4,
            newton_tol: 1e-12,
            max_newton_iters: 30,
            svd_rel_tol: 1e-12,
            payoff_smoothing_eps: 0.5,
            obstacle_smoothing_eps: 0.0,
            antithetic: true,
            seed: 5151,
        };
    let k_base = [100.0, 0.22, 0.35, 0.30];
    let k_dual = try_solve_dbdp_ift(&make_knightian_generic(
        Dual::variable(k_base[0], 0),
        Dual::variable(k_base[1], 1),
        Dual::variable(k_base[2], 2),
        Dual::variable(k_base[3], 3),
    ))
    .expect("Knightian eps=0 IFT Dual<4>");

    let k_tape_grads = {
        let _g = TapeScope::guard();
        let [ts0, tv0, trho, tkap] = TapeScope::with_active(|t| {
            [
                t.input(k_base[0]),
                t.input(k_base[1]),
                t.input(k_base[2]),
                t.input(k_base[3]),
            ]
        });
        let spec_t = NonlinearFbsdeIftSpec {
            spots: vec![ts0, TapeVar::from_f64(102.0)],
            drifts: vec![TapeVar::from_f64(0.03); 2],
            dividends: vec![TapeVar::from_f64(0.01); 2],
            vols: vec![tv0, TapeVar::from_f64(0.24)],
            corr: vec![vec![TapeVar::one(), trho], vec![trho, TapeVar::one()]],
            maturity: TapeVar::from_f64(0.5),
            driver: FbsdeDriverReal::KnightianAmbiguity {
                rate: TapeVar::from_f64(0.03),
                kappa: tkap,
                upper_expectation: true,
                smoothing_eps: 0.0,
            },
            terminal_payoff: FbsdePayoffKind::ArithmeticBasketCall {
                strike: 100.0,
                weights: vec![0.55, 0.45],
            },
            obstacle: FbsdeObstacleSpec::Unreflected,
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_steps: 4,
            n_paths: 256,
            ridge_lambda: 1e-4,
            newton_tol: 1e-12,
            max_newton_iters: 30,
            svd_rel_tol: 1e-12,
            payoff_smoothing_eps: 0.5,
            obstacle_smoothing_eps: 0.0,
            antithetic: true,
            seed: 5151,
        };
        let rep = try_solve_dbdp_ift(&spec_t).expect("Knightian eps=0 IFT TapeVar");
        let adj = TapeScope::gradient_from(rep.y0);
        [
            adj.gradient(ts0),
            adj.gradient(tv0),
            adj.gradient(trho),
            adj.gradient(tkap),
        ]
    };

    let k_hs = [1e-4, 1e-5, 1e-5, 1e-5];
    for idx in 0..4 {
        assert!(
            rel_err(k_tape_grads[idx], k_dual.y0.d[idx]) < 1e-9,
            "Knightian eps=0 param {idx}: TapeVar={} vs Dual={}",
            k_tape_grads[idx],
            k_dual.y0.d[idx]
        );
        let (mut hi, mut lo) = (k_base, k_base);
        hi[idx] += k_hs[idx];
        lo[idx] -= k_hs[idx];
        let yh = try_solve_dbdp_ift(&make_knightian_ift(hi[0], hi[1], hi[2], hi[3]))
            .unwrap()
            .y0;
        let yl = try_solve_dbdp_ift(&make_knightian_ift(lo[0], lo[1], lo[2], lo[3]))
            .unwrap()
            .y0;
        let fd = (yh - yl) / (2.0 * k_hs[idx]);
        assert!(
            rel_err(k_dual.y0.d[idx], fd) < 1e-5,
            "Knightian eps=0 param {idx}: Dual={} vs FD={fd}",
            k_dual.y0.d[idx]
        );
    }

    // 2nd-order Dual2<2> (s0_0, kappa) at smoothing_eps == 0.0 vs central FD.
    let k_d2 = try_solve_dbdp_ift(&NonlinearFbsdeIftSpec {
        spots: vec![Dual2::<2>::variable(k_base[0], 0), Dual2::from_f64(102.0)],
        drifts: vec![Dual2::from_f64(0.03); 2],
        dividends: vec![Dual2::from_f64(0.01); 2],
        vols: vec![Dual2::from_f64(k_base[1]), Dual2::from_f64(0.24)],
        corr: vec![
            vec![Dual2::one(), Dual2::from_f64(k_base[2])],
            vec![Dual2::from_f64(k_base[2]), Dual2::one()],
        ],
        maturity: Dual2::from_f64(0.5),
        driver: FbsdeDriverReal::KnightianAmbiguity {
            rate: Dual2::from_f64(0.03),
            kappa: Dual2::variable(k_base[3], 1),
            upper_expectation: true,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketCall {
            strike: 100.0,
            weights: vec![0.55, 0.45],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_steps: 4,
        n_paths: 256,
        ridge_lambda: 1e-4,
        newton_tol: 1e-12,
        max_newton_iters: 30,
        svd_rel_tol: 1e-12,
        payoff_smoothing_eps: 0.5,
        obstacle_smoothing_eps: 0.0,
        antithetic: true,
        seed: 5151,
    })
    .expect("Knightian eps=0 IFT Dual2<2>");
    let y_mid = try_solve_dbdp_ift(&make_knightian_ift(
        k_base[0], k_base[1], k_base[2], k_base[3],
    ))
    .unwrap()
    .y0;
    let hs = 1e-2;
    let hk = 1e-3;
    let fd_s2 = (try_solve_dbdp_ift(&make_knightian_ift(
        k_base[0] + hs,
        k_base[1],
        k_base[2],
        k_base[3],
    ))
    .unwrap()
    .y0 - 2.0 * y_mid
        + try_solve_dbdp_ift(&make_knightian_ift(
            k_base[0] - hs,
            k_base[1],
            k_base[2],
            k_base[3],
        ))
        .unwrap()
        .y0)
        / (hs * hs);
    let fd_k2 = (try_solve_dbdp_ift(&make_knightian_ift(
        k_base[0],
        k_base[1],
        k_base[2],
        k_base[3] + hk,
    ))
    .unwrap()
    .y0 - 2.0 * y_mid
        + try_solve_dbdp_ift(&make_knightian_ift(
            k_base[0],
            k_base[1],
            k_base[2],
            k_base[3] - hk,
        ))
        .unwrap()
        .y0)
        / (hk * hk);
    assert!(
        rel_err(k_d2.y0.d2[0][0], fd_s2) < 5e-4,
        "Knightian eps=0 d2Y/dS0^2={} vs FD={fd_s2}",
        k_d2.y0.d2[0][0]
    );
    assert!(
        rel_err(k_d2.y0.d2[1][1], fd_k2) < 5e-4,
        "Knightian eps=0 d2Y/dkappa^2={} vs FD={fd_k2}",
        k_d2.y0.d2[1][1]
    );

    // (a2) d = 2 EndogenousImXva at smoothing_eps == 0.0 (unsmoothed ||z||_2 IM curvature):
    let make_xva_eps0 = |s0_0: f64, vol_0: f64, s_im: f64, lam_c: f64| NonlinearFbsdeIftSpec {
        spots: vec![s0_0, 99.0],
        drifts: vec![0.03, 0.03],
        dividends: vec![0.0, 0.0],
        vols: vec![vol_0, 0.25],
        corr: vec![vec![1.0, 0.3], vec![0.3, 1.0]],
        maturity: 0.5,
        driver: FbsdeDriverReal::EndogenousImXva {
            risk_free_rate: 0.03,
            funding_spread_pos: 0.015,
            funding_spread_neg: 0.005,
            counterparty_hazard: lam_c,
            counterparty_recovery: 0.4,
            own_hazard: 0.01,
            own_recovery: 0.4,
            collateral_ratio: 0.4,
            collateral_const: -20.0, // keeps e > 0 away from y-kink while testing exact ||z||_2 Hessian
            im_confidence: 0.99,
            mpor: 10.0 / 252.0,
            im_funding_spread: s_im,
            smoothing_eps: 0.0,
            convention: FbsdeXvaSignConvention::ValuationAdjustment,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketPut {
            strike: 100.0,
            weights: vec![0.5, 0.5],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_steps: 4,
        n_paths: 256,
        ridge_lambda: 1e-4,
        newton_tol: 1e-12,
        max_newton_iters: 30,
        svd_rel_tol: 1e-12,
        payoff_smoothing_eps: 0.5,
        obstacle_smoothing_eps: 0.0,
        antithetic: true,
        seed: 6161,
    };
    let x_base = [100.0, 0.22, 0.12, 0.025];
    let x_dual = try_solve_dbdp_ift(&NonlinearFbsdeIftSpec {
        spots: vec![Dual::<4>::variable(x_base[0], 0), Dual::from_f64(99.0)],
        drifts: vec![Dual::from_f64(0.03); 2],
        dividends: vec![Dual::from_f64(0.0); 2],
        vols: vec![Dual::variable(x_base[1], 1), Dual::from_f64(0.25)],
        corr: vec![
            vec![Dual::one(), Dual::from_f64(0.3)],
            vec![Dual::from_f64(0.3), Dual::one()],
        ],
        maturity: Dual::from_f64(0.5),
        driver: FbsdeDriverReal::EndogenousImXva {
            risk_free_rate: Dual::from_f64(0.03),
            funding_spread_pos: Dual::from_f64(0.015),
            funding_spread_neg: Dual::from_f64(0.005),
            counterparty_hazard: Dual::variable(x_base[3], 3),
            counterparty_recovery: Dual::from_f64(0.4),
            own_hazard: Dual::from_f64(0.01),
            own_recovery: Dual::from_f64(0.4),
            collateral_ratio: Dual::from_f64(0.4),
            collateral_const: Dual::from_f64(-20.0),
            im_confidence: 0.99,
            mpor: Dual::from_f64(10.0 / 252.0),
            im_funding_spread: Dual::variable(x_base[2], 2),
            smoothing_eps: 0.0,
            convention: FbsdeXvaSignConvention::ValuationAdjustment,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketPut {
            strike: 100.0,
            weights: vec![0.5, 0.5],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_steps: 4,
        n_paths: 256,
        ridge_lambda: 1e-4,
        newton_tol: 1e-12,
        max_newton_iters: 30,
        svd_rel_tol: 1e-12,
        payoff_smoothing_eps: 0.5,
        obstacle_smoothing_eps: 0.0,
        antithetic: true,
        seed: 6161,
    })
    .expect("EndogenousImXva eps=0 IFT Dual<4>");
    let x_hs = [1e-4, 1e-5, 1e-5, 1e-5];
    for idx in 0..4 {
        let (mut hi, mut lo) = (x_base, x_base);
        hi[idx] += x_hs[idx];
        lo[idx] -= x_hs[idx];
        let yh = try_solve_dbdp_ift(&make_xva_eps0(hi[0], hi[1], hi[2], hi[3]))
            .unwrap()
            .y0;
        let yl = try_solve_dbdp_ift(&make_xva_eps0(lo[0], lo[1], lo[2], lo[3]))
            .unwrap()
            .y0;
        let fd = (yh - yl) / (2.0 * x_hs[idx]);
        assert!(
            rel_err(x_dual.y0.d[idx], fd) < 1e-5,
            "EndogenousImXva eps=0 param {idx}: Dual={} vs FD={fd}",
            x_dual.y0.d[idx]
        );
    }

    // (a3) Reject non-constant correlation diagonal derivative lanes & unconverged IFT slices.
    let mut bad_diag = make_knightian_generic(
        Dual::from_f64(100.0),
        Dual::from_f64(0.22),
        Dual::from_f64(0.35),
        Dual::from_f64(0.30),
    );
    bad_diag.corr[0][0] = Dual::variable(1.0, 0);
    assert!(matches!(
        try_solve_dbdp_ift(&bad_diag),
        Err(NonlinearFbsdeError::InvalidInput(_))
    ));

    let mut unconverged = make_knightian_ift(100.0, 0.22, 0.35, 0.30);
    unconverged.max_newton_iters = 1;
    unconverged.newton_tol = 1e-15;
    assert!(matches!(
        try_solve_dbdp_ift(&unconverged),
        Err(NonlinearFbsdeError::ConvergenceFailure(_))
    ));
}

#[test]
fn test_tensor_train_frozen_policy_primal_and_simd8_vs_fd() {
    let prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(2, 100.0, 0.01, 0.03, 0.24, 0.35),
        driver: FbsdeDriverSpec::Bergman {
            lending_rate: 0.01,
            borrowing_rate: 0.07,
            ref_rate: 0.01,
            smoothing_eps: 0.05,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketCall {
            strike: 100.0,
            weights: vec![0.55, 0.45],
        },
        obstacle: FbsdeObstacleSpec::SinglyReflected {
            lower_payoff: FbsdePayoffKind::ArithmeticBasketCall {
                strike: 100.0,
                weights: vec![0.55, 0.45],
            },
            exercise_mask: None,
        },
        maturity: 0.5,
        n_steps: 6,
    };
    // domain_sigmas = 1.5 deliberately exercises [lower, upper] clamping and zero exterior gradient.
    let tt_policy = try_solve_dbdp(
        &prob,
        &DbdpConfig {
            basis: FbsdeBasisKind::ChebyshevTensorTrain {
                degree: 4,
                max_rank: 3,
                tolerance: 1e-5,
                domain_sigmas: 1.5,
            },
            n_paths: 1024,
            ridge_lambda: 1e-5,
            seed: 4242,
            ..DbdpConfig::default()
        },
    )
    .expect("DBDP TT 2D");
    assert!(tt_policy.slices.iter().all(|s| s.tensor_train.is_some()));

    for n_eval in [256usize, 19usize] {
        let cfg = FbsdeSimd8Config {
            n_eval_paths: n_eval,
            antithetic: true,
            seed: 8181,
            payoff_smoothing_eps: 0.05,
            obstacle_smoothing_eps: 0.25,
            implicit_euler_iters: 4,
        };
        let (primal_y0, primal_se) =
            try_eval_fbsde_frozen_policy_primal(&prob, &tt_policy, &cfg).expect("TT primal");
        let simd_rep =
            try_compute_fbsde_simd8_sensitivities(&prob, &tt_policy, &cfg).expect("TT SIMD8");
        assert!(
            (simd_rep.eval_y0 - primal_y0).abs() < 1e-11,
            "TT n_eval={n_eval}: SIMD8 eval_y0={} vs primal={primal_y0}",
            simd_rep.eval_y0
        );
        assert!(
            (simd_rep.eval_std_err - primal_se).abs() < 1e-11,
            "TT n_eval={n_eval}: SIMD8 se={} vs primal={primal_se}",
            simd_rep.eval_std_err
        );

        let fd = |mut ph: NonlinearFbsdeProblem, mut pl: NonlinearFbsdeProblem, h: f64| {
            let yh = try_eval_fbsde_frozen_policy_primal(&ph, &tt_policy, &cfg)
                .unwrap()
                .0;
            let yl = try_eval_fbsde_frozen_policy_primal(&pl, &tt_policy, &cfg)
                .unwrap()
                .0;
            let _ = (&mut ph, &mut pl);
            (yh - yl) / (2.0 * h)
        };
        // d_spots[0], d_vols[1], d_corr[0][1], d_r_b
        let (mut ph, mut pl) = (prob.clone(), prob.clone());
        if let ForwardSdeSpec::GbmLogNormal { spots, .. } = &mut ph.forward_sde {
            spots[0] += 1e-3;
        }
        if let ForwardSdeSpec::GbmLogNormal { spots, .. } = &mut pl.forward_sde {
            spots[0] -= 1e-3;
        }
        assert!(
            rel_err(simd_rep.d_spots[0], fd(ph, pl, 1e-3)) < 1e-4,
            "TT n_eval={n_eval}: d_spots[0] mismatch"
        );

        let (mut ph, mut pl) = (prob.clone(), prob.clone());
        if let ForwardSdeSpec::GbmLogNormal { vols, .. } = &mut ph.forward_sde {
            vols[1] += 1e-4;
        }
        if let ForwardSdeSpec::GbmLogNormal { vols, .. } = &mut pl.forward_sde {
            vols[1] -= 1e-4;
        }
        assert!(
            rel_err(simd_rep.d_vols[1], fd(ph, pl, 1e-4)) < 1e-4,
            "TT n_eval={n_eval}: d_vols[1] mismatch"
        );

        let (mut ph, mut pl) = (prob.clone(), prob.clone());
        if let ForwardSdeSpec::GbmLogNormal { corr, .. } = &mut ph.forward_sde {
            corr[0][1] += 1e-4;
            corr[1][0] += 1e-4;
        }
        if let ForwardSdeSpec::GbmLogNormal { corr, .. } = &mut pl.forward_sde {
            corr[0][1] -= 1e-4;
            corr[1][0] -= 1e-4;
        }
        assert!(
            rel_err(simd_rep.d_corr[0][1], fd(ph, pl, 1e-4)) < 1e-4,
            "TT n_eval={n_eval}: d_corr[0][1] mismatch"
        );

        if n_eval == 256 {
            // Stripping tensor_train falls back to unclamped Hermite basis and changes eval_y0.
            let mut raw_policy = tt_policy.clone();
            for s in &mut raw_policy.slices {
                s.tensor_train = None;
            }
            let (raw_y0, _) =
                try_eval_fbsde_frozen_policy_primal(&prob, &raw_policy, &cfg).expect("raw primal");
            assert!(
                (primal_y0 - raw_y0).abs() > 1e-4,
                "TT clamping must produce a distinct policy from unclamped Hermite ({primal_y0} vs {raw_y0})"
            );
        }
    }
}

#[test]
fn test_antithetic_se_and_implicit_euler_pole_guards() {
    // (c1) Exact antithetic SE on odd/even path counts:
    // 1D OU with zero drift, 1 step, linear payoff -> X_T^(2m) + X_T^(2m+1) == 0 identically!
    let ou_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::ou_equicorrelated(1, 0.0, 0.0, 0.0, 0.5, 0.0),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.0,
            kappa: 0.0,
            upper_expectation: true,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::LinearStateSum {
            constant: 10.0,
            weights: vec![1.0],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.0,
        n_steps: 1,
    };
    let mut ou_pol = try_solve_dbdp(
        &ou_prob,
        &DbdpConfig {
            n_paths: 64,
            seed: 12,
            ..DbdpConfig::default()
        },
    )
    .expect("OU 1-step policy");
    ou_pol.z0 = vec![0.0];

    let even_cfg = FbsdeSimd8Config {
        n_eval_paths: 64,
        antithetic: true,
        seed: 77,
        ..FbsdeSimd8Config::default()
    };
    let (m_even, se_even) =
        try_eval_fbsde_frozen_policy_primal(&ou_prob, &ou_pol, &even_cfg).expect("even primal");
    let simd_even =
        try_compute_fbsde_simd8_sensitivities(&ou_prob, &ou_pol, &even_cfg).expect("even simd8");
    assert!((m_even - 10.0).abs() < 1e-12);
    assert!(
        se_even < 1e-12,
        "Exact antithetic cancellation must yield ~0 pair SE, got {se_even}"
    );
    assert!((simd_even.eval_y0 - m_even).abs() < 1e-12);
    assert!((simd_even.eval_std_err - se_even).abs() < 1e-12);

    // At weak reversion the drift is still one when the target is very large.
    let mut weak = ou_prob.clone();
    weak.forward_sde = ForwardSdeSpec::ou_equicorrelated(1, 1.0, 1e-200, 1e200, 0.5, 0.);
    let (price, _) = try_eval_fbsde_frozen_policy_primal(&weak, &ou_pol, &even_cfg).unwrap();
    let simd = try_compute_fbsde_simd8_sensitivities(&weak, &ou_pol, &even_cfg).unwrap();
    assert!((price - 12.0).abs() < 1e-12);
    assert!((simd.eval_y0 - price).abs() < 1e-12);
    assert!((simd.d_spots[0] - 1.0).abs() < 1e-12);

    // Non-antithetic has strictly positive SE (~ 0.5 / sqrt(64) ~ 0.06).
    let no_anti_cfg = FbsdeSimd8Config {
        antithetic: false,
        ..even_cfg
    };
    let (_, se_no_anti) =
        try_eval_fbsde_frozen_policy_primal(&ou_prob, &ou_pol, &no_anti_cfg).expect("no-anti");
    assert!(se_no_anti > 0.02);

    // Odd path count (65 = 32 pairs + 1 unpaired singleton): SE must be strictly positive
    // and match exact AntitheticStats formula across primal and SIMD8!
    let odd_cfg = FbsdeSimd8Config {
        n_eval_paths: 65,
        antithetic: true,
        seed: 77,
        ..FbsdeSimd8Config::default()
    };
    let (m_odd, se_odd) =
        try_eval_fbsde_frozen_policy_primal(&ou_prob, &ou_pol, &odd_cfg).expect("odd primal");
    let simd_odd =
        try_compute_fbsde_simd8_sensitivities(&ou_prob, &ou_pol, &odd_cfg).expect("odd simd8");
    assert!(
        se_odd > 1e-4,
        "Odd unpaired antithetic draw must contribute nonzero SE, got {se_odd}"
    );
    assert!((simd_odd.eval_y0 - m_odd).abs() < 1e-12);
    assert!((simd_odd.eval_std_err - se_odd).abs() < 1e-12);

    // Verify exact AntitheticStats pair-mean behavior on a symmetric even payoff (Call + Put).
    // For X_T symmetric around 0 with zero mean, |X_T| has X(-w) == X(+w), so pair SE is sqrt(2) * naive SE.
    let mut ref_stats = AntitheticStats::new(true);
    let vals = [1.0, 1.0, 3.0, 3.0, 5.0, 5.0, 7.0, 7.0];
    for &v in &vals {
        ref_stats.push(v).unwrap();
    }
    let (_, ref_se) = ref_stats.finish().unwrap();
    assert!((ref_se - (20.0_f64 / 12.0).sqrt()).abs() < 1e-12);

    // (c2) Implicit-Euler pole guard: rate = -1 / dt -> 1 - df_dy * dt = 1 + rate * dt = 0.0.
    let base_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.02, 0.0, 0.2, 0.0),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.02,
            kappa: 0.0,
            upper_expectation: true,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::EuropeanCall {
            strike: 100.0,
            asset_index: 0,
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.0,
        n_steps: 4,
    };
    let base_pol = try_solve_dbdp(
        &base_prob,
        &DbdpConfig {
            n_paths: 64,
            seed: 9,
            ..DbdpConfig::default()
        },
    )
    .expect("base policy");
    let pole_prob = NonlinearFbsdeProblem {
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: -4.0, // dt = 0.25 => 1 - (-(-4.0))*0.25 = 0.0!
            kappa: 0.0,
            upper_expectation: true,
            smoothing_eps: 0.0,
        },
        ..base_prob.clone()
    };
    let pole_cfg = FbsdeSimd8Config {
        n_eval_paths: 16,
        ..FbsdeSimd8Config::default()
    };
    assert!(matches!(
        try_eval_fbsde_frozen_policy_primal(&pole_prob, &base_pol, &pole_cfg),
        Err(NonlinearFbsdeError::ConvergenceFailure(_))
    ));
    assert!(matches!(
        try_compute_fbsde_simd8_sensitivities(&pole_prob, &base_pol, &pole_cfg),
        Err(NonlinearFbsdeError::ConvergenceFailure(_))
    ));

    // BenderDenk scalar implicit Euler rejects unconverged exit when max_implicit_iters = 1.
    let stiff_bergman = NonlinearFbsdeProblem {
        driver: FbsdeDriverSpec::Bergman {
            lending_rate: 0.01,
            borrowing_rate: 0.50,
            ref_rate: 0.01,
            smoothing_eps: 0.05,
        },
        ..base_prob
    };
    assert!(matches!(
        try_solve_bender_denk(
            &stiff_bergman,
            &BenderDenkConfig {
                n_paths: 64,
                implicit_tol: 1e-14,
                max_implicit_iters: 1,
                ..BenderDenkConfig::default()
            }
        ),
        Err(NonlinearFbsdeError::ConvergenceFailure(_))
    ));
}

#[test]
fn test_obstacle_safety_outer_simd_tape_and_validation_contracts() {
    // (d1) DoublyReflected L > U rejected even at obstacle_smoothing_eps > 0 in SIMD8,
    // AND outer SimdTapeScope is preserved intact on both Ok and mid-loop Err.
    let good_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.01, 0.0, 0.22, 0.0),
        driver: FbsdeDriverSpec::Bergman {
            lending_rate: 0.01,
            borrowing_rate: 0.06,
            ref_rate: 0.01,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::EuropeanPut {
            strike: 100.0,
            asset_index: 0,
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 4,
    };
    let pol = try_solve_dbdp(
        &good_prob,
        &DbdpConfig {
            n_paths: 128,
            seed: 21,
            ..DbdpConfig::default()
        },
    )
    .expect("base policy");
    let bad_dynkin = NonlinearFbsdeProblem {
        obstacle: FbsdeObstacleSpec::DoublyReflected {
            lower_payoff: FbsdePayoffKind::PlusSpread {
                base: Box::new(FbsdePayoffKind::EuropeanPut {
                    strike: 100.0,
                    asset_index: 0,
                }),
                spread: 3.0,
            },
            upper_payoff: FbsdePayoffKind::EuropeanPut {
                strike: 100.0,
                asset_index: 0,
            },
            exercise_mask: None,
            cancel_mask: None,
        },
        ..good_prob.clone()
    };
    let smooth_obs_cfg = FbsdeSimd8Config {
        n_eval_paths: 16,
        obstacle_smoothing_eps: 0.25,
        ..FbsdeSimd8Config::default()
    };
    {
        let _outer = SimdTapeScope::guard();
        let ox = SimdTapeScope::input_splat(3.0);
        let oy = ox * ox * 2.0 + ox; // dy/dx = 4*3 + 1 = 13 per lane, sum = 104
        let len_before = SimdTapeScope::with_active(|t| t.len());

        // Ok run preserves outer tape.
        assert!(try_compute_fbsde_simd8_sensitivities(&good_prob, &pol, &smooth_obs_cfg).is_ok());
        assert_eq!(len_before, SimdTapeScope::with_active(|t| t.len()));

        // Mid-loop DoublyReflected L > U error at obstacle_smoothing_eps > 0 preserves outer tape.
        assert!(matches!(
            try_compute_fbsde_simd8_sensitivities(&bad_dynkin, &pol, &smooth_obs_cfg),
            Err(NonlinearFbsdeError::InvalidInput(_))
        ));
        assert_eq!(len_before, SimdTapeScope::with_active(|t| t.len()));

        let adj = SimdTapeScope::gradient_from(oy);
        assert!(
            (adj.gradient_sum(ox) - 104.0).abs() < 1e-12,
            "Outer SimdTapeScope gradient corrupted: {}",
            adj.gradient_sum(ox)
        );
    }

    // (d2) Obstacle OOB mask safety & NaN bound rejection.
    let masked_obs = FbsdeObstacleSpec::DoublyReflected {
        lower_payoff: FbsdePayoffKind::EuropeanPut {
            strike: 100.0,
            asset_index: 0,
        },
        upper_payoff: FbsdePayoffKind::PlusSpread {
            base: Box::new(FbsdePayoffKind::EuropeanPut {
                strike: 100.0,
                asset_index: 0,
            }),
            spread: 5.0,
        },
        exercise_mask: Some(vec![true, false]),
        cancel_mask: Some(vec![false, true]),
    };
    assert!(!masked_obs.can_exercise(5));
    assert!(!masked_obs.can_cancel(5));
    assert!(matches!(
        masked_obs.eval_bounds_f64(0, &[f64::NAN], 0.0),
        Err(NonlinearFbsdeError::NonFinite("obstacle bound"))
    ));

    // (d3) Exact u == 0.0 parity in smooth_pos_and_d1_simd8 vs f64 (Bergman at B_t == 0 selects r_l).
    let zero_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::ou_equicorrelated(1, 0.0, 0.0, 0.0, 0.2, 0.0),
        driver: FbsdeDriverSpec::Bergman {
            lending_rate: 0.01,
            borrowing_rate: 0.09,
            ref_rate: 0.01,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::LinearStateSum {
            constant: 0.0,
            weights: vec![0.0],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 1,
    };
    let mut zero_pol = try_solve_dbdp(
        &zero_prob,
        &DbdpConfig {
            n_paths: 32,
            ..DbdpConfig::default()
        },
    )
    .unwrap();
    zero_pol.z0 = vec![0.0];
    let z_rep = try_compute_fbsde_simd8_sensitivities(
        &zero_prob,
        &zero_pol,
        &FbsdeSimd8Config {
            n_eval_paths: 16,
            ..FbsdeSimd8Config::default()
        },
    )
    .expect("exact u==0 Bergman SIMD8");
    assert_eq!(z_rep.eval_y0, 0.0);
    assert_eq!(
        z_rep.d_r_b, 0.0,
        "At B_t == 0, smooth_pos_and_d1_simd8(0, 0) must select r_l, not r_b"
    );

    // (d4) DbdpSolution::validate_for_problem & sub-floor smoothing_eps & closed-form validation.
    let mut bad_pol = pol.clone();
    bad_pol.slices.pop();
    assert!(bad_pol.validate_for_problem(&good_prob).is_err());
    assert!(
        try_certify_fbsde_primal_dual(&good_prob, &bad_pol, &FbsdePrimalDualConfig::default())
            .is_err()
    );
    assert!(
        try_eval_fbsde_frozen_policy_primal(&good_prob, &bad_pol, &FbsdeSimd8Config::default())
            .is_err()
    );
    assert!(
        try_compute_fbsde_simd8_sensitivities(&good_prob, &bad_pol, &FbsdeSimd8Config::default())
            .is_err()
    );
    let mut bad_anc = pol.clone();
    bad_anc.anchor[0] = -1.0;
    assert!(bad_anc.validate_for_problem(&good_prob).is_err());
    assert!(
        try_certify_fbsde_primal_dual(
            &good_prob,
            &pol,
            &FbsdePrimalDualConfig {
                payoff_smoothing_eps: 1e-15,
                ..FbsdePrimalDualConfig::default()
            }
        )
        .is_err()
    );

    // Deterministic discounted Black-Scholes limit (vol == 0 and strike == 0).
    let (bs_zero_vol, d_zero_vol) =
        fbsde_black_scholes_call_put(100.0, 100.0, 0.05, 0.0, 0.0, 1.0, true);
    let expected_zv = 100.0 - 100.0 * (-0.05_f64).exp();
    assert!((bs_zero_vol - expected_zv).abs() < 1e-12 && (d_zero_vol - 1.0).abs() < 1e-12);
    let (bs_k0, d_k0) = fbsde_black_scholes_call_put(100.0, 0.0, 0.05, 0.02, 0.2, 1.0, true);
    let df_q = (-0.02_f64).exp();
    assert!((bs_k0 - 100.0 * df_q).abs() < 1e-12 && (d_k0 - df_q).abs() < 1e-12);
    let (kg_zero, kg_z) = knightian_geometric_basket_closed_form(
        &[100.0],
        &[0.05],
        &[0.0],
        &[0.2],
        &[vec![1.0]],
        1.0,
        0.05,
        0.1,
        true,
        0.5,
        &[0.0],
        true,
    )
    .expect("zero-weight geometric basket");
    assert!((kg_zero - 0.5 * (-0.05_f64).exp()).abs() < 1e-12 && kg_z == vec![0.0]);

    // Closed-form NaN / invalid domain checks.
    assert!(
        cole_hopf_affine_closed_form(
            &[0.02],
            &[0.0],
            &[-0.2],
            &[vec![1.0]],
            1.0,
            0.02,
            0.5,
            1.0,
            &[1.0]
        )
        .is_err()
    );
    assert!(
        cole_hopf_log_sum_exp_closed_form(
            &[0.02],
            &[0.0],
            &[0.2],
            &[vec![1.0]],
            1.0,
            0.5,
            &[0.0],
            &[vec![1.0]]
        )
        .is_err()
    );
    assert!(
        knightian_geometric_basket_closed_form(
            &[-100.0],
            &[0.02],
            &[0.0],
            &[0.2],
            &[vec![1.0]],
            1.0,
            0.02,
            0.1,
            true,
            100.0,
            &[1.0],
            true
        )
        .is_err()
    );
}

#[test]
fn test_simd8_xva_funding_cole_hopf_gamma_and_mixed_curvature_brackets() {
    // (e1) SIMD8 central FD checks for d_s_f_pos, d_s_f_neg (EndogenousImXva) & d_gamma (ColeHopf).
    let simd_cfg = FbsdeSimd8Config {
        n_eval_paths: 1024,
        antithetic: true,
        seed: 9191,
        payoff_smoothing_eps: 0.05,
        obstacle_smoothing_eps: 0.0,
        implicit_euler_iters: 4,
    };
    let prob_xva = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(2, 100.0, 0.03, 0.0, 0.22, 0.30),
        driver: FbsdeDriverSpec::EndogenousImXva {
            risk_free_rate: 0.03,
            funding_spread_pos: 0.020,
            funding_spread_neg: 0.008,
            counterparty_hazard: 0.020,
            counterparty_recovery: 0.4,
            own_hazard: 0.010,
            own_recovery: 0.4,
            collateral_ratio: 0.3,
            collateral_const: 2.5, // splits paths across e > 0 and e < 0 so both spreads are active
            im_confidence: 0.99,
            mpor: 10.0 / 252.0,
            im_funding_spread: 0.015,
            smoothing_eps: 0.05,
            convention: FbsdeXvaSignConvention::ValuationAdjustment,
        },
        terminal_payoff: FbsdePayoffKind::ArithmeticBasketPut {
            strike: 100.0,
            weights: vec![0.5, 0.5],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 8,
    };
    let pol_xva = try_solve_dbdp(
        &prob_xva,
        &DbdpConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_paths: 1024,
            seed: 505,
            ..DbdpConfig::default()
        },
    )
    .expect("XVA funding DBDP");
    let rep_xva =
        try_compute_fbsde_simd8_sensitivities(&prob_xva, &pol_xva, &simd_cfg).expect("XVA SIMD8");
    let h = 1e-4;
    for (name, aad, bump) in [
        (
            "s_f_pos",
            rep_xva.d_s_f_pos,
            (|p: &mut NonlinearFbsdeProblem, dh: f64| {
                if let FbsdeDriverSpec::EndogenousImXva {
                    funding_spread_pos, ..
                } = &mut p.driver
                {
                    *funding_spread_pos += dh;
                }
            }) as fn(&mut NonlinearFbsdeProblem, f64),
        ),
        (
            "s_f_neg",
            rep_xva.d_s_f_neg,
            (|p: &mut NonlinearFbsdeProblem, dh: f64| {
                if let FbsdeDriverSpec::EndogenousImXva {
                    funding_spread_neg, ..
                } = &mut p.driver
                {
                    *funding_spread_neg += dh;
                }
            }) as fn(&mut NonlinearFbsdeProblem, f64),
        ),
    ] {
        let (mut ph, mut pl) = (prob_xva.clone(), prob_xva.clone());
        bump(&mut ph, h);
        bump(&mut pl, -h);
        let fd = (try_eval_fbsde_frozen_policy_primal(&ph, &pol_xva, &simd_cfg)
            .unwrap()
            .0
            - try_eval_fbsde_frozen_policy_primal(&pl, &pol_xva, &simd_cfg)
                .unwrap()
                .0)
            / (2.0 * h);
        assert!(
            aad.abs() > 1e-3 && rel_err(aad, fd) < 1e-4,
            "SIMD8 {name}: AAD={aad} vs FD={fd}"
        );
    }

    // ColeHopfQuadratic d_gamma vs central FD.
    let prob_ch = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(2, 100.0, 0.03, 0.01, 0.22, 0.30),
        driver: FbsdeDriverSpec::ColeHopfQuadratic {
            rate: 0.03,
            gamma: 0.6,
        },
        terminal_payoff: FbsdePayoffKind::AffineLogSpot {
            constant: 1.5,
            weights: vec![0.4, 0.6],
            anchor_spots: vec![100.0, 100.0],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 8,
    };
    let pol_ch = try_solve_dbdp(
        &prob_ch,
        &DbdpConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_paths: 1024,
            seed: 606,
            ..DbdpConfig::default()
        },
    )
    .expect("ColeHopf DBDP");
    let rep_ch =
        try_compute_fbsde_simd8_sensitivities(&prob_ch, &pol_ch, &simd_cfg).expect("CH SIMD8");
    let (mut ph, mut pl) = (prob_ch.clone(), prob_ch.clone());
    if let FbsdeDriverSpec::ColeHopfQuadratic { gamma, .. } = &mut ph.driver {
        *gamma += h;
    }
    if let FbsdeDriverSpec::ColeHopfQuadratic { gamma, .. } = &mut pl.driver {
        *gamma -= h;
    }
    let fd_gamma = (try_eval_fbsde_frozen_policy_primal(&ph, &pol_ch, &simd_cfg)
        .unwrap()
        .0
        - try_eval_fbsde_frozen_policy_primal(&pl, &pol_ch, &simd_cfg)
            .unwrap()
            .0)
        / (2.0 * h);
    assert!(
        rep_ch.d_gamma > 0.0 && rel_err(rep_ch.d_gamma, fd_gamma) < 1e-4,
        "ColeHopf SIMD8 d_gamma={} vs FD={fd_gamma}",
        rep_ch.d_gamma
    );

    // (e2) Primal-dual brackets for ReplicationCost (Convex) and mixed-curvature (a_pos < a_neg).
    let call1 = FbsdePayoffKind::EuropeanCall {
        strike: 100.0,
        asset_index: 0,
    };
    let pd_cfg = FbsdePrimalDualConfig {
        n_eval_paths: 4096,
        antithetic: true,
        seed: 7373,
        payoff_smoothing_eps: 0.0,
    };
    let cases = [
        (
            "ReplicationCost-Convex",
            FbsdeDriverSpec::EndogenousImXva {
                risk_free_rate: 0.03,
                funding_spread_pos: 0.020,
                funding_spread_neg: 0.005,
                counterparty_hazard: 0.020,
                counterparty_recovery: 0.4,
                own_hazard: 0.010,
                own_recovery: 0.4,
                collateral_ratio: 0.5,
                collateral_const: 0.0,
                im_confidence: 0.99,
                mpor: 10.0 / 252.0,
                im_funding_spread: 0.015,
                smoothing_eps: 1e-4,
                convention: FbsdeXvaSignConvention::ReplicationCost,
            },
            FbsdeDriverCurvature::Convex,
        ),
        (
            "Mixed-ValuationAdjustment",
            FbsdeDriverSpec::EndogenousImXva {
                risk_free_rate: 0.03,
                funding_spread_pos: 0.005,
                funding_spread_neg: 0.025,
                counterparty_hazard: 0.005,
                counterparty_recovery: 0.4,
                own_hazard: 0.025,
                own_recovery: 0.4,
                collateral_ratio: 0.5,
                collateral_const: 0.0,
                im_confidence: 0.99,
                mpor: 10.0 / 252.0,
                im_funding_spread: 0.015,
                smoothing_eps: 1e-4,
                convention: FbsdeXvaSignConvention::ValuationAdjustment,
            },
            FbsdeDriverCurvature::MixedConvexYConcaveZ,
        ),
        (
            "Mixed-ReplicationCost",
            FbsdeDriverSpec::EndogenousImXva {
                risk_free_rate: 0.03,
                funding_spread_pos: 0.005,
                funding_spread_neg: 0.025,
                counterparty_hazard: 0.005,
                counterparty_recovery: 0.4,
                own_hazard: 0.025,
                own_recovery: 0.4,
                collateral_ratio: 0.5,
                collateral_const: 0.0,
                im_confidence: 0.99,
                mpor: 10.0 / 252.0,
                im_funding_spread: 0.015,
                smoothing_eps: 1e-4,
                convention: FbsdeXvaSignConvention::ReplicationCost,
            },
            FbsdeDriverCurvature::MixedConcaveYConvexZ,
        ),
    ];
    for (label, driver, exp_curv) in cases {
        let prob = NonlinearFbsdeProblem {
            forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.03, 0.05, 0.25, 0.0),
            driver,
            terminal_payoff: call1.clone(),
            obstacle: FbsdeObstacleSpec::SinglyReflected {
                lower_payoff: call1.clone(),
                exercise_mask: None,
            },
            maturity: 0.5,
            n_steps: 10,
        };
        let sol = try_solve_dbdp(
            &prob,
            &DbdpConfig {
                basis: FbsdeBasisKind::HermitePolynomial { degree: 4 },
                n_paths: 4096,
                seed: 818,
                ..DbdpConfig::default()
            },
        )
        .expect(label);
        let rep = try_certify_fbsde_primal_dual(&prob, &sol, &pd_cfg).expect(label);
        assert_eq!(rep.curvature, exp_curv, "{label}: unexpected curvature");
        let slack = 3.5 * (rep.lower_bound_std_err + rep.upper_bound_std_err) + 0.06;
        assert!(
            rep.y0_lower_bound <= rep.y0_dbdp + slack && rep.y0_dbdp <= rep.y0_upper_bound + slack,
            "{label}: bracket violated: lo={:.4} (se={:.4}), dbdp={:.4}, up={:.4} (se={:.4})",
            rep.y0_lower_bound,
            rep.lower_bound_std_err,
            rep.y0_dbdp,
            rep.y0_upper_bound,
            rep.upper_bound_std_err
        );
        assert!(
            rep.y0_lower_bound <= rep.y0_upper_bound,
            "{label}: lo > up ({} > {})",
            rep.y0_lower_bound,
            rep.y0_upper_bound
        );
        assert!(
            rep.relative_gap < 0.12,
            "{label}: duality gap too wide: {:.4}",
            rep.relative_gap
        );
    }

    // Overflow and negative-upper-obstacle edge cases:
    // (a) Huge-scale payoff overflowing obj to +inf must return NonFinite rather than fake convergence.
    let huge_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.10, 0.0, 0.2, 0.0),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.10,
            kappa: 0.0,
            upper_expectation: true,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::LinearStateSum {
            constant: 1e160,
            weights: vec![0.0],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.0,
        n_steps: 2,
    };
    assert!(matches!(
        try_solve_dbdp(
            &huge_prob,
            &DbdpConfig {
                basis: FbsdeBasisKind::HermitePolynomial { degree: 1 },
                n_paths: 64,
                seed: 911,
                ..DbdpConfig::default()
            }
        ),
        Err(NonlinearFbsdeError::NonFinite(_))
    ));

    // (b) DoublyReflected with negative upper obstacle must still reflect at L_1 = 0 (not Y_0 = -10).
    let neg_upper_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 90.0, 0.0, 0.0, 0.01, 0.0),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.0,
            kappa: 0.0,
            upper_expectation: true,
            smoothing_eps: 0.0,
        },
        terminal_payoff: FbsdePayoffKind::EuropeanCall {
            strike: 100.0,
            asset_index: 0,
        },
        obstacle: FbsdeObstacleSpec::DoublyReflected {
            lower_payoff: FbsdePayoffKind::EuropeanCall {
                strike: 100.0,
                asset_index: 0,
            },
            upper_payoff: FbsdePayoffKind::LinearStateSum {
                constant: -10.0,
                weights: vec![0.0],
            },
            exercise_mask: Some(vec![false, true, false]),
            cancel_mask: Some(vec![false, false, true]),
        },
        maturity: 0.5,
        n_steps: 3,
    };
    let neg_upper_sol = try_solve_dbdp(
        &neg_upper_prob,
        &DbdpConfig {
            basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
            n_paths: 512,
            seed: 912,
            ..DbdpConfig::default()
        },
    )
    .expect("neg-upper Dynkin solve");
    assert!(
        neg_upper_sol.y0 >= -1e-6,
        "negative upper obstacle suppressed L_1=0 reflection: y0={}",
        neg_upper_sol.y0
    );

    // (c) fbsde_black_scholes_call_put propagates NaN on maturity <= 0 and vol <= 0.
    assert!(
        fbsde_black_scholes_call_put(f64::NAN, 100.0, 0.03, 0.0, 0.2, 0.0, true)
            .0
            .is_nan()
    );
    assert!(
        fbsde_black_scholes_call_put(100.0, f64::NAN, 0.03, 0.0, 0.0, 1.0, true)
            .0
            .is_nan()
    );
}

#[test]
fn test_correlation_unit_diagonal_symmetry_validation_and_tape_rollback() {
    let invalid_corrs = [
        // Non-unit diagonal SPD covariance matrix (would silently diverge vs SIMD8 unit diagonal):
        vec![vec![4.0, 0.0], vec![0.0, 4.0]],
        vec![vec![4.0, 1.5], vec![1.5, 4.0]],
        // Slightly off-unit diagonal beyond 1e-12:
        vec![vec![1.0 + 1e-9, 0.2], vec![0.2, 1.0]],
        // Asymmetric beyond 1e-10:
        vec![vec![1.0, 0.3], vec![0.3 + 1e-8, 1.0]],
        // Non-square row:
        vec![vec![1.0, 0.2], vec![0.2]],
        // Non-finite entry:
        vec![vec![1.0, f64::NAN], vec![f64::NAN, 1.0]],
    ];

    let valid_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(2, 100.0, 0.03, 0.01, 0.2, 0.3),
        driver: FbsdeDriverSpec::ColeHopfQuadratic {
            rate: 0.03,
            gamma: 0.1,
        },
        terminal_payoff: FbsdePayoffKind::AffineLogSpot {
            constant: 0.0,
            weights: vec![0.5, 0.5],
            anchor_spots: vec![100.0, 100.0],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 0.5,
        n_steps: 3,
    };
    let valid_pol = try_solve_dbdp(
        &valid_prob,
        &DbdpConfig {
            n_paths: 64,
            seed: 77,
            ..DbdpConfig::default()
        },
    )
    .expect("valid reference DBDP solve");

    for bad_corr in &invalid_corrs {
        let bad_sde = ForwardSdeSpec::GbmLogNormal {
            spots: vec![100.0, 100.0],
            drifts: vec![0.03, 0.03],
            dividends: vec![0.01, 0.01],
            vols: vec![0.2, 0.2],
            corr: bad_corr.clone(),
        };
        assert!(
            matches!(
                bad_sde.validate_and_factor(),
                Err(NonlinearFbsdeError::InvalidInput(_))
            ),
            "expected InvalidInput from validate_and_factor for corr={bad_corr:?}"
        );

        let bad_prob = NonlinearFbsdeProblem {
            forward_sde: bad_sde,
            ..valid_prob.clone()
        };
        assert!(matches!(
            try_solve_dbdp(
                &bad_prob,
                &DbdpConfig {
                    n_paths: 64,
                    ..DbdpConfig::default()
                }
            ),
            Err(NonlinearFbsdeError::InvalidInput(_))
        ));

        assert!(matches!(
            try_eval_fbsde_frozen_policy_primal(
                &bad_prob,
                &valid_pol,
                &FbsdeSimd8Config {
                    n_eval_paths: 16,
                    ..FbsdeSimd8Config::default()
                }
            ),
            Err(NonlinearFbsdeError::InvalidInput(_))
        ));

        // Verify SimdTapeScope rollback on invalid correlation in SIMD8 sensitivities.
        {
            let _guard = SimdTapeScope::guard();
            let _sentinel = SimdTapeScope::input_splat(1.0);
            let before = SimdTapeScope::with_active(|t| t.len());
            assert!(matches!(
                try_compute_fbsde_simd8_sensitivities(
                    &bad_prob,
                    &valid_pol,
                    &FbsdeSimd8Config {
                        n_eval_paths: 16,
                        ..FbsdeSimd8Config::default()
                    }
                ),
                Err(NonlinearFbsdeError::InvalidInput(_))
            ));
            let after = SimdTapeScope::with_active(|t| t.len());
            assert_eq!(before, after, "SimdTapeScope leaked ops on invalid corr");
        }

        // Verify all three closed-form benchmarks reject invalid correlations with InvalidInput.
        assert!(matches!(
            cole_hopf_affine_closed_form(
                &[0.03, 0.03],
                &[0.01, 0.01],
                &[0.2, 0.2],
                bad_corr,
                0.5,
                0.03,
                0.1,
                0.0,
                &[0.5, 0.5],
            ),
            Err(NonlinearFbsdeError::InvalidInput(_))
        ));
        assert!(matches!(
            cole_hopf_log_sum_exp_closed_form(
                &[0.03, 0.03],
                &[0.01, 0.01],
                &[0.2, 0.2],
                bad_corr,
                0.5,
                0.5,
                &[0.6, 0.4],
                &[vec![0.5, 0.2], vec![0.1, 0.4]],
            ),
            Err(NonlinearFbsdeError::InvalidInput(_))
        ));
        assert!(matches!(
            knightian_geometric_basket_closed_form(
                &[100.0, 100.0],
                &[0.03, 0.03],
                &[0.01, 0.01],
                &[0.2, 0.2],
                bad_corr,
                0.5,
                0.03,
                0.15,
                true,
                100.0,
                &[0.5, 0.5],
                true,
            ),
            Err(NonlinearFbsdeError::InvalidInput(_))
        ));
    }

    // Verify TapeScope rollback in try_solve_dbdp_ift on non-unit diagonal & asymmetric correlations.
    {
        let _guard = TapeScope::guard();
        let x = TapeScope::with_active(|t| t.input(100.0));
        let before = TapeScope::with_active(|t| t.len());
        let mut bad_ift = make_ift_spec_bergman::<TapeVar>(
            x,
            TapeVar::from_f64(100.0),
            TapeVar::from_f64(0.2),
            TapeVar::from_f64(0.3),
            TapeVar::from_f64(0.01),
            TapeVar::from_f64(0.05),
            false,
        );
        bad_ift.corr = vec![
            vec![TapeVar::from_f64(4.0), TapeVar::from_f64(0.0)],
            vec![TapeVar::from_f64(0.0), TapeVar::from_f64(4.0)],
        ];
        assert!(matches!(
            try_solve_dbdp_ift(&bad_ift),
            Err(NonlinearFbsdeError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);

        bad_ift.corr = vec![
            vec![TapeVar::from_f64(1.0), TapeVar::from_f64(0.2)],
            vec![TapeVar::from_f64(0.25), TapeVar::from_f64(1.0)],
        ];
        assert!(matches!(
            try_solve_dbdp_ift(&bad_ift),
            Err(NonlinearFbsdeError::InvalidInput(_))
        ));
        assert_eq!(TapeScope::with_active(|t| t.len()), before);
    }
}

#[test]
fn test_try_solve_dbdp_rejects_unconverged_smooth_c2_driver() {
    // ColeHopfQuadratic (globally C^infinity) and smoothed Bergman (smoothing_eps > 0) are smooth C^2.
    let ch_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(2, 100.0, 0.03, 0.01, 0.25, 0.4),
        driver: FbsdeDriverSpec::ColeHopfQuadratic {
            rate: 0.02,
            gamma: 1.5,
        },
        terminal_payoff: FbsdePayoffKind::LogSumExpLogSpot {
            gamma: 1.5,
            weights: vec![0.6, 0.4],
            loadings: vec![vec![0.4, 0.1], vec![0.1, 0.5]],
            anchor_spots: vec![100.0, 100.0],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.0,
        n_steps: 4,
    };
    assert!(ch_prob.driver.is_smooth_c2());

    // With max_newton_iters: 1, nonlinear quadratic-Z stationarity cannot converge to 1e-13.
    let starved_cfg = DbdpConfig {
        basis: FbsdeBasisKind::HermitePolynomial { degree: 2 },
        n_paths: 256,
        max_newton_iters: 1,
        newton_tol: 1e-13,
        seed: 101,
        ..DbdpConfig::default()
    };
    assert!(matches!(
        try_solve_dbdp(&ch_prob, &starved_cfg),
        Err(NonlinearFbsdeError::ConvergenceFailure(_))
    ));

    // With normal Newton iteration budget, the exact same smooth-C^2 problem converges cleanly.
    let ok_cfg = DbdpConfig {
        max_newton_iters: 25,
        ..starved_cfg
    };
    let sol = try_solve_dbdp(&ch_prob, &ok_cfg).expect("smooth C^2 Cole-Hopf should converge");
    assert!(sol.max_stationarity_residual < 1e-10);

    // Also verify smooth-C^2 classification for smoothed Bergman vs nonsmooth Bergman.
    let smooth_bergman = FbsdeDriverSpec::Bergman {
        lending_rate: 0.01,
        borrowing_rate: 0.08,
        ref_rate: 0.01,
        smoothing_eps: 1e-3,
    };
    let nonsmooth_bergman = FbsdeDriverSpec::Bergman {
        lending_rate: 0.01,
        borrowing_rate: 0.08,
        ref_rate: 0.01,
        smoothing_eps: 0.0,
    };
    let linear_bergman = FbsdeDriverSpec::Bergman {
        lending_rate: 0.03,
        borrowing_rate: 0.03,
        ref_rate: 0.03,
        smoothing_eps: 0.0,
    };
    assert!(smooth_bergman.is_smooth_c2());
    assert!(!nonsmooth_bergman.is_smooth_c2());
    assert!(linear_bergman.is_smooth_c2());
    // Out-of-domain or non-finite parameters must never panic or report smooth C^2.
    assert!(
        !FbsdeDriverSpec::<f64>::Bergman {
            lending_rate: 0.01,
            borrowing_rate: 0.05,
            ref_rate: 0.01,
            smoothing_eps: f64::INFINITY,
        }
        .is_smooth_c2()
    );
    assert!(
        !FbsdeDriverSpec::<f64>::EndogenousImXva {
            risk_free_rate: 0.02,
            funding_spread_pos: 0.01,
            funding_spread_neg: 0.01,
            counterparty_hazard: 0.02,
            counterparty_recovery: 0.4,
            own_hazard: 0.02,
            own_recovery: 0.4,
            collateral_ratio: 0.5,
            collateral_const: 0.0,
            im_confidence: 1.0,
            mpor: 0.0,
            im_funding_spread: 0.0,
            smoothing_eps: 0.0,
            convention: FbsdeXvaSignConvention::ValuationAdjustment,
        }
        .is_smooth_c2()
    );
    assert!(
        !FbsdeDriverSpec::<f64>::EndogenousImXva {
            risk_free_rate: 0.02,
            funding_spread_pos: 0.01,
            funding_spread_neg: 0.01,
            counterparty_hazard: 0.02,
            counterparty_recovery: 0.4,
            own_hazard: 0.02,
            own_recovery: 0.4,
            collateral_ratio: 0.5,
            collateral_const: 0.0,
            im_confidence: 0.99,
            mpor: -0.04,
            im_funding_spread: 0.01,
            smoothing_eps: 1e-4,
            convention: FbsdeXvaSignConvention::ValuationAdjustment,
        }
        .is_smooth_c2()
    );

    let bergman_prob = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 100.0, 0.02, 0.0, 0.25, 0.0),
        driver: smooth_bergman,
        terminal_payoff: FbsdePayoffKind::EuropeanPut {
            strike: 105.0,
            asset_index: 0,
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.0,
        n_steps: 4,
    };
    assert!(matches!(
        try_solve_dbdp(&bergman_prob, &starved_cfg),
        Err(NonlinearFbsdeError::ConvergenceFailure(_))
    ));
    let sol_b = try_solve_dbdp(&bergman_prob, &ok_cfg).expect("smoothed Bergman should converge");
    assert!(sol_b.max_stationarity_residual < 1e-10);
}

#[test]
fn polynomial_slices_use_each_total_degree_term_once() {
    let problem = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::ou_equicorrelated(2, 0., 0., 0., 0.3, 0.),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.,
            kappa: 0.,
            upper_expectation: true,
            smoothing_eps: 0.,
        },
        terminal_payoff: FbsdePayoffKind::LinearStateSum {
            constant: 2.,
            weights: vec![1., -1.],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.,
        n_steps: 2,
    };
    for basis in [
        FbsdeBasisKind::HermitePolynomial { degree: 2 },
        FbsdeBasisKind::ChebyshevPolynomial {
            degree: 2,
            clip_sigma: 3.,
        },
    ] {
        let fit = try_solve_dbdp(
            &problem,
            &DbdpConfig {
                basis,
                n_paths: 64,
                ..Default::default()
            },
        )
        .unwrap();
        // 1, x, y, x², xy, y²
        assert_eq!(fit.slices[0].theta.len(), 6);
        assert!(fit.eval_slice_u_and_z(1, &[1.]).is_err());
        assert!(fit.eval_slice_u_and_z(0, &[1., f64::NAN]).is_err());
        assert!(fit.slices[0].eval_u_and_z(&[1., 1.], &[vec![1.]]).is_err());
        let mut bad = fit.clone();
        bad.slices[0].theta.pop();
        assert!(bad.eval_slice_u_and_z(1, &[1., 1.]).is_err());
        bad = fit;
        bad.times[1] = 0.9;
        assert!(bad.validate_for_problem(&problem).is_err());
    }
}

#[test]
fn linear_primal_dual_values_use_the_same_implicit_discount_on_both_sides() {
    let mut problem = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::ou_equicorrelated(1, 0., 0., 0., 0.3, 0.),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.,
            kappa: 0.,
            upper_expectation: true,
            smoothing_eps: 0.,
        },
        terminal_payoff: FbsdePayoffKind::LinearStateSum {
            constant: 10.,
            weights: vec![0.],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.,
        n_steps: 1,
    };
    // A suboptimal initial mark yields the same exact bound for a deterministic claim.
    let mut policy = try_solve_dbdp(
        &problem,
        &DbdpConfig {
            n_paths: 16,
            ..Default::default()
        },
    )
    .unwrap();
    policy.y0 = 0.;
    policy.continuation_y0 = 0.;
    policy.z0.fill(0.);
    let cfg = FbsdePrimalDualConfig {
        n_eval_paths: 8,
        ..Default::default()
    };
    for (upper_expectation, mark) in [(true, 0.), (false, 0.), (true, 1e18), (false, -1e18)] {
        policy.y0 = mark;
        for rate in [0.5, -0.75, -1.] {
            problem.driver = FbsdeDriverSpec::KnightianAmbiguity {
                rate,
                kappa: 0.,
                upper_expectation,
                smoothing_eps: 0.,
            };
            let report = try_certify_fbsde_primal_dual(&problem, &policy, &cfg);
            if rate == -1. {
                assert!(matches!(
                    report,
                    Err(NonlinearFbsdeError::ConvergenceFailure(_))
                ));
            } else {
                let report = report.unwrap();
                let expected = 10. / (1. + rate);
                assert!(
                    (report.y0_lower_bound - expected).abs() < 1e-12,
                    "{report:?}"
                );
                assert!(
                    (report.y0_upper_bound - expected).abs() < 1e-12,
                    "{report:?}"
                );
                assert_eq!(report.lower_bound_std_err, 0.);
                assert_eq!(report.upper_bound_std_err, 0.);
            }
        }
    }
}

#[test]
fn fbsde_dimensions_and_overflow_fail_before_invalid_paths_are_exposed() {
    let basis = FbsdeBasisKind::CosineRandomFourier {
        num_features: usize::MAX,
        length_scale: None,
        seed: 1,
    };
    assert!(basis.validate(2).is_err());
    let sde = ForwardSdeSpec::gbm_equicorrelated(1, 10., 0., 0., 0.1, 0.);
    assert!(simulate_fbsde_paths(&sde, 1., usize::MAX, 2, false, 1).is_err());
    assert!(simulate_fbsde_paths(&sde, 1., 2, usize::MAX, false, 1).is_err());
    assert!(simulate_fbsde_paths(&sde, f64::from_bits(2), 3, 4, true, 1).is_err());
    let sde = ForwardSdeSpec::gbm_equicorrelated(1, 10., 1e4, 0., 0.1, 0.);
    assert!(simulate_fbsde_paths(&sde, 1., 2, 2, false, 1).is_err());
}

#[test]
fn obstacle_bounds_reject_invalid_public_inputs_and_crossings_in_small_units() {
    let active = |lower_payoff| FbsdeObstacleSpec::SinglyReflected {
        lower_payoff,
        exercise_mask: None,
    };
    let max = active(FbsdePayoffKind::MaxCall { strike: 1. });
    assert!(max.eval_bounds_f64(0, &[], 0.).is_err());
    assert!(max.eval_bounds_f64(0, &[1.], -1.).is_err());
    let basket = active(FbsdePayoffKind::ArithmeticBasketCall {
        strike: 1.,
        weights: vec![1., 2.],
    });
    assert!(basket.eval_bounds_f64(0, &[1.], 0.).is_err());
    let put = active(FbsdePayoffKind::EuropeanPut {
        strike: 1.,
        asset_index: 1,
    });
    assert!(put.eval_bounds_f64(0, &[1.], 0.).is_err());
    let payoff = |constant| FbsdePayoffKind::LinearStateSum {
        constant,
        weights: vec![0.],
    };
    let walls = FbsdeObstacleSpec::DoublyReflected {
        lower_payoff: payoff(2e-10),
        upper_payoff: payoff(1e-10),
        exercise_mask: None,
        cancel_mask: None,
    };
    assert!(walls.eval_bounds_f64(0, &[1.], 0.).is_err());
}

#[test]
fn fbsde_checked_pricers_reject_nonfinite_forward_states_and_negative_discounts() {
    let mut p = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 1., 0., 0., 0.3, 0.),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.02,
            kappa: 0.,
            upper_expectation: true,
            smoothing_eps: 0.,
        },
        terminal_payoff: FbsdePayoffKind::EuropeanPut {
            strike: 1.,
            asset_index: 0,
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.,
        n_steps: 2,
    };
    let mut policy = try_solve_dbdp(
        &p,
        &DbdpConfig {
            n_paths: 32,
            ..Default::default()
        },
    )
    .unwrap();
    let c = FbsdePrimalDualConfig {
        n_eval_paths: 16,
        ..Default::default()
    };
    let sc = FbsdeSimd8Config {
        n_eval_paths: 16,
        ..Default::default()
    };
    let reject = |p: &NonlinearFbsdeProblem| {
        assert!(try_certify_fbsde_primal_dual(p, &policy, &c).is_err());
        assert!(try_eval_fbsde_frozen_policy_primal(p, &policy, &sc).is_err());
        assert!(try_compute_fbsde_simd8_sensitivities(p, &policy, &sc).is_err());
    };
    for drift in [1000., -1000.] {
        p.forward_sde = ForwardSdeSpec::gbm_equicorrelated(1, 1., drift, 0., 0.3, 0.);
        reject(&p);
    }
    p.forward_sde = ForwardSdeSpec::gbm_equicorrelated(1, 1., 0., 0., 0.3, 0.);
    let mut invalid = p.clone();
    invalid.driver = FbsdeDriverSpec::Bergman {
        lending_rate: -3.,
        borrowing_rate: -3.,
        ref_rate: -3.,
        smoothing_eps: 0.,
    };
    reject(&invalid);
    policy.max_stationarity_residual = f64::NAN;
    assert!(policy.validate_for_problem(&p).is_err());
    policy.max_stationarity_residual = 0.;
    policy.slices[0].stationarity_residual = f64::NAN;
    assert!(policy.validate_for_problem(&p).is_err());
    policy.slices[0].stationarity_residual = 0.;
    policy.sigma0[0][0] = 0.;
    assert!(policy.validate_for_problem(&p).is_err());
}

#[test]
fn primal_dual_errors_include_uncertainty_of_the_hedging_dispersion() {
    let mut p = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::ou_equicorrelated(1, 0., 0., 0., 0.3, 0.),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.02,
            kappa: 0.4,
            upper_expectation: true,
            smoothing_eps: 0.,
        },
        terminal_payoff: FbsdePayoffKind::LinearStateSum {
            constant: 0.,
            weights: vec![1.],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.,
        n_steps: 1,
    };
    let mut policy = try_solve_dbdp(
        &p,
        &DbdpConfig {
            n_paths: 32,
            ..Default::default()
        },
    )
    .unwrap();
    policy.y0 = 0.;
    policy.continuation_y0 = 0.;
    policy.z0.fill(0.);
    let cfg = FbsdePrimalDualConfig {
        n_eval_paths: 16,
        seed: 42,
        ..Default::default()
    };
    // Every pair has zero mean residual. Only the squared shock is random.
    let paths = simulate_fbsde_paths(
        &p.forward_sde,
        1.,
        1,
        16,
        true,
        cfg.seed ^ 0x5555_6666_7777_8888,
    )
    .unwrap();
    let squared: Vec<_> = paths.states[1]
        .iter()
        .step_by(2)
        .map(|s| (s[0] / 1.02).powi(2))
        .collect();
    let mean_sq = squared.iter().sum::<f64>() / 8.;
    let se_sq = (squared.iter().map(|x| (x - mean_sq).powi(2)).sum::<f64>() / (7. * 8.)).sqrt();
    let correction = (0.16_f64.exp_m1() * mean_sq * 16. / 15.).sqrt();
    let expected_error = correction * se_sq / (2. * mean_sq);
    for upper in [true, false] {
        p.driver = FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.02,
            kappa: 0.4,
            upper_expectation: upper,
            smoothing_eps: 0.,
        };
        let report = try_certify_fbsde_primal_dual(&p, &policy, &cfg).unwrap();
        let (actual, error) = if upper {
            (report.y0_upper_bound, report.upper_bound_std_err)
        } else {
            (-report.y0_lower_bound, report.lower_bound_std_err)
        };
        assert!((actual - correction).abs() < 1e-14);
        assert!((error - expected_error).abs() < 1e-14);
    }
}

#[test]
fn primal_dual_paths_follow_the_requested_market_after_a_volatility_change() {
    let mut problem = NonlinearFbsdeProblem {
        forward_sde: ForwardSdeSpec::ou_equicorrelated(1, 0., 0., 0., 0.3, 0.),
        driver: FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.,
            kappa: 0.,
            upper_expectation: true,
            smoothing_eps: 0.,
        },
        terminal_payoff: FbsdePayoffKind::LinearStateSum {
            constant: 0.,
            weights: vec![1.],
        },
        obstacle: FbsdeObstacleSpec::Unreflected,
        maturity: 1.,
        n_steps: 1,
    };
    let mut policy = try_solve_dbdp(
        &problem,
        &DbdpConfig {
            n_paths: 16,
            ..Default::default()
        },
    )
    .unwrap();
    policy.y0 = 0.;
    policy.continuation_y0 = 0.;
    policy.z0.fill(0.);
    let cfg = FbsdePrimalDualConfig {
        n_eval_paths: 16,
        antithetic: false,
        ..Default::default()
    };
    let base = try_certify_fbsde_primal_dual(&problem, &policy, &cfg).unwrap();
    problem.forward_sde = ForwardSdeSpec::ou_equicorrelated(1, 0., 0., 0., 0.6, 0.);
    let bumped = try_certify_fbsde_primal_dual(&problem, &policy, &cfg).unwrap();
    for (small, large) in [
        (base.y0_lower_bound, bumped.y0_lower_bound),
        (base.y0_upper_bound, bumped.y0_upper_bound),
        (base.lower_bound_std_err, bumped.lower_bound_std_err),
        (base.upper_bound_std_err, bumped.upper_bound_std_err),
    ] {
        assert!(
            small != 0. && (large - 2. * small).abs() < 1e-14,
            "{small} -> {large}"
        );
    }
    // A unit state hedge has exposure sigma in each market.
    policy.z0[0] = 0.3;
    let hedged = try_certify_fbsde_primal_dual(&problem, &policy, &cfg).unwrap();
    assert!(hedged.y0_lower_bound.abs() < 1e-14 && hedged.y0_upper_bound.abs() < 1e-14);
    assert!(hedged.lower_bound_std_err < 1e-14 && hedged.upper_bound_std_err < 1e-14);
    let cfg = FbsdeSimd8Config {
        n_eval_paths: 16,
        ..Default::default()
    };
    let aad = try_compute_fbsde_simd8_sensitivities(&problem, &policy, &cfg).unwrap();
    assert!(aad.malliavin_ito_z0_l2_diff < 1e-14);
    problem.terminal_payoff = FbsdePayoffKind::LinearStateSum {
        constant: 0.,
        weights: vec![1e160],
    };
    let scaled = try_compute_fbsde_simd8_sensitivities(&problem, &policy, &cfg).unwrap();
    assert!((scaled.malliavin_ito_z0_l2_diff / 1e160 - 0.6).abs() < 1e-14);
}

#[test]
fn bergman_smoothed_gradient_and_dual_keep_both_tails() {
    let c = Dual2::<1>::from_value;
    let d = FbsdeDriverSpec::Bergman {
        lending_rate: c(0.),
        borrowing_rate: c(1.),
        ref_rate: c(0.),
        smoothing_eps: 1e-8,
    };
    for u in [-100_f64, 0., 100.] {
        let r = u.hypot(1e-8);
        let x = Dual2::variable(u, 0);
        let mut grad = [c(0.)];
        let (price, dy) = d.eval_val_and_grad_real(c(0.), &[x], &[c(1.)], &mut grad);
        let dual = d.to_primal().fenchel_dual_point(0., &[u], &[1.]);
        let gap = 0.5e-8 * (1e-8 / r);
        assert!((grad[0].val / price.d1[0] - 1.).abs() < 1e-14);
        assert!((grad[0].d1[0] / (gap / r / r) - 1.).abs() < 1e-14);
        assert!((price.d2[0][0] / (gap / r / r) - 1.).abs() < 1e-14);
        assert_eq!(dy.val, -grad[0].val);
        assert_eq!(dual.beta, grad[0].val);
        assert_eq!(dual.gamma[0], -grad[0].val);
        assert!((dual.conjugate_value / gap + 1.).abs() < 1e-14);
    }
}

#[test]
fn knightian_values_gradients_and_duals_keep_exposure_units() {
    for (x, eps) in [
        (1e180_f64, 0.),
        (1e-200, 0.),
        (1e-6, 1.),
        (1., 1e180),
        (1., 1e-8),
    ] {
        let d = FbsdeDriverSpec::KnightianAmbiguity {
            rate: 0.,
            kappa: 1.,
            upper_expectation: true,
            smoothing_eps: eps,
        };
        let mut grad = [0.];
        let (value, _) = d.eval_val_and_grad_f64(0., &[x], &[1.], &mut grad);
        let dual = d.fenchel_dual_point(0., &[x], &[1.]);
        let r = x.hypot(eps);
        let expected = x * (x / r) / (1. + eps / r);
        assert!((value / expected - 1.).abs() < 1e-14);
        assert!((grad[0] / (x / r) - 1.).abs() < 1e-14);
        assert_eq!(dual.gamma[0], -grad[0]);
        if eps > 0. {
            assert!((dual.conjugate_value / (expected * (eps / r)) - 1.).abs() < 1e-14);
        } else {
            assert_eq!(dual.conjugate_value, 0.);
        }
    }
}

#[test]
fn continuous_ambiguity_and_euler_discount_have_distinct_mesh_biases() {
    // At kappa=1, sigma=rate=1/2, Y=S and Z=sigma*S solve the
    // continuous BSDE. The conditional Euler projections give the same
    // answer since E[S_next*dW | S] = sigma*S*dt.
    let mut previous = f64::INFINITY;
    for n_steps in [1, 8] {
        let problem = NonlinearFbsdeProblem {
            forward_sde: ForwardSdeSpec::gbm_equicorrelated(1, 1., 0., 0., 0.5, 0.),
            driver: FbsdeDriverSpec::KnightianAmbiguity {
                rate: 0.5,
                kappa: 1.,
                upper_expectation: true,
                smoothing_eps: 0.,
            },
            terminal_payoff: FbsdePayoffKind::EuropeanCall {
                strike: 0.,
                asset_index: 0,
            },
            obstacle: FbsdeObstacleSpec::Unreflected,
            maturity: 1.,
            n_steps,
        };
        let policy = try_solve_dbdp(
            &problem,
            &DbdpConfig {
                basis: FbsdeBasisKind::HermitePolynomial { degree: 1 },
                n_paths: 4096,
                seed: 456,
                ..DbdpConfig::default()
            },
        )
        .unwrap();
        // An affine log-spot policy has state-independent Z. Positive Z
        // selects the same drift shift on every step of every sample.
        for k in 0..n_steps {
            assert!(policy.eval_slice_u_and_z(k, &[0.]).unwrap().1[0] > 0.);
        }
        let cfg = FbsdePrimalDualConfig {
            n_eval_paths: 8192,
            seed: 5643,
            ..FbsdePrimalDualConfig::default()
        };
        let r = try_evaluate_fbsde_primal_dual(&problem, &policy, &cfg).unwrap();
        let lower = r.y0_lower_bound;
        let se = r.lower_bound_std_err;
        let expected = 0.5_f64.exp() / (1. + 0.5 / n_steps as f64).powi(n_steps as i32);
        assert!((lower - expected).abs() < 6. * se);
        if n_steps == 1 {
            assert_eq!(
                r,
                try_certify_fbsde_primal_dual(&problem, &policy, &cfg).unwrap()
            );
            assert!(lower - 8. * se > 1.);
            assert!((r.y0_dbdp - 1.).abs() < 0.03);
        }
        assert!(lower < previous);
        previous = lower;
    }
}

#[test]
fn at_the_money_black_and_knightian_limits_keep_tiny_diffusion() {
    for s in [1., 100.] {
        for vol in [1e-16, 1e-170] {
            for call in [true, false] {
                let (price, delta) = fbsde_black_scholes_call_put(s, s, 0., 0., vol, 1., call);
                let (basket, z) = knightian_geometric_basket_closed_form(
                    &[s],
                    &[0.],
                    &[0.],
                    &[vol],
                    &[vec![1.]],
                    1.,
                    0.,
                    0.,
                    true,
                    s,
                    &[1.],
                    call,
                )
                .unwrap();
                // For S=K, r=q=0 and T=1, both options cost S*erf(sigma/sqrt(8)).
                let expected = s * vol / (2. * std::f64::consts::PI).sqrt();
                let slope = if call { 0.5 } else { -0.5 };
                for value in [price, basket] {
                    assert!((value / expected - 1.).abs() < 1e-13);
                }
                assert!((delta - slope).abs() < 1e-14);
                assert!((z[0] / (s * vol) - slope).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn zero_strike_and_zero_width_discounting_is_resolved_in_cash() {
    let (price, delta) = fbsde_black_scholes_call_put(1e300, 0., 0., 800., 0.2, 1., true);
    let expected = 1e300 * (-400f64).exp() * (-400f64).exp();
    assert!(
        (price / expected - 1.).abs() < 1e-14 && delta == 0.,
        "zero-strike got {price:e}, delta {delta}, expected {expected:e}"
    );
}

#[test]
fn deterministic_forward_gap_preserves_tiny_carry() {
    for call in [true, false] {
        let r = if call { 1e-18_f64 } else { -1e-18 };
        let (price, delta) = fbsde_black_scholes_call_put(100., 100., r, 0., 0., 1., call);
        let expected = 100. * (-r).exp_m1().abs();
        assert!(
            (price / expected - 1.).abs() < 1e-14 && delta == r.signum(),
            "r={r:e} price={price:e} expected {expected:e} delta={delta}"
        );
        assert_eq!(
            fbsde_black_scholes_call_put(100., 100., 0., 0., 0., 1., call),
            (0., 0.)
        );
    }
}

#[test]
fn tiny_ambiguity_shift_is_independent_of_funding_discount() {
    let value = |rate| {
        knightian_geometric_basket_closed_form(
            &[100.],
            &[0.],
            &[0.],
            &[1e-16],
            &[vec![1.]],
            1.,
            rate,
            0.3,
            true,
            100.,
            &[1.],
            true,
        )
        .unwrap()
    };
    let (a, z) = value(0.);
    let (b, g) = value(0.1);
    let df = (-0.1f64).exp();
    assert!(
        (a * df / b - 1.).abs() < 1e-13 && (z[0] * df / g[0] - 1.).abs() < 1e-13,
        "got {b:e} vs {:e}, z={:e} vs {:e}",
        a * df,
        g[0],
        z[0] * df
    );
}

#[test]
fn geometric_basket_keeps_ties_and_neighboring_spot_returns() {
    let k = 100_f64;
    let call = FbsdePayoffKind::GeometricBasketCall {
        strike: k,
        weights: vec![0.5, 0.5],
    };
    let put = FbsdePayoffKind::GeometricBasketPut {
        strike: k,
        weights: vec![0.5, 0.5],
    };
    let spots = [k, k.next_up(), k.next_down(), 1., 200., 95., 101., k];
    let _guard = SimdTapeScope::guard();
    for (payoff, sign) in [(&call, 1.), (&put, -1.)] {
        let lanes = payoff
            .eval_simd8(&[ql_ad::TapeVar8::from_array(spots); 2], 0.)
            .to_array();
        for (i, s) in spots.into_iter().enumerate() {
            let state = [Dual::<1>::variable(s, 0), Dual::from_value(s)];
            let cash = payoff.eval_real(&state, 0.);
            let expected = (sign * (s - k)).max(0.);
            let slope = if expected > 0. { 0.5 * sign } else { 0. };
            let tol = 1e-13 * expected;
            assert!((cash.val - expected).abs() <= tol, "{s} {cash:?}");
            assert!((lanes[i] - expected).abs() <= tol, "{s} {:?}", lanes);
            assert!((cash.d[0] - slope).abs() < 1e-14);
        }
    }
}

#[test]
fn subnormal_geometric_basket_slope_survives_reciprocal_overflow() {
    let strike = 1e-310f64;
    let s = strike.next_up();
    let payoff = FbsdePayoffKind::GeometricBasketCall {
        strike,
        weights: vec![0.5, 0.5],
    };
    let v = payoff.eval_real(&[Dual::<1>::variable(s, 0), Dual::from_value(s)], 0.);
    let _guard = SimdTapeScope::guard();
    let x = SimdTapeScope::input_splat(s);
    SimdTapeScope::set_mark();
    let y = payoff.eval_simd8(&[x, ql_ad::TapeVar8::from_f64(s)], 0.);
    SimdTapeScope::propagate_to_mark(y);
    SimdTapeScope::propagate_mark_to_start();
    let avg = SimdTapeScope::reduce_lanes_to_f64(x.idx) / 8.;
    assert_eq!(v.val, s - strike);
    assert!((v.d[0] - 0.5).abs() < 1e-14);
    assert!((avg - 0.5).abs() < 1e-14);
    // The local curve under a relative spot bump is s * sqrt(1+h) - K.
    let mut bumped = Dual2::<1>::from_value(s);
    bumped.d1[0] = s;
    let v = payoff.eval_real(&[bumped, Dual2::from_value(s)], 0.);
    assert!((v.d1[0] / s - 0.5).abs() < 1e-12);
    assert!((v.d2[0][0] / s + 0.25).abs() < 1e-12);
}
