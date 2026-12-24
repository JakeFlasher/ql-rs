//! Integration test suite for discontinuous Differential Machine Learning:
//! - Leave-one-out `ControlVariateLrm` on 1D and multi-asset Black-Scholes & Bachelier digitals
//! - `FirstStepBarrierLrm` `O(1)` variance vs `O(m)` naive substep LRM variance explosion
//! - `MalliavinEulerLrm` (CEV & conditional Euler-Heston) and `HybridPwLr` vs bumped MC
//! - Analytical tri-objective `SecondOrderTwinNet` exact weight-gradient verification (`< 1e-7`)
//!   and `f64` / `Dual` / `Dual2` / `ArenaTape` AD consistency alongside `GammaDiffPolynomialRegressor`.

use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_dml::*;

fn geometric_basket_digital_analytical_3d(
    spot: &[f64; 3],
    strike: f64,
    rate: f64,
    div_yields: &[f64; 3],
    vols: &[f64; 3],
    corr: &[Vec<f64>],
    maturity: f64,
) -> (f64, [f64; 3], [[f64; 3]; 3]) {
    // Geometric average G_T = (S_{T,0} S_{T,1} S_{T,2})^{1/3} is exact lognormal:
    // ln G_T = (1/3) sum_j ln S_{0,j} + mu_G * T + sigma_G * sqrt(T) * Z.
    let mut var_g = 0.0;
    for i in 0..3 {
        for j in 0..3 {
            var_g += vols[i] * vols[j] * corr[i][j] / 9.0;
        }
    }
    let sigma_g = var_g.sqrt();
    let mu_g = (0..3)
        .map(|j| rate - div_yields[j] - 0.5 * vols[j] * vols[j])
        .sum::<f64>()
        / 3.0;
    let df = (-rate * maturity).exp();
    let vst = sigma_g * maturity.sqrt();

    let eval_price = |s: [Dual2<3>; 3]| -> Dual2<3> {
        let log_g0 = (s[0].ln() + s[1].ln() + s[2].ln()) / 3.0;
        let d2 = (log_g0 - strike.ln() + mu_g * maturity) / vst;
        d2.norm_cdf() * df
    };
    let s_ad = [
        Dual2::<3>::variable(spot[0], 0),
        Dual2::<3>::variable(spot[1], 1),
        Dual2::<3>::variable(spot[2], 2),
    ];
    let jet = eval_price(s_ad);
    (jet.val, jet.d1, jet.d2)
}

fn independent_bachelier(d: usize) -> MultiAssetTerminalSpec {
    MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::Bachelier,
        spot_lower: vec![0.0; d],
        spot_upper: vec![1.0; d],
        div_yields: vec![0.0; d],
        vols: vec![1.0; d],
        rate: 0.0,
        maturity: 1.0,
        correlation: (0..d)
            .map(|i| (0..d).map(|j| f64::from(i == j)).collect())
            .collect(),
        payoff: DiscontinuousPayoffKind::VanillaCall { strike: -10.0 },
        n_samples: 2,
        antithetic_subpaths: true,
        seed: 42,
    }
}

#[test]
fn terminal_scores_use_independent_state_and_shock_draws_across_64_assets() {
    for (d, first, second) in [(1, 16, 32), (64, 16, 32), (65, 17, 34)] {
        let spec = independent_bachelier(d);
        let ds = generate_terminal_lrm_dataset(&spec).unwrap();
        let rng = ql_math::PhiloxRng::new(spec.seed);
        for (i, state) in ds.states.iter().enumerate() {
            let path = i as u64;
            let z = |start, j: usize| rng.normal4(path, start + (j / 4) as u32)[j % 4];
            let (a, b) = (z(first, 0), z(second, 0));
            for j in 0..d {
                assert_eq!(state[j], rng.uniform4(path, (j / 4) as u32)[j % 4]);
                // Unit covariance makes the score Z. In each in-the-money pair,
                // the constant part of the call payoff cancels against -Z.
                let raw = (state[0] + a + 10.0) * z(first, j);
                let paired = 0.5 * (a * z(first, j) + b * z(second, j));
                assert!((ds.uncontrolled_delta_labels[i][j] - raw).abs() < 1e-12);
                assert!((ds.delta_labels[i][j] - paired).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn terminal_scores_check_correlation_dimension_and_sample_capacity() {
    let mut spec = independent_bachelier(2);
    spec.n_samples = usize::MAX;
    assert!(generate_terminal_lrm_dataset(&spec).is_err());
    spec.n_samples = 2;
    let ones = [1.0; 2];
    let zeros = [0.0; 2];
    for d in [1, 3] {
        spec.correlation = independent_bachelier(d).correlation;
        let corr = &spec.correlation;
        assert!(generate_terminal_lrm_dataset(&spec).is_err());
        assert!(bachelier_terminal_scores(&ones, &ones, &zeros, &ones, corr, 1.0).is_err());
        assert!(
            black_scholes_terminal_scores(&ones, &ones, 0.0, &zeros, &ones, corr, 1.0).is_err()
        );
    }
}

#[test]
fn loo_sherman_morrison_matches_bruteforce_leave_one_out_refit() {
    let spec = MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::BlackScholes,
        spot_lower: vec![85.0],
        spot_upper: vec![115.0],
        rate: 0.03,
        div_yields: vec![0.0],
        vols: vec![0.20],
        correlation: vec![vec![1.0]],
        maturity: 0.25,
        payoff: DiscontinuousPayoffKind::DigitalCall { strike: 100.0 },
        n_samples: 64,
        antithetic_subpaths: false,
        seed: 777,
    };
    let ds = generate_terminal_lrm_dataset(&spec).unwrap();
    let m = ds.payoffs.len();

    // Recover raw scores S_i from uncontrolled_delta_labels where g_i > 0, or recompute directly:
    let mut scores = Vec::with_capacity(m);
    let rng = ql_math::PhiloxRng::new(spec.seed);
    for (i, state) in ds.states.iter().enumerate() {
        let z = rng.normal4(i as u64, 16)[0];
        let s0 = state[0];
        let s_t = s0
            * ((spec.rate - 0.5 * spec.vols[0] * spec.vols[0]) * spec.maturity
                + spec.vols[0] * spec.maturity.sqrt() * z)
                .exp();
        let (s1, _) = black_scholes_terminal_scores(
            &[s0],
            &[s_t],
            spec.rate,
            &spec.div_yields,
            &spec.vols,
            &spec.correlation,
            spec.maturity,
        )
        .unwrap();
        scores.push(s1[0]);
    }

    // 1. Verify exact scalar LOO formula against O(M^2) brute-force leave-one-out sums.
    let fast_scalar = loo_scalar_cv_1d(&ds.payoffs, &scores);
    for i in 0..m {
        let mut num = 0.0;
        let mut den = 0.0;
        for k in 0..m {
            if k != i {
                num += ds.payoffs[k] * scores[k] * scores[k];
                den += scores[k] * scores[k];
            }
        }
        let beta_brute = num / den;
        let brute_lbl = (ds.payoffs[i] - beta_brute) * scores[i];
        assert!(
            (fast_scalar[i] - brute_lbl).abs() < 1e-13,
            "scalar LOO mismatch at {i}: {} vs {}",
            fast_scalar[i],
            brute_lbl
        );
    }

    // 2. Verify spatial LOO has zero dependence on g_i (perturbing payoffs[i] leaves beta_{-i} unchanged!).
    let base_spatial = loo_spatial_cv_1d(&ds.states, &ds.payoffs, &scores, true);
    for i in [0, 11, 29, 63] {
        let mut pert_payoffs = ds.payoffs.clone();
        pert_payoffs[i] += 12.5;
        let pert_spatial = loo_spatial_cv_1d(&ds.states, &pert_payoffs, &scores, true);
        // Since ell_i = (g_i - beta_{-i}) * s_i, shifting g_i by +12.5 shifts ell_i by +12.5 * s_i
        // iff beta_{-i} has ZERO dependence on g_i!
        let expected = base_spatial[i] + 12.5 * scores[i];
        assert!(
            (pert_spatial[i] - expected).abs() < 1e-11,
            "spatial LOO leaked sample {i}: got {}, expected {}",
            pert_spatial[i],
            expected
        );
    }
}

#[test]
fn bs_digital_call_cv_lrm_recovers_price_delta_gamma_and_reduces_short_maturity_variance() {
    // Part 1: Short-maturity T = 0.05 variance reduction (> 5x over uncontrolled LRM)
    // and verification that naive pathwise derivative is identically 0.0 a.s.!
    let short_fixed_spec = MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::BlackScholes,
        spot_lower: vec![110.0],
        spot_upper: vec![110.0],
        rate: 0.03,
        div_yields: vec![0.0],
        vols: vec![0.20],
        correlation: vec![vec![1.0]],
        maturity: 0.05,
        payoff: DiscontinuousPayoffKind::DigitalCall { strike: 100.0 },
        n_samples: 4096,
        antithetic_subpaths: false,
        seed: 2026,
    };
    let ds_short_fixed = generate_terminal_lrm_dataset(&short_fixed_spec).unwrap();
    assert!(
        ds_short_fixed
            .naive_pathwise_delta_labels
            .iter()
            .all(|r| r[0] == 0.0),
        "naive pathwise digital derivative must be identically 0.0"
    );
    let vr_fixed = ds_short_fixed.delta_variance_reduction_ratios()[0];
    assert!(
        vr_fixed > 7.5,
        "expected > 5x variance reduction at T = 0.05 fixed ITM spot, got {vr_fixed:.2}x"
    );

    let ds_short_cross_single = generate_terminal_lrm_dataset(&MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::BlackScholes,
        spot_lower: vec![85.0],
        spot_upper: vec![115.0],
        rate: 0.03,
        div_yields: vec![0.0],
        vols: vec![0.20],
        correlation: vec![vec![1.0]],
        maturity: 0.05,
        payoff: DiscontinuousPayoffKind::DigitalCall { strike: 88.0 },
        n_samples: 4096,
        antithetic_subpaths: false,
        seed: 2028,
    })
    .unwrap();
    let vr_cross_single = ds_short_cross_single.delta_variance_reduction_ratios()[0];
    assert!(
        vr_cross_single > 5.5,
        "expected > 5x single-draw spatial LOO CV variance reduction at T = 0.05, got {vr_cross_single:.2}x"
    );

    let short_cross_spec = MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::BlackScholes,
        spot_lower: vec![85.0],
        spot_upper: vec![115.0],
        rate: 0.03,
        div_yields: vec![0.0],
        vols: vec![0.20],
        correlation: vec![vec![1.0]],
        maturity: 0.05,
        payoff: DiscontinuousPayoffKind::DigitalCall { strike: 100.0 },
        n_samples: 4096,
        antithetic_subpaths: true,
        seed: 2027,
    };
    let ds_short_cross = generate_terminal_lrm_dataset(&short_cross_spec).unwrap();
    let vr_cross = ds_short_cross.delta_variance_reduction_ratios()[0];
    assert!(
        vr_cross > 6.0,
        "expected > 5x cross-sectional variance reduction at T = 0.05 over [85, 115], got {vr_cross:.2}x"
    );

    // Part 2: Cross-sectional surrogate training across S_0 in [85, 115] for BOTH
    // GammaDiffPolynomialRegressor and SecondOrderTwinNet vs analytical BS digital!
    let rate = 0.03;
    let div_q = 0.01;
    let vol = 0.25;
    let maturity = 0.50;
    let strike = 100.0;

    let train_spec = MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::BlackScholes,
        spot_lower: vec![82.0],
        spot_upper: vec![118.0],
        rate,
        div_yields: vec![div_q],
        vols: vec![vol],
        correlation: vec![vec![1.0]],
        maturity,
        payoff: DiscontinuousPayoffKind::DigitalCall { strike },
        n_samples: 8192,
        antithetic_subpaths: true,
        seed: 314159,
    };
    let ds = generate_terminal_lrm_dataset(&train_spec).unwrap();
    assert!(ds.naive_pathwise_delta_labels.iter().all(|r| r[0] == 0.0));

    // Fit naive pathwise DML regressor (fed biased 0.0 pathwise derivatives) to demonstrate failure:
    let zero_gammas = vec![vec![vec![0.0]]; ds.states.len()];
    let biased_poly = GammaDiffPolynomialRegressor::fit(
        &ds.states,
        &ds.payoffs,
        &ds.naive_pathwise_delta_labels,
        &zero_gammas,
        &GammaDiffPolynomialConfig {
            degree: 6,
            basis: PolynomialBasisKind::Chebyshev,
            w_value: 1.0,
            w_delta: 5.0,
            w_gamma: 0.0,
            ridge: 1e-8,
            scale_weights_by_domain: true,
        },
    )
    .unwrap();

    // Fit tri-objective GammaDiffPolynomialRegressor on unbiased ControlVariateLrm labels:
    let cv_poly = GammaDiffPolynomialRegressor::fit(
        &ds.states,
        &ds.payoffs,
        &ds.delta_labels,
        &ds.gamma_labels,
        &GammaDiffPolynomialConfig {
            degree: 6,
            basis: PolynomialBasisKind::Chebyshev,
            w_value: 1.0,
            w_delta: 1.5,
            w_gamma: 0.5,
            ridge: 1e-7,
            scale_weights_by_domain: true,
        },
    )
    .unwrap();

    // Fit tri-objective SecondOrderTwinNet on the unbiased ControlVariateLrm dataset:
    let net_n = 2048;
    let twin_net = SecondOrderTwinNet::fit(
        &ds.states[..net_n],
        &ds.payoffs[..net_n],
        &ds.delta_labels[..net_n],
        &ds.gamma_labels[..net_n],
        &SecondOrderTwinNetConfig {
            hidden_dims: vec![12, 12],
            activation: SmoothActivation::Tanh,
            w_value: 1.0,
            w_delta: 1.5,
            w_gamma: 0.5,
            ridge: 1e-5,
            learning_rate: 1.5e-2,
            min_learning_rate: 3e-4,
            epochs: 120,
            batch_size: 256,
            balance_label_scales: true,
            seed: 99,
        },
    )
    .unwrap();

    let test_spots = [85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0];
    let mut poly_v_rmse = 0.0;
    let mut poly_d_rmse = 0.0;
    let mut poly_g_rmse = 0.0;
    let mut net_v_rmse = 0.0;
    let mut net_d_rmse = 0.0;
    let mut net_g_rmse = 0.0;
    let mut biased_d_rmse = 0.0;

    for &s0 in &test_spots {
        let (v_ref, d_ref, g_ref) =
            black_scholes_digital_call_analytical(s0, strike, rate, div_q, vol, maturity).unwrap();
        let (vp, dp, gp) = cv_poly.predict_value_delta_gamma(&[s0]).unwrap();
        let (vn, dn, gn) = twin_net.predict_value_delta_gamma(&[s0]).unwrap();
        let (_, db, _) = biased_poly.predict_value_delta_gamma(&[s0]).unwrap();

        poly_v_rmse += (vp - v_ref).powi(2);
        poly_d_rmse += (dp[0] - d_ref).powi(2);
        poly_g_rmse += (gp[0][0] - g_ref).powi(2);

        net_v_rmse += (vn - v_ref).powi(2);
        net_d_rmse += (dn[0] - d_ref).powi(2);
        net_g_rmse += (gn[0][0] - g_ref).powi(2);

        biased_d_rmse += (db[0] - d_ref).powi(2);
    }
    let n_test = test_spots.len() as f64;
    poly_v_rmse = (poly_v_rmse / n_test).sqrt();
    poly_d_rmse = (poly_d_rmse / n_test).sqrt();
    poly_g_rmse = (poly_g_rmse / n_test).sqrt();
    net_v_rmse = (net_v_rmse / n_test).sqrt();
    net_d_rmse = (net_d_rmse / n_test).sqrt();
    net_g_rmse = (net_g_rmse / n_test).sqrt();
    biased_d_rmse = (biased_d_rmse / n_test).sqrt();

    // Biased pathwise DML collapses Delta toward 0 (RMSE ~ 0.014+), whereas both CV-LRM
    // surrogates recover analytical digital price, Delta, and Gamma cleanly!
    assert!(
        biased_d_rmse > 5.0 * poly_d_rmse,
        "naive pathwise DML should be severely biased: biased_d_rmse={biased_d_rmse}, poly_d_rmse={poly_d_rmse}"
    );
    assert!(
        poly_v_rmse < 0.012,
        "poly price RMSE too large: {poly_v_rmse}"
    );
    assert!(
        poly_d_rmse < 0.0018,
        "poly Delta RMSE too large: {poly_d_rmse}"
    );
    assert!(
        poly_g_rmse < 0.00035,
        "poly Gamma RMSE too large: {poly_g_rmse}"
    );

    assert!(
        net_v_rmse < 0.015,
        "TwinNet price RMSE too large: {net_v_rmse}"
    );
    assert!(
        net_d_rmse < 0.0022,
        "TwinNet Delta RMSE too large: {net_d_rmse}"
    );
    assert!(
        net_g_rmse < 0.00045,
        "TwinNet Gamma RMSE too large: {net_g_rmse}"
    );
}

#[test]
fn multi_asset_correlated_3d_digital_recovers_delta_and_cross_gamma_matrix() {
    let corr = vec![
        vec![1.0, 0.40, 0.25],
        vec![0.40, 1.0, 0.50],
        vec![0.25, 0.50, 1.0],
    ];
    let vols = [0.20, 0.22, 0.25];
    let divs = [0.01, 0.0, 0.015];
    let rate = 0.03;
    let maturity = 0.50;

    // 1. 3D Correlated Geometric Basket Digital across [90, 110]^3 vs exact analytical 3x3 Cross-Gamma!
    let geom_spec = MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::BlackScholes,
        spot_lower: vec![90.0, 90.0, 90.0],
        spot_upper: vec![110.0, 110.0, 110.0],
        rate,
        div_yields: divs.to_vec(),
        vols: vols.to_vec(),
        correlation: corr.clone(),
        maturity,
        payoff: DiscontinuousPayoffKind::GeometricBasketDigitalCall { strike: 100.0 },
        n_samples: 8192,
        antithetic_subpaths: true,
        seed: 5150,
    };
    let ds_geom = generate_terminal_lrm_dataset(&geom_spec).unwrap();
    let reg_geom = GammaDiffPolynomialRegressor::fit(
        &ds_geom.states,
        &ds_geom.payoffs,
        &ds_geom.delta_labels,
        &ds_geom.gamma_labels,
        &GammaDiffPolynomialConfig {
            degree: 4,
            basis: PolynomialBasisKind::Chebyshev,
            w_value: 1.0,
            w_delta: 1.5,
            w_gamma: 0.5,
            ridge: 1e-6,
            scale_weights_by_domain: true,
        },
    )
    .unwrap();

    let eval_pt = [102.0, 99.0, 101.0];
    let (v_exact, d_exact, g_exact) = geometric_basket_digital_analytical_3d(
        &eval_pt, 100.0, rate, &divs, &vols, &corr, maturity,
    );
    let (v_hat, d_hat, g_hat) = reg_geom.predict_value_delta_gamma(&eval_pt).unwrap();
    assert!(
        (v_hat - v_exact).abs() < 0.015,
        "3D basket digital price mismatch: {v_hat} vs {v_exact}"
    );
    for j in 0..3 {
        assert!(
            (d_hat[j] - d_exact[j]).abs() < 0.0020,
            "3D basket digital Delta[{j}] mismatch: {} vs {}",
            d_hat[j],
            d_exact[j]
        );
        for l in 0..3 {
            assert!(
                (g_hat[j][l] - g_exact[j][l]).abs() < 0.00035,
                "3D basket digital Cross-Gamma[{j}][{l}] mismatch: {} vs {}",
                g_hat[j][l],
                g_exact[j][l]
            );
        }
    }

    // 2. 3D Correlated Worst-Of Digital Call `1_{min(S_1, S_2, S_3) > K}`:
    // Verify ControlVariateLrm + GammaDiffPolynomialRegressor recovers both the 3-vector
    // Delta and the 3x3 Cross-Gamma matrix (with positive off-diagonal cross-Gammas!)
    // against a high-sample fixed-point CV-LRM reference at S_0 = [100, 100, 100].
    let strike_wo = 92.0;
    let wo_train = MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::BlackScholes,
        spot_lower: vec![92.0, 92.0, 92.0],
        spot_upper: vec![108.0, 108.0, 108.0],
        rate,
        div_yields: divs.to_vec(),
        vols: vols.to_vec(),
        correlation: corr.clone(),
        maturity,
        payoff: DiscontinuousPayoffKind::WorstOfDigitalCall { strike: strike_wo },
        n_samples: 10_240,
        antithetic_subpaths: true,
        seed: 8080,
    };
    let ds_wo = generate_terminal_lrm_dataset(&wo_train).unwrap();
    let reg_wo = GammaDiffPolynomialRegressor::fit(
        &ds_wo.states,
        &ds_wo.payoffs,
        &ds_wo.delta_labels,
        &ds_wo.gamma_labels,
        &GammaDiffPolynomialConfig {
            degree: 4,
            basis: PolynomialBasisKind::Chebyshev,
            w_value: 1.0,
            w_delta: 2.0,
            w_gamma: 0.5,
            ridge: 1e-5,
            scale_weights_by_domain: true,
        },
    )
    .unwrap();

    let wo_ref = generate_terminal_lrm_dataset(&MultiAssetTerminalSpec {
        spot_lower: vec![100.0, 100.0, 100.0],
        spot_upper: vec![100.0, 100.0, 100.0],
        n_samples: 32_768,
        seed: 9090,
        ..wo_train
    })
    .unwrap();
    let ref_price = wo_ref.mean_payoff();
    let ref_delta = wo_ref.mean_delta_estimate();
    let ref_gamma = wo_ref.mean_gamma_estimate();

    let (wo_v, wo_d, wo_g) = reg_wo
        .predict_value_delta_gamma(&[100.0, 100.0, 100.0])
        .unwrap();
    assert!((wo_v - ref_price).abs() < 0.015);
    for j in 0..3 {
        assert!(
            (wo_d[j] - ref_delta[j]).abs() < 0.0025,
            "worst-of Delta[{j}] mismatch: {} vs {}",
            wo_d[j],
            ref_delta[j]
        );
        for l in 0..3 {
            assert!(
                (wo_g[j][l] - ref_gamma[j][l]).abs() < 0.00055,
                "worst-of Cross-Gamma[{j}][{l}] mismatch: {} vs {}",
                wo_g[j][l],
                ref_gamma[j][l]
            );
        }
    }
    // Off-diagonal cross-Gamma of a worst-of digital call is strictly positive!
    assert!(wo_g[0][1] > 0.0 && ref_gamma[0][1] > 0.0);

    // 3. Also verify 3D correlated Bachelier score unbiasedness on arithmetic basket digital.
    let bach_ds = generate_terminal_lrm_dataset(&MultiAssetTerminalSpec {
        law: TerminalDiffusionLaw::Bachelier,
        spot_lower: vec![100.0, 100.0, 100.0],
        spot_upper: vec![100.0, 100.0, 100.0],
        rate: 0.0,
        div_yields: vec![1.0, 1.0, 1.0],
        vols: vec![15.0, 18.0, 20.0],
        correlation: corr,
        maturity: 0.5,
        payoff: DiscontinuousPayoffKind::BasketDigitalCall {
            weights: vec![1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
            strike: 98.0,
        },
        n_samples: 4096,
        antithetic_subpaths: false,
        seed: 4242,
    })
    .unwrap();
    assert!(bach_ds.delta_variance_reduction_ratios()[0] > 1.5);
    assert!(bach_ds.mean_delta_estimate().iter().all(|&d| d > 0.005));
}

#[test]
fn discrete_down_and_out_barrier_first_step_lrm_o1_variance_vs_naive_om_explosion() {
    // Windowed discrete down-and-out digital call monitored at m = 8 vs m = 64 dates
    // across [t_1, T] = [0.20, 1.00] (t_1 = 0.20 fixed; grid substep spacing delta_t = (T - t_1)/(m - 1)).
    let t_start = 0.20;
    let t_end = 1.00;
    let times_8: Vec<f64> = (0..8)
        .map(|k| t_start + (t_end - t_start) * (k as f64) / 7.0)
        .collect();
    let times_64: Vec<f64> = (0..64)
        .map(|k| t_start + (t_end - t_start) * (k as f64) / 63.0)
        .collect();

    let spec_8 = DiscreteBarrierLrmSpec {
        spot_lower: 100.0,
        spot_upper: 100.0,
        strike: 100.0,
        barrier: 86.0,
        is_down_and_out: true,
        is_digital: true,
        rate: 0.03,
        div_yield: 0.0,
        vol: 0.20,
        monitoring_times: times_8,
        n_samples: 8192,
        seed: 12345,
    };
    let spec_64 = DiscreteBarrierLrmSpec {
        monitoring_times: times_64,
        ..spec_8.clone()
    };

    let fs_8 = generate_first_step_barrier_lrm_dataset(&spec_8).unwrap();
    let fs_64 = generate_first_step_barrier_lrm_dataset(&spec_64).unwrap();

    // Naive uniform-substep LRM with grid resolution proportional to m (16 vs 128 uniform steps on [0, T]):
    let naive_8 = generate_naive_substep_barrier_lrm_dataset(&spec_8, 16).unwrap();
    let naive_64 = generate_naive_substep_barrier_lrm_dataset(&spec_64, 128).unwrap();

    let var_fs_8 = fs_8.delta_label_variance()[0];
    let var_fs_64 = fs_64.delta_label_variance()[0];
    let ratio_first_step = var_fs_64 / var_fs_8;

    let var_naive_8 = naive_8.uncontrolled_delta_label_variance()[0];
    let var_naive_64 = naive_64.uncontrolled_delta_label_variance()[0];
    let ratio_naive = var_naive_64 / var_naive_8;

    // FirstStepBarrierLrm variance stays O(1) as m grows 8 -> 64, whereas naive full-grid LRM explodes ~8x!
    assert!(
        (0.75..=1.35).contains(&ratio_first_step),
        "FirstStepBarrierLrm variance should stay O(1) for m=8->64, got ratio {ratio_first_step:.3}"
    );
    assert!(
        (6.0..=10.5).contains(&ratio_naive),
        "naive full-path LRM variance should grow ~8x for m=8->64, got ratio {ratio_naive:.3}"
    );

    // Also check unbiasedness of FirstStepBarrierLrm Delta against central FD on CRN!
    let h = 0.5;
    let fs_up = generate_first_step_barrier_lrm_dataset(&DiscreteBarrierLrmSpec {
        spot_lower: 100.0 + h,
        spot_upper: 100.0 + h,
        n_samples: 20_000,
        ..spec_8.clone()
    })
    .unwrap();
    let fs_dn = generate_first_step_barrier_lrm_dataset(&DiscreteBarrierLrmSpec {
        spot_lower: 100.0 - h,
        spot_upper: 100.0 - h,
        n_samples: 20_000,
        ..spec_8.clone()
    })
    .unwrap();
    let fd_delta = (fs_up.mean_payoff() - fs_dn.mean_payoff()) / (2.0 * h);
    let fs_mid = generate_first_step_barrier_lrm_dataset(&DiscreteBarrierLrmSpec {
        n_samples: 20_000,
        ..spec_8
    })
    .unwrap();
    assert!(
        (fs_mid.mean_delta_estimate()[0] - fd_delta).abs() < 0.0025,
        "FirstStepBarrierLrm Delta {} vs central FD {fd_delta}",
        fs_mid.mean_delta_estimate()[0]
    );
}

#[test]
fn malliavin_euler_lrm_cev_heston_and_hybrid_pw_lr_match_bumped_mc() {
    // 1. CEV digital call (`dX_t = r X_t dt + sigma0 * X_t^gamma dW_t`, gamma = 0.80)
    let cev_model = EulerDiffusionModel::Cev {
        rate: 0.03,
        div_yield: 0.0,
        sigma0: 0.55, // at X_0 = 100, local vol = 0.55 * 100^{-0.2} = 0.219
        cev_exponent: 0.80,
    };
    let digital = DiscontinuousPayoffKind::DigitalCall { strike: 100.0 };
    let maturity = 0.50;
    let n_steps = 24;

    let (cev_v_fd, cev_d_fd, cev_g_fd) = benchmark_euler_central_fd(
        &cev_model, &digital, 100.0, 0.25, maturity, n_steps, 16_384, 7001,
    )
    .unwrap();

    let cev_bel = generate_euler_discontinuous_dataset(&EulerDiscontinuousSpec {
        model: cev_model,
        mode: DiscontinuousScoreMode::MalliavinEulerLrm,
        spot_lower: 100.0,
        spot_upper: 100.0,
        payoff: digital.clone(),
        maturity,
        n_steps,
        localization_power: 0.5,
        n_samples: 16_384,
        seed: 7001,
    })
    .unwrap();

    let cev_hyb = generate_euler_discontinuous_dataset(&EulerDiscontinuousSpec {
        model: cev_model,
        mode: DiscontinuousScoreMode::HybridPwLr,
        spot_lower: 100.0,
        spot_upper: 100.0,
        payoff: digital.clone(),
        maturity,
        n_steps,
        localization_power: 0.0,
        n_samples: 16_384,
        seed: 7001,
    })
    .unwrap();

    assert!((cev_bel.mean_payoff() - cev_v_fd).abs() < 0.008);
    assert!(
        (cev_bel.mean_delta_estimate()[0] - cev_d_fd).abs() < 0.0020,
        "CEV MalliavinEulerLrm Delta {} vs FD {cev_d_fd}",
        cev_bel.mean_delta_estimate()[0]
    );
    assert!(
        (cev_bel.mean_gamma_estimate()[0][0] - cev_g_fd).abs() < 0.0008,
        "CEV MalliavinEulerLrm Gamma {} vs FD {cev_g_fd}",
        cev_bel.mean_gamma_estimate()[0][0]
    );
    assert!(
        (cev_hyb.mean_delta_estimate()[0] - cev_d_fd).abs() < 0.0005,
        "CEV HybridPwLr Delta {} vs FD {cev_d_fd}",
        cev_hyb.mean_delta_estimate()[0]
    );
    assert!(
        (cev_hyb.mean_gamma_estimate()[0][0] - cev_g_fd).abs() < 0.0002,
        "CEV HybridPwLr Gamma {} vs FD {cev_g_fd}",
        cev_hyb.mean_gamma_estimate()[0][0]
    );
    // LOO control-variate BEL reduces variance over uncontrolled BEL, and 4-step Vibrato
    // conditional smoothing reduces digital Delta variance below uncontrolled LRM!
    assert!(cev_bel.delta_variance_reduction_ratios()[0] > 2.5);
    let cev_hyb_4 = generate_euler_discontinuous_dataset(&EulerDiscontinuousSpec {
        model: cev_model,
        mode: DiscontinuousScoreMode::HybridPwLr,
        spot_lower: 100.0,
        spot_upper: 100.0,
        payoff: digital.clone(),
        maturity,
        n_steps: 4,
        localization_power: 0.0,
        n_samples: 4096,
        seed: 7001,
    })
    .unwrap();
    assert!(
        cev_hyb_4.delta_label_variance()[0] < 0.3 * cev_bel.uncontrolled_delta_label_variance()[0]
    );

    // 2. Conditional Euler-Heston digital call (`rho = -0.60`)
    let heston_model = EulerDiffusionModel::EulerHeston {
        rate: 0.03,
        div_yield: 0.01,
        v0: 0.04,
        kappa: 2.0,
        theta: 0.04,
        xi: 0.30,
        rho: -0.60,
    };
    let (hes_v_fd, hes_d_fd, hes_g_fd) = benchmark_euler_central_fd(
        &heston_model,
        &digital,
        100.0,
        0.25,
        maturity,
        n_steps,
        16_384,
        8002,
    )
    .unwrap();

    let hes_cond = generate_euler_discontinuous_dataset(&EulerDiscontinuousSpec {
        model: heston_model,
        mode: DiscontinuousScoreMode::MalliavinEulerLrm,
        spot_lower: 100.0,
        spot_upper: 100.0,
        payoff: digital.clone(),
        maturity,
        n_steps,
        localization_power: 0.0,
        n_samples: 16_384,
        seed: 8002,
    })
    .unwrap();

    let hes_hyb = generate_euler_discontinuous_dataset(&EulerDiscontinuousSpec {
        model: heston_model,
        mode: DiscontinuousScoreMode::HybridPwLr,
        spot_lower: 100.0,
        spot_upper: 100.0,
        payoff: digital,
        maturity,
        n_steps,
        localization_power: 0.0,
        n_samples: 16_384,
        seed: 8002,
    })
    .unwrap();

    assert!((hes_cond.mean_payoff() - hes_v_fd).abs() < 0.008);
    assert!(
        (hes_cond.mean_delta_estimate()[0] - hes_d_fd).abs() < 0.0020,
        "Heston conditional LRM Delta {} vs FD {hes_d_fd}",
        hes_cond.mean_delta_estimate()[0]
    );
    assert!(
        (hes_cond.mean_gamma_estimate()[0][0] - hes_g_fd).abs() < 0.0006,
        "Heston conditional LRM Gamma {} vs FD {hes_g_fd}",
        hes_cond.mean_gamma_estimate()[0][0]
    );
    assert!(
        (hes_hyb.mean_delta_estimate()[0] - hes_d_fd).abs() < 0.0005,
        "Heston HybridPwLr Delta {} vs FD {hes_d_fd}",
        hes_hyb.mean_delta_estimate()[0]
    );
}

#[test]
fn second_order_twin_net_exact_weight_gradients_and_ad_jet_consistency() {
    let states = vec![
        vec![95.0, 102.0],
        vec![101.5, 97.0],
        vec![108.0, 105.5],
        vec![90.0, 93.5],
        vec![100.0, 100.0],
    ];
    let payoffs = vec![0.42, 0.55, 0.88, 0.14, 0.51];
    let delta_labels = vec![
        vec![0.025, 0.031],
        vec![0.033, 0.021],
        vec![0.012, 0.018],
        vec![0.009, 0.014],
        vec![0.029, 0.028],
    ];
    let gamma_labels = vec![
        vec![vec![-0.0012, 0.0008], vec![0.0008, -0.0015]],
        vec![vec![-0.0009, 0.0011], vec![0.0011, -0.0007]],
        vec![vec![-0.0021, 0.0004], vec![0.0004, -0.0019]],
        vec![vec![0.0014, 0.0005], vec![0.0005, 0.0012]],
        vec![vec![-0.0003, 0.0010], vec![0.0010, -0.0004]],
    ];

    // 1. Verify exact analytical weight & bias gradients < 1e-7 (actually < 1e-9) across all 3 activations!
    for activation in [
        SmoothActivation::Softplus,
        SmoothActivation::Silu,
        SmoothActivation::Tanh,
    ] {
        let mut net = SecondOrderTwinNet::new(2, vec![6, 5], activation, 1337).unwrap();
        net.x_mean = vec![99.5, 99.8];
        net.x_std = vec![6.4, 4.9];
        net.y_mean = 0.50;
        net.y_std = 0.27;

        let w0 = 1.3;
        let w1 = 25.0;
        let w2 = 400.0;
        let ridge = 0.07;

        let (base_loss, analytic_grad) = net
            .compute_loss_and_gradients(
                &states,
                &payoffs,
                &delta_labels,
                &gamma_labels,
                w0,
                w1,
                w2,
                ridge,
            )
            .unwrap();
        assert!(base_loss.is_finite() && base_loss > 0.0);

        let base_theta = net.flatten_parameters();
        assert_eq!(base_theta.len(), analytic_grad.len());

        let h = 1e-6;
        let mut max_grad_err = 0.0_f64;
        for k in 0..base_theta.len() {
            let mut th_up = base_theta.clone();
            let mut th_dn = base_theta.clone();
            th_up[k] += h;
            th_dn[k] -= h;

            net.set_parameters_from_slice(&th_up).unwrap();
            let (loss_up, _) = net
                .compute_loss_and_gradients(
                    &states,
                    &payoffs,
                    &delta_labels,
                    &gamma_labels,
                    w0,
                    w1,
                    w2,
                    ridge,
                )
                .unwrap();

            net.set_parameters_from_slice(&th_dn).unwrap();
            let (loss_dn, _) = net
                .compute_loss_and_gradients(
                    &states,
                    &payoffs,
                    &delta_labels,
                    &gamma_labels,
                    w0,
                    w1,
                    w2,
                    ridge,
                )
                .unwrap();

            let fd_grad = (loss_up - loss_dn) / (2.0 * h);
            let err = (analytic_grad[k] - fd_grad).abs();
            max_grad_err = max_grad_err.max(err);
        }
        net.set_parameters_from_slice(&base_theta).unwrap();
        assert!(
            max_grad_err < 1e-7,
            "activation {activation:?} weight-gradient FD max error {max_grad_err:.3e} >= 1e-7"
        );

        // 2. Verify Dual<2>, Dual2<2>, and ArenaTape consistency on SecondOrderTwinNet!
        let x0 = [98.5, 101.2];
        let (v_f64, d_f64, g_f64) = net.predict_value_delta_gamma(&x0).unwrap();

        let x_dual = [Dual::<2>::variable(x0[0], 0), Dual::<2>::variable(x0[1], 1)];
        let (v_dual, d_dual, _) = net.predict_value_delta_gamma(&x_dual).unwrap();
        assert!((v_dual.val - v_f64).abs() < 1e-14);
        for i in 0..2 {
            assert!((v_dual.d[i] - d_f64[i]).abs() < 1e-13);
            for j in 0..2 {
                assert!((d_dual[i].d[j] - g_f64[i][j]).abs() < 1e-13);
            }
        }

        let x_dual2 = [
            Dual2::<2>::variable(x0[0], 0),
            Dual2::<2>::variable(x0[1], 1),
        ];
        let (v_dual2, d_dual2, g_dual2) = net.predict_value_delta_gamma(&x_dual2).unwrap();
        assert!((v_dual2.val - v_f64).abs() < 1e-14);
        for i in 0..2 {
            assert!((v_dual2.d1[i] - d_f64[i]).abs() < 1e-13);
            assert!((d_dual2[i].val - d_f64[i]).abs() < 1e-14);
            for j in 0..2 {
                assert!((v_dual2.d2[i][j] - g_f64[i][j]).abs() < 1e-12);
                assert!((g_dual2[i][j].val - g_f64[i][j]).abs() < 1e-13);
            }
        }

        let _guard = TapeScope::guard();
        let x_tape: [TapeVar; 2] =
            TapeScope::with_active(|t| [t.variable(x0[0]), t.variable(x0[1])]);
        let (v_tape, d_tape, _) = net.predict_value_delta_gamma(&x_tape).unwrap();
        let adj_v = TapeScope::gradient_from(v_tape);
        for i in 0..2 {
            assert!((adj_v.gradient(x_tape[i]) - d_f64[i]).abs() < 1e-13);
            let adj_di = TapeScope::gradient_from(d_tape[i]);
            for j in 0..2 {
                assert!((adj_di.gradient(x_tape[j]) - g_f64[i][j]).abs() < 1e-12);
            }
        }
    }

    // 3. Verify Dual<2>, Dual2<2>, and ArenaTape consistency across all 3 polynomial bases!
    for basis in [
        PolynomialBasisKind::Monomial,
        PolynomialBasisKind::Chebyshev,
        PolynomialBasisKind::Hermite,
    ] {
        let poly = GammaDiffPolynomialRegressor::fit(
            &states,
            &payoffs,
            &delta_labels,
            &gamma_labels,
            &GammaDiffPolynomialConfig {
                degree: 3,
                basis,
                w_value: 1.0,
                w_delta: 1.0,
                w_gamma: 0.5,
                ridge: 1e-4,
                scale_weights_by_domain: true,
            },
        )
        .unwrap();

        let x0 = [98.5, 101.2];
        let (vp, dp, gp) = poly.predict_value_delta_gamma(&x0).unwrap();
        let x_dual2 = [
            Dual2::<2>::variable(x0[0], 0),
            Dual2::<2>::variable(x0[1], 1),
        ];
        let (vp2, _, _) = poly.predict_value_delta_gamma(&x_dual2).unwrap();
        assert!((vp2.val - vp).abs() < 1e-14);
        for i in 0..2 {
            assert!((vp2.d1[i] - dp[i]).abs() < 1e-13);
            for j in 0..2 {
                assert!((vp2.d2[i][j] - gp[i][j]).abs() < 1e-12);
            }
        }

        let _guard = TapeScope::guard();
        let x_tape: [TapeVar; 2] =
            TapeScope::with_active(|t| [t.variable(x0[0]), t.variable(x0[1])]);
        let (vt, dt, _) = poly.predict_value_delta_gamma(&x_tape).unwrap();
        let adj_v = TapeScope::gradient_from(vt);
        for i in 0..2 {
            assert!((adj_v.gradient(x_tape[i]) - dp[i]).abs() < 1e-13);
            let adj_di = TapeScope::gradient_from(dt[i]);
            for j in 0..2 {
                assert!((adj_di.gradient(x_tape[j]) - gp[i][j]).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn error_variants_validate_inputs_correlations_samples_singularity_and_architecture() {
    // 1. NonPositiveDefiniteCorrelation
    let bad_corr = vec![
        vec![1.0, 0.9, 0.9],
        vec![0.9, 1.0, -0.9],
        vec![0.9, -0.9, 1.0],
    ];
    let err_corr = black_scholes_terminal_scores(
        &[100.0, 100.0, 100.0],
        &[101.0, 99.0, 102.0],
        0.02,
        &[0.0, 0.0, 0.0],
        &[0.2, 0.2, 0.2],
        &bad_corr,
        1.0,
    )
    .unwrap_err();
    assert!(matches!(
        err_corr,
        DiscontinuousDmlError::NonPositiveDefiniteCorrelation(_)
    ));

    // 2. InvalidInput
    let err_in =
        black_scholes_digital_call_analytical(-100.0, 100.0, 0.02, 0.0, 0.2, 1.0).unwrap_err();
    assert!(matches!(err_in, DiscontinuousDmlError::InvalidInput(_)));

    // 3. InsufficientSamples
    let err_samp = apply_loo_control_variate_1st_order(&[vec![100.0]], &[1.0], &[vec![0.1]], false)
        .unwrap_err();
    assert!(matches!(
        err_samp,
        DiscontinuousDmlError::InsufficientSamples(_)
    ));

    // 4. SingularDesignMatrix (identical state rows with zero ridge!)
    let err_sing = GammaDiffPolynomialRegressor::fit(
        &[vec![100.0], vec![100.0], vec![100.0], vec![100.0]],
        &[0.5, 0.5, 0.5, 0.5],
        &[vec![0.02], vec![0.02], vec![0.02], vec![0.02]],
        &[
            vec![vec![0.0]],
            vec![vec![0.0]],
            vec![vec![0.0]],
            vec![vec![0.0]],
        ],
        &GammaDiffPolynomialConfig {
            degree: 3,
            basis: PolynomialBasisKind::Monomial,
            w_value: 1.0,
            w_delta: 1.0,
            w_gamma: 0.0,
            ridge: 0.0,
            scale_weights_by_domain: false,
        },
    )
    .unwrap_err();
    assert!(matches!(
        err_sing,
        DiscontinuousDmlError::SingularDesignMatrix(_)
    ));

    // 5. InvalidNetworkArchitecture
    let err_arch = SecondOrderTwinNet::new(2, vec![16, 0], SmoothActivation::Silu, 1).unwrap_err();
    assert!(matches!(
        err_arch,
        DiscontinuousDmlError::InvalidNetworkArchitecture(_)
    ));
}

#[test]
fn gamma_diff_evaluate_basis_jet2_validates_scaling_outputs_and_rolls_back_tape() {
    let base = GammaDiffPolynomialRegressor {
        input_dim: 2,
        degree: 3,
        basis: PolynomialBasisKind::Monomial,
        mean: vec![0.0, 0.0],
        scale: vec![1.0, 1.0],
        multi_indices: vec![vec![0, 0], vec![1, 0], vec![0, 1], vec![3, 0]],
        coefficients: vec![1.0, 2.0, 3.0, 4.0],
    };

    // 1. Mismatched mean / scale lengths and non-positive / non-finite scale.
    let mut bad_mean_len = base.clone();
    bad_mean_len.mean = vec![0.0];
    assert!(matches!(
        bad_mean_len.evaluate_basis_jet2(&[1.0, 2.0]),
        Err(DiscontinuousDmlError::InvalidInput(_))
    ));

    let mut bad_scale_len = base.clone();
    bad_scale_len.scale = vec![1.0];
    assert!(matches!(
        bad_scale_len.evaluate_basis_jet2(&[1.0, 2.0]),
        Err(DiscontinuousDmlError::InvalidInput(_))
    ));

    for bad_s in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        let mut bad_scale = base.clone();
        bad_scale.scale[1] = bad_s;
        assert!(matches!(
            bad_scale.evaluate_basis_jet2(&[1.0, 2.0]),
            Err(DiscontinuousDmlError::InvalidInput(_))
        ));
    }

    // 2. Output overflow (u^3 overflows f64::MAX) rejected for f64, Dual, and TapeVar
    //    with exact ArenaTape length rollback.
    let mut tiny_scale = base.clone();
    tiny_scale.scale = vec![1e-120, 1.0];
    assert!(matches!(
        tiny_scale.evaluate_basis_jet2(&[1.0, 0.5]),
        Err(DiscontinuousDmlError::InvalidInput(_))
    ));

    let x_dual = [Dual::<2>::variable(1.0, 0), Dual::<2>::variable(0.5, 1)];
    assert!(matches!(
        tiny_scale.evaluate_basis_jet2(&x_dual),
        Err(DiscontinuousDmlError::InvalidInput(_))
    ));

    let guard = TapeScope::guard_with_capacity(512);
    let x_tv = TapeScope::with_active(|t| [t.variable(1.0), t.variable(0.5)]);
    let snap = TapeScope::with_active(|t| t.len());
    assert!(matches!(
        tiny_scale.evaluate_basis_jet2(&x_tv),
        Err(DiscontinuousDmlError::InvalidInput(_))
    ));
    assert_eq!(
        TapeScope::with_active(|t| t.len()),
        snap,
        "failed evaluate_basis_jet2 must roll back active ArenaTape"
    );
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}
