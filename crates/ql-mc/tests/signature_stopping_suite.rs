use ql_ad::{Dual, Dual2, Real, TapeScope, TapeVar};
use ql_mc::*;

/// Reference CRR binomial Bermudan option value with `substeps_per_exercise` binomial steps
/// between each of the `n_exercise_dates` discrete Bermudan exercise opportunities.
#[allow(clippy::too_many_arguments)]
fn crr_bermudan_reference(
    spot: f64,
    strike: f64,
    rate: f64,
    div: f64,
    vol: f64,
    maturity: f64,
    n_exercise_dates: usize,
    substeps_per_exercise: usize,
    is_call: bool,
) -> f64 {
    let total_steps = n_exercise_dates * substeps_per_exercise;
    let dt = maturity / (total_steps as f64);
    let u = (vol * dt.sqrt()).exp();
    let d = 1.0 / u;
    let df = (-rate * dt).exp();
    let p = (((rate - div) * dt).exp() - d) / (u - d);
    let q = 1.0 - p;

    let mut values = (0..=total_steps)
        .map(|j| {
            let s = spot * u.powi(j as i32) * d.powi((total_steps - j) as i32);
            if is_call {
                (s - strike).max(0.0)
            } else {
                (strike - s).max(0.0)
            }
        })
        .collect::<Vec<_>>();

    for step in (0..total_steps).rev() {
        let is_bermudan_date = step % substeps_per_exercise == 0;
        for j in 0..=step {
            let cont = df * (p * values[j + 1] + q * values[j]);
            if is_bermudan_date {
                let s = spot * u.powi(j as i32) * d.powi((step - j) as i32);
                let ex = if is_call {
                    (s - strike).max(0.0)
                } else {
                    (strike - s).max(0.0)
                };
                values[j] = cont.max(ex);
            } else {
                values[j] = cont;
            }
        }
    }
    values[0]
}

#[test]
fn chen_identity_time_reversal_and_lyndon_log_signature_dimensions() {
    // 1. Exact Witt dimensions for Lyndon log-signature basis:
    // c = 2 -> [2, 3, 5, 8], c = 3 -> [3, 6, 14, 32] for N = 1, 2, 3, 4.
    let expected_c2 = [2usize, 3, 5, 8];
    let expected_c3 = [3usize, 6, 14, 32];
    for (lvl, &exp_d) in (1..=4).zip(expected_c2.iter()) {
        assert_eq!(log_signature_dimension(2, lvl).unwrap(), exp_d);
        assert_eq!(LyndonBasis::new(2, lvl).unwrap().dimension(), exp_d);
    }
    for (lvl, &exp_d) in (1..=4).zip(expected_c3.iter()) {
        assert_eq!(log_signature_dimension(3, lvl).unwrap(), exp_d);
        assert_eq!(LyndonBasis::new(3, lvl).unwrap().dimension(), exp_d);
    }

    // 2. Chen's identity S^{<=4}(X * Y) = S^{<=4}(X) \otimes S^{<=4}(Y) in c = 3.
    let path_x = vec![
        vec![0.0, 1.0, -0.5],
        vec![0.25, 1.35, -0.15],
        vec![0.55, 0.90, 0.40],
        vec![0.80, 1.60, 0.10],
    ];
    let path_y = vec![
        vec![0.80, 1.60, 0.10],
        vec![1.05, 1.20, -0.35],
        vec![1.40, 2.05, 0.55],
        vec![1.75, 1.75, 0.25],
    ];
    let mut path_xy = path_x.clone();
    path_xy.extend_from_slice(&path_y[1..]);

    let sig_x = compute_path_signatures(&path_x, 4).unwrap().pop().unwrap();
    let sig_y = compute_path_signatures(&path_y, 4).unwrap().pop().unwrap();
    let sig_xy = compute_path_signatures(&path_xy, 4).unwrap().pop().unwrap();
    let prod_xy = tensor_product_truncated(&sig_x, &sig_y, 3, 4).unwrap();

    assert_eq!(sig_xy.len(), signature_dimension(3, 4).unwrap());
    for (a, b) in sig_xy.iter().zip(prod_xy.iter()) {
        assert!(
            (a - b).abs() < 1e-13,
            "Chen identity mismatch: {a} vs {b} (diff={})",
            (a - b).abs()
        );
    }

    // 3. Inverse / time-reversal identity: S^{<=4}(X) \otimes S^{<=4}(\overleftarrow{X}) = 1.
    let mut path_x_rev = path_x.clone();
    path_x_rev.reverse();
    let sig_x_rev = compute_path_signatures(&path_x_rev, 4)
        .unwrap()
        .pop()
        .unwrap();
    let should_be_id = tensor_product_truncated(&sig_x, &sig_x_rev, 3, 4).unwrap();
    let id = identity_signature(3, 4).unwrap();
    for (idx, (a, b)) in should_be_id.iter().zip(id.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-13,
            "time-reversal inverse mismatch at {idx}: {a} vs {b}"
        );
    }

    // 4. Exact Lie roundtrip: Lyndon coordinates reconstruct tensor_log_truncated(S) and exp(log(S)) == S.
    let basis = LyndonBasis::new(3, 4).unwrap();
    let lyndon_coords = extract_log_signature_lyndon(&sig_xy, 3, 4).unwrap();
    assert_eq!(lyndon_coords.len(), 32);
    let log_direct = tensor_log_truncated(&sig_xy, 3, 4).unwrap();
    let log_reconstructed = basis.reconstruct_lie_tensor(&lyndon_coords).unwrap();
    for (idx, (a, b)) in log_direct.iter().zip(log_reconstructed.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-13,
            "Lyndon Lie reconstruction mismatch at {idx}: {a} vs {b}"
        );
    }
    let exp_log_sig = tensor_exp_truncated(&log_reconstructed, 3, 4).unwrap();
    for (idx, (a, b)) in sig_xy.iter().zip(exp_log_sig.iter()).enumerate() {
        assert!(
            (a - b).abs() < 1e-13,
            "exp(log(S)) roundtrip mismatch at {idx}: {a} vs {b}"
        );
    }
}

#[test]
fn differentiable_lyndon_projection_retains_zero_primal_tangents() {
    let c = Dual::<1>::from_value;
    let x = Dual::<1>::variable(0.0, 0);
    let path = [[c(0.0), c(0.0)], [x, c(0.0)], [x, c(2.0)]];
    let basis = LyndonBasis::new(2, 5).unwrap();
    let sig = compute_path_signatures_real(&path, 5)
        .unwrap()
        .pop()
        .unwrap();
    let coords = basis.extract_real(&sig).unwrap();
    // The [0,1] area coordinate of this L-shaped path is x * 2 / 2.
    assert_eq!(coords[2].val, 0.0);
    assert_eq!(coords[2].d[0], 1.0);

    let evaluate = |x: f64| {
        let path = [vec![0.0, 0.0], vec![x, 0.0], vec![x, 2.0]];
        let sig = compute_path_signatures(&path, 5).unwrap().pop().unwrap();
        basis.extract(&sig).unwrap()
    };
    let h = 1e-5;
    let (base, up, down) = (evaluate(0.0), evaluate(h), evaluate(-h));
    for (i, coord) in coords.iter().enumerate() {
        assert_eq!(coord.val, base[i]);
        assert!((coord.d[0] - (up[i] - down[i]) / (2.0 * h)).abs() < 1e-9);
    }
}

#[test]
fn signature_arithmetic_rejects_nonfinite_values_and_tangents() {
    let extreme = [[-f64::MAX, 0.0], [f64::MAX, 0.0]];
    assert!(matches!(
        compute_path_signatures_real(&extreme, 1),
        Err(SignatureStoppingError::InvalidInput(_))
    ));
    let x = Dual::<1> {
        val: 2.0,
        d: [f64::NAN],
    };
    let basis = LyndonBasis::new(2, 1).unwrap();
    assert!(matches!(
        basis.extract_real(&[Dual::one(), x, Dual::zero()]),
        Err(SignatureStoppingError::InvalidInput(_))
    ));
    let steep = Dual::<1> {
        val: 4.0,
        d: [f64::MAX],
    };
    let zero = Dual::zero();
    assert!(compute_path_signatures_real(&[[zero, zero], [steep, zero]], 2).is_err());
    let mut sig = [zero; 7];
    sig[0] = Dual::one();
    sig[1] = steep;
    sig[2] = Dual::from_value(4.0);
    let basis = LyndonBasis::new(2, 2).unwrap();
    assert!(basis.extract_real(&sig).is_err());
    // The [0,0] log coefficient overflows even though it is not a Lyndon word.
    let hidden_overflow = [1.0, 1e200, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(basis.extract(&hidden_overflow).is_err());
    assert!(tensor_log_truncated(&hidden_overflow, 2, 2).is_err());
    assert!(tensor_product_truncated(&hidden_overflow, &hidden_overflow, 2, 2).is_err());
    let mut inc = hidden_overflow;
    inc[0] = 0.0;
    assert!(tensor_exp_truncated(&inc, 2, 2).is_err());
    let mut prefix = identity_signature(2, 2).unwrap();
    assert!(step_signature(&mut prefix, &inc[1..3], 2, 2).is_err());
    assert_eq!(prefix, identity_signature(2, 2).unwrap());
}

#[test]
fn failed_signature_arithmetic_rolls_back_the_active_tape() {
    let guard = TapeScope::guard();
    let x = TapeScope::with_active(|t| t.input(1e200));
    TapeScope::set_mark();
    let y = x * 2.0;
    let zero = TapeVar::from_f64(0.0);
    let snapshot = || TapeScope::with_active(|t| (t.len(), t.mark()));
    let before = snapshot();
    // The first step is representable, then the second-order terms overflow.
    let path = [[zero, zero], [zero, TapeVar::one()], [x, x]];
    assert!(compute_path_signatures_real(&path, 2).is_err());
    assert_eq!(snapshot(), before);
    let basis = LyndonBasis::new(2, 2).unwrap();
    let sig = [TapeVar::one(), x, x, zero, zero, zero, zero];
    assert!(basis.extract_real(&sig).is_err());
    assert_eq!(snapshot(), before);
    assert_eq!(guard.stop().unwrap().gradient_from(y).gradient(x), 2.0);
}

#[test]
fn fbm_non_markovian_optimal_stopping_and_brownian_zero_benchmark() {
    // Part A: Standard Brownian motion H = 0.5 -> sup_tau E[W_tau] = 0 by Optional Sampling.
    let bm_train = simulate_fbm_cholesky(0.5, 40, 1.0, 4_096, true, 101).unwrap();
    let bm_eval = simulate_fbm_cholesky(0.5, 40, 1.0, 4_096, true, 202).unwrap();
    let primal_cfg_bm = SignaturePrimalConfig {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::TimeState,
        itm_only: false,
        allow_exercise_at_zero: true,
        discount_rate: 0.0,
        ridge_lambda: 1e-3,
    };
    let dual_cfg_bm = SignatureDualConfig {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::TimeState,
        discount_rate: 0.0,
        allow_exercise_at_zero: true,
        dual_lambda: 1e-5,
        lse_temperatures: vec![0.1, 0.02, 0.004],
        max_iters_per_stage: 60,
    };
    let bm_bounds = solve_signature_primal_dual_bounds(
        &bm_train,
        &bm_eval,
        &primal_cfg_bm,
        &dual_cfg_bm,
        |_step, _t, x| x[0],
    )
    .unwrap();
    assert!(
        bm_bounds.lower_bound.abs() < 2.5 * bm_bounds.lower_se + 1.5e-2,
        "BM H=0.5 primal lower={} se={}",
        bm_bounds.lower_bound,
        bm_bounds.lower_se
    );
    assert!(
        bm_bounds.upper_bound >= -2.5 * bm_bounds.upper_se - 5e-3 && bm_bounds.upper_bound < 3.5e-2,
        "BM H=0.5 dual upper={} se={}",
        bm_bounds.upper_bound,
        bm_bounds.upper_se
    );
    assert!(bm_bounds.max_martingale_drift_abs < 5e-3);

    // Part B: Rough non-Markovian fBm H = 0.2 (anti-persistent).
    let n_steps = 50;
    let fbm_train = simulate_fbm_cholesky(0.2, n_steps, 1.0, 4_096, true, 1_337).unwrap();
    let fbm_eval = simulate_fbm_cholesky(0.2, n_steps, 1.0, 4_096, true, 2_337).unwrap();

    // Markovian N=1 state-only LSM (cannot see past increments):
    let markov_n1_cfg = SignaturePrimalConfig {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 1,
        augmentation: StateAugmentationMode::TimeState,
        itm_only: false,
        allow_exercise_at_zero: true,
        discount_rate: 0.0,
        ridge_lambda: 1e-4,
    };
    let markov_n1 =
        solve_signature_primal_stopping(&fbm_train, &fbm_eval, &markov_n1_cfg, |_step, _t, x| x[0])
            .unwrap();

    // Signature Primal + Martingale Dual (N = 3, TimeState):
    let sig_primal_cfg = SignaturePrimalConfig {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::TimeState,
        itm_only: false,
        allow_exercise_at_zero: true,
        discount_rate: 0.0,
        ridge_lambda: 1e-4,
    };
    let sig_dual_cfg = SignatureDualConfig {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::TimeState,
        discount_rate: 0.0,
        allow_exercise_at_zero: true,
        dual_lambda: 1e-5,
        lse_temperatures: vec![0.1, 0.02, 0.004],
        max_iters_per_stage: 60,
    };
    let fbm_h02 = solve_signature_primal_dual_bounds(
        &fbm_train,
        &fbm_eval,
        &sig_primal_cfg,
        &sig_dual_cfg,
        |_step, _t, x| x[0],
    )
    .unwrap();

    println!(
        "fBm H=0.2 (L=50): markov_n1={:.4}, sig_L={:.4} (se={:.4}), sig_U={:.4} (se={:.4}), drift={:.6}",
        markov_n1.lower_bound,
        fbm_h02.lower_bound,
        fbm_h02.lower_se,
        fbm_h02.upper_bound,
        fbm_h02.upper_se,
        fbm_h02.max_martingale_drift_abs
    );

    assert!(
        fbm_h02.lower_bound > 0.52 && fbm_h02.lower_bound > markov_n1.lower_bound + 0.20,
        "H=0.2 Signature N=3 ({}) must strongly outperform Markovian N=1 ({})",
        fbm_h02.lower_bound,
        markov_n1.lower_bound
    );
    assert!(
        fbm_h02.max_martingale_drift_abs < 5e-3,
        "H=0.2 martingale drift {} exceeded 5e-3",
        fbm_h02.max_martingale_drift_abs
    );
    let se_h02 = fbm_h02.lower_se.hypot(fbm_h02.upper_se);
    assert!(
        fbm_h02.lower_bound <= fbm_h02.upper_bound + 2.5 * se_h02,
        "H=0.2 primal-dual ordering violated: L={} U={} se={}",
        fbm_h02.lower_bound,
        fbm_h02.upper_bound,
        se_h02
    );

    // Part C: Persistent non-Markovian fBm H = 0.75 where naive ITM Markovian LSM (stopping only when B_t^H > 0)
    // severely underperforms (< 0.08, in fact <= 0) while full-history Signature N=3 achieves > 0.20 (~0.23-0.25)!
    let fbm75_train = simulate_fbm_cholesky(0.75, 50, 1.0, 4_096, true, 3_337).unwrap();
    let fbm75_eval = simulate_fbm_cholesky(0.75, 50, 1.0, 4_096, true, 4_337).unwrap();

    let naive_itm_markov_cfg = SignaturePrimalConfig {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 1,
        augmentation: StateAugmentationMode::TimeState,
        itm_only: true,
        allow_exercise_at_zero: true,
        discount_rate: 0.0,
        ridge_lambda: 1e-4,
    };
    let naive_itm_75 = solve_signature_primal_stopping(
        &fbm75_train,
        &fbm75_eval,
        &naive_itm_markov_cfg,
        |_step, _t, x| x[0],
    )
    .unwrap();
    assert!(
        naive_itm_75.lower_bound < 0.08,
        "ITM-restricted Markovian N=1 on persistent fBm must be < 0.08, got {}",
        naive_itm_75.lower_bound
    );

    let fbm_h75 = solve_signature_primal_dual_bounds(
        &fbm75_train,
        &fbm75_eval,
        &sig_primal_cfg,
        &sig_dual_cfg,
        |_step, _t, x| x[0],
    )
    .unwrap();
    println!(
        "fBm H=0.75 (L=50): itm_markov={:.4}, sig_L={:.4} (se={:.4}), sig_U={:.4} (se={:.4}), drift={:.6}",
        naive_itm_75.lower_bound,
        fbm_h75.lower_bound,
        fbm_h75.lower_se,
        fbm_h75.upper_bound,
        fbm_h75.upper_se,
        fbm_h75.max_martingale_drift_abs
    );
    assert!(
        fbm_h75.lower_bound > 0.20,
        "H=0.75 Signature N=3 primal should exceed 0.20, got {}",
        fbm_h75.lower_bound
    );
    assert!(fbm_h75.max_martingale_drift_abs < 5e-3);
    let se_h75 = fbm_h75.lower_se.hypot(fbm_h75.upper_se);
    assert!(fbm_h75.lower_bound <= fbm_h75.upper_bound + 2.5 * se_h75);
}

#[test]
fn black_scholes_bermudan_put_brackets_crr_reference() {
    let spot = 100.0;
    let strike = 100.0;
    let rate = 0.05;
    let div = 0.0;
    let vol = 0.20;
    let maturity = 1.0;
    let n_steps = 16;

    let v_ref = crr_bermudan_reference(spot, strike, rate, div, vol, maturity, n_steps, 100, false);

    let train =
        simulate_gbm_batch(spot, vol, rate, div, n_steps, maturity, 6_000, true, 501).unwrap();
    let eval =
        simulate_gbm_batch(spot, vol, rate, div, n_steps, maturity, 8_000, true, 601).unwrap();

    let primal_cfg = SignaturePrimalConfig {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        itm_only: true,
        allow_exercise_at_zero: true,
        discount_rate: rate,
        ridge_lambda: 1e-4,
    };
    let dual_cfg = SignatureDualConfig {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        discount_rate: rate,
        allow_exercise_at_zero: true,
        dual_lambda: 1e-5,
        lse_temperatures: vec![0.1, 0.02, 0.004],
        max_iters_per_stage: 60,
    };

    let rep =
        solve_signature_primal_dual_bounds(&train, &eval, &primal_cfg, &dual_cfg, |_, _, x| {
            (strike - x[0]).max(0.0)
        })
        .unwrap();

    println!(
        "BS Bermudan put: ref={v_ref:.4}, L={:.4} (se={:.4}), U={:.4} (se={:.4}), gap={:.4}",
        rep.lower_bound, rep.lower_se, rep.upper_bound, rep.upper_se, rep.duality_gap
    );

    assert!(
        rep.lower_bound <= v_ref + 2.5 * rep.lower_se,
        "primal lower {} exceeded reference {v_ref} + 2.5*se ({})",
        rep.lower_bound,
        rep.lower_se
    );
    assert!(
        v_ref <= rep.upper_bound + 2.5 * rep.upper_se,
        "reference {v_ref} exceeded dual upper {} + 2.5*se ({})",
        rep.upper_bound,
        rep.upper_se
    );
    assert!(
        rep.duality_gap < 0.35,
        "BS Bermudan put duality gap {} too wide",
        rep.duality_gap
    );
}

#[test]
fn rough_bergomi_reproduces_the_two_date_volterra_covariance() {
    // At H = 0.1, the covariance between times 1/2 and 1 is
    // 0.2 * (1/2)^0.2 * integral_0^1 (x (1 + x))^(-0.4) dx.
    let covariance = 0.258_801_519_398_313_86;
    let (h, dt, rho) = (0.1_f64, 0.5_f64, -0.7);
    let paths = simulate_rough_bergomi(100., 0.04, 1., rho, h, 0.03, 2, 1., 4, true, 42).unwrap();
    let g0 = rho * (2. * h).sqrt() * dt.powf(h) / (h + 0.5);
    let g1 = g0 * (2_f64.powf(h + 0.5) - 1.);
    let l11 = (dt.powf(2. * h) - g0 * g0).sqrt();
    let l21 = (covariance - g0 * g1) / l11;
    let l22 = (1. - g0 * g0 - g1 * g1 - l21 * l21).sqrt();
    for (dw, states) in paths.brownian_increments.iter().zip(&paths.states) {
        let expected =
            (g1 * dw[0][0] + l21 * dw[0][1] + g0 * dw[1][0] + l22 * dw[1][1]) / dt.sqrt();
        let actual = (states[2][1] / 0.04).ln() + 0.5;
        assert!((actual - expected).abs() < 5e-14, "{actual} vs {expected}");
    }
}

#[test]
fn rough_bergomi_dense_grids_preserve_singular_drivers_and_philox_pairs() {
    let (n, seed) = (252, 42);
    let rng = PhiloxRng::new(seed);
    for (h, rho) in [(0.49, -1.), (0.95, -0.7), (0.5, 1.), (0.5, -1.)] {
        let batch =
            simulate_rough_bergomi(100., 0.04, 1., rho, h, 0.03, n, 1., 2, true, seed).unwrap();
        let mut w = 0.;
        for i in 0..n {
            let z = rng.normal4(0, i as u32);
            let dw = [z[0], z[1]].map(|x| (1. / n as f64).sqrt() * x);
            assert_eq!(batch.brownian_increments[0][i], dw);
            assert_eq!(batch.brownian_increments[1][i], dw.map(|x| -x));
            w += dw[0];
            if h == 0.5 {
                let expected = 0.04 * (rho * w - 0.5 * batch.times[i + 1]).exp();
                assert!((batch.states[0][i + 1][1] / expected - 1.).abs() < 5e-14);
            }
        }
    }
}

#[test]
fn rough_bergomi_bermudan_put_primal_dual_and_log_signature_compression() {
    let s0 = 100.0;
    let strike = 100.0;
    let v0 = 0.04;
    let eta = 1.5;
    let rho = -0.7;
    let hurst = 0.1;
    let rate = 0.05;
    let maturity = 1.0;
    let n_steps = 16;

    let train = simulate_rough_bergomi(
        s0, v0, eta, rho, hurst, rate, n_steps, maturity, 3_000, true, 777,
    )
    .unwrap();
    let eval = simulate_rough_bergomi(
        s0, v0, eta, rho, hurst, rate, n_steps, maturity, 4_000, true, 888,
    )
    .unwrap();

    // Verify risk-neutral forward variance E[v_T] == v0 and discounted spot martingale E[e^{-rT} S_T] == S_0:
    let mean_vt =
        eval.states.iter().map(|p| p[n_steps][1]).sum::<f64>() / (eval.states.len() as f64);
    let disc_st = eval
        .states
        .iter()
        .map(|p| (-rate * maturity).exp() * p[n_steps][0])
        .collect::<Vec<_>>();
    let mean_disc_st = disc_st.iter().sum::<f64>() / (disc_st.len() as f64);
    assert!(
        (mean_vt - v0).abs() < 4e-3,
        "rBergomi terminal variance mean {mean_vt} drifted from v0={v0}"
    );
    assert!(
        (mean_disc_st - s0).abs() < 0.8,
        "rBergomi discounted terminal spot {mean_disc_st} drifted from s0={s0}"
    );

    let primal_sig_cfg = SignaturePrimalConfig {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        itm_only: true,
        allow_exercise_at_zero: true,
        discount_rate: rate,
        ridge_lambda: 1e-3,
    };
    let primal_logsig_cfg = SignaturePrimalConfig {
        basis_kind: SignatureBasisKind::TruncatedLogSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        itm_only: true,
        allow_exercise_at_zero: true,
        discount_rate: rate,
        ridge_lambda: 1e-3,
    };
    let dual_logsig_cfg = SignatureDualConfig {
        basis_kind: SignatureBasisKind::TruncatedLogSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        discount_rate: rate,
        allow_exercise_at_zero: true,
        dual_lambda: 1e-4,
        lse_temperatures: vec![0.1, 0.02, 0.004],
        max_iters_per_stage: 50,
    };

    let sig_primal = solve_signature_primal_stopping(&train, &eval, &primal_sig_cfg, |_, _, x| {
        (strike - x[0]).max(0.0)
    })
    .unwrap();
    let logsig_bounds = solve_signature_primal_dual_bounds(
        &train,
        &eval,
        &primal_logsig_cfg,
        &dual_logsig_cfg,
        |_, _, x| (strike - x[0]).max(0.0),
    )
    .unwrap();

    println!(
        "rBergomi H=0.1: sig_L={:.4} (dim={}), logsig_L={:.4} (dim={}), logsig_U={:.4} (se_L={:.4}, se_U={:.4})",
        sig_primal.lower_bound,
        sig_primal.feature_dimension,
        logsig_bounds.lower_bound,
        logsig_bounds.primal.feature_dimension,
        logsig_bounds.upper_bound,
        logsig_bounds.lower_se,
        logsig_bounds.upper_se,
    );

    assert!(
        logsig_bounds.primal.feature_dimension * 2 < sig_primal.feature_dimension,
        "TruncatedLogSignature feature dim ({}) must be < half of TruncatedSignature dim ({})",
        logsig_bounds.primal.feature_dimension,
        sig_primal.feature_dimension
    );
    let diff_primal = (sig_primal.lower_bound - logsig_bounds.lower_bound).abs();
    assert!(
        diff_primal < 2.5 * sig_primal.lower_se.hypot(logsig_bounds.lower_se) + 0.12,
        "Log-signature primal {} should closely match full signature primal {}",
        logsig_bounds.lower_bound,
        sig_primal.lower_bound
    );
    let combined_se = logsig_bounds.lower_se.hypot(logsig_bounds.upper_se);
    assert!(
        logsig_bounds.lower_bound <= logsig_bounds.upper_bound + 2.5 * combined_se,
        "rBergomi primal-dual ordering violated: L={} U={} se={}",
        logsig_bounds.lower_bound,
        logsig_bounds.upper_bound,
        combined_se
    );
}

#[test]
fn envelope_ad_dual_dual2_and_arena_tape_greeks_match_crn_fd() {
    let n_steps = 12;
    let n_train = 3_000;
    let n_eval = 6_000;
    let make_f64_spec = |spot: f64, vol: f64, rate: f64| SignatureBermudanSpec {
        spot,
        strike: 100.0,
        rate,
        dividend: 0.01,
        vol,
        maturity: 1.0,
        is_call: false,
        n_steps,
        n_train_paths: n_train,
        n_eval_paths: n_eval,
        antithetic: true,
        seed: 9_001,
        basis_kind: SignatureBasisKind::TruncatedLogSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        ridge_lambda: 1e-3,
        compute_dual: false,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.25,
        payoff_smoothing_width: 0.25,
    };

    let s0 = 100.0;
    let vol0 = 0.22;
    let r0 = 0.04;

    let small = SignatureBermudanSpec {
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 1,
        n_steps: 2,
        n_train_paths: 64,
        n_eval_paths: 5,
        compute_dual: true,
        seed: 77_182,
        payoff_smoothing_width: 0.5,
        ..make_f64_spec(s0, vol0, r0)
    };
    let odd = price_signature_bermudan_option(&small).unwrap();
    assert!(odd.dual_exact_upper_bound.unwrap() <= odd.dual_smooth_value.unwrap() + 1e-9);

    // 1. Forward-mode Dual<3> sensitivities (Delta, Vega, Rho) + smooth Dual envelope:
    let dual_spec = SignatureBermudanSpec {
        spot: Dual::<3>::variable(s0, 0),
        strike: Dual::<3>::from_f64(100.0),
        rate: Dual::<3>::variable(r0, 2),
        dividend: Dual::<3>::from_f64(0.01),
        vol: Dual::<3>::variable(vol0, 1),
        maturity: Dual::<3>::from_f64(1.0),
        is_call: false,
        n_steps,
        n_train_paths: n_train,
        n_eval_paths: n_eval,
        antithetic: true,
        seed: 9_001,
        basis_kind: SignatureBasisKind::TruncatedLogSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        ridge_lambda: 1e-3,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.25,
        payoff_smoothing_width: 0.25,
    };
    let dual_res = price_signature_bermudan_option(&dual_spec).unwrap();
    let delta_ad = dual_res.primal_value.d[0];
    let vega_ad = dual_res.primal_value.d[1];
    let rho_ad = dual_res.primal_value.d[2];

    // 2. Bumped CRN central finite differences AND exact CRR binomial Bermudan Greeks:
    let hs = 1.0;
    let hv = 1.5e-2;
    let hr = 2.0e-2;
    let fd_delta = (price_signature_bermudan_option(&make_f64_spec(s0 + hs, vol0, r0))
        .unwrap()
        .primal_value
        - price_signature_bermudan_option(&make_f64_spec(s0 - hs, vol0, r0))
            .unwrap()
            .primal_value)
        / (2.0 * hs);
    let fd_vega = (price_signature_bermudan_option(&make_f64_spec(s0, vol0 + hv, r0))
        .unwrap()
        .primal_value
        - price_signature_bermudan_option(&make_f64_spec(s0, vol0 - hv, r0))
            .unwrap()
            .primal_value)
        / (2.0 * hv);
    let fd_rho = (price_signature_bermudan_option(&make_f64_spec(s0, vol0, r0 + hr))
        .unwrap()
        .primal_value
        - price_signature_bermudan_option(&make_f64_spec(s0, vol0, r0 - hr))
            .unwrap()
            .primal_value)
        / (2.0 * hr);

    let crr_delta =
        (crr_bermudan_reference(s0 + 1e-2, 100.0, r0, 0.01, vol0, 1.0, n_steps, 80, false)
            - crr_bermudan_reference(s0 - 1e-2, 100.0, r0, 0.01, vol0, 1.0, n_steps, 80, false))
            / 2e-2;
    let crr_vega =
        (crr_bermudan_reference(s0, 100.0, r0, 0.01, vol0 + 1e-4, 1.0, n_steps, 80, false)
            - crr_bermudan_reference(s0, 100.0, r0, 0.01, vol0 - 1e-4, 1.0, n_steps, 80, false))
            / 2e-4;
    let crr_rho =
        (crr_bermudan_reference(s0, 100.0, r0 + 1e-4, 0.01, vol0, 1.0, n_steps, 80, false)
            - crr_bermudan_reference(s0, 100.0, r0 - 1e-4, 0.01, vol0, 1.0, n_steps, 80, false))
            / 2e-4;

    println!(
        "Bermudan Greeks: Delta(AD={delta_ad:.4}, CRN_FD={fd_delta:.4}, CRR={crr_delta:.4}), Vega(AD={vega_ad:.4}, CRN_FD={fd_vega:.4}, CRR={crr_vega:.4}), Rho(AD={rho_ad:.4}, CRN_FD={fd_rho:.4}, CRR={crr_rho:.4})"
    );

    assert!(
        (delta_ad - crr_delta).abs() < 2e-2 && (delta_ad - fd_delta).abs() < 3.5e-2,
        "Delta mismatch: AD={delta_ad} FD={fd_delta} CRR={crr_delta}"
    );
    assert!(
        (vega_ad - crr_vega).abs() < 1.5 && (vega_ad - fd_vega).abs() < 2.5,
        "Vega mismatch: AD={vega_ad} FD={fd_vega} CRR={crr_vega}"
    );
    assert!(
        (rho_ad - crr_rho).abs() < 2.0 && (rho_ad - fd_rho).abs() < 3.5,
        "Rho mismatch: AD={rho_ad} FD={fd_rho} CRR={crr_rho}"
    );

    // 3. Second-order Dual2<2> sensitivities (Gamma & Volga finite, positive, and consistent):
    let dual2_spec = SignatureBermudanSpec {
        spot: Dual2::<2>::variable(s0, 0),
        strike: Dual2::<2>::from_f64(100.0),
        rate: Dual2::<2>::from_f64(r0),
        dividend: Dual2::<2>::from_f64(0.01),
        vol: Dual2::<2>::variable(vol0, 1),
        maturity: Dual2::<2>::from_f64(1.0),
        is_call: false,
        n_steps,
        n_train_paths: n_train,
        n_eval_paths: n_eval,
        antithetic: true,
        seed: 9_001,
        basis_kind: SignatureBasisKind::TruncatedLogSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        ridge_lambda: 1e-3,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.25,
        payoff_smoothing_width: 0.25,
    };
    let dual2_res = price_signature_bermudan_option(&dual2_spec).unwrap();
    assert!((dual2_res.primal_value.d1[0] - delta_ad).abs() < 1e-12);
    assert!((dual2_res.primal_value.d1[1] - vega_ad).abs() < 1e-12);
    assert!(
        dual2_res.primal_value.d2[0][0] > 0.0 && dual2_res.primal_value.d2[0][0].is_finite(),
        "Dual2 smooth primal Gamma must be positive and finite, got {}",
        dual2_res.primal_value.d2[0][0]
    );
    let dual_env = dual2_res.dual_smooth_value.unwrap();
    assert!(dual_env.all_lanes_finite() && dual_env.d2[0][0] > 0.0);
    // At a two-date tie the smooth maximum has curvature 1/(4 tau)
    // in the payoff difference. Only the contracted curvature fits f64.
    let sharp = SignatureBermudanSpec {
        spot: Dual2::from_f64(1e-150),
        strike: Dual2::zero(),
        rate: Dual2::zero(),
        dividend: Dual2::zero(),
        vol: Dual2::variable(0., 1),
        is_call: true,
        n_steps: 1,
        n_train_paths: 4,
        n_eval_paths: 2,
        seed: 0,
        dual_smooth_tau: 1e-310,
        payoff_smoothing_width: 0.,
        ..dual2_spec.clone()
    };
    let value = price_signature_bermudan_option(&sharp)
        .unwrap()
        .dual_smooth_value
        .unwrap();
    let z = PhiloxRng::new(1_000_000).normal4(0, 0)[0];
    let s = sharp.spot.val;
    let expected = 0.5 * s * (z * z - 1.) + 0.25 * s * s * z * z / sharp.dual_smooth_tau;
    assert!((value.d2[1][1] / expected - 1.).abs() < 1e-14);
    for width in [1e-170, 1e160, 1e308] {
        let flat = SignatureBermudanSpec {
            rate: Dual2::zero(),
            dividend: Dual2::zero(),
            vol: Dual2::zero(),
            n_steps: 1,
            n_train_paths: 4,
            n_eval_paths: 5,
            compute_dual: false,
            payoff_smoothing_width: width,
            ..dual2_spec.clone()
        };
        let price = price_signature_bermudan_option(&flat).unwrap().primal_value;
        assert!((price.val / width - 0.5).abs() < 1e-14);
        assert_eq!(price.d1[0], -0.5);
        assert!((price.d2[0][0] * width - 0.5).abs() < 1e-14);
    }

    // 4. Reverse-mode ArenaTape consistency with Dual<3> to machine precision:
    let guard = TapeScope::guard();
    let s_var = TapeScope::with_active(|t| t.input(s0));
    let v_var = TapeScope::with_active(|t| t.input(vol0));
    let r_var = TapeScope::with_active(|t| t.input(r0));
    let tape_spec = SignatureBermudanSpec {
        spot: s_var,
        strike: TapeVar::from_f64(100.0),
        rate: r_var,
        dividend: TapeVar::from_f64(0.01),
        vol: v_var,
        maturity: TapeVar::from_f64(1.0),
        is_call: false,
        n_steps,
        n_train_paths: n_train,
        n_eval_paths: n_eval,
        antithetic: true,
        seed: 9_001,
        basis_kind: SignatureBasisKind::TruncatedLogSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        ridge_lambda: 1e-3,
        compute_dual: false,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.25,
        payoff_smoothing_width: 0.25,
    };
    let tape_res = price_signature_bermudan_option(&tape_spec).unwrap();
    let tape = guard.stop().expect("active ArenaTape");
    let adj = tape.gradient_from(tape_res.primal_value);

    assert!((tape_res.primal_value.val() - dual_res.primal_value.val).abs() < 1e-12);
    assert!((adj.gradient(s_var) - delta_ad).abs() < 1e-10);
    assert!((adj.gradient(v_var) - vega_ad).abs() < 1e-10);
    assert!((adj.gradient(r_var) - rho_ad).abs() < 1e-10);
}

fn terminal_batch(payoffs: &[f64]) -> NonMarkovianPathBatch {
    NonMarkovianPathBatch {
        times: vec![0.0, 1.0],
        states: payoffs.iter().map(|&x| vec![vec![0.0], vec![x]]).collect(),
        brownian_increments: vec![vec![vec![0.0]]; payoffs.len()],
        antithetic: true,
    }
}

#[test]
fn signature_bounds_share_path_cashflows_even_with_different_bases() {
    let train = simulate_gbm_batch(100., 0.2, 0.02, 0., 4, 20., 16, true, 1).unwrap();
    let eval = simulate_gbm_batch(100., 0.2, 0.02, 0., 4, 20., 10, true, 2).unwrap();
    let payoff = |_: usize, _: f64, x: &[f64]| (100. - x[0]).max(0.);
    let primal = SignaturePrimalConfig {
        discount_rate: 0.02,
        ..Default::default()
    };
    for kind in [
        SignatureBasisKind::TruncatedSignature,
        SignatureBasisKind::TruncatedLogSignature,
    ] {
        let dual = SignatureDualConfig {
            basis_kind: kind,
            discount_rate: primal.discount_rate,
            truncation_level: primal.truncation_level,
            augmentation: primal.augmentation,
            max_iters_per_stage: 5,
            ..Default::default()
        };
        let calls = std::cell::Cell::new(0);
        let both = solve_signature_primal_dual_bounds(&train, &eval, &primal, &dual, |j, t, x| {
            calls.set(calls.get() + 1);
            payoff(j, t, x)
        })
        .unwrap();
        assert_eq!(calls.get(), (16 + 10) * 5);
        assert_eq!(
            both.primal,
            solve_signature_primal_stopping(&train, &eval, &primal, payoff).unwrap()
        );
        assert_eq!(
            both.dual,
            solve_signature_dual_stopping(&train, &eval, &dual, payoff).unwrap()
        );
    }
}

#[test]
fn signature_stopping_weights_every_evaluation_path_once() {
    let train = terminal_batch(&[0.0, 1.0, 2.0, 3.0]);
    let primal = SignaturePrimalConfig {
        allow_exercise_at_zero: false,
        ..Default::default()
    };
    let dual = SignatureDualConfig {
        allow_exercise_at_zero: false,
        ..Default::default()
    };
    for (values, mean, se) in [
        (&[1.0, 3.0, 8.0][..], 4.0, (88.5_f64 / 9.0).sqrt()),
        (&[1.0, 3.0, 5.0, 7.0, 9.0], 5.0, (73.0_f64 / 25.0).sqrt()),
        (&[1e308, 1e308], 1e308, 0.0),
        // Pair means 10^16 and 10^16 + 1 have standard error 1/2.
        (&[1e16, 1e16, 1e16, 1e16 + 2.], 1e16, 0.5),
        (&[1e20, 1., -1e20, 0.], 0.25, 5e19),
    ] {
        let report = solve_signature_primal_dual_bounds(
            &train,
            &terminal_batch(values),
            &primal,
            &dual,
            |_, _, x| x[0],
        )
        .unwrap();
        assert_eq!(
            (
                report.lower_bound,
                report.upper_bound,
                report.point_estimate
            ),
            (mean, mean, mean)
        );
        assert_eq!(report.duality_gap, 0.0);
        assert!((report.lower_se - se).abs() < 1e-14);
        assert_eq!(report.lower_se, report.upper_se);
    }
}

#[test]
fn one_in_the_money_path_fits_a_constant_instead_of_skipping_exercise() {
    let mut batch = terminal_batch(&[0.0; 4]);
    batch.times.insert(1, 0.5);
    for (p, path) in batch.states.iter_mut().enumerate() {
        path.insert(1, vec![if p == 0 { 10.0 } else { 0.0 }]);
        batch.brownian_increments[p].push(vec![0.0]);
    }
    let report = solve_signature_primal_stopping(
        &batch,
        &batch,
        &SignaturePrimalConfig::default(),
        |_, _, x| x[0],
    )
    .unwrap();
    assert_eq!(report.lower_bound, 2.5);
    assert_eq!(report.eval_stopping_steps, [1, 2, 2, 2]);
}

#[test]
fn signature_dual_honors_the_temperature_schedule_and_iteration_cap() {
    let mut paths = terminal_batch(&[1., 3., 1., 3.]);
    for (p, noise) in paths.brownian_increments.iter_mut().enumerate() {
        noise[0][0] = if p % 2 == 0 { -1. } else { 1. };
    }
    let config = SignatureDualConfig {
        max_iters_per_stage: 0,
        ..Default::default()
    };
    let frozen = solve_signature_dual_stopping(&paths, &paths, &config, |_, _, x| x[0]).unwrap();
    assert!(frozen.weights.iter().all(|&x| x == 0.));
    for tau in [1e-10, f64::from_bits(1), 1e308] {
        let config = SignatureDualConfig {
            lse_temperatures: vec![0.1, tau],
            ..Default::default()
        };
        let tied = solve_signature_dual_stopping(&paths, &paths, &config, |_, _, _| 1.).unwrap();
        assert_eq!(
            tied.train_smooth_objective,
            1. + tau * std::f64::consts::LN_2
        );
    }
}

#[test]
fn signature_reports_preserve_units_and_reject_incompatible_bounds() {
    let mut paths = terminal_batch(&[1.0, 3.0, 1.0, 3.0]);
    let mut primal = SignaturePrimalConfig::default();
    let mut dual = SignatureDualConfig::default();
    let tied = solve_signature_dual_stopping(&paths, &paths, &dual, |_, _, _| 1.0).unwrap();
    assert_eq!(
        tied.train_smooth_objective,
        1.0 + dual.lse_temperatures.last().unwrap() * 2.0_f64.ln()
    );
    for (p, noise) in paths.brownian_increments.iter_mut().enumerate() {
        noise[0][0] = if p % 2 == 0 { -1.0 } else { 1.0 };
    }
    let solve = |p: &_, d: &_, scale| {
        solve_signature_primal_dual_bounds(&paths, &paths, p, d, |_, _, x| x[0] * scale)
    };
    let unit = solve(&primal, &dual, 1.0).unwrap();
    let mut tiny_noise = paths.clone();
    for noise in &mut tiny_noise.brownian_increments {
        noise[0][0] *= 1e-14;
    }
    let rescaled =
        solve_signature_dual_stopping(&tiny_noise, &tiny_noise, &dual, |_, _, x| x[0]).unwrap();
    assert!((rescaled.weights[0] * 1e-14 - unit.dual.weights[0]).abs() < 1e-12);
    assert_eq!(
        rescaled.train_smooth_objective,
        unit.dual.train_smooth_objective
    );
    let tiny = solve(&primal, &dual, 1e-310).unwrap();
    assert!((tiny.dual.weights[0] / 1e-310 - unit.dual.weights[0]).abs() < 1e-11);
    let scale = 1e160;
    let large = solve(&primal, &dual, scale).unwrap();
    assert_eq!(large.lower_bound / scale, unit.lower_bound);
    assert!((large.upper_bound / scale - unit.upper_bound).abs() < 1e-12);
    assert!((large.dual.weights[0] / scale - unit.dual.weights[0]).abs() < 1e-12);
    assert!(large.dual.train_smooth_objective.is_finite());
    let mut large_noise = paths.clone();
    for noise in &mut large_noise.brownian_increments {
        noise[0][0] = 1e308;
    }
    let diagnostics =
        solve_signature_dual_stopping(&paths, &large_noise, &dual, |_, _, x| x[0]).unwrap();
    for value in [
        diagnostics.max_martingale_drift_abs,
        diagnostics.max_martingale_mean_abs,
    ] {
        assert!((value / 1e308 - unit.dual.weights[0].abs()).abs() < 1e-12);
    }
    dual.allow_exercise_at_zero = false;
    assert!(solve(&primal, &dual, 1.0).is_err());
    primal.allow_exercise_at_zero = false;
    dual.discount_rate = -800.0;
    assert!(solve(&primal, &dual, 1.0).is_err());
    primal.discount_rate = -800.0;
    assert!(solve(&primal, &dual, 1.0).is_err());
}

#[test]
fn signature_grids_preserve_short_intervals_and_reject_invalid_trajectories() {
    let aug = |times: &[f64], last| {
        augment_trajectory(
            times,
            &[vec![1.0], vec![last]],
            &[0.0; 2],
            StateAugmentationMode::TimeState,
        )
    };
    assert_eq!(aug(&[0.0, 1e-16], 1.0).unwrap()[1][0], 1.0);
    assert!(aug(&[1.0, 0.0], 1.0).is_err());
    assert!(aug(&[0.0, 1.0], f64::NAN).is_err());
    let short = simulate_fbm_cholesky(0.5, 1, 1e-16, 1, false, 1).unwrap();
    assert_eq!(short.states[0][1], short.brownian_increments[0][0]);
    assert!(simulate_gbm_batch(100.0, 0.2, 0.0, 0.0, 2, f64::from_bits(1), 1, false, 1).is_err());
    assert!(simulate_gbm_batch(100.0, 0.2, 800.0, 0.0, 1, 1.0, 1, false, 1).is_err());
    assert!(simulate_rough_bergomi(100.0, 0.1, 0.0, 0.0, 0.5, 800.0, 1, 1.0, 1, false, 1).is_err());
}

#[test]
fn path_simulation_rejects_unrepresentable_sizes_before_allocating() {
    for (steps, paths) in [(usize::MAX, 1), (1, usize::MAX)] {
        assert!(simulate_gbm_batch(100.0, 0.2, 0.0, 0.0, steps, 1.0, paths, false, 1).is_err());
        assert!(simulate_fbm_cholesky(0.5, steps, 1.0, paths, false, 1).is_err());
        assert!(
            simulate_rough_bergomi(100.0, 0.1, 0.0, 0.0, 0.5, 0.0, steps, 1.0, paths, false, 1)
                .is_err()
        );
    }
    let too_large = (isize::MAX as usize / size_of::<f64>()).isqrt() + 1;
    for steps in [usize::MAX, too_large.div_ceil(2)] {
        assert!(matches!(
            simulate_rough_bergomi(100.0, 0.04, 1.5, -0.5, 0.1, 0.05, steps, 1.0, 2, false, 1),
            Err(SignatureStoppingError::InvalidInput(_))
        ));
    }
    assert!(matches!(
        simulate_fbm_cholesky(0.5, too_large, 1.0, 2, false, 1),
        Err(SignatureStoppingError::InvalidInput(_))
    ));
}

#[test]
fn signature_stopping_input_validation_guards() {
    assert!(matches!(
        signature_dimension(2, 0),
        Err(SignatureStoppingError::InvalidTruncationLevel(0))
    ));
    assert!(matches!(
        signature_dimension(2, MAX_SIGNATURE_LEVEL + 1),
        Err(SignatureStoppingError::InvalidTruncationLevel(lvl)) if lvl == MAX_SIGNATURE_LEVEL + 1
    ));
    assert!(signature_dimension(10, 20).is_err());
    assert!(matches!(
        signature_dimension(10, 6),
        Err(SignatureStoppingError::InvalidInput(_))
    ));
    assert!(matches!(
        signature_dimension(1, 2),
        Err(SignatureStoppingError::InvalidInput(_))
    ));
    assert!(matches!(
        simulate_fbm_cholesky(0.0, 10, 1.0, 16, false, 1),
        Err(SignatureStoppingError::InvalidHurstExponent(_))
    ));
    assert!(matches!(
        simulate_fbm_cholesky(1.0, 10, 1.0, 16, false, 1),
        Err(SignatureStoppingError::InvalidHurstExponent(_))
    ));
    assert!(matches!(
        simulate_rough_bergomi(100.0, 0.04, 1.5, -1.2, 0.1, 0.05, 10, 1.0, 16, false, 1),
        Err(SignatureStoppingError::InvalidInput(_))
    ));

    let mut bad_dual_spec = SignatureBermudanSpec {
        spot: Dual::<1>::from_value(100.0),
        strike: Dual::<1>::from_value(100.0),
        rate: Dual::<1>::from_value(0.03),
        dividend: Dual::<1>::from_value(0.0),
        vol: Dual::<1>::from_value(0.2),
        maturity: Dual::<1>::from_value(1.0),
        is_call: false,
        n_steps: 4,
        n_train_paths: 16,
        n_eval_paths: 16,
        antithetic: true,
        seed: 42,
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 2,
        augmentation: StateAugmentationMode::TimeState,
        ridge_lambda: 1e-3,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.0,
        payoff_smoothing_width: 0.0,
    };
    assert!(matches!(
        price_signature_bermudan_option(&bad_dual_spec),
        Err(SignatureStoppingError::InvalidInput(_))
    ));
    bad_dual_spec.dual_smooth_tau = 0.25;
    bad_dual_spec.spot.d[0] = f64::NAN;
    assert!(matches!(
        price_signature_bermudan_option(&bad_dual_spec),
        Err(SignatureStoppingError::InvalidInput(_))
    ));

    let guard = TapeScope::guard_with_capacity(256);
    let s_tv = TapeScope::with_active(|t| t.input(100.0));
    let snap = TapeScope::with_active(|t| t.len());
    let bad_tape_spec = SignatureBermudanSpec {
        spot: s_tv,
        strike: TapeVar::from_f64(100.0),
        rate: TapeVar::from_f64(0.03),
        dividend: TapeVar::from_f64(0.0),
        vol: TapeVar::from_f64(0.2),
        maturity: TapeVar::from_f64(1.0),
        is_call: false,
        n_steps: 4,
        n_train_paths: 16,
        n_eval_paths: 16,
        antithetic: true,
        seed: 42,
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 2,
        augmentation: StateAugmentationMode::TimeState,
        ridge_lambda: 1e-3,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: -0.1,
        payoff_smoothing_width: 0.0,
    };
    assert!(price_signature_bermudan_option(&bad_tape_spec).is_err());
    assert_eq!(TapeScope::with_active(|t| t.len()), snap);
    if let Some(mut t) = guard.stop() {
        t.clear();
    }
}

#[test]
fn gbm_path_preserves_finite_spot_when_growth_exceeds_binary64_range() {
    for (spot, dividend) in [(1e-300, -720.0_f64), (1e300, 750.0)] {
        let paths = simulate_gbm_batch(spot, 0.0, 0.0, dividend, 1, 1.0, 1, false, 42).unwrap();
        let half = (-0.5 * dividend).exp();
        let expected = spot * half * half;
        assert!((paths.states[0][1][0] / expected - 1.0).abs() < 1e-15);
    }
}

#[test]
fn signature_bermudan_averages_primal_and_smooth_dual_tangents() {
    let d = Dual::<1>::from_value;
    let spec = SignatureBermudanSpec {
        spot: Dual {
            val: 100.,
            d: [1e308],
        },
        strike: d(1.),
        rate: d(0.),
        dividend: d(0.),
        vol: d(0.),
        maturity: d(1.),
        is_call: true,
        n_steps: 1,
        n_train_paths: 4,
        n_eval_paths: 4,
        antithetic: true,
        seed: 0,
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 1,
        augmentation: StateAugmentationMode::TimeState,
        ridge_lambda: 1e-8,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: 1e-8,
        payoff_smoothing_width: 0.,
    };
    let result = price_signature_bermudan_option(&spec).unwrap();
    assert_eq!(result.primal_value.d[0], 1e308);
    assert_eq!(result.dual_smooth_value.unwrap().d[0], 1e308);
    assert_eq!(
        result.dual_smooth_value.unwrap().val,
        99. + spec.dual_smooth_tau * std::f64::consts::LN_2
    );
    let mut sharp = SignatureBermudanSpec {
        vol: d(0.2),
        spot: Dual {
            val: 100.,
            d: [1e5],
        },
        ..spec
    };
    let reference = price_signature_bermudan_option(&sharp).unwrap();
    sharp.dual_smooth_tau = 1e-310;
    let narrow = price_signature_bermudan_option(&sharp).unwrap();
    assert_eq!(
        narrow.dual_smooth_value.map(Dual::into_parts),
        reference.dual_smooth_value.map(Dual::into_parts)
    );
}

#[test]
fn signature_gbm_rescales_drift_before_squaring_extreme_volatility() {
    let normal = simulate_gbm_batch(100., 2.5, 0., 0., 2, 1., 4, true, 7).unwrap();
    let short = simulate_gbm_batch(100., 2.5e154, 0., 0., 2, 1e-308, 4, true, 7).unwrap();
    for (a, b) in normal
        .states
        .iter()
        .flatten()
        .zip(short.states.iter().flatten())
    {
        assert!((b[0] / a[0] - 1.).abs() < 1e-13);
    }
}

fn one_step_signature_call<T: Real>(dividend: T) -> SignatureBermudanSpec<T> {
    let c = T::from_f64;
    SignatureBermudanSpec {
        spot: c(110.),
        strike: c(100.),
        rate: c(0.),
        dividend,
        vol: c(0.),
        maturity: c(1.),
        is_call: true,
        n_steps: 1,
        n_train_paths: 32,
        n_eval_paths: 12,
        antithetic: true,
        seed: 7,
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 1,
        augmentation: StateAugmentationMode::TimeState,
        ridge_lambda: 1e-4,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: 1e-2,
        payoff_smoothing_width: 0.,
    }
}

#[test]
fn signature_stopping_keeps_third_order_carry_in_both_estimates() {
    let q = ql_ad::Jet1::<Dual2<1>>::variable(Dual2::variable(-0.1, 0));
    let m = price_signature_bermudan_option(&one_step_signature_call(q)).unwrap();
    // Zero volatility and negative dividend yield make continuation certain.
    // The soft maximum differs by less than exp(-1000).
    for pv in [m.primal_value, m.dual_smooth_value.unwrap()] {
        assert!((pv.dv.d2[0][0] + 110. * 0.1_f64.exp()).abs() < 2e-12);
    }
}

#[test]
fn sub_ulp_atm_movements_select_the_correct_signature_payoff() {
    let c = Dual::<1>::from_value;
    let vol = 1e-20;
    let m = price_signature_bermudan_option(&SignatureBermudanSpec {
        spot: Dual::variable(1., 0),
        strike: c(1.),
        vol: c(vol),
        n_eval_paths: 256,
        ..one_step_signature_call(c(0.))
    })
    .unwrap();
    let rng = PhiloxRng::new(7 + 1_000_000);
    let expected = (0..128).map(|p| rng.normal4(p, 0)[0].abs()).sum::<f64>() / 256.;
    assert!((m.primal_value.val / vol - expected).abs() < 1e-14);
    assert_eq!(m.primal_value.d[0], 0.5);
}

#[test]
fn nested_signature_risk_keeps_the_scalar_dual_value() {
    fn envelope<T: Real>(dividend: T) -> f64 {
        let c = T::from_f64;
        price_signature_bermudan_option(&SignatureBermudanSpec {
            spot: c(113.),
            rate: c(0.05_f64.next_down()),
            vol: c(0.205_f64.next_up()),
            n_steps: 3,
            n_train_paths: 8,
            n_eval_paths: 4,
            seed: 14,
            dual_smooth_tau: 16.384,
            ..one_step_signature_call(dividend)
        })
        .unwrap()
        .dual_smooth_value
        .unwrap()
        .val()
    }
    let dividend = ql_ad::Jet1::<Dual2<1>>::variable(Dual2::variable(0.095, 0));
    assert_eq!(envelope(dividend), envelope(0.095));
}

#[test]
fn signature_smoothing_retains_curvature_inside_the_money() {
    let c = Dual2::<1>::from_value;
    let m = price_signature_bermudan_option(&SignatureBermudanSpec {
        spot: Dual2::variable(2., 0),
        strike: c(1.),
        payoff_smoothing_width: 1e-8,
        ..one_step_signature_call(c(0.))
    })
    .unwrap();
    for pv in [m.primal_value, m.dual_smooth_value.unwrap()] {
        assert!((pv.d2[0][0] / 5e-17 - 1.).abs() < 1e-13, "{pv:?}");
    }
}

#[test]
fn signature_envelope_preserves_large_and_small_cash_derivatives_at_a_tie() {
    use ql_ad::Jet1;
    type J = Jet1<Jet1<Dual2<1>>>;
    let q = J::variable(Jet1::variable(Dual2::variable(0., 0)));
    for unit in [1., 1e160, 1e-160] {
        let m = price_signature_bermudan_option(&SignatureBermudanSpec {
            spot: J::from_f64(2. * unit),
            strike: J::from_f64(unit),
            dual_smooth_tau: unit,
            ..one_step_signature_call(q)
        })
        .unwrap();
        // Per unit the dual is 1 + ln(1 + exp(2(exp(−q) − 1))).
        let v = m.dual_smooth_value.unwrap();
        assert!(
            (v.dv.dv.d2[0][0] / unit - 6.).abs() < 1e-12,
            "{unit:e} {v:?}"
        );
    }
}

#[test]
fn signature_bermudan_replays_the_held_out_terminal_contact() {
    // At the higher terminal point the exact call payoff keeps its left operand
    // on equality. A second GBM simulation can move this contact by one ulp.
    let paths = simulate_gbm_batch(100.0, 0.2, 0.05, 0.01, 1, 1.0, 2, true, 1_000_004).unwrap();
    let strike = paths.states[0][1][0].max(paths.states[1][1][0]);
    for compute_dual in [false, true] {
        let result = price_signature_bermudan_option(&SignatureBermudanSpec {
            spot: Dual::<1>::from_f64(100.0),
            strike: Dual::variable(strike, 0),
            rate: Dual::from_f64(0.05),
            dividend: Dual::from_f64(0.01),
            vol: Dual::from_f64(0.2),
            maturity: Dual::one(),
            is_call: true,
            n_steps: 1,
            n_train_paths: 32,
            n_eval_paths: 2,
            antithetic: true,
            seed: 4,
            basis_kind: SignatureBasisKind::TruncatedSignature,
            truncation_level: 1,
            augmentation: StateAugmentationMode::TimeState,
            ridge_lambda: 1e-3,
            compute_dual,
            dual_lambda: 1e-4,
            dual_smooth_tau: 0.25,
            payoff_smoothing_width: 0.0,
        })
        .unwrap();
        assert_eq!(result.primal_value.val, 0.0);
        assert_eq!(result.primal_value.d[0], -0.5 * (-0.05_f64).exp());
    }
}

#[test]
fn signature_bermudan_weak_duality_scale_invariance_and_dual_ad() {
    // 1. OTM put with smooth_w = 2.0 must satisfy weak duality (primal <= dual_exact_upper_bound).
    let otm_spec = SignatureBermudanSpec {
        spot: 140.0_f64,
        strike: 100.0,
        rate: 0.05,
        dividend: 0.0,
        vol: 0.05,
        maturity: 1.0,
        is_call: false,
        n_steps: 8,
        n_train_paths: 1_024,
        n_eval_paths: 2_048,
        antithetic: true,
        seed: 42,
        basis_kind: SignatureBasisKind::TruncatedSignature,
        truncation_level: 3,
        augmentation: StateAugmentationMode::PayoffExtended,
        ridge_lambda: 1e-3,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.25,
        payoff_smoothing_width: 2.0,
    };
    let otm_res = price_signature_bermudan_option(&otm_spec).unwrap();
    let otm_upper = otm_res.dual_exact_upper_bound.unwrap();
    let otm_se = otm_res.primal_se.hypot(otm_res.dual_se.unwrap());
    assert!(
        otm_res.primal_value <= otm_upper + 3.0 * otm_se,
        "weak duality violated: primal={} > upper={} (se={})",
        otm_res.primal_value,
        otm_upper,
        otm_se
    );

    // 2. Scaling spot and all cash-valued inputs preserves the exercise policy and bounds.
    let unit_spec = SignatureBermudanSpec {
        spot: 100.0_f64,
        strike: 100.0,
        rate: 0.05,
        dividend: 0.0,
        vol: 0.25,
        maturity: 1.0,
        is_call: false,
        n_steps: 8,
        n_train_paths: 1_024,
        n_eval_paths: 1_024,
        antithetic: true,
        seed: 123,
        basis_kind: SignatureBasisKind::TruncatedLogSignature,
        truncation_level: 2,
        augmentation: StateAugmentationMode::PayoffExtended,
        ridge_lambda: 1e-3,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.25,
        payoff_smoothing_width: 0.5,
    };
    let u_res = price_signature_bermudan_option(&unit_spec).unwrap();
    for scale in [1e-6, 1e-14, 1e-170] {
        let scaled_spec = SignatureBermudanSpec {
            spot: unit_spec.spot * scale,
            strike: unit_spec.strike * scale,
            dual_smooth_tau: unit_spec.dual_smooth_tau * scale,
            payoff_smoothing_width: unit_spec.payoff_smoothing_width * scale,
            ..unit_spec.clone()
        };
        let s_res = price_signature_bermudan_option(&scaled_spec).unwrap();
        assert!(
            (s_res.primal_value / scale - u_res.primal_value).abs() < 1e-6,
            "primal scale drift: {} vs {}",
            s_res.primal_value / scale,
            u_res.primal_value
        );
        assert!(
            (s_res.dual_smooth_value.unwrap() / scale - u_res.dual_smooth_value.unwrap()).abs()
                < 1e-5,
            "dual_smooth scale drift: {} vs {}",
            s_res.dual_smooth_value.unwrap() / scale,
            u_res.dual_smooth_value.unwrap()
        );
        assert!(
            (s_res.dual_exact_upper_bound.unwrap() / scale - u_res.dual_exact_upper_bound.unwrap())
                .abs()
                < 1e-5,
            "dual_exact scale drift: {} vs {}",
            s_res.dual_exact_upper_bound.unwrap() / scale,
            u_res.dual_exact_upper_bound.unwrap()
        );
    }

    // 3. ATM put dual_smooth_value AD vs CRN FD & TapeVar parity (both TruncatedSignature and TruncatedLogSignature).
    let (s0, k0, r0, q0, v0, t0) = (100.0, 100.0, 0.05, 0.0, 0.25, 1.0);
    for (basis_kind, level) in [
        (SignatureBasisKind::TruncatedSignature, 3),
        (SignatureBasisKind::TruncatedLogSignature, 3),
    ] {
        let dual_spec = SignatureBermudanSpec {
            spot: Dual::<3>::variable(s0, 0),
            strike: Dual::<3>::from_f64(k0),
            rate: Dual::<3>::variable(r0, 1),
            dividend: Dual::<3>::from_f64(q0),
            vol: Dual::<3>::variable(v0, 2),
            maturity: Dual::<3>::from_f64(t0),
            is_call: false,
            n_steps: 8,
            n_train_paths: 1_024,
            n_eval_paths: 1_024,
            antithetic: true,
            seed: 77,
            basis_kind,
            truncation_level: level,
            augmentation: StateAugmentationMode::PayoffExtended,
            ridge_lambda: 1e-3,
            compute_dual: true,
            dual_lambda: 1e-4,
            dual_smooth_tau: 0.5,
            payoff_smoothing_width: 0.5,
        };
        let dual_res = price_signature_bermudan_option(&dual_spec).unwrap();
        let d_env = dual_res.dual_smooth_value.unwrap();

        let make_f64 = |spot: f64, rate: f64, vol: f64| SignatureBermudanSpec {
            spot,
            strike: k0,
            rate,
            dividend: q0,
            vol,
            maturity: t0,
            is_call: false,
            n_steps: 8,
            n_train_paths: 1_024,
            n_eval_paths: 1_024,
            antithetic: true,
            seed: 77,
            basis_kind,
            truncation_level: level,
            augmentation: StateAugmentationMode::PayoffExtended,
            ridge_lambda: 1e-3,
            compute_dual: true,
            dual_lambda: 1e-4,
            dual_smooth_tau: 0.5,
            payoff_smoothing_width: 0.5,
        };
        let hs = 1e-2;
        let hv = 1e-3;
        let fd_s = (price_signature_bermudan_option(&make_f64(s0 + hs, r0, v0))
            .unwrap()
            .dual_smooth_value
            .unwrap()
            - price_signature_bermudan_option(&make_f64(s0 - hs, r0, v0))
                .unwrap()
                .dual_smooth_value
                .unwrap())
            / (2.0 * hs);
        let fd_v = (price_signature_bermudan_option(&make_f64(s0, r0, v0 + hv))
            .unwrap()
            .dual_smooth_value
            .unwrap()
            - price_signature_bermudan_option(&make_f64(s0, r0, v0 - hv))
                .unwrap()
                .dual_smooth_value
                .unwrap())
            / (2.0 * hv);
        assert!(
            d_env.d[0] < -0.25 && d_env.d[0] > -0.60,
            "{basis_kind:?} dual_smooth_value Delta out of range: {}",
            d_env.d[0]
        );
        assert!(
            d_env.d[2] > 25.0 && d_env.d[2] < 55.0,
            "{basis_kind:?} dual_smooth_value Vega out of range: {}",
            d_env.d[2]
        );
        if basis_kind == SignatureBasisKind::TruncatedLogSignature {
            assert!(
                (d_env.d[0] - fd_s).abs() < 2e-2,
                "LogSig dual_smooth d/dS AD={} vs FD={fd_s}",
                d_env.d[0]
            );
            assert!(
                (d_env.d[2] - fd_v).abs() < 1.0,
                "LogSig dual_smooth d/dvol AD={} vs FD={fd_v}",
                d_env.d[2]
            );
        }

        // Reverse-mode TapeVar must match Dual<3> on dual_smooth_value to machine precision.
        let guard = TapeScope::guard();
        let s_tv = TapeScope::with_active(|t| t.input(s0));
        let r_tv = TapeScope::with_active(|t| t.input(r0));
        let v_tv = TapeScope::with_active(|t| t.input(v0));
        let tv_spec = SignatureBermudanSpec {
            spot: s_tv,
            strike: TapeVar::from_f64(k0),
            rate: r_tv,
            dividend: TapeVar::from_f64(q0),
            vol: v_tv,
            maturity: TapeVar::from_f64(t0),
            is_call: false,
            n_steps: 8,
            n_train_paths: 1_024,
            n_eval_paths: 1_024,
            antithetic: true,
            seed: 77,
            basis_kind,
            truncation_level: level,
            augmentation: StateAugmentationMode::PayoffExtended,
            ridge_lambda: 1e-3,
            compute_dual: true,
            dual_lambda: 1e-4,
            dual_smooth_tau: 0.5,
            payoff_smoothing_width: 0.5,
        };
        let tv_res = price_signature_bermudan_option(&tv_spec).unwrap();
        let tape = guard.stop().expect("active ArenaTape");
        let adj = tape.gradient_from(tv_res.dual_smooth_value.unwrap());
        assert!((tv_res.dual_smooth_value.unwrap().val() - d_env.val).abs() < 1e-12);
        assert!((adj.gradient(s_tv) - d_env.d[0]).abs() < 1e-10);
        assert!((adj.gradient(r_tv) - d_env.d[1]).abs() < 1e-10);
        assert!((adj.gradient(v_tv) - d_env.d[2]).abs() < 1e-10);
    }
}

fn word_flat_index(channels: usize, word: &[usize]) -> usize {
    let mut offset = 0usize;
    let mut pow_c = 1usize;
    for _ in 0..word.len() {
        offset += pow_c;
        pow_c *= channels;
    }
    let mut rel = 0usize;
    for &ch in word {
        rel = rel * channels + ch;
    }
    offset + rel
}

fn shuffle_words(u: &[usize], v: &[usize]) -> Vec<Vec<usize>> {
    if u.is_empty() {
        return vec![v.to_vec()];
    }
    if v.is_empty() {
        return vec![u.to_vec()];
    }
    let mut out = Vec::new();
    for mut tail in shuffle_words(&u[1..], v) {
        let mut w = Vec::with_capacity(1 + tail.len());
        w.push(u[0]);
        w.append(&mut tail);
        out.push(w);
    }
    for mut tail in shuffle_words(u, &v[1..]) {
        let mut w = Vec::with_capacity(1 + tail.len());
        w.push(v[0]);
        w.append(&mut tail);
        out.push(w);
    }
    out
}

#[test]
fn higher_order_signatures_n5_n6_chen_scaling_polynomial_and_stopping() {
    // 1. Exact tensor & Witt Lyndon log-signature dimensions for N = 5, 6, 7.
    let expected_c2_sig = [(5, 63usize), (6, 127), (7, 255)];
    let expected_c2_log = [(5, 14usize), (6, 23), (7, 41)];
    for (&(lvl, exp_sig), &(_, exp_log)) in expected_c2_sig.iter().zip(&expected_c2_log) {
        assert_eq!(signature_dimension(2, lvl).unwrap(), exp_sig);
        assert_eq!(log_signature_dimension(2, lvl).unwrap(), exp_log);
        assert_eq!(LyndonBasis::new(2, lvl).unwrap().dimension(), exp_log);
    }
    let expected_c3_sig = [(5, 364usize), (6, 1093), (7, 3280)];
    let expected_c3_log = [(5, 80usize), (6, 196), (7, 508)];
    for (&(lvl, exp_sig), &(_, exp_log)) in expected_c3_sig.iter().zip(&expected_c3_log) {
        assert_eq!(signature_dimension(3, lvl).unwrap(), exp_sig);
        assert_eq!(log_signature_dimension(3, lvl).unwrap(), exp_log);
        assert_eq!(LyndonBasis::new(3, lvl).unwrap().dimension(), exp_log);
    }
    assert_eq!(signature_dimension(4, 5).unwrap(), 1365);
    assert_eq!(signature_dimension(4, 6).unwrap(), 5461);

    // 2. Chen's identity, time-reversal inverse, scaling homogeneity, shuffle product,
    //    and Lyndon Lie roundtrip at N = 5 and N = 6 for a 3-channel path.
    let path_x = vec![
        vec![0.0, 1.0, -0.5],
        vec![0.25, 1.35, -0.15],
        vec![0.55, 0.90, 0.40],
        vec![0.80, 1.60, 0.10],
    ];
    let path_y = vec![
        vec![0.80, 1.60, 0.10],
        vec![1.05, 1.20, -0.35],
        vec![1.40, 2.05, 0.55],
        vec![1.75, 1.75, 0.25],
    ];
    let mut path_xy = path_x.clone();
    path_xy.extend_from_slice(&path_y[1..]);
    let mut path_x_rev = path_x.clone();
    path_x_rev.reverse();

    let lambda = 1.35_f64;
    let path_xy_scaled: Vec<Vec<f64>> = path_xy
        .iter()
        .map(|pt| pt.iter().map(|&v| v * lambda).collect())
        .collect();

    for level in [5usize, 6usize] {
        let sig_x = compute_path_signatures(&path_x, level)
            .unwrap()
            .pop()
            .unwrap();
        let sig_y = compute_path_signatures(&path_y, level)
            .unwrap()
            .pop()
            .unwrap();
        let sig_xy = compute_path_signatures(&path_xy, level)
            .unwrap()
            .pop()
            .unwrap();
        let prod_xy = tensor_product_truncated(&sig_x, &sig_y, 3, level).unwrap();
        assert_eq!(sig_xy.len(), signature_dimension(3, level).unwrap());
        for (idx, (&a, &b)) in sig_xy.iter().zip(&prod_xy).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "N={level} Chen mismatch at {idx}: {a} vs {b}"
            );
        }

        // Time-reversal inverse: S(X) \otimes S(\overleftarrow{X}) = 1.
        let sig_x_rev = compute_path_signatures(&path_x_rev, level)
            .unwrap()
            .pop()
            .unwrap();
        let inv_check = tensor_product_truncated(&sig_x, &sig_x_rev, 3, level).unwrap();
        let id = identity_signature(3, level).unwrap();
        for (idx, (&a, &b)) in inv_check.iter().zip(&id).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "N={level} inverse mismatch at {idx}: {a} vs {b}"
            );
        }

        // Scaling homogeneity: level-m coordinates scale by lambda^m.
        let sig_scaled = compute_path_signatures(&path_xy_scaled, level)
            .unwrap()
            .pop()
            .unwrap();
        let mut cursor = 0usize;
        let mut pow_c = 1usize;
        for m in 0..=level {
            let scale_m = lambda.powi(m as i32);
            for offset in 0..pow_c {
                let idx = cursor + offset;
                assert!(
                    (sig_scaled[idx] - sig_xy[idx] * scale_m).abs()
                        < 1e-11 * (1.0 + sig_scaled[idx].abs()),
                    "N={level} level-{m} scaling mismatch at {idx}: {} vs {}",
                    sig_scaled[idx],
                    sig_xy[idx] * scale_m
                );
            }
            cursor += pow_c;
            pow_c *= 3;
        }

        // Exact shuffle product identities reaching levels 5 and 6.
        let check_shuffle = |u: &[usize], v: &[usize]| {
            let lhs = sig_xy[word_flat_index(3, u)] * sig_xy[word_flat_index(3, v)];
            let rhs: f64 = shuffle_words(u, v)
                .iter()
                .map(|w| sig_xy[word_flat_index(3, w)])
                .sum();
            assert!(
                (lhs - rhs).abs() < 1e-12 * (1.0 + lhs.abs()),
                "N={level} shuffle ({u:?} sh {v:?}) mismatch: lhs={lhs} vs rhs={rhs}"
            );
        };
        check_shuffle(&[0, 1], &[1, 2, 0]); // level 5
        if level >= 6 {
            check_shuffle(&[0, 1, 2], &[2, 1, 0]); // level 6
        }

        // Lyndon Lie-algebra log-signature extraction, reconstruction, and exp(log(S)) == S.
        let basis = LyndonBasis::new(3, level).unwrap();
        let coords = basis.extract(&sig_xy).unwrap();
        assert_eq!(coords.len(), log_signature_dimension(3, level).unwrap());
        let log_direct = tensor_log_truncated(&sig_xy, 3, level).unwrap();
        let log_recon = basis.reconstruct_lie_tensor(&coords).unwrap();
        for (idx, (&a, &b)) in log_direct.iter().zip(&log_recon).enumerate() {
            assert!(
                (a - b).abs() < 1e-12 * (1.0 + a.abs()),
                "N={level} Lyndon reconstruction mismatch at {idx}: {a} vs {b}"
            );
        }
        let exp_log = tensor_exp_truncated(&log_recon, 3, level).unwrap();
        for (idx, (&a, &b)) in sig_xy.iter().zip(&exp_log).enumerate() {
            assert!(
                (a - b).abs() < 1e-11 * (1.0 + a.abs()),
                "N={level} exp(log(S)) mismatch at {idx}: {a} vs {b}"
            );
        }
    }

    // 3. Exact polynomial iterated integrals for X(t) = (t, t^2) on [0, 1] at levels 5 and 6.
    let n_grid = 2_000usize;
    let poly_path: Vec<Vec<f64>> = (0..=n_grid)
        .map(|k| {
            let t = (k as f64) / (n_grid as f64);
            vec![t, t * t]
        })
        .collect();
    let poly_sig = compute_path_signatures(&poly_path, 6)
        .unwrap()
        .pop()
        .unwrap();
    let poly_checks: &[(&[usize], f64, f64)] = &[
        (&[0, 0, 0, 0, 0], 1.0 / 120.0, 1e-13),
        (&[1, 1, 1, 1, 1], 1.0 / 120.0, 1e-13),
        (&[0, 0, 0, 0, 1], 1.0 / 72.0, 5e-6),
        (&[1, 0, 0, 0, 0], 1.0 / 360.0, 5e-6),
        (&[0, 1, 0, 1, 0], 1.0 / 126.0, 5e-6),
        (&[0, 0, 0, 0, 0, 0], 1.0 / 720.0, 1e-13),
        (&[0, 0, 0, 0, 0, 1], 1.0 / 420.0, 5e-6),
        (&[0, 1, 0, 1, 0, 1], 1.0 / 567.0, 5e-6),
        (&[1, 1, 0, 0, 1, 0], 1.0 / 2160.0, 5e-6),
    ];
    for &(word, expected, tol) in poly_checks {
        let actual = poly_sig[word_flat_index(2, word)];
        assert!(
            (actual - expected).abs() < tol,
            "poly integral S^{word:?}: actual={actual:.12e} vs expected={expected:.12e}"
        );
    }

    // 4. Optimal stopping with truncation_level = 5 (both TruncatedSignature and TruncatedLogSignature)
    //    on rough fBm H = 0.2, plus Real-generic Dual<2>/TapeVar Bermudan AD at N = 5.
    let fbm_train = simulate_fbm_cholesky(0.2, 24, 1.0, 2_048, true, 5_501).unwrap();
    let fbm_eval = simulate_fbm_cholesky(0.2, 24, 1.0, 2_048, true, 5_502).unwrap();

    for (basis_kind, expected_dim) in [
        (SignatureBasisKind::TruncatedSignature, 63usize),
        (SignatureBasisKind::TruncatedLogSignature, 15usize),
    ] {
        let primal_cfg = SignaturePrimalConfig {
            basis_kind,
            truncation_level: 5,
            augmentation: StateAugmentationMode::TimeState,
            itm_only: false,
            allow_exercise_at_zero: true,
            discount_rate: 0.0,
            ridge_lambda: 1e-3,
        };
        let dual_cfg = SignatureDualConfig {
            basis_kind,
            truncation_level: 5,
            augmentation: StateAugmentationMode::TimeState,
            discount_rate: 0.0,
            allow_exercise_at_zero: true,
            dual_lambda: 1e-4,
            lse_temperatures: vec![0.1, 0.02, 0.005],
            max_iters_per_stage: 50,
        };
        let rep = solve_signature_primal_dual_bounds(
            &fbm_train,
            &fbm_eval,
            &primal_cfg,
            &dual_cfg,
            |_step, _t, x| x[0],
        )
        .unwrap();
        assert_eq!(rep.primal.feature_dimension, expected_dim);
        assert!(
            rep.lower_bound > 0.45,
            "N=5 {basis_kind:?} primal lower bound too low: {}",
            rep.lower_bound
        );
        assert!(rep.max_martingale_drift_abs < 8e-3);
        let se = rep.lower_se.hypot(rep.upper_se);
        assert!(
            rep.lower_bound <= rep.upper_bound + 2.5 * se,
            "N=5 {basis_kind:?} primal-dual ordering violated: L={} U={} se={se}",
            rep.lower_bound,
            rep.upper_bound
        );
    }

    // Real-generic Bermudan AD at N = 5 exercises step_signature_level_rec with Dual<2> and TapeVar.
    let (s0, v0) = (100.0, 0.22);
    let dual_spec = SignatureBermudanSpec {
        spot: Dual::<2>::variable(s0, 0),
        strike: Dual::<2>::from_f64(100.0),
        rate: Dual::<2>::from_f64(0.05),
        dividend: Dual::<2>::from_f64(0.0),
        vol: Dual::<2>::variable(v0, 1),
        maturity: Dual::<2>::from_f64(1.0),
        is_call: false,
        n_steps: 6,
        n_train_paths: 512,
        n_eval_paths: 512,
        antithetic: true,
        seed: 5_005,
        basis_kind: SignatureBasisKind::TruncatedLogSignature,
        truncation_level: 5,
        augmentation: StateAugmentationMode::TimeState,
        ridge_lambda: 1e-3,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.4,
        payoff_smoothing_width: 0.5,
    };
    let dual_res = price_signature_bermudan_option(&dual_spec).unwrap();
    let d_env = dual_res.dual_smooth_value.unwrap();

    let guard = TapeScope::guard();
    let (s_tv, v_tv) = TapeScope::with_active(|t| (t.input(s0), t.input(v0)));
    let tv_spec = SignatureBermudanSpec {
        spot: s_tv,
        strike: TapeVar::from_f64(100.0),
        rate: TapeVar::from_f64(0.05),
        dividend: TapeVar::from_f64(0.0),
        vol: v_tv,
        maturity: TapeVar::from_f64(1.0),
        is_call: false,
        n_steps: 6,
        n_train_paths: 512,
        n_eval_paths: 512,
        antithetic: true,
        seed: 5_005,
        basis_kind: SignatureBasisKind::TruncatedLogSignature,
        truncation_level: 5,
        augmentation: StateAugmentationMode::TimeState,
        ridge_lambda: 1e-3,
        compute_dual: true,
        dual_lambda: 1e-4,
        dual_smooth_tau: 0.4,
        payoff_smoothing_width: 0.5,
    };
    let tv_res = price_signature_bermudan_option(&tv_spec).unwrap();
    let tape = guard.stop().expect("active ArenaTape");
    let adj = tape.gradient_from(tv_res.dual_smooth_value.unwrap());
    assert!((tv_res.dual_smooth_value.unwrap().val() - d_env.val).abs() < 1e-12);
    assert!((adj.gradient(s_tv) - d_env.d[0]).abs() < 1e-10);
    assert!((adj.gradient(v_tv) - d_env.d[1]).abs() < 1e-10);
}
